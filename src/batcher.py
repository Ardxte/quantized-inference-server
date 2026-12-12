"""Dynamic micro-batching scheduler with priority queuing, timed flushes, and backpressure."""

from __future__ import annotations

import heapq
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np

from src.model_runtime import QuantizedMLPClassifier
from src.schemas import BatcherStats, PredictResponse


class QueueFullError(RuntimeError):
    """Raised when incoming load exceeds max_queue_size backpressure limit."""


@dataclass(order=True)
class _QueuedItem:
    sort_key: tuple[int, int]
    enqueued_ns: int = field(compare=False)
    features: np.ndarray = field(compare=False)
    future: Future[PredictResponse] = field(compare=False)


class DynamicMicroBatcher:
    """Thread-safe dynamic micro-batcher grouping concurrent requests into vectorized batches.

    Flushes whenever either:
    - Pending queue size reaches `max_batch_size`, OR
    - The oldest pending request has waited `max_wait_ms` milliseconds.

    Uses a bounded min-heap priority queue (`-priority, seq`) for priority scheduling
    and explicit backpressure (`QueueFullError`) when `max_queue_size` is reached.
    """

    def __init__(
        self,
        model: QuantizedMLPClassifier,
        max_batch_size: int = 16,
        max_wait_ms: float = 5.0,
        max_queue_size: int = 256,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1.")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be >= 0.")
        if max_queue_size < max_batch_size:
            raise ValueError("max_queue_size must be >= max_batch_size.")

        self.model = model
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.max_queue_size = max_queue_size

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._heap: list[_QueuedItem] = []
        self._seq = 0
        self._running = False
        self._worker: threading.Thread | None = None

        self._total_requests = 0
        self._total_batches = 0
        self._rejected_requests = 0

    def start(self) -> None:
        """Start the background batch-execution worker thread."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="dynamic-micro-batcher",
                daemon=True,
            )
            self._worker.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Gracefully drain pending requests and stop the worker thread."""
        with self._cond:
            if not self._running:
                return
            self._running = False
            self._cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=timeout)
            self._worker = None

    def __enter__(self) -> DynamicMicroBatcher:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def submit(
        self,
        features: list[float] | np.ndarray,
        priority: int = 0,
    ) -> Future[PredictResponse]:
        """Enqueue one inference request and return a Future resolving to PredictResponse."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.model.input_dim:
            raise ValueError(f"Expected 1D feature vector of length {self.model.input_dim}.")

        fut: Future[PredictResponse] = Future()
        now_ns = time.perf_counter_ns()

        with self._cond:
            if not self._running:
                raise RuntimeError("DynamicMicroBatcher is not running; call start() first.")
            if len(self._heap) >= self.max_queue_size:
                self._rejected_requests += 1
                raise QueueFullError(
                    f"Inference queue full ({self.max_queue_size} pending requests)."
                )

            self._seq += 1
            item = _QueuedItem(
                sort_key=(-priority, self._seq),
                enqueued_ns=now_ns,
                features=arr,
                future=fut,
            )
            heapq.heappush(self._heap, item)
            self._cond.notify()

        return fut

    def predict(
        self,
        features: list[float] | np.ndarray,
        priority: int = 0,
        timeout: float = 10.0,
    ) -> PredictResponse:
        """Submit a request and synchronously wait for its batched PredictResponse."""
        return self.submit(features=features, priority=priority).result(timeout=timeout)

    def _pop_next_batch(self) -> list[_QueuedItem]:
        """Wait until a batch is ready (capacity or max_wait_ms) and pop up to max_batch_size."""
        with self._cond:
            while self._running and not self._heap:
                self._cond.wait()

            if not self._heap:
                return []

            # Wait up to max_wait_ms from the earliest arrival to coalesce concurrent arrivals.
            while self._running and len(self._heap) < self.max_batch_size:
                oldest_ns = min(item.enqueued_ns for item in self._heap)
                elapsed_ms = (time.perf_counter_ns() - oldest_ns) / 1e6
                remaining_sec = (self.max_wait_ms - elapsed_ms) / 1000.0
                if remaining_sec <= 0.0:
                    break
                self._cond.wait(timeout=remaining_sec)

            count = min(len(self._heap), self.max_batch_size)
            return [heapq.heappop(self._heap) for _ in range(count)]

    def _worker_loop(self) -> None:
        while True:
            batch = self._pop_next_batch()
            if not batch:
                with self._lock:
                    if not self._running and not self._heap:
                        return
                continue

            exec_start_ns = time.perf_counter_ns()
            try:
                x_batch = np.stack([item.features for item in batch], axis=0)
                probs_batch = self.model.predict_batch(x_batch)
                exec_end_ns = time.perf_counter_ns()
                compute_ms = (exec_end_ns - exec_start_ns) / 1e6
                batch_len = len(batch)

                with self._lock:
                    self._total_batches += 1
                    self._total_requests += batch_len

                for idx, item in enumerate(batch):
                    probs = probs_batch[idx]
                    pred_cls = int(np.argmax(probs))
                    queue_wait_ms = max(0.0, (exec_start_ns - item.enqueued_ns) / 1e6)
                    total_ms = max(0.0, (exec_end_ns - item.enqueued_ns) / 1e6)
                    response = PredictResponse(
                        predicted_class=pred_cls,
                        probabilities=[round(float(p), 6) for p in probs],
                        precision=self.model.precision,
                        batch_size_executed=batch_len,
                        queue_wait_ms=round(queue_wait_ms, 3),
                        compute_ms=round(compute_ms, 3),
                        total_ms=round(total_ms, 3),
                    )
                    if not item.future.done():
                        item.future.set_result(response)
            except Exception as exc:  # noqa: BLE001
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)

    def stats(self) -> BatcherStats:
        """Return live throughput and queue depth metrics."""
        with self._lock:
            avg_bsz = (
                self._total_requests / self._total_batches if self._total_batches > 0 else 0.0
            )
            return BatcherStats(
                total_requests=self._total_requests,
                total_batches=self._total_batches,
                rejected_requests=self._rejected_requests,
                avg_batch_size=round(avg_bsz, 2),
                current_queue_depth=len(self._heap),
                max_batch_size=self.max_batch_size,
                max_wait_ms=self.max_wait_ms,
                max_queue_size=self.max_queue_size,
            )
