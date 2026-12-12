"""Hardware-aware latency, memory, accuracy, and dynamic-batching profiler."""

from __future__ import annotations

import platform
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psutil

from src.batcher import DynamicMicroBatcher, QueueFullError
from src.model_runtime import QuantizedMLPClassifier
from src.schemas import (
    BatchSweepRow,
    HardwareInfo,
    PrecisionBenchmarkRow,
    PrecisionMode,
)


def collect_hardware_info() -> HardwareInfo:
    """Capture host CPU, RAM, and current process RSS snapshot."""
    vm = psutil.virtual_memory()
    proc = psutil.Process()
    cpu_name = platform.processor() or platform.machine() or "unknown"
    return HardwareInfo(
        cpu_model=cpu_name,
        physical_cores=psutil.cpu_count(logical=False) or 1,
        logical_cores=psutil.cpu_count(logical=True) or 1,
        total_ram_gb=round(vm.total / (1024**3), 2),
        process_rss_mb=round(proc.memory_info().rss / (1024**2), 2),
    )


def benchmark_precisions(
    base_model: QuantizedMLPClassifier,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    precisions: Sequence[PrecisionMode] = (
        PrecisionMode.FP32,
        PrecisionMode.FP16,
        PrecisionMode.INT8_PER_TENSOR,
        PrecisionMode.INT8_PER_CHANNEL,
        PrecisionMode.INT4_GROUP,
    ),
    batch_size: int = 32,
    warmup_runs: int = 10,
    timed_runs: int = 60,
    group_size: int = 32,
) -> list[PrecisionBenchmarkRow]:
    """Benchmark weight compression, numerical fidelity, task accuracy, and speed per precision."""
    sample_batch = np.ascontiguousarray(x_eval[:batch_size], dtype=np.float32)
    actual_bsz = sample_batch.shape[0]

    fp32_accuracy = base_model.evaluate_accuracy(x_eval, y_eval)
    rows: list[PrecisionBenchmarkRow] = []

    for mode in precisions:
        q_model, q_metrics = base_model.clone_quantized(precision=mode, group_size=group_size)
        acc = q_model.evaluate_accuracy(x_eval, y_eval)
        acc_drop_pct = (fp32_accuracy - acc) * 100.0

        for _ in range(warmup_runs):
            q_model.predict_batch(sample_batch)

        latencies_ms: list[float] = []
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            q_model.predict_batch(sample_batch)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        lat_arr = np.array(latencies_ms, dtype=np.float64)
        total_sec = float(np.sum(lat_arr)) / 1000.0
        throughput = (timed_runs * actual_bsz) / max(total_sec, 1e-9)

        rows.append(
            PrecisionBenchmarkRow(
                precision=mode,
                weight_kb=round(q_metrics.quantized_bytes / 1024.0, 2),
                compression_ratio=q_metrics.compression_ratio,
                memory_reduction_pct=q_metrics.memory_reduction_pct,
                weight_rmse=q_metrics.weight_rmse,
                cosine_similarity=q_metrics.cosine_similarity,
                task_accuracy=round(acc, 4),
                accuracy_drop_pct=round(acc_drop_pct, 2),
                throughput_samples_per_sec=round(throughput, 1),
                p50_ms=round(float(np.percentile(lat_arr, 50)), 3),
                p95_ms=round(float(np.percentile(lat_arr, 95)), 3),
                p99_ms=round(float(np.percentile(lat_arr, 99)), 3),
            )
        )

    return rows


def benchmark_dynamic_batching(
    model: QuantizedMLPClassifier,
    x_eval: np.ndarray,
    batch_sizes: Sequence[int] = (1, 4, 8, 16, 32),
    max_wait_ms: float = 4.0,
    concurrency: int = 32,
    total_requests: int = 320,
) -> list[BatchSweepRow]:
    """Sweep max_batch_size under concurrent client load to map throughput vs. tail latency."""
    rows: list[BatchSweepRow] = []
    num_samples = x_eval.shape[0]

    for bsz in batch_sizes:
        wait_ms = 0.0 if bsz == 1 else max_wait_ms
        max_queue = max(512, total_requests)
        latencies_ms: list[float] = []
        rejected = 0

        with DynamicMicroBatcher(
            model=model,
            max_batch_size=bsz,
            max_wait_ms=wait_ms,
            max_queue_size=max_queue,
        ) as batcher:

            def _send(req_idx: int, active_batcher: DynamicMicroBatcher = batcher) -> float | None:
                vec = x_eval[req_idx % num_samples]
                try:
                    resp = active_batcher.predict(vec, priority=req_idx % 3)
                    return resp.total_ms
                except QueueFullError:
                    return None

            t_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                results = list(pool.map(_send, range(total_requests)))
            wall_sec = max(time.perf_counter() - t_start, 1e-9)

            stats = batcher.stats()

        for res in results:
            if res is None:
                rejected += 1
            else:
                latencies_ms.append(res)

        lat_arr = np.array(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
        completed = len(latencies_ms)
        rows.append(
            BatchSweepRow(
                precision=model.precision,
                max_batch_size=bsz,
                max_wait_ms=wait_ms,
                concurrency=concurrency,
                total_requests=completed,
                avg_batch_size=stats.avg_batch_size,
                throughput_req_per_sec=round(completed / wall_sec, 1),
                p50_ms=round(float(np.percentile(lat_arr, 50)), 3),
                p95_ms=round(float(np.percentile(lat_arr, 95)), 3),
                p99_ms=round(float(np.percentile(lat_arr, 99)), 3),
                rejected_requests=rejected,
            )
        )

    return rows


def format_precision_table(rows: list[PrecisionBenchmarkRow]) -> str:
    """Format precision benchmark results as a Markdown table."""
    header = (
        "| Precision | Weight KB | Compression | Mem Saved | Weight RMSE | Cos Sim "
        "| Accuracy | Acc Drop | Throughput (samples/s) | p50 (ms) | p99 (ms) |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [
        (
            f"| `{r.precision.value}` | {r.weight_kb:.1f} | {r.compression_ratio:.2f}x "
            f"| {r.memory_reduction_pct:.1f}% | {r.weight_rmse:.5f} | {r.cosine_similarity:.5f} "
            f"| {r.task_accuracy:.4f} | {r.accuracy_drop_pct:+.2f}% "
            f"| {r.throughput_samples_per_sec:,.1f} | {r.p50_ms:.2f} | {r.p99_ms:.2f} |"
        )
        for r in rows
    ]
    return "\n".join([header, sep, *lines])


def format_batch_sweep_table(rows: list[BatchSweepRow]) -> str:
    """Format dynamic micro-batching sweep results as a Markdown table."""
    header = (
        "| Max Batch | Wait (ms) | Avg Batch | Throughput (req/s) "
        "| p50 (ms) | p95 (ms) | p99 (ms) | Rejected |"
    )
    sep = "|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [
        (
            f"| {r.max_batch_size} | {r.max_wait_ms:.1f} | {r.avg_batch_size:.2f} "
            f"| {r.throughput_req_per_sec:,.1f} | {r.p50_ms:.2f} | {r.p95_ms:.2f} "
            f"| {r.p99_ms:.2f} | {r.rejected_requests} |"
        )
        for r in rows
    ]
    return "\n".join([header, sep, *lines])
