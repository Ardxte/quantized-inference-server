"""Unit tests for DynamicMicroBatcher (coalescing, priority, backpressure) and FastAPI routes."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.routing import APIRoute

from src.batcher import DynamicMicroBatcher, QueueFullError
from src.model_runtime import QuantizedMLPClassifier
from src.schemas import PrecisionMode, PredictRequest
from src.server import create_app


def _small_model() -> QuantizedMLPClassifier:
    model = QuantizedMLPClassifier(input_dim=16, hidden_dims=[32], num_classes=4, seed=1)
    model.apply_quantization(PrecisionMode.INT8_PER_CHANNEL)
    return model


def test_dynamic_batcher_coalesces_concurrent_requests() -> None:
    model = _small_model()
    vec = np.ones(16, dtype=np.float32)

    with DynamicMicroBatcher(model=model, max_batch_size=8, max_wait_ms=15.0) as batcher:
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(lambda _: batcher.predict(vec), range(16)))

        stats = batcher.stats()

    assert len(responses) == 16
    assert stats.total_requests == 16
    assert stats.avg_batch_size > 1.0
    assert any(r.batch_size_executed > 1 for r in responses)


def test_dynamic_batcher_enforces_backpressure_queue_limit() -> None:
    class SlowModel(QuantizedMLPClassifier):
        def predict_batch(self, x: np.ndarray) -> np.ndarray:
            time.sleep(0.08)
            return super().predict_batch(x)

    model = SlowModel(input_dim=16, hidden_dims=[16], num_classes=4, seed=2)
    vec = np.ones(16, dtype=np.float32)

    with DynamicMicroBatcher(
        model=model,
        max_batch_size=1,
        max_wait_ms=0.0,
        max_queue_size=2,
    ) as batcher:
        futures = []
        rejected = 0
        for _ in range(12):
            try:
                futures.append(batcher.submit(vec))
            except QueueFullError:
                rejected += 1
        for fut in futures:
            fut.result(timeout=5.0)
        assert rejected > 0
        assert batcher.stats().rejected_requests == rejected


def test_fastapi_server_routes_and_validation() -> None:
    model = _small_model()
    app = create_app(model=model, max_batch_size=4, max_wait_ms=2.0)
    routes = {
        route.path: route.endpoint
        for route in app.routes
        if isinstance(route, APIRoute)
    }
    assert {"/health", "/model/info", "/metrics", "/predict"} <= set(routes)

    batcher: DynamicMicroBatcher = app.state.batcher
    batcher.start()
    try:
        health = routes["/health"]()
        assert health.status == "ok"
        assert health.precision == PrecisionMode.INT8_PER_CHANNEL

        info = routes["/model/info"]()
        assert info.input_dim == 16
        assert info.compression_ratio > 2.5

        resp = routes["/predict"](PredictRequest(features=[0.5] * 16, priority=3))
        assert 0 <= resp.predicted_class < 4
        assert abs(sum(resp.probabilities) - 1.0) < 1e-4

        with pytest.raises(HTTPException) as bad_dim:
            routes["/predict"](PredictRequest(features=[0.5] * 4))
        assert bad_dim.value.status_code == 422

        metrics = routes["/metrics"]()
        assert metrics.total_requests == 1
    finally:
        batcher.stop()
