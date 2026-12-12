"""FastAPI inference server backed by DynamicMicroBatcher and runtime telemetry."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.batcher import DynamicMicroBatcher, QueueFullError
from src.model_runtime import QuantizedMLPClassifier, generate_synthetic_dataset
from src.schemas import (
    BatcherStats,
    ModelInfoResponse,
    PrecisionMode,
    PredictRequest,
    PredictResponse,
)


class HealthStatus(BaseModel):
    """Health check payload for GET /health."""

    status: str
    precision: PrecisionMode
    queue_depth: int


def build_default_model(
    precision: PrecisionMode = PrecisionMode.INT8_PER_CHANNEL,
) -> QuantizedMLPClassifier:
    """Create and quickly calibrate a default quantized model for serving."""
    x_data, y_data = generate_synthetic_dataset(num_samples=600, input_dim=128, num_classes=8)
    model = QuantizedMLPClassifier(input_dim=128, hidden_dims=[512, 512, 256], num_classes=8)
    model.fit(x_data, y_data, epochs=10, batch_size=64, lr=0.04)
    model.apply_quantization(precision=precision)
    return model


def create_app(
    model: QuantizedMLPClassifier | None = None,
    max_batch_size: int = 16,
    max_wait_ms: float = 5.0,
    max_queue_size: int = 256,
) -> FastAPI:
    """Build a FastAPI inference server wired to a DynamicMicroBatcher."""
    active_model = model or build_default_model()
    batcher = DynamicMicroBatcher(
        model=active_model,
        max_batch_size=max_batch_size,
        max_wait_ms=max_wait_ms,
        max_queue_size=max_queue_size,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        batcher.start()
        try:
            yield
        finally:
            batcher.stop()

    api = FastAPI(
        title="Hardware-Aware Quantized Inference Server",
        version="0.1.0",
        description="Dynamic micro-batching inference service with FP16/INT8/INT4 quantization.",
        lifespan=lifespan,
    )
    api.state.batcher = batcher
    api.state.model = active_model

    @api.get("/health", response_model=HealthStatus)
    def health() -> HealthStatus:
        return HealthStatus(
            status="ok",
            precision=active_model.precision,
            queue_depth=batcher.stats().current_queue_depth,
        )

    @api.get("/model/info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        return active_model.model_info()

    @api.get("/metrics", response_model=BatcherStats)
    def metrics() -> BatcherStats:
        return batcher.stats()

    @api.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        try:
            return batcher.predict(features=request.features, priority=request.priority)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except QueueFullError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return api
