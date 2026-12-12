"""Pydantic v2 data models for quantization, inference serving, batching, and profiling."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class PrecisionMode(StrEnum):
    """Supported weight precision and post-training quantization schemes."""

    FP32 = "fp32"
    FP16 = "fp16"
    INT8_PER_TENSOR = "int8_per_tensor"
    INT8_PER_CHANNEL = "int8_per_channel"
    INT4_GROUP = "int4_group"


class QuantizationMetrics(BaseModel):
    """Compression and numerical fidelity metrics for a quantized weight set."""

    precision: PrecisionMode
    original_bytes: int
    quantized_bytes: int
    compression_ratio: float
    memory_reduction_pct: float
    weight_rmse: float
    cosine_similarity: float
    max_abs_error: float


class HardwareInfo(BaseModel):
    """Host hardware and current process memory snapshot."""

    cpu_model: str
    physical_cores: int
    logical_cores: int
    total_ram_gb: float
    process_rss_mb: float


class PredictRequest(BaseModel):
    """Single inference request payload for POST /predict."""

    features: list[float] = Field(min_length=1)
    priority: int = Field(default=0, ge=0, le=10)


class PredictResponse(BaseModel):
    """Inference prediction with batching and latency telemetry."""

    predicted_class: int
    probabilities: list[float]
    precision: PrecisionMode
    batch_size_executed: int = Field(ge=1)
    queue_wait_ms: float
    compute_ms: float
    total_ms: float


class BatcherStats(BaseModel):
    """Live telemetry counters for the dynamic micro-batching scheduler."""

    total_requests: int
    total_batches: int
    rejected_requests: int
    avg_batch_size: float
    current_queue_depth: int
    max_batch_size: int
    max_wait_ms: float
    max_queue_size: int


class ModelInfoResponse(BaseModel):
    """Metadata describing the loaded quantized model."""

    model_name: str
    input_dim: int
    hidden_dims: list[int]
    num_classes: int
    num_parameters: int
    precision: PrecisionMode
    weight_kb: float
    compression_ratio: float
    memory_reduction_pct: float


class PrecisionBenchmarkRow(BaseModel):
    """Single row of the precision vs. accuracy/memory/latency benchmark."""

    precision: PrecisionMode
    weight_kb: float
    compression_ratio: float
    memory_reduction_pct: float
    weight_rmse: float
    cosine_similarity: float
    task_accuracy: float
    accuracy_drop_pct: float
    throughput_samples_per_sec: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


class BatchSweepRow(BaseModel):
    """Single row of the dynamic micro-batching latency-vs-throughput sweep."""

    precision: PrecisionMode
    max_batch_size: int
    max_wait_ms: float
    concurrency: int
    total_requests: int
    avg_batch_size: float
    throughput_req_per_sec: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    rejected_requests: int
