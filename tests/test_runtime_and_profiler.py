"""Unit tests for QuantizedMLPClassifier training, profiler sweeps, and Ollama adapter."""

from __future__ import annotations

from typing import Any

import httpx

from src.model_runtime import (
    OllamaBenchmarkAdapter,
    QuantizedMLPClassifier,
    generate_synthetic_dataset,
)
from src.profiler import (
    benchmark_dynamic_batching,
    benchmark_precisions,
    collect_hardware_info,
    format_batch_sweep_table,
    format_precision_table,
)
from src.schemas import PrecisionMode


def test_trained_model_retains_accuracy_after_int8_and_int4_quantization() -> None:
    x_all, y_all = generate_synthetic_dataset(num_samples=400, input_dim=32, num_classes=4, seed=5)
    x_train, y_train = x_all[:300], y_all[:300]
    x_eval, y_eval = x_all[300:], y_all[300:]

    model = QuantizedMLPClassifier(input_dim=32, hidden_dims=[64, 32], num_classes=4, seed=5)
    model.fit(x_train, y_train, epochs=15, batch_size=32, lr=0.05, seed=5)

    fp32_acc = model.evaluate_accuracy(x_eval, y_eval)
    assert fp32_acc >= 0.85

    int8_model, _ = model.clone_quantized(PrecisionMode.INT8_PER_CHANNEL)
    int4_model, _ = model.clone_quantized(PrecisionMode.INT4_GROUP)
    assert int8_model.evaluate_accuracy(x_eval, y_eval) >= fp32_acc - 0.05
    assert int4_model.evaluate_accuracy(x_eval, y_eval) >= fp32_acc - 0.08


def test_profiler_precision_and_batch_sweeps() -> None:
    hw = collect_hardware_info()
    assert hw.logical_cores >= 1
    assert hw.total_ram_gb > 0.0

    x_eval, y_eval = generate_synthetic_dataset(num_samples=64, input_dim=32, num_classes=4, seed=9)
    model = QuantizedMLPClassifier(input_dim=32, hidden_dims=[64], num_classes=4, seed=9)

    p_rows = benchmark_precisions(
        base_model=model,
        x_eval=x_eval,
        y_eval=y_eval,
        precisions=(PrecisionMode.FP32, PrecisionMode.INT8_PER_CHANNEL, PrecisionMode.INT4_GROUP),
        batch_size=16,
        warmup_runs=2,
        timed_runs=5,
    )
    assert len(p_rows) == 3
    assert "| Precision |" in format_precision_table(p_rows)

    b_rows = benchmark_dynamic_batching(
        model=model,
        x_eval=x_eval,
        batch_sizes=(1, 4),
        max_wait_ms=2.0,
        concurrency=4,
        total_requests=16,
    )
    assert len(b_rows) == 2
    assert "| Max Batch |" in format_batch_sweep_table(b_rows)


def test_ollama_benchmark_adapter_mocked(monkeypatch: Any) -> None:
    def fake_post(self: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={
                "response": "INT8 maps FP32 weights to 8-bit integers.",
                "prompt_eval_count": 12,
                "eval_count": 40,
                "eval_duration": 2_000_000_000,
            },
            request=req,
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    adapter = OllamaBenchmarkAdapter()
    result = adapter.benchmark_prompt(model="llama3.2:3b")
    assert result.model == "llama3.2:3b"
    assert result.generated_tokens == 40
    assert result.tokens_per_sec == 20.0
