"""Reproducible precision & dynamic micro-batching benchmark runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model_runtime import QuantizedMLPClassifier, generate_synthetic_dataset  # noqa: E402
from src.profiler import (  # noqa: E402
    benchmark_dynamic_batching,
    benchmark_precisions,
    collect_hardware_info,
    format_batch_sweep_table,
    format_precision_table,
)
from src.schemas import PrecisionMode  # noqa: E402


def main() -> int:
    """Train baseline FP32 model, sweep precisions & dynamic batch sizes, save JSON report."""
    output_path = REPO_ROOT / "data" / "processed" / "benchmark_report.json"

    hw = collect_hardware_info()
    x_all, y_all = generate_synthetic_dataset(
        num_samples=1600,
        input_dim=128,
        num_classes=8,
        seed=42,
    )
    x_train, y_train = x_all[:1200], y_all[:1200]
    x_eval, y_eval = x_all[1200:], y_all[1200:]

    base_model = QuantizedMLPClassifier(
        input_dim=128,
        hidden_dims=[768, 768, 256],
        num_classes=8,
        seed=42,
    )
    base_model.fit(x_train, y_train, epochs=16, batch_size=64, lr=0.04, seed=42)

    precision_rows = benchmark_precisions(
        base_model=base_model,
        x_eval=x_eval,
        y_eval=y_eval,
        batch_size=32,
        warmup_runs=10,
        timed_runs=60,
    )

    int8_model, _ = base_model.clone_quantized(PrecisionMode.INT8_PER_CHANNEL)
    batch_rows = benchmark_dynamic_batching(
        model=int8_model,
        x_eval=x_eval,
        batch_sizes=(1, 4, 8, 16, 32),
        max_wait_ms=4.0,
        concurrency=32,
        total_requests=320,
    )

    report = {
        "hardware": hw.model_dump(),
        "model": base_model.model_info().model_dump(),
        "precision_sweep": [r.model_dump() for r in precision_rows],
        "dynamic_batching_sweep": [r.model_dump() for r in batch_rows],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"Hardware: {hw.cpu_model} | {hw.physical_cores}C/{hw.logical_cores}T | "
        f"{hw.total_ram_gb:.1f} GB RAM | RSS={hw.process_rss_mb:.1f} MB"
    )
    print(f"Model: {base_model.model_name} ({base_model.num_parameters:,} params)\n")
    print("## 1. Precision Quantization Benchmark (batch_size=32)")
    print(format_precision_table(precision_rows))
    print("\n## 2. Dynamic Micro-Batching Sweep (int8_per_channel, concurrency=32)")
    print(format_batch_sweep_table(batch_rows))
    print(f"\nSaved benchmark report to {output_path.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
