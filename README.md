# Quantized Inference Server & Profiler

A lightweight model inference server and CPU profiler built from scratch in Python and NumPy to study how post-training quantization (FP16, INT8, packed INT4) and dynamic micro-batching trade off memory footprint, throughput, and tail latency under concurrent load.

## Key results at a glance

Measured on an Intel Core i7-13620H (10C/16T, 16 GB RAM, CPU) across an 888K-parameter classifier (`128 -> 768 -> 768 -> 256 -> 8`):

- **74.8% smaller model weights with per-channel INT8:** `3,464 KB -> 873 KB` (`3.97x` compression) with `0%` accuracy drop, cutting weight error by **36%** vs. per-tensor INT8 at `<1%` extra storage cost.
- **85.9% smaller weights with bit-packed INT4:** `3,464 KB -> 487 KB` (`7.11x` compression) using 4-bit nibble packing (`0.995` cosine similarity)—while demonstrating the software unpacking bottleneck that motivates fused SIMD/AVX-512 kernels in production engines.
- **2.69x higher throughput & 67.5% lower p99 latency with dynamic micro-batching:** Grouping concurrent requests (`max_batch_size=4, max_wait_ms=4ms`) increased throughput from `442.5 -> 1,191.1 req/s` and cut `p99` latency from `217.9 ms -> 70.7 ms`.

## Quickstart (Windows PowerShell)

1. **Install dependencies:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\pip install -e ".[dev]"
   ```

2. **Start the inference server:**
   ```powershell
   .venv\Scripts\python.exe -m uvicorn src.server:create_app --factory --reload
   ```
   Open **`http://127.0.0.1:8000/docs`** for the interactive Swagger UI to try out `/model/info` (precision & compression stats), `/predict` (priority-queued inference), `/metrics` (live batcher stats), and `/health`.

3. **Run the full precision & micro-batching benchmark:**
   ```powershell
   .venv\Scripts\python.exe eval/run_benchmark.py
   ```

4. **Run lint and unit tests:**
   ```powershell
   .venv\Scripts\python.exe -m ruff check .
   .venv\Scripts\python.exe -m pytest -q
   ```

## How it works

```text
  Concurrent Clients (REST / Load Generator)
         │
         ▼
  FastAPI Server (src/server.py)
  ├─ POST /predict     (priority queuing + HTTP 503 backpressure)
  ├─ GET  /model/info  (precision, parameter count, compression ratio)
  └─ GET  /metrics & /health
         │
         ▼
  Dynamic Micro-Batcher (src/batcher.py)
  ├─ Bounded min-heap priority queue (-priority, seq)
  ├─ Timed flush on max_batch_size OR max_wait_ms
  └─ Explicit QueueFullError backpressure when saturated
         │
         ▼
  Quantized Runtime (src/model_runtime.py + src/quantization.py)
  ├─ FP32 · FP16 · INT8 (per-tensor & per-channel) · Packed INT4 (group-wise)
  └─ Optional OllamaBenchmarkAdapter for profiling local GGUF models
         │
         ▼
  Profiler & Benchmark Suite (src/profiler.py + eval/run_benchmark.py)
```

## Benchmark details

### 1. Precision quantization sweep (`batch_size=32`)

| Precision | Weight KB | Compression | Mem Saved | Weight RMSE | Cos Sim | Accuracy | Throughput (samples/s) | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 3,464.0 | 1.00x | 0.0% | 0.00000 | 1.00000 | 1.0000 | 6,534.4 | 2.34 | 28.97 |
| `fp16` | 1,732.0 | 2.00x | 50.0% | 0.00001 | 1.00000 | 1.0000 | 5,335.1 | 5.36 | 15.59 |
| `int8_per_tensor` | 866.0 | 4.00x | 75.0% | 0.00072 | 0.99994 | 1.0000 | 6,112.9 | 3.85 | 22.43 |
| `int8_per_channel` | 873.0 | 3.97x | 74.8% | 0.00046 | 0.99998 | 1.0000 | 6,011.8 | 4.16 | 16.66 |
| `int4_group` | 487.1 | 7.11x | 85.9% | 0.00620 | 0.99532 | 1.0000 | 2,191.1 | 13.06 | 37.19 |

### 2. Dynamic micro-batching sweep (`int8_per_channel`, 32 concurrent clients)

| Max Batch | Wait (ms) | Avg Batch | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Rejected |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0 | 1.00 | 442.5 | 5.04 | 214.44 | 217.87 | 0 |
| 4 | 4.0 | 4.00 | 1,191.1 | 6.53 | 68.32 | 70.74 | 0 |
| 8 | 4.0 | 8.00 | 405.5 | 43.99 | 170.37 | 199.32 | 0 |
| 16 | 4.0 | 15.24 | 639.7 | 46.36 | 73.22 | 73.94 | 0 |
| 32 | 4.0 | 16.84 | 687.6 | 41.27 | 74.63 | 86.87 | 0 |

## Takeaways & known limits

- **Why per-channel INT8 beats per-tensor:** Storing one FP32 scale per output channel adds almost zero memory (`873 KB` vs `866 KB`), cuts quantization RMSE by 36%, and keeps `p99` latency under `17 ms`.
- **Why INT4 is smaller but slower here:** Unpacking 4-bit nibbles in pure NumPy before matrix multiplication adds CPU overhead (`2,191` vs `6,012 samples/s`). That's why engines like `llama.cpp` and TensorRT rely on fused C++/SIMD/GPU INT4 GEMM kernels.
- **Why larger batches aren't always better:** On CPU, `max_batch_size=4` hits the sweet spot (`1,191 req/s`, `70.7 ms` p99). Pushing to `8`–`32` makes requests sit in the queue waiting for the batch to fill, raising `p50` from `6.5 ms` to `41–46 ms`.
- **Scope:** Uses a synthetic MLP classifier by default so benchmarks run offline in seconds with no weight downloads; real local GGUF models can be profiled via `OllamaBenchmarkAdapter`.

## Project layout

```text
.
├── src/
│   ├── schemas.py        # Pydantic v2 models for quantization, serving, and profiling
│   ├── quantization.py   # FP32/FP16/INT8 (per-tensor & per-channel) + bit-packed group INT4
│   ├── model_runtime.py  # Quantized multi-layer runtime + Ollama GGUF benchmark adapter
│   ├── batcher.py        # Thread-safe priority dynamic micro-batcher with backpressure
│   ├── server.py         # FastAPI inference server (/predict, /model/info, /metrics, /health)
│   └── profiler.py       # CPU/RAM snapshot, precision sweep, and concurrent load generator
├── eval/
│   └── run_benchmark.py  # Reproducible precision & batching sweep -> data/processed/benchmark_report.json
├── tests/                # Fast offline unit tests (pytest)
└── data/processed/       # Generated benchmark reports
```
