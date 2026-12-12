# Hardware-Aware Quantized Model Inference Server & Profiler

A low-latency model inference server and hardware profiler implementing **post-training quantization (FP32, FP16, per-tensor/per-channel INT8, and bit-packed group-wise INT4)**, a **thread-safe dynamic micro-batching scheduler with priority queuing and backpressure**, a **FastAPI serving layer**, and a **reproducible throughput/memory/p99-latency benchmark suite**.

---

## Architecture

```text
  Concurrent Clients (REST / Load Generator)
         │
         ▼
  FastAPI Server (src/server.py)
  ├─ POST /predict (priority + backpressure HTTP 503)
  ├─ GET  /model/info (precision, param count, compression ratio)
  └─ GET  /metrics & /health
         │
         ▼
  Dynamic Micro-Batcher (src/batcher.py)
  ├─ Bounded min-heap priority queue (-priority, seq)
  ├─ Condition-variable timed flush (max_batch_size OR max_wait_ms)
  └─ Explicit QueueFullError backpressure
         │
         ▼
  Quantized Runtime (src/model_runtime.py + src/quantization.py)
  ├─ FP32 baseline · FP16 · INT8 (per-tensor & per-channel) · Packed INT4 (group-wise)
  └─ Optional OllamaBenchmarkAdapter for profiling local GGUF models
         │
         ▼
  Hardware Profiler & Benchmarks (src/profiler.py + eval/run_benchmark.py)
```

---

## Benchmark Results (Intel Core i7-13620H, 10C/16T, 16 GB RAM, CPU)

Measured via `.venv\Scripts\python.exe eval/run_benchmark.py` on an 888,584-parameter multi-layer classifier (`128 -> 768 -> 768 -> 256 -> 8`):

### 1. Precision Quantization Sweep (`batch_size=32`)

| Precision | Weight KB | Compression | Mem Saved | Weight RMSE | Cos Sim | Accuracy | Acc Drop | Throughput (samples/s) | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 3,464.0 | 1.00x | 0.0% | 0.00000 | 1.00000 | 1.0000 | +0.00% | 6,534.4 | 2.34 | 28.97 |
| `fp16` | 1,732.0 | 2.00x | 50.0% | 0.00001 | 1.00000 | 1.0000 | +0.00% | 5,335.1 | 5.36 | 15.59 |
| `int8_per_tensor` | 866.0 | 4.00x | 75.0% | 0.00072 | 0.99994 | 1.0000 | +0.00% | 6,112.9 | 3.85 | 22.43 |
| `int8_per_channel` | 873.0 | 3.97x | 74.8% | 0.00046 | 0.99998 | 1.0000 | +0.00% | 6,011.8 | 4.16 | 16.66 |
| `int4_group` | 487.1 | 7.11x | 85.9% | 0.00620 | 0.99532 | 1.0000 | +0.00% | 2,191.1 | 13.06 | 37.19 |

### 2. Dynamic Micro-Batching Sweep (`int8_per_channel`, 32 concurrent clients)

| Max Batch | Wait (ms) | Avg Batch | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Rejected |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0 | 1.00 | 442.5 | 5.04 | 214.44 | 217.87 | 0 |
| 4 | 4.0 | 4.00 | 1,191.1 | 6.53 | 68.32 | 70.74 | 0 |
| 8 | 4.0 | 8.00 | 405.5 | 43.99 | 170.37 | 199.32 | 0 |
| 16 | 4.0 | 15.24 | 639.7 | 46.36 | 73.22 | 73.94 | 0 |
| 32 | 4.0 | 16.84 | 687.6 | 41.27 | 74.63 | 86.87 | 0 |

### Key Hardware & Systems Takeaways
* **Per-channel vs. per-tensor INT8:** Storing one FP32 scale per output channel adds <1% storage overhead (`873 KB` vs `866 KB`) while cutting weight RMSE by **36%** (`0.00072` → `0.00046`) and holding `p99` latency under `17ms`.
* **Memory vs. compute trade-off in INT4:** True 4-bit nibble packing shrinks weights by **85.9% (7.11× compression)** with `0.995` cosine similarity, but without a fused SIMD/AVX-512 INT4 GEMM kernel, software unpacking adds dequantization overhead (`2,191` vs `6,012 samples/s`)—highlighting why hardware-specific fused kernels matter in inference engines like `llama.cpp` and TensorRT.
* **Dynamic micro-batching sweet spot:** Coalescing concurrent requests into micro-batches (`max_batch_size=4, max_wait_ms=4.0`) boosted throughput by **2.69×** (`442.5` → `1,191.1 req/s`) while slashing `p99` tail latency by **67.5%** (`217.87ms` → `70.74ms`).

---

## Project Structure

```text
.
├── src/
│   ├── schemas.py        # Pydantic v2 models for quantization, serving, and profiling
│   ├── quantization.py   # FP32/FP16/INT8 (per-tensor & per-channel) + bit-packed group INT4
│   ├── model_runtime.py  # Quantized multi-layer neural runtime + Ollama GGUF benchmark adapter
│   ├── batcher.py        # Thread-safe priority dynamic micro-batcher with backpressure
│   ├── server.py         # FastAPI async inference server (/predict, /model/info, /metrics)
│   └── profiler.py       # CPU/RAM snapshot, precision sweep, and concurrent load generator
├── eval/
│   └── run_benchmark.py  # Reproducible precision & batching sweep -> data/processed/benchmark_report.json
├── tests/                # Fast offline unit tests (pytest)
└── data/processed/       # Generated benchmark reports
```

---

## Setup & Usage (Windows PowerShell)

1. **Create virtual environment & install dependencies:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\pip install -e ".[dev]"
   ```

2. **Run the precision & dynamic micro-batching benchmark:**
   ```powershell
   .venv\Scripts\python.exe eval/run_benchmark.py
   ```

3. **Start the inference server:**
   ```powershell
   .venv\Scripts\python.exe -m uvicorn src.server:create_app --factory --reload
   ```

4. **Run lint & unit tests:**
   ```powershell
   .venv\Scripts\python.exe -m ruff check .
   .venv\Scripts\python.exe -m pytest -q
   ```
