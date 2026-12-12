# AGENTS.md
## Commands (run from repo root)
- Activate/Python path: `.venv\Scripts\python.exe` (never use global Python)
- Install package: `.venv\Scripts\pip install <pkg>` (ask before adding new dependencies)
- Test, all: `.venv\Scripts\python.exe -m pytest -q`
- Test, one file: `.venv\Scripts\python.exe -m pytest path/to/test_file.py -q`
- Lint & format check: `.venv\Scripts\python.exe -m ruff check .`
- Run benchmark: `.venv\Scripts\python.exe eval/run_benchmark.py`
Run lint and tests for files you touched before calling a task done.

## Stack
Python 3.11+ (Windows; use `pathlib.Path`), Pydantic v2, NumPy, FastAPI, Uvicorn, httpx, psutil, pytest, ruff.

## Code style
- Type hints on all function signatures; Pydantic models or dataclasses for structured data.
- Keep functions small and pure where possible; separate quantization math, runtime, batching, and API/CLI.
- Keep unit tests fast and offline at $0 cost.

## Architecture
- `src/` core quantization, runtime, batching, profiler, and API · `tests/` fast unit tests · `eval/` benchmark sweeps · `data/` local outputs.
- `src/` must never import from `tests/` or `eval/`.
- Write benchmark outputs only to `data/processed/` or `artifacts/`.

## Workflow & Boundaries
- **Plan first:** For tasks touching >1 file, output a brief Implementation Plan and wait for approval before editing.
- Never hardcode API keys or local paths.
- Never commit `.env*`, `.venv/`, or large data/model files.
- Never silence errors with bare `except:` or alter test assertions just to make failing tests pass.

## Git
- Conventional commits: `feat:`, `fix:`, `chore:`, `docs:`.
- One logical feature per commit; keep diffs small and reviewable.
