# Changelog

All notable changes to EdgeBench are documented in this file.

## [1.0.0] - 2026-12-27

First stable release of EdgeBench, covering the full Apple M2 Air (8 GB) benchmark pipeline, artifacts, tests, and technical report.

### Added
- **Core profiler (`models.py`, `hardware.py`, `stats.py`):** Pydantic schemas, macOS `sysctl -n vm.swapusage` parser, CPU/RAM/swap telemetry sampling, linear-interpolated percentiles, and stage aggregation separating warmups and preserving failure counts.
- **Storage & client (`store.py`, `ollama.py`, `runner.py`):** SQLite WAL persistence (`runs`, `requests`, `telemetry`, `eval_results`), async NDJSON streaming client for Ollama (`TTFT`, `TPOT`, `tok/s`, reasoning `thinking` token handling, HTTP/timeout/JSON error capture), and `asyncio.Semaphore` concurrency sweep runner.
- **Suite & micro-evals (`config.py`, `evals.py`):** Declarative JSON suite configs, isolated cold-load measurement (`keep_alive=0`), and 10 deterministic micro-evaluation tasks graded without an LLM judge.
- **Reporting & figures (`report.py`):** Exporters for JSON, CSV, GitHub-flavored Markdown, `booktabs` LaTeX tables, and print-clean monochrome Matplotlib plots (`tradeoffs.png`, `drift.png`).
- **Sustained drift mode (`edgebench drift`):** Zero-cooldown repeated decode loop with ordinary least-squares throughput slope (`tok/s/min`), first-vs-last quartile comparison, and RAM/swap time-series figure.
- **Packaging, CI & docs:** `uv` lockfile (Python 3.12 pinned), `Dockerfile`, GitHub Actions CI across Python 3.11-3.13, 16 unit tests, controlled `Q4_K_M` vs `Q8_0` vs `7B Q4_0` results, 24-iteration drift trial, and compiled 3-page LaTeX technical report (`docs/EdgeBench_Technical_Report.pdf`).
