# EdgeBench

[![CI](https://github.com/bhargav59/EdgeBench/actions/workflows/ci.yml/badge.svg)](https://github.com/bhargav59/EdgeBench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/bhargav59/EdgeBench)](https://github.com/bhargav59/EdgeBench/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

Local LLM inference, quantization, and memory-pressure profiler built for constrained consumer hardware (tested on an 8 GB unified-memory Apple M2 MacBook Air).

## Why this project exists

Running open-weight language models on laptops looks simple until memory pressure, swap activity, concurrent requests, and passive cooling change the numbers. Single-run averages hide tail latency and cold-start overhead.

EdgeBench runs repeatable benchmark suites against local inference servers (starting with Ollama), logs per-request latency and system telemetry into SQLite, and produces structured JSON summaries plus tables and plots for comparing models across speed, memory, and output quality.

## Planned scope

- **Async load runner:** configurable concurrency, warmup requests, cooldown gaps, and fixed seeds.
- **Latency metrics:** time to first token (TTFT), time per output token (TPOT), decode tokens/sec, and p50/p95/p99 end-to-end latency.
- **System telemetry:** CPU load, process RSS, unified memory usage, and macOS swap deltas during each run.
- **Quality checks:** deterministic micro-eval suite to track accuracy drop under tighter quantization.
- **Reproducible artifacts:** CLI export to JSON, CSV, Markdown/LaTeX tables, and Pareto tradeoff plots.

## Status

`v1.0.0` released. Controlled quantization study (`Qwen2.5-1.5B` in `Q4_K_M` vs `Q8_0`, plus `dolphin-mistral:latest` `7B Q4_0`) and sustained zero-cooldown drift profiler (`edgebench drift`) are verified on Apple M2 Air (8 GB). Artifacts live under [`results/`](results/), `Dockerfile` is checked in, and the 3-page LaTeX technical report is compiled at [`docs/EdgeBench_Technical_Report.pdf`](docs/EdgeBench_Technical_Report.pdf).

## Controlled M2 Air results (`configs/m3_quant_pareto.json`)

Hardware: Apple M2 (8 logical cores, 8192 MB unified RAM, fanless, macOS 27.3), Ollama 0.35.0, Python 3.12.15, `seed=42`, `temperature=0.0`, `max_tokens=128`, `eval_max_tokens=192`, `cooldown=5s`, `n=6` requests per stage.

| Model | Quant | Stage | OK/Total | Cold Load (ms) | TTFT p50 (ms) | Decode (tok/s) | E2E p95 (ms) | RAM Peak (MB) | Swap Δ (MB) | Eval |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:1.5b` | `Q4_K_M` | `c1` | 6/6 | 1815.8 | 45.4 | 61.94 | 2148.7 | 4962 | 0.0 | 4/10 |
| `qwen2.5:1.5b` | `Q4_K_M` | `c2` | 6/6 | 1815.8 | 1477.5 | 61.59 | 3919.7 | 4879 | 0.0 | 4/10 |
| `qwen2.5:1.5b-instruct-q8_0` | `Q8_0` | `c1` | 6/6 | 22180.0 | 51.4 | 45.71 | 3041.4 | 5744 | 0.0 | 6/10 |
| `qwen2.5:1.5b-instruct-q8_0` | `Q8_0` | `c2` | 6/6 | 22180.0 | 2107.2 | 46.68 | 5583.9 | 5489 | 0.0 | 6/10 |
| `dolphin-mistral:latest` | `Q4_0` | `c1` | 6/6 | 4660.3 | 206.9 | 18.05 | 7737.3 | 6484 | +320.2 | 5/10 |
| `dolphin-mistral:latest` | `Q4_0` | `c2` | 6/6 | 4660.3 | 6824.7 | 18.67 | 13878.5 | 6322 | -63.1 | 5/10 |

![EdgeBench latency, RAM, and eval tradeoff figure](results/tradeoffs.png)

Key findings:

- **Quantization tradeoff (`Qwen2.5-1.5B`):** `Q4_K_M` runs 1.35x faster decode than `Q8_0` (61.94 vs 45.71 tok/s) and uses 782 MB less peak RAM (4962 vs 5744 MB), with 0.0 MB swap growth on both. `Q8_0` wins accuracy (`6/10` vs `4/10`), fixing `logic_trans` and strict JSON integer typing (`8080` vs `"8080"`).
- **8 GB memory wall (`7B` vs `1.5B`):** `dolphin-mistral:latest` pushed RAM to 6484 MB / 8192 MB, grew swap by +320.2 MB during `c1`, and decoded 3.43x slower than `qwen2.5:1.5b` (`Q4_K_M`).
- **Queueing cliff at `c2`:** moving from 1 to 2 concurrent requests increased TTFT p50 by 32.5x (`qwen2.5 Q4_K_M`), 41.0x (`qwen2.5 Q8_0`), and 33.0x (`dolphin Q4_0`) while per-model decode rate stayed nearly flat.
- **Cold-load caveat:** `Q8_0` took 22.18 s on its very first load right after `ollama pull` (cold page cache and Metal shader compilation); `dolphin-mistral` had already loaded earlier in the session (4.66 s).
- **Token-budget check:** raising `eval_max_tokens` from 64 (M2 pilot) to 192 recovered two truncated math answers on `dolphin-mistral`, lifting it from 3/10 to 5/10.

Full write-up: [docs/EdgeBench_Technical_Report.pdf](docs/EdgeBench_Technical_Report.pdf) (source: [docs/report.tex](docs/report.tex)).

## Sustained zero-cooldown drift (`edgebench drift`, run `cba5e7091e46`)

24 back-to-back generations on `qwen2.5:1.5b` (`Q4_K_M`, `max_tokens=192`, zero cooldown, `79.55 s` continuous run, `24/24 ok`):

- First quartile vs last quartile decode speed: `58.24` → `58.22 tok/s` (`-0.05%`), OLS slope `-0.34 tok/s/min`, no `pmset -g therm` warnings.
- Transient swap correlation: peak RAM reached `4102.6 MB` and swap stepped up `+74.9 MB` around `t ≈ 75 s`, coinciding with a single-iteration dip to `55.1 tok/s` before recovery to `58.6 tok/s`.

![EdgeBench sustained decode and memory drift figure](results/drift.png)

## Quickstart

```bash
uv sync --dev
uv run edgebench probe
uv run edgebench suite configs/m3_quant_pareto.json --db results/raw/m3_quant_pareto.db
uv run edgebench report --db results/raw/m3_quant_pareto.db --out-dir results --plot
uv run edgebench drift --model qwen2.5:1.5b --iterations 24 --db results/raw/m4_drift.db --out-dir results
```

Docker:

```bash
docker build -t edgebench .
docker run --rm edgebench --help
```

Run checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

See [docs/methodology.md](docs/methodology.md) for measurement definitions and experimental controls.

## Repository layout

```text
src/edgebench/   # models, hardware, stats, store, ollama, config, evals, runner, report, cli
configs/         # declarative JSON suite configs (m2_air_baseline, m3_quant_pareto)
results/         # exported summary JSON/CSV/MD/LaTeX tables and monochrome figures
docs/            # methodology.md, report.tex, EdgeBench_Technical_Report.pdf
tests/           # 16 unit tests covering stats, parsers, SQLite, streaming, evals, drift
Dockerfile       # reproducible CLI container image
Makefile         # install, lint, test, check, report targets
```

## License

MIT. See [LICENSE](LICENSE). Release notes: [CHANGELOG.md](CHANGELOG.md).
