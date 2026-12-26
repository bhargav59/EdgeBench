# EdgeBench

Local LLM inference, quantization, and memory-pressure profiler built for constrained consumer hardware (starting with an 8 GB unified-memory Apple M2 MacBook Air).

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

Milestone 1 complete: host/swap probe, Ollama streaming client, SQLite telemetry store, concurrency runner, CLI, and unit tests are implemented. Checked-in benchmark tables will be added after seeded multi-model runs finish.

## Test hardware baseline

- Apple M2, 8 GB unified memory, fanless chassis (macOS)
- Local backend: Ollama (`dolphin-mistral:latest`, `qwen3.5:4b`, `nomic-embed-text:latest` planned as initial local suite)

## Quickstart

```bash
uv sync --dev
uv run edgebench probe
uv run edgebench run --model qwen3.5:4b --concurrency 1,2 --requests 3 --warmup 1 --max-tokens 128
uv run edgebench runs
```

Run checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

See [docs/methodology.md](docs/methodology.md) for measurement definitions and experimental controls.

## License

MIT. See [LICENSE](LICENSE).
