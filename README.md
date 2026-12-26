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

Milestone 2 complete: declarative JSON suite runner, isolated cold-load timing, deterministic micro-evaluations (no LLM judge), CSV/JSON/Markdown/LaTeX `booktabs` exports, and print-clean matplotlib plots are implemented. Initial baseline results from the Apple M2 Air (8 GB) are checked in under [`results/`](results/).

## Initial baseline results (Apple M2 Air, 8 GB, Ollama 0.35.0)

Generated from [`configs/m2_air_baseline.json`](configs/m2_air_baseline.json) (run `9bdaddc49531`, seed `42`, `temperature=0`, `max_tokens=96`, `eval_max_tokens=64`, `cooldown=3s`):

| Model | Quant | Stage | OK/Total | Cold Load (ms) | TTFT p50 (ms) | Decode (tok/s) | E2E p95 (ms) | RAM Peak (MB) | Swap Δ (MB) | Eval |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dolphin-mistral:latest` | `Q4_0` | `c1` | 4/4 | 4682.9 | 285.3 | 18.76 | 5859.4 | 6506 | +325.7 | 3/10 |
| `dolphin-mistral:latest` | `Q4_0` | `c2` | 4/4 | 4682.9 | 5748.7 | 17.00 | 11834.1 | 6468 | -215.7 | 3/10 |

![EdgeBench latency and RAM tradeoff figure](results/tradeoffs.png)

Key observations from this baseline:

- **Queueing cliff at `c2`:** moving from 1 to 2 concurrent requests increased TTFT p50 from 285.3 ms to 5748.7 ms (20.2x) and E2E p95 from 5.86 s to 11.83 s (2.0x), while decode throughput dropped 9.4% (18.76 to 17.00 tok/s).
- **Memory pressure:** loading the 3.83 GB `Q4_0` model pushed peak system RAM to 6506 MB / 8192 MB with +325.7 MB swap growth during `c1`.
- **Cold-load gap:** the isolated warm-cache reload took 4.68 s (the very first uncached disk load earlier in exploration took 22.57 s).
- **Eval note (`3/10`):** `dolphin-mistral:latest` passed `algo_big_o`, `paging_tlb`, and `logic_trans`. It failed arithmetic (`303` vs `323`, `2047` vs `987`), affirmed the consequent on `logic_converse`, and misformatted JSON extraction. Two verbose math prompts (`littles_law`, `kv_mem_mb`) truncated at `eval_max_tokens=64`, so raising `eval_max_tokens` is queued for the multi-model quantization sweep.

## Quickstart

```bash
uv sync --dev
uv run edgebench probe
uv run edgebench suite configs/m2_air_baseline.json
uv run edgebench report --db results/raw/edgebench.db --out-dir results --plot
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
