# Benchmark Methodology (Draft)

This document defines the metrics, controls, and storage schema EdgeBench will use before any benchmark results are published.

## 1. Core metrics

| Metric | Unit | Definition |
| --- | --- | --- |
| TTFT | ms | Elapsed monotonic time from request send to first non-empty streamed token |
| TPOT | ms/token | Mean time between consecutive output tokens after the first token |
| Decode throughput | tokens/s | Generated tokens divided by decode window (`total_latency - ttft`) |
| E2E latency (p50, p95, p99) | ms | Empirical percentiles across completed requests in a stage |
| Memory footprint | MB | Baseline vs peak process/system memory captured around each stage |
| Swap delta | MB | Change in OS swap used from stage start to stage end |

## 2. Experimental controls

- **Monotonic clock:** use `time.perf_counter_ns()` for all timing; wall clock timestamps are stored only for audit logs.
- **Warmup exclusion:** run configurable unmeasured warmup calls before each stage so cold model loading is tracked separately from steady-state decode.
- **Cold-load trial:** measure model load time independently after unloading the model from memory.
- **Cooldown window:** insert a fixed idle interval between concurrency sweeps on fanless hardware (such as the M2 MacBook Air) to reduce thermal carryover across configs.
- **Deterministic decoding:** pin `temperature=0`, `seed`, prompt templates, and `max_tokens` per benchmark profile.
- **Environment capture:** record OS version, chip, RAM, Python version, backend version, model digest/quantization, and git commit SHA with every run.

## 3. Concurrency and failure policy

- Benchmark sweeps test increasing concurrency (for example `1, 2, 4`).
- Timeouts, HTTP errors, and empty generations are counted and reported explicitly; they are never silently dropped from error-rate statistics.
- Percentile calculations exclude failed requests while reporting `success_rate` alongside latency numbers.

## 4. Storage and reproducibility

- Raw per-request events and periodic host telemetry snapshots are written to local SQLite (ignored in git under `results/raw/`).
- Checked-in benchmark artifacts under `results/` will contain compact aggregated JSON/CSV tables, exact config files, and hardware metadata so reviewers can inspect or rerun every reported number.
