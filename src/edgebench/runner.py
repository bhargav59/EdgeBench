"""Async benchmark sweep runner with cold-load, warmup, telemetry, and evals."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import Sequence

import psutil

from edgebench.config import SuiteConfig
from edgebench.evals import DEFAULT_EVAL_TASKS, EvalTask, score_task
from edgebench.hardware import collect_host_info, sample_telemetry
from edgebench.models import (
    BenchmarkRun,
    DriftSummary,
    EvalResult,
    RequestRecord,
    StageSummary,
    TelemetrySample,
)
from edgebench.ollama import OllamaClient
from edgebench.stats import summarize_drift, summarize_stage
from edgebench.store import SQLiteStore

DEFAULT_PROMPTS: tuple[tuple[str, str], ...] = (
    ("sum_short", "Explain virtual memory paging in three concise bullet points."),
    ("code_sort", "Write a Python function that merges two sorted lists without calling sort()."),
    (
        "math_step",
        "A server handles 40 req/s at 25 ms mean latency. Estimate concurrency via Little's Law.",
    ),
)


async def _telemetry_loop(
    run_id: str,
    stage: str,
    interval_s: float,
    stop_event: asyncio.Event,
    sink: list[TelemetrySample],
) -> None:
    """Sample host utilization periodically until ``stop_event`` is set."""
    psutil.cpu_percent(interval=None)
    sink.append(sample_telemetry(run_id, stage))
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
        except TimeoutError:
            sink.append(sample_telemetry(run_id, stage))
    sink.append(sample_telemetry(run_id, stage))


async def run_sweep(
    *,
    client: OllamaClient,
    store: SQLiteStore,
    model: str,
    concurrency_levels: Sequence[int] = (1,),
    requests_per_stage: int = 3,
    warmup_requests: int = 1,
    max_tokens: int = 128,
    eval_max_tokens: int = 96,
    seed: int = 42,
    temperature: float = 0.0,
    cooldown_s: float = 2.0,
    telemetry_interval_s: float = 0.25,
    measure_cold_load: bool = False,
    run_evals: bool = False,
    think: bool | None = None,
    prompts: Sequence[tuple[str, str]] = DEFAULT_PROMPTS,
    eval_tasks: Sequence[EvalTask] = DEFAULT_EVAL_TASKS,
    notes: str = "",
) -> tuple[BenchmarkRun, list[StageSummary]]:
    """Execute optional cold-load, warmup, concurrency stages, and micro-evals."""
    if not concurrency_levels or any(c < 1 for c in concurrency_levels):
        raise ValueError("concurrency_levels must contain positive integers")
    if requests_per_stage < 1:
        raise ValueError("requests_per_stage must be >= 1")
    if warmup_requests < 0:
        raise ValueError("warmup_requests must be >= 0")
    if not prompts:
        raise ValueError("prompts must not be empty")

    _, backend_version = await client.health()
    model_digest: str | None = None
    quantization_level: str | None = None
    with contextlib.suppress(Exception):
        for info in await client.list_models():
            if info.name == model:
                model_digest = info.digest
                quantization_level = info.quantization_level
                break

    run_id = uuid.uuid4().hex[:12]
    config = {
        "model": model,
        "concurrency_levels": list(concurrency_levels),
        "requests_per_stage": requests_per_stage,
        "warmup_requests": warmup_requests,
        "max_tokens": max_tokens,
        "eval_max_tokens": eval_max_tokens,
        "seed": seed,
        "temperature": temperature,
        "cooldown_s": cooldown_s,
        "telemetry_interval_s": telemetry_interval_s,
        "measure_cold_load": measure_cold_load,
        "run_evals": run_evals,
        "think": think,
        "prompt_ids": [pid for pid, _ in prompts],
    }
    run = BenchmarkRun(
        run_id=run_id,
        backend="ollama",
        backend_version=backend_version,
        model=model,
        model_digest=model_digest,
        quantization_level=quantization_level,
        host=collect_host_info(),
        config_json=json.dumps(config, sort_keys=True),
        notes=notes,
    )
    store.create_run(run)

    # Optional isolated cold-load measurement after evicting model from memory.
    if measure_cold_load:
        with contextlib.suppress(Exception):
            await client.unload_model(model)
        cold_record = await client.generate_stream(
            run_id=run_id,
            stage="cold_load",
            prompt_id="cold_ping",
            request_index=0,
            concurrency=1,
            model=model,
            prompt="Reply with OK.",
            max_tokens=8,
            seed=seed,
            temperature=temperature,
            is_warmup=True,
            think=think,
        )
        store.insert_requests([cold_record])

    # Warmup stage runs sequentially and is excluded from steady-state percentiles.
    warmup_records: list[RequestRecord] = []
    for idx in range(warmup_requests):
        prompt_id, prompt_text = prompts[idx % len(prompts)]
        record = await client.generate_stream(
            run_id=run_id,
            stage="warmup",
            prompt_id=prompt_id,
            request_index=idx,
            concurrency=1,
            model=model,
            prompt=prompt_text,
            max_tokens=min(max_tokens, 64),
            seed=seed,
            temperature=temperature,
            is_warmup=True,
            think=think,
        )
        warmup_records.append(record)
    store.insert_requests(warmup_records)

    summaries: list[StageSummary] = []
    for stage_idx, concurrency in enumerate(concurrency_levels):
        if stage_idx > 0 and cooldown_s > 0:
            await asyncio.sleep(cooldown_s)

        stage_name = f"c{concurrency}"
        semaphore = asyncio.Semaphore(concurrency)
        samples: list[TelemetrySample] = []
        stop_event = asyncio.Event()
        sampler_task = asyncio.create_task(
            _telemetry_loop(run_id, stage_name, telemetry_interval_s, stop_event, samples)
        )

        async def _worker(
            req_idx: int,
            sem: asyncio.Semaphore = semaphore,
            stage: str = stage_name,
            conc: int = concurrency,
        ) -> RequestRecord:
            prompt_id, prompt_text = prompts[req_idx % len(prompts)]
            async with sem:
                return await client.generate_stream(
                    run_id=run_id,
                    stage=stage,
                    prompt_id=prompt_id,
                    request_index=req_idx,
                    concurrency=conc,
                    model=model,
                    prompt=prompt_text,
                    max_tokens=max_tokens,
                    seed=seed,
                    temperature=temperature,
                    is_warmup=False,
                    think=think,
                )

        try:
            records = list(
                await asyncio.gather(*(_worker(idx) for idx in range(requests_per_stage)))
            )
        finally:
            stop_event.set()
            await sampler_task

        store.insert_requests(records)
        store.insert_telemetry(samples)
        summaries.append(summarize_stage(stage_name, concurrency, records, samples))

    if run_evals:
        eval_results: list[EvalResult] = []
        for idx, task in enumerate(eval_tasks):
            rec, text = await client.generate_eval(
                run_id=run_id,
                prompt_id=task.task_id,
                request_index=idx,
                model=model,
                prompt=task.prompt,
                max_tokens=eval_max_tokens,
                seed=seed,
                temperature=temperature,
                think=think,
            )
            if not rec.success:
                passed, reason = False, rec.error or "request failed"
            else:
                passed, reason = score_task(task, text)
            eval_results.append(
                EvalResult(
                    run_id=run_id,
                    task_id=task.task_id,
                    category=task.category,
                    passed=passed,
                    reason=reason,
                    latency_ms=rec.total_latency_ms,
                    response_preview=text.strip()[:120],
                )
            )
        store.insert_eval_results(eval_results)

    return run, summaries


async def run_suite(
    *,
    config: SuiteConfig,
    client: OllamaClient,
    store: SQLiteStore,
) -> list[tuple[BenchmarkRun, list[StageSummary]]]:
    """Execute a declarative multi-model suite config sequentially."""
    outputs: list[tuple[BenchmarkRun, list[StageSummary]]] = []
    for idx, model in enumerate(config.models):
        if idx > 0 and config.cooldown_s > 0:
            await asyncio.sleep(config.cooldown_s)
        outputs.append(
            await run_sweep(
                client=client,
                store=store,
                model=model,
                concurrency_levels=config.concurrency_levels,
                requests_per_stage=config.requests_per_stage,
                warmup_requests=config.warmup_requests,
                max_tokens=config.max_tokens,
                eval_max_tokens=config.eval_max_tokens,
                seed=config.seed,
                temperature=config.temperature,
                cooldown_s=config.cooldown_s,
                telemetry_interval_s=config.telemetry_interval_s,
                measure_cold_load=config.measure_cold_load,
                run_evals=config.run_evals,
                think=config.think,
                notes=f"suite:{config.name} {config.notes}".strip(),
            )
        )
    return outputs


async def run_drift(
    *,
    client: OllamaClient,
    store: SQLiteStore,
    model: str,
    iterations: int = 20,
    warmup_requests: int = 1,
    max_tokens: int = 192,
    seed: int = 42,
    temperature: float = 0.0,
    telemetry_interval_s: float = 0.5,
    prompt: str = (
        "Explain how memory bandwidth, quantization, and KV-cache sizing govern "
        "local LLM decode latency on unified-memory laptops."
    ),
    notes: str = "",
) -> tuple[BenchmarkRun, DriftSummary, list[float], list[RequestRecord], list[TelemetrySample]]:
    """Run sustained back-to-back generations with zero cooldown to measure drift."""
    if iterations < 2:
        raise ValueError("iterations must be >= 2 to measure drift")
    if warmup_requests < 0:
        raise ValueError("warmup_requests must be >= 0")

    _, backend_version = await client.health()
    model_digest: str | None = None
    quantization_level: str | None = None
    with contextlib.suppress(Exception):
        for info in await client.list_models():
            if info.name == model:
                model_digest = info.digest
                quantization_level = info.quantization_level
                break

    run_id = uuid.uuid4().hex[:12]
    config = {
        "mode": "drift",
        "model": model,
        "iterations": iterations,
        "warmup_requests": warmup_requests,
        "max_tokens": max_tokens,
        "seed": seed,
        "temperature": temperature,
        "telemetry_interval_s": telemetry_interval_s,
    }
    run = BenchmarkRun(
        run_id=run_id,
        backend="ollama",
        backend_version=backend_version,
        model=model,
        model_digest=model_digest,
        quantization_level=quantization_level,
        host=collect_host_info(),
        config_json=json.dumps(config, sort_keys=True),
        notes=notes,
    )
    store.create_run(run)

    warmup_records: list[RequestRecord] = []
    for idx in range(warmup_requests):
        warmup_records.append(
            await client.generate_stream(
                run_id=run_id,
                stage="warmup",
                prompt_id="drift_warmup",
                request_index=idx,
                concurrency=1,
                model=model,
                prompt="Reply with OK.",
                max_tokens=16,
                seed=seed,
                temperature=temperature,
                is_warmup=True,
            )
        )
    store.insert_requests(warmup_records)

    samples: list[TelemetrySample] = []
    stop_event = asyncio.Event()
    sampler_task = asyncio.create_task(
        _telemetry_loop(run_id, "drift", telemetry_interval_s, stop_event, samples)
    )

    records: list[RequestRecord] = []
    elapsed_seconds: list[float] = []
    t0_ns = time.perf_counter_ns()
    try:
        for idx in range(iterations):
            rec = await client.generate_stream(
                run_id=run_id,
                stage="drift",
                prompt_id="drift_prompt",
                request_index=idx,
                concurrency=1,
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                seed=seed,
                temperature=temperature,
                is_warmup=False,
            )
            records.append(rec)
            elapsed_seconds.append(round((time.perf_counter_ns() - t0_ns) / 1_000_000_000.0, 3))
    finally:
        stop_event.set()
        await sampler_task

    store.insert_requests(records)
    store.insert_telemetry(samples)
    summary = summarize_drift(
        run_id=run_id,
        model=model,
        quantization_level=quantization_level,
        elapsed_seconds=elapsed_seconds,
        records=records,
        samples=samples,
    )
    return run, summary, elapsed_seconds, records, samples
