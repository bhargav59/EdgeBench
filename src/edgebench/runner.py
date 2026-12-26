"""Async benchmark sweep runner with warmup exclusion and telemetry sampling."""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections.abc import Sequence

import psutil

from edgebench.hardware import collect_host_info, sample_telemetry
from edgebench.models import BenchmarkRun, RequestRecord, StageSummary, TelemetrySample
from edgebench.ollama import OllamaClient
from edgebench.stats import summarize_stage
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
    seed: int = 42,
    temperature: float = 0.0,
    cooldown_s: float = 2.0,
    telemetry_interval_s: float = 0.25,
    prompts: Sequence[tuple[str, str]] = DEFAULT_PROMPTS,
    notes: str = "",
) -> tuple[BenchmarkRun, list[StageSummary]]:
    """Execute warmup and concurrency stages, persisting raw logs to SQLite."""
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
        "seed": seed,
        "temperature": temperature,
        "cooldown_s": cooldown_s,
        "telemetry_interval_s": telemetry_interval_s,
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

    return run, summaries
