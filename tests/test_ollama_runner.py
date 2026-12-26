"""Async unit tests for OllamaClient streaming and run_sweep orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from edgebench.ollama import OllamaClient
from edgebench.runner import run_sweep
from edgebench.store import SQLiteStore


def _ndjson(events: list[dict[str, object]]) -> bytes:
    return "\n".join(json.dumps(e) for e in events).encode("utf-8") + b"\n"


@pytest.mark.asyncio
async def test_ollama_stream_parses_metrics_and_thinking_chunks() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            return httpx.Response(
                200,
                content=_ndjson(
                    [
                        {"thinking": "Let me ", "done": False},
                        {"response": "Hello", "done": False},
                        {"response": " world", "done": False},
                        {
                            "done": True,
                            "prompt_eval_count": 12,
                            "eval_count": 3,
                            "load_duration": 50_000_000,
                            "eval_duration": 100_000_000,
                        },
                    ]
                ),
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(handler)
    ) as http:
        client = OllamaClient(base_url="http://test", client=http)
        rec = await client.generate_stream(
            run_id="r1",
            stage="c1",
            prompt_id="p1",
            request_index=0,
            concurrency=1,
            model="qwen3.5:4b",
            prompt="hi",
        )

    assert rec.success is True
    assert rec.ttft_ms is not None and rec.ttft_ms >= 0.0
    assert rec.prompt_tokens == 12
    assert rec.output_tokens == 3
    assert rec.decode_tok_per_s == pytest.approx(30.0)
    assert rec.backend_load_ms == pytest.approx(50.0)
    assert rec.backend_eval_ms == pytest.approx(100.0)


@pytest.mark.asyncio
async def test_ollama_stream_captures_http_and_empty_errors() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(500, text="model load failed")
        if call_count == 2:
            return httpx.Response(200, content=b"{not-json\n")
        return httpx.Response(200, content=_ndjson([{"done": True, "eval_count": 0}]))

    async with httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(handler)
    ) as http:
        client = OllamaClient(base_url="http://test", client=http)
        r1 = await client.generate_stream(
            run_id="r1",
            stage="c1",
            prompt_id="p1",
            request_index=0,
            concurrency=1,
            model="bad",
            prompt="hi",
        )
        r2 = await client.generate_stream(
            run_id="r1",
            stage="c1",
            prompt_id="p1",
            request_index=1,
            concurrency=1,
            model="bad",
            prompt="hi",
        )
        r3 = await client.generate_stream(
            run_id="r1",
            stage="c1",
            prompt_id="p1",
            request_index=2,
            concurrency=1,
            model="bad",
            prompt="hi",
        )

    assert r1.success is False and "HTTP 500" in (r1.error or "")
    assert r2.success is False and "Malformed stream JSON" in (r2.error or "")
    assert r3.success is False and "Empty generation" in (r3.error or "")


@pytest.mark.asyncio
async def test_run_sweep_persists_warmup_and_concurrency_stages(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.35.0"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen3.5:4b",
                            "digest": "sha256:abc",
                            "size": 3_400_000_000,
                            "details": {"parameter_size": "4.7B", "quantization_level": "Q4_K_M"},
                        }
                    ]
                },
            )
        if request.url.path == "/api/generate":
            return httpx.Response(
                200,
                content=_ndjson(
                    [
                        {"response": "tok", "done": False},
                        {"response": "en", "done": False},
                        {
                            "done": True,
                            "prompt_eval_count": 8,
                            "eval_count": 2,
                            "eval_duration": 50_000_000,
                        },
                    ]
                ),
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(handler)
    ) as http:
        client = OllamaClient(base_url="http://test", client=http)
        with SQLiteStore(tmp_path / "sweep.db") as store:
            run, summaries = await run_sweep(
                client=client,
                store=store,
                model="qwen3.5:4b",
                concurrency_levels=(1, 2),
                requests_per_stage=2,
                warmup_requests=1,
                cooldown_s=0.0,
                telemetry_interval_s=0.05,
            )
            saved_requests = store.get_run_requests(run.run_id)
            saved_telemetry = store.get_run_telemetry(run.run_id)

    assert run.backend_version == "0.35.0"
    assert run.quantization_level == "Q4_K_M"
    assert len(summaries) == 2
    assert [s.stage for s in summaries] == ["c1", "c2"]
    assert all(s.succeeded == 2 and s.failed == 0 for s in summaries)
    assert len(saved_requests) == 5  # 1 warmup + 2 (c1) + 2 (c2)
    assert sum(1 for r in saved_requests if r.is_warmup) == 1
    assert len(saved_telemetry) >= 2
