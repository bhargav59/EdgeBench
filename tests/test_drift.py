"""Unit tests for OLS slope math, drift summary, and sustained drift runner/plot."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from edgebench.models import RequestRecord, TelemetrySample
from edgebench.ollama import OllamaClient
from edgebench.report import export_drift_plot
from edgebench.runner import run_drift
from edgebench.stats import linear_slope, summarize_drift
from edgebench.store import SQLiteStore


def test_linear_slope_and_edge_cases() -> None:
    assert linear_slope([], []) is None
    assert linear_slope([1.0], [2.0]) is None
    assert linear_slope([3.0, 3.0], [1.0, 2.0]) is None
    assert linear_slope([0.0, 1.0, 2.0], [10.0, 8.0, 6.0]) == pytest.approx(-2.0)


def test_summarize_drift_computes_quartile_change_and_slope() -> None:
    records = [
        RequestRecord(
            run_id="d1",
            stage="drift",
            prompt_id="p",
            request_index=i,
            concurrency=1,
            success=True,
            ttft_ms=50.0 + i,
            total_latency_ms=1000.0,
            decode_tok_per_s=60.0 - 2.0 * i,
        )
        for i in range(4)
    ]
    elapsed = [0.0, 60.0, 120.0, 180.0]
    samples = [
        TelemetrySample(
            run_id="d1",
            stage="drift",
            ts_mono_ns=1,
            cpu_percent=40.0,
            ram_used_mb=5000.0,
            ram_available_mb=3000.0,
            swap_used_mb=100.0,
        ),
        TelemetrySample(
            run_id="d1",
            stage="drift",
            ts_mono_ns=2,
            cpu_percent=50.0,
            ram_used_mb=5400.0,
            ram_available_mb=2600.0,
            swap_used_mb=110.0,
        ),
    ]

    summary = summarize_drift(
        run_id="d1",
        model="qwen2.5:1.5b",
        quantization_level="Q4_K_M",
        elapsed_seconds=elapsed,
        records=records,
        samples=samples,
    )
    assert summary.succeeded == 4
    assert summary.tok_per_s_slope_per_min == pytest.approx(-2.0)
    assert summary.tok_per_s_first_q_mean == pytest.approx(60.0)
    assert summary.tok_per_s_last_q_mean == pytest.approx(54.0)
    assert summary.tok_per_s_change_pct == pytest.approx(-10.0)
    assert summary.ram_peak_mb == 5400.0
    assert summary.swap_delta_mb == 10.0


@pytest.mark.asyncio
async def test_run_drift_and_export_plot(tmp_path: Path) -> None:
    def _ndjson(events: list[dict[str, object]]) -> bytes:
        return "\n".join(json.dumps(e) for e in events).encode("utf-8") + b"\n"

    call = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.35.0"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen2.5:1.5b",
                            "digest": "sha256:abc",
                            "size": 1024,
                            "details": {"quantization_level": "Q4_K_M"},
                        }
                    ]
                },
            )
        if request.url.path == "/api/generate":
            call += 1
            return httpx.Response(
                200,
                content=_ndjson(
                    [
                        {"response": "ok", "done": False},
                        {
                            "done": True,
                            "prompt_eval_count": 5,
                            "eval_count": 4,
                            "eval_duration": (50 + call * 5) * 1_000_000,
                        },
                    ]
                ),
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(handler)
    ) as http:
        client = OllamaClient(base_url="http://test", client=http)
        with SQLiteStore(tmp_path / "drift.db") as store:
            run, summary, elapsed, records, samples = await run_drift(
                client=client,
                store=store,
                model="qwen2.5:1.5b",
                iterations=4,
                warmup_requests=1,
                telemetry_interval_s=0.05,
            )
            saved = store.get_run_requests(run.run_id)

    assert len(saved) == 5  # 1 warmup + 4 drift iterations
    assert summary.succeeded == 4
    assert summary.failed == 0
    assert len(elapsed) == 4
    plot_path = export_drift_plot(
        elapsed_seconds=elapsed,
        records=records,
        samples=samples,
        summary=summary,
        path=tmp_path / "drift.png",
    )
    assert plot_path.exists() and plot_path.stat().st_size > 1000
