"""Unit tests for hardware parsing and statistical aggregation."""

from __future__ import annotations

import pytest

from edgebench.hardware import parse_swapusage_mb
from edgebench.models import RequestRecord, TelemetrySample
from edgebench.stats import percentile, summarize_stage


def test_parse_swapusage_mb_valid_macos_output() -> None:
    raw = "total = 2048.00M  used = 1207.44M  free = 840.56M  (encrypted)"
    total_mb, used_mb = parse_swapusage_mb(raw)
    assert total_mb == 2048.0
    assert used_mb == 1207.44


def test_parse_swapusage_mb_handles_gb_and_missing() -> None:
    assert parse_swapusage_mb("total = 2.00G  used = 512.00M") == (2048.0, 512.0)
    assert parse_swapusage_mb(None) == (None, None)
    assert parse_swapusage_mb("not swap info") == (None, None)


def test_percentile_interpolation_and_bounds() -> None:
    assert percentile([], 50.0) is None
    assert percentile([42.5], 99.0) == 42.5
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 95.0) == 38.5
    with pytest.raises(ValueError):
        percentile([1.0], 101.0)


def test_summarize_stage_excludes_warmups_and_keeps_error_rate() -> None:
    records = [
        RequestRecord(
            run_id="r1",
            stage="c1",
            prompt_id="p0",
            request_index=0,
            concurrency=1,
            is_warmup=True,
            success=True,
            ttft_ms=9999.0,
            tpot_ms=500.0,
            total_latency_ms=12000.0,
            decode_tok_per_s=1.0,
        ),
        RequestRecord(
            run_id="r1",
            stage="c1",
            prompt_id="p1",
            request_index=1,
            concurrency=1,
            success=True,
            ttft_ms=100.0,
            tpot_ms=20.0,
            total_latency_ms=500.0,
            decode_tok_per_s=50.0,
        ),
        RequestRecord(
            run_id="r1",
            stage="c1",
            prompt_id="p2",
            request_index=2,
            concurrency=1,
            success=True,
            ttft_ms=200.0,
            tpot_ms=30.0,
            total_latency_ms=900.0,
            decode_tok_per_s=30.0,
        ),
        RequestRecord(
            run_id="r1",
            stage="c1",
            prompt_id="p3",
            request_index=3,
            concurrency=1,
            success=False,
            error="Timeout",
            total_latency_ms=10000.0,
        ),
    ]
    samples = [
        TelemetrySample(
            run_id="r1",
            stage="c1",
            ts_mono_ns=1,
            cpu_percent=20.0,
            ram_used_mb=5000.0,
            ram_available_mb=3000.0,
            swap_used_mb=100.0,
        ),
        TelemetrySample(
            run_id="r1",
            stage="c1",
            ts_mono_ns=2,
            cpu_percent=60.0,
            ram_used_mb=6200.0,
            ram_available_mb=1800.0,
            swap_used_mb=145.5,
        ),
    ]

    summary = summarize_stage("c1", 1, records, samples)
    assert summary.total_requests == 3
    assert summary.succeeded == 2
    assert summary.failed == 1
    assert summary.success_rate == pytest.approx(0.6667)
    assert summary.ttft_p50_ms == 150.0
    assert summary.e2e_p50_ms == 700.0
    assert summary.decode_tok_per_s_mean == 40.0
    assert summary.ram_peak_mb == 6200.0
    assert summary.swap_delta_mb == 45.5
    assert summary.cpu_mean_percent == 40.0
