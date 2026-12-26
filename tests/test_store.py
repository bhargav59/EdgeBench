"""Unit tests for SQLite persistence layer."""

from __future__ import annotations

from pathlib import Path

from edgebench.models import BenchmarkRun, HostInfo, RequestRecord, TelemetrySample
from edgebench.store import SQLiteStore


def _make_run(run_id: str) -> BenchmarkRun:
    return BenchmarkRun(
        run_id=run_id,
        backend_version="0.35.0",
        model="qwen3.5:4b",
        model_digest="abc123",
        quantization_level="Q4_K_M",
        host=HostInfo(
            os="Darwin",
            os_version="27.3",
            arch="arm64",
            cpu_brand="Apple M2",
            cpu_cores_logical=8,
            ram_total_mb=8192.0,
            swap_total_mb=2048.0,
            swap_used_mb=1200.0,
            python_version="3.12.15",
            git_sha="1f04322",
        ),
        config_json='{"requests_per_stage": 2}',
    )


def test_store_round_trip(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "edgebench.db"
    with SQLiteStore(db_file) as store:
        store.create_run(_make_run("run1"))
        store.insert_requests(
            [
                RequestRecord(
                    run_id="run1",
                    stage="warmup",
                    prompt_id="p0",
                    request_index=0,
                    concurrency=1,
                    is_warmup=True,
                    success=True,
                    total_latency_ms=300.0,
                ),
                RequestRecord(
                    run_id="run1",
                    stage="c1",
                    prompt_id="p1",
                    request_index=0,
                    concurrency=1,
                    success=True,
                    ttft_ms=80.0,
                    tpot_ms=15.0,
                    total_latency_ms=420.0,
                    output_tokens=20,
                    decode_tok_per_s=60.5,
                ),
            ]
        )
        store.insert_telemetry(
            [
                TelemetrySample(
                    run_id="run1",
                    stage="c1",
                    ts_mono_ns=12345,
                    cpu_percent=41.2,
                    ram_used_mb=5100.0,
                    ram_available_mb=3092.0,
                    swap_used_mb=1210.5,
                )
            ]
        )

        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0]["run_id"] == "run1"
        assert runs[0]["measured_requests"] == 1
        assert runs[0]["succeeded"] == 1

        reqs = store.get_run_requests("run1")
        assert len(reqs) == 2
        assert reqs[0].is_warmup is True
        assert reqs[1].decode_tok_per_s == 60.5

        tels = store.get_run_telemetry("run1")
        assert len(tels) == 1
        assert tels[0].swap_used_mb == 1210.5
