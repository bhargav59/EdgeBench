"""Unit tests for deterministic micro-evals, suite configs, and report exports."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from edgebench.config import load_suite_config
from edgebench.evals import DEFAULT_EVAL_TASKS, EvalTask, score_task, strip_thinking
from edgebench.ollama import OllamaClient
from edgebench.report import (
    build_report_rows,
    export_csv,
    export_json,
    export_latex,
    export_markdown,
    export_tradeoff_plot,
)
from edgebench.runner import run_suite
from edgebench.store import SQLiteStore


def test_strip_thinking_and_scorers() -> None:
    assert strip_thinking("<think>17*19=323</think>\n323") == "323"

    int_task = EvalTask("t1", "math", "?", "exact_int", "323")
    assert score_task(int_task, "<think>hmm</think>323")[0] is True
    assert score_task(int_task, "1,024")[0] is False
    assert score_task(int_task, "no digits")[0] is False

    tok_task = EvalTask("t2", "cs", "?", "contains_all", ("tlb",))
    assert score_task(tok_task, "The TLB caches translations.")[0] is True
    assert score_task(tok_task, "Page table only.")[0] is False

    json_task = EvalTask("t3", "json", "?", "json_keys_match", {"name": "edgebench", "port": 8080})
    assert score_task(json_task, '```json\n{"name": "edgebench", "port": 8080}\n```')[0] is True
    assert score_task(json_task, '{"name": "edgebench", "port": 9000}')[0] is False
    assert score_task(json_task, "not json")[0] is False


def test_load_suite_config_validates_concurrency(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    good.write_text(
        json.dumps({"name": "demo", "models": ["m1"], "concurrency_levels": [1, 2]}),
        encoding="utf-8",
    )
    cfg = load_suite_config(good)
    assert cfg.name == "demo"
    assert cfg.concurrency_levels == [1, 2]

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps({"name": "bad", "models": ["m1"], "concurrency_levels": [0]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_suite_config(bad)


def _ndjson(events: list[dict[str, object]]) -> bytes:
    return "\n".join(json.dumps(e) for e in events).encode("utf-8") + b"\n"


@pytest.mark.asyncio
async def test_suite_cold_load_evals_and_report_exports(tmp_path: Path) -> None:
    answers = {
        "Compute 17 * 19": "323",
        "Compute 2^10 - 37": "987",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.35.0"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "test-model:q4",
                            "digest": "sha256:123",
                            "size": 1024,
                            "details": {"quantization_level": "Q4_0"},
                        }
                    ]
                },
            )
        if request.url.path == "/api/generate":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("keep_alive") == 0:
                return httpx.Response(200, json={"done": True})
            prompt = str(body.get("prompt", ""))
            reply = "ok"
            for prefix, ans in answers.items():
                if prompt.startswith(prefix):
                    reply = ans
                    break
            return httpx.Response(
                200,
                content=_ndjson(
                    [
                        {"response": reply, "done": False},
                        {
                            "done": True,
                            "prompt_eval_count": 10,
                            "eval_count": 3,
                            "load_duration": 100_000_000,
                            "eval_duration": 100_000_000,
                        },
                    ]
                ),
            )
        return httpx.Response(404)

    cfg_path = tmp_path / "suite.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "unit_suite",
                "models": ["test-model:q4"],
                "concurrency_levels": [1, 2],
                "requests_per_stage": 2,
                "warmup_requests": 1,
                "cooldown_s": 0.0,
                "telemetry_interval_s": 0.05,
                "measure_cold_load": True,
                "run_evals": True,
            }
        ),
        encoding="utf-8",
    )
    cfg = load_suite_config(cfg_path)
    db_path = tmp_path / "bench.db"

    async with httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(handler)
    ) as http:
        client = OllamaClient(base_url="http://test", client=http)
        with SQLiteStore(db_path) as store:
            outputs = await run_suite(config=cfg, client=client, store=store)
            run_id = outputs[0][0].run_id
            evals = store.get_run_eval_results(run_id)
            assert len(evals) == len(DEFAULT_EVAL_TASKS)
            assert sum(1 for e in evals if e.passed) == 2

            rows = build_report_rows(store)

    assert len(rows) == 2
    assert rows[0]["cold_load_ms"] == pytest.approx(100.0)
    assert rows[0]["eval_passed"] == 2
    assert rows[0]["eval_total"] == len(DEFAULT_EVAL_TASKS)

    out_dir = tmp_path / "out"
    csv_file = export_csv(rows, out_dir / "summary.csv")
    json_file = export_json(rows, out_dir / "summary.json")
    md_file = export_markdown(rows, out_dir / "summary.md")
    tex_file = export_latex(rows, out_dir / "summary.tex")
    png_file = export_tradeoff_plot(rows, out_dir / "tradeoffs.png")

    assert csv_file.exists() and "decode_tok_per_s_mean" in csv_file.read_text(encoding="utf-8")
    assert json_file.exists() and "test-model:q4" in json_file.read_text(encoding="utf-8")
    assert md_file.exists() and "| test-model:q4 |" in md_file.read_text(encoding="utf-8")
    assert tex_file.exists() and r"\toprule" in tex_file.read_text(encoding="utf-8")
    assert png_file.exists() and png_file.stat().st_size > 1000
