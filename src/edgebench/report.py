"""Export SQLite benchmark runs to JSON, CSV, Markdown, LaTeX, and PNG plots."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from edgebench.stats import summarize_stage
from edgebench.store import SQLiteStore

CSV_COLUMNS = (
    "run_id",
    "model",
    "quantization_level",
    "stage",
    "concurrency",
    "succeeded",
    "total_requests",
    "success_rate",
    "cold_load_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "tpot_mean_ms",
    "decode_tok_per_s_mean",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "ram_peak_mb",
    "swap_delta_mb",
    "cpu_mean_percent",
    "eval_passed",
    "eval_total",
    "eval_accuracy",
)


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _latex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def build_report_rows(store: SQLiteStore, limit: int = 100) -> list[dict[str, Any]]:
    """Aggregate all stored runs into flat per-stage rows for export."""
    rows: list[dict[str, Any]] = []
    for run in store.list_runs(limit=limit):
        run_id = str(run["run_id"])
        requests = store.get_run_requests(run_id)
        telemetry = store.get_run_telemetry(run_id)
        evals = store.get_run_eval_results(run_id)

        cold_loads = [r for r in requests if r.stage == "cold_load" and r.success]
        cold_load_ms = (
            round(cold_loads[0].backend_load_ms or cold_loads[0].total_latency_ms, 2)
            if cold_loads
            else None
        )

        eval_total = len(evals)
        eval_passed = sum(1 for e in evals if e.passed)
        eval_acc = round(eval_passed / eval_total, 4) if eval_total else None

        by_stage: dict[str, list[Any]] = defaultdict(list)
        tel_by_stage: dict[str, list[Any]] = defaultdict(list)
        for req in requests:
            if not req.is_warmup:
                by_stage[req.stage].append(req)
        for sample in telemetry:
            tel_by_stage[sample.stage].append(sample)

        for stage_name in sorted(by_stage, key=lambda s: (len(s), s)):
            stage_reqs = by_stage[stage_name]
            conc = stage_reqs[0].concurrency
            summary = summarize_stage(stage_name, conc, stage_reqs, tel_by_stage[stage_name])
            rows.append(
                {
                    "run_id": run_id,
                    "model": run["model"],
                    "quantization_level": run.get("quantization_level") or "-",
                    "stage": summary.stage,
                    "concurrency": summary.concurrency,
                    "succeeded": summary.succeeded,
                    "total_requests": summary.total_requests,
                    "success_rate": summary.success_rate,
                    "cold_load_ms": cold_load_ms,
                    "ttft_p50_ms": summary.ttft_p50_ms,
                    "ttft_p95_ms": summary.ttft_p95_ms,
                    "tpot_mean_ms": summary.tpot_mean_ms,
                    "decode_tok_per_s_mean": summary.decode_tok_per_s_mean,
                    "e2e_p50_ms": summary.e2e_p50_ms,
                    "e2e_p95_ms": summary.e2e_p95_ms,
                    "ram_peak_mb": summary.ram_peak_mb,
                    "swap_delta_mb": summary.swap_delta_mb,
                    "cpu_mean_percent": summary.cpu_mean_percent,
                    "eval_passed": eval_passed if eval_total else None,
                    "eval_total": eval_total if eval_total else None,
                    "eval_accuracy": eval_acc,
                }
            )
    return rows


def export_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write report rows to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in CSV_COLUMNS})
    return out


def export_json(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write report rows to formatted JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    return out


def export_markdown(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write a GitHub-flavored Markdown summary table."""
    lines = [
        "| Model | Quant | Stage | OK/Total | Cold Load (ms) | TTFT p50 (ms) | "
        "Decode (tok/s) | E2E p95 (ms) | RAM Peak (MB) | Swap Δ (MB) | Eval |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        eval_str = f"{r['eval_passed']}/{r['eval_total']}" if r.get("eval_total") else "-"
        lines.append(
            f"| {r['model']} | {r['quantization_level']} | {r['stage']} | "
            f"{r['succeeded']}/{r['total_requests']} | {_fmt(r['cold_load_ms'], 1)} | "
            f"{_fmt(r['ttft_p50_ms'], 1)} | {_fmt(r['decode_tok_per_s_mean'], 2)} | "
            f"{_fmt(r['e2e_p95_ms'], 1)} | {_fmt(r['ram_peak_mb'], 0)} | "
            f"{_fmt(r['swap_delta_mb'], 1)} | {eval_str} |"
        )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_latex(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write a booktabs-formatted LaTeX summary table."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{EdgeBench Local Inference Summary}",
        r"\label{tab:edgebench-summary}",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"Model & Quant & Stage & Cold (ms) & TTFT p50 & tok/s & E2E p95 & RAM (MB) & Eval \\",
        r"\midrule",
    ]
    for r in rows:
        eval_str = f"{r['eval_passed']}/{r['eval_total']}" if r.get("eval_total") else "--"
        lines.append(
            f"{_latex_escape(str(r['model']))} & "
            f"{_latex_escape(str(r['quantization_level']))} & "
            f"{_latex_escape(str(r['stage']))} & "
            f"{_fmt(r['cold_load_ms'], 1)} & "
            f"{_fmt(r['ttft_p50_ms'], 1)} & "
            f"{_fmt(r['decode_tok_per_s_mean'], 2)} & "
            f"{_fmt(r['e2e_p95_ms'], 1)} & "
            f"{_fmt(r['ram_peak_mb'], 0)} & "
            f"{eval_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_tradeoff_plot(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Render a print-clean monochrome two-panel latency/memory figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "axes.edgecolor": "#000000",
            "axes.linewidth": 0.8,
            "text.color": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
        }
    )

    labels: list[str] = []
    for r in rows:
        base = str(r["model"]).split(":")[0].replace("-mistral", "")
        quant = str(r.get("quantization_level") or "-")
        labels.append(f"{base} {quant} ({r['stage']})")
    ttfts = [float(r["ttft_p50_ms"] or 0.0) for r in rows]
    toks = [float(r["decode_tok_per_s_mean"] or 0.0) for r in rows]
    rams = [float(r["ram_peak_mb"] or 0.0) for r in rows]
    evals = [
        float(r["eval_accuracy"]) * 100.0 if r.get("eval_accuracy") is not None else 0.0
        for r in rows
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.3), facecolor="#FFFFFF")

    x_mid = (min(ttfts) + max(ttfts)) / 2.0 if ttfts else 0.0
    markers = ["o", "s", "^", "D", "v", "P"]
    for idx, (row, label, x, y) in enumerate(zip(rows, labels, ttfts, toks, strict=True)):
        ax1.scatter(
            [x],
            [y],
            s=65,
            facecolor="#FFFFFF" if idx % 2 else "#000000",
            edgecolor="#000000",
            linewidth=1.1,
            marker=markers[idx % len(markers)],
            zorder=3,
        )
        align_right = len(ttfts) > 1 and x > x_mid
        is_c1 = str(row["stage"]) == "c1"
        y_off = 9 if is_c1 else -13
        x_off = -6 if align_right else 6
        ax1.annotate(
            label,
            (x, y),
            xytext=(x_off, y_off),
            textcoords="offset points",
            ha="right" if align_right else "left",
            fontsize=7.2,
        )
    ax1.margins(x=0.22, y=0.22)
    ax1.set_title("Decode Throughput vs TTFT p50", fontsize=10, fontweight="bold")
    ax1.set_xlabel("TTFT p50 (ms)")
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.grid(True, linestyle="--", linewidth=0.5, color="#BFBFBF", zorder=0)

    x_pos = list(range(len(labels)))
    ax2.bar(x_pos, rams, color="#D9D9D9", edgecolor="#000000", linewidth=0.9, zorder=3)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.2)
    ax2.set_title("Peak System RAM per Stage", fontsize=10, fontweight="bold")
    ax2.set_ylabel("RAM Peak (MB)")
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.5, color="#BFBFBF", zorder=0)

    ax3.bar(x_pos, evals, color="#FFFFFF", edgecolor="#000000", linewidth=0.9, hatch="//", zorder=3)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.2)
    ax3.set_ylim(0, 105)
    ax3.set_title("Deterministic Micro-Eval Accuracy", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Accuracy (%)")
    ax3.grid(True, axis="y", linestyle="--", linewidth=0.5, color="#BFBFBF", zorder=0)

    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)
    return out
