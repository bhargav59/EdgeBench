"""Command-line interface for EdgeBench."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.table import Table

from edgebench import __version__
from edgebench.config import load_suite_config
from edgebench.hardware import collect_host_info
from edgebench.ollama import DEFAULT_OLLAMA_URL, OllamaClient
from edgebench.report import (
    build_report_rows,
    export_csv,
    export_drift_plot,
    export_json,
    export_latex,
    export_markdown,
    export_tradeoff_plot,
)
from edgebench.runner import run_drift, run_suite, run_sweep
from edgebench.store import SQLiteStore

app = typer.Typer(
    name="edgebench",
    help="Reproducible local LLM inference, quantization, and memory-pressure profiler.",
    no_args_is_help=True,
)
console = Console()


def _parse_concurrency_list(raw: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise typer.BadParameter(f"Invalid concurrency list: {raw!r}") from exc
    if not values or any(v < 1 for v in values):
        raise typer.BadParameter("Concurrency values must be positive integers.")
    return values


def _fmt_num(value: float | None, suffix: str = "") -> str:
    if value is None:
        return "-"
    return f"{value:.2f}{suffix}"


@app.callback()
def main() -> None:
    """EdgeBench command-line interface."""


@app.command()
def version() -> None:
    """Print the installed EdgeBench version."""
    typer.echo(f"edgebench {__version__}")


@app.command()
def probe(
    ollama_url: str = typer.Option(DEFAULT_OLLAMA_URL, help="Ollama server base URL."),
    json_output: bool = typer.Option(False, "--json", help="Emit probe output as JSON."),
) -> None:
    """Inspect local hardware, memory/swap state, and available Ollama models."""
    host = collect_host_info()

    async def _probe_backend() -> tuple[bool, str | None, list[dict[str, object]], str | None]:
        async with OllamaClient(base_url=ollama_url) as client:
            ok, backend_ver = await client.health()
            if not ok:
                return (False, None, [], f"Unable to reach Ollama at {ollama_url}")
            try:
                models = [m.model_dump() for m in await client.list_models()]
            except httpx.HTTPError as exc:
                return (True, backend_ver, [], f"Model listing failed: {exc}")
            return (True, backend_ver, models, None)

    backend_ok, backend_version, models, backend_error = asyncio.run(_probe_backend())

    if json_output:
        payload = {
            "host": host.model_dump(),
            "ollama": {
                "url": ollama_url,
                "reachable": backend_ok,
                "version": backend_version,
                "error": backend_error,
                "models": models,
            },
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    console.print(
        f"[bold]Host:[/bold] {host.cpu_brand} | {host.cpu_cores_logical} cores | "
        f"{host.ram_total_mb:.0f} MB RAM | {host.os} {host.os_version} ({host.arch})"
    )
    if host.swap_total_mb is not None and host.swap_used_mb is not None:
        console.print(
            f"[bold]Swap:[/bold] {host.swap_used_mb:.1f} MB used / "
            f"{host.swap_total_mb:.1f} MB total"
        )
    console.print(
        f"[bold]Runtime:[/bold] Python {host.python_version} | git {host.git_sha or 'n/a'}"
    )

    if not backend_ok:
        console.print(f"[bold]Ollama:[/bold] unreachable ({backend_error})")
        raise typer.Exit(code=1)

    console.print(f"[bold]Ollama:[/bold] {backend_version or 'unknown'} at {ollama_url}")
    table = Table(title="Installed Models")
    table.add_column("Name")
    table.add_column("Params")
    table.add_column("Quant")
    table.add_column("Size (GB)", justify="right")
    table.add_column("Ctx", justify="right")
    for m in models:
        size_bytes = m.get("size_bytes")
        size_gb = f"{size_bytes / (1024**3):.2f}" if isinstance(size_bytes, int) else "-"
        ctx = m.get("context_length")
        table.add_row(
            str(m.get("name", "-")),
            str(m.get("parameter_size") or "-"),
            str(m.get("quantization_level") or "-"),
            size_gb,
            str(ctx) if isinstance(ctx, int) else "-",
        )
    console.print(table)


@app.command()
def run(
    model: str = typer.Option(..., "--model", "-m", help="Ollama model name to benchmark."),
    concurrency: str = typer.Option(
        "1", "--concurrency", "-c", help="Comma-separated concurrency levels (e.g. 1,2,4)."
    ),
    requests: int = typer.Option(3, "--requests", "-n", min=1, help="Measured requests per stage."),
    warmup: int = typer.Option(1, "--warmup", min=0, help="Unmeasured warmup requests."),
    max_tokens: int = typer.Option(128, "--max-tokens", min=1, help="Max tokens per response."),
    seed: int = typer.Option(42, "--seed", help="Deterministic decoding seed."),
    cooldown: float = typer.Option(
        2.0, "--cooldown", min=0.0, help="Idle seconds between concurrency stages."
    ),
    db_path: Annotated[
        Path,
        typer.Option("--db", help="SQLite output database path."),
    ] = Path("results/raw/edgebench.db"),
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Optional path to export structured summary JSON."),
    ] = None,
    ollama_url: str = typer.Option(DEFAULT_OLLAMA_URL, help="Ollama server base URL."),
    measure_cold_load: Annotated[
        bool,
        typer.Option("--cold-load", help="Evict model first and time an isolated cold load."),
    ] = False,
    run_evals: Annotated[
        bool,
        typer.Option("--evals", help="Run deterministic micro-eval tasks after sweeps."),
    ] = False,
    notes: str = typer.Option("", "--notes", help="Optional experiment note."),
) -> None:
    """Run a seeded streaming inference sweep and save results to SQLite."""
    levels = _parse_concurrency_list(concurrency)

    async def _execute() -> tuple[dict[str, object], list[dict[str, object]]]:
        async with OllamaClient(base_url=ollama_url) as client:
            ok, _ = await client.health()
            if not ok:
                console.print(f"Ollama server unreachable at {ollama_url}", style="bold")
                raise typer.Exit(code=1)
            with SQLiteStore(db_path) as store:
                bench_run, summaries = await run_sweep(
                    client=client,
                    store=store,
                    model=model,
                    concurrency_levels=levels,
                    requests_per_stage=requests,
                    warmup_requests=warmup,
                    max_tokens=max_tokens,
                    seed=seed,
                    cooldown_s=cooldown,
                    measure_cold_load=measure_cold_load,
                    run_evals=run_evals,
                    notes=notes,
                )
        return (bench_run.model_dump(mode="json"), [s.model_dump() for s in summaries])

    run_dict, summary_dicts = asyncio.run(_execute())

    table = Table(title=f"EdgeBench Run {run_dict['run_id']} ({model})")
    table.add_column("Stage")
    table.add_column("OK/Total", justify="right")
    table.add_column("TTFT p50", justify="right")
    table.add_column("TTFT p95", justify="right")
    table.add_column("TPOT avg", justify="right")
    table.add_column("tok/s", justify="right")
    table.add_column("E2E p95", justify="right")
    table.add_column("RAM peak", justify="right")
    table.add_column("Swap Δ", justify="right")
    for s in summary_dicts:
        table.add_row(
            str(s["stage"]),
            f"{s['succeeded']}/{s['total_requests']}",
            _fmt_num(s["ttft_p50_ms"], " ms"),
            _fmt_num(s["ttft_p95_ms"], " ms"),
            _fmt_num(s["tpot_mean_ms"], " ms"),
            _fmt_num(s["decode_tok_per_s_mean"]),
            _fmt_num(s["e2e_p95_ms"], " ms"),
            _fmt_num(s["ram_peak_mb"], " MB"),
            _fmt_num(s["swap_delta_mb"], " MB"),
        )
    console.print(table)
    console.print(f"Saved raw logs to {db_path}")

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps({"run": run_dict, "stages": summary_dicts}, indent=2),
            encoding="utf-8",
        )
        console.print(f"Exported summary JSON to {json_out}")


@app.command()
def runs(
    db_path: Annotated[
        Path,
        typer.Option("--db", help="SQLite database path."),
    ] = Path("results/raw/edgebench.db"),
    limit: int = typer.Option(15, "--limit", min=1, help="Max runs to display."),
) -> None:
    """List previously recorded benchmark runs stored in SQLite."""
    if not db_path.exists():
        console.print(f"No database found at {db_path}")
        raise typer.Exit(code=1)

    with SQLiteStore(db_path) as store:
        rows = store.list_runs(limit=limit)

    table = Table(title=f"Recorded Runs ({db_path})")
    table.add_column("Run ID")
    table.add_column("Started (UTC)")
    table.add_column("Model")
    table.add_column("Quant")
    table.add_column("OK/Total", justify="right")
    for row in rows:
        table.add_row(
            str(row["run_id"]),
            str(row["started_at_utc"])[:19],
            str(row["model"]),
            str(row["quantization_level"] or "-"),
            f"{row['succeeded'] or 0}/{row['measured_requests'] or 0}",
        )
    console.print(table)


@app.command()
def suite(
    config_path: Annotated[
        Path,
        typer.Argument(help="Path to a JSON suite configuration file."),
    ],
    db_path: Annotated[
        Path,
        typer.Option("--db", help="SQLite output database path."),
    ] = Path("results/raw/edgebench.db"),
    ollama_url: str = typer.Option(DEFAULT_OLLAMA_URL, help="Ollama server base URL."),
) -> None:
    """Run a declarative multi-model suite defined by a JSON config file."""
    cfg = load_suite_config(config_path)

    async def _execute() -> list[tuple[str, str, int]]:
        async with OllamaClient(base_url=ollama_url) as client:
            ok, _ = await client.health()
            if not ok:
                console.print(f"Ollama server unreachable at {ollama_url}", style="bold")
                raise typer.Exit(code=1)
            with SQLiteStore(db_path) as store:
                outputs = await run_suite(config=cfg, client=client, store=store)
        return [(run.run_id, run.model, len(sums)) for run, sums in outputs]

    completed = asyncio.run(_execute())
    console.print(f"Completed suite '{cfg.name}' ({len(completed)} run(s)) -> {db_path}")
    for run_id, model_name, stage_count in completed:
        console.print(f"  - {run_id}: {model_name} ({stage_count} stage(s))")


@app.command()
def report(
    db_path: Annotated[
        Path,
        typer.Option("--db", help="SQLite database path."),
    ] = Path("results/raw/edgebench.db"),
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Output directory for exported tables and plot."),
    ] = Path("results"),
    plot: Annotated[
        bool,
        typer.Option("--plot", help="Render monochrome latency/memory tradeoff PNG."),
    ] = True,
) -> None:
    """Export stored runs to JSON, CSV, Markdown, LaTeX booktabs, and PNG plot."""
    if not db_path.exists():
        console.print(f"No database found at {db_path}")
        raise typer.Exit(code=1)

    with SQLiteStore(db_path) as store:
        rows = build_report_rows(store)

    if not rows:
        console.print("No measured stages found to export.")
        raise typer.Exit(code=1)

    written = [
        export_json(rows, out_dir / "summary.json"),
        export_csv(rows, out_dir / "summary.csv"),
        export_markdown(rows, out_dir / "summary.md"),
        export_latex(rows, out_dir / "summary.tex"),
    ]
    if plot:
        written.append(export_tradeoff_plot(rows, out_dir / "tradeoffs.png"))

    for item in written:
        console.print(f"Wrote {item}")


@app.command()
def drift(
    model: str = typer.Option(..., "--model", "-m", help="Ollama model name to stress test."),
    iterations: int = typer.Option(
        20, "--iterations", "-i", min=2, help="Back-to-back measured generations (no cooldown)."
    ),
    warmup: int = typer.Option(1, "--warmup", min=0, help="Unmeasured warmup requests."),
    max_tokens: int = typer.Option(192, "--max-tokens", min=1, help="Max tokens per iteration."),
    seed: int = typer.Option(42, "--seed", help="Deterministic decoding seed."),
    db_path: Annotated[
        Path,
        typer.Option("--db", help="SQLite output database path."),
    ] = Path("results/raw/edgebench.db"),
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Output directory for drift JSON and PNG plot."),
    ] = Path("results"),
    ollama_url: str = typer.Option(DEFAULT_OLLAMA_URL, help="Ollama server base URL."),
    notes: str = typer.Option("", "--notes", help="Optional experiment note."),
) -> None:
    """Measure sustained decode throughput and memory drift across repeated runs."""

    async def _execute() -> tuple[dict[str, object], Path]:
        async with OllamaClient(base_url=ollama_url) as client:
            ok, _ = await client.health()
            if not ok:
                console.print(f"Ollama server unreachable at {ollama_url}", style="bold")
                raise typer.Exit(code=1)
            with SQLiteStore(db_path) as store:
                _, summary, elapsed_s, records, samples = await run_drift(
                    client=client,
                    store=store,
                    model=model,
                    iterations=iterations,
                    warmup_requests=warmup,
                    max_tokens=max_tokens,
                    seed=seed,
                    notes=notes,
                )
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_path = export_drift_plot(
            elapsed_seconds=elapsed_s,
            records=records,
            samples=samples,
            summary=summary,
            path=out_dir / "drift.png",
        )
        json_path = out_dir / "drift.json"
        json_path.write_text(
            json.dumps(
                {
                    "summary": summary.model_dump(),
                    "elapsed_seconds": elapsed_s,
                    "iterations": [
                        {
                            "index": r.request_index,
                            "elapsed_s": t,
                            "success": r.success,
                            "ttft_ms": r.ttft_ms,
                            "decode_tok_per_s": r.decode_tok_per_s,
                            "total_latency_ms": r.total_latency_ms,
                        }
                        for t, r in zip(elapsed_s, records, strict=True)
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return (summary.model_dump(), plot_path)

    summary_dict, plot_path = asyncio.run(_execute())
    console.print(
        f"[bold]Drift Run {summary_dict['run_id']}[/bold] ({model}) | "
        f"{summary_dict['succeeded']}/{summary_dict['iterations']} ok | "
        f"{summary_dict['duration_s']} s"
    )
    console.print(
        f"  First-Q: {_fmt_num(summary_dict['tok_per_s_first_q_mean'], ' tok/s')} -> "
        f"Last-Q: {_fmt_num(summary_dict['tok_per_s_last_q_mean'], ' tok/s')} "
        f"({_fmt_num(summary_dict['tok_per_s_change_pct'], '%')}) | "
        f"Slope: {_fmt_num(summary_dict['tok_per_s_slope_per_min'], ' tok/s/min')}"
    )
    console.print(
        f"  RAM peak: {_fmt_num(summary_dict['ram_peak_mb'], ' MB')} | "
        f"Swap Δ: {_fmt_num(summary_dict['swap_delta_mb'], ' MB')}"
    )
    console.print(f"Wrote {out_dir / 'drift.json'} and {plot_path}")


if __name__ == "__main__":
    app()
