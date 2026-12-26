"""Statistical helpers for summarizing EdgeBench request logs and telemetry."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import fmean

from edgebench.models import DriftSummary, RequestRecord, StageSummary, TelemetrySample


def percentile(values: Sequence[float], q: float) -> float | None:
    """Compute an empirical percentile with linear interpolation (``0 <= q <= 100``).

    Returns ``None`` for an empty sequence.
    """
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"Percentile q must be within [0, 100], got {q}")
    if not values:
        return None

    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 3)

    pos = (len(ordered) - 1) * (q / 100.0)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    interpolated = ordered[low] + (ordered[high] - ordered[low]) * frac
    return round(float(interpolated), 3)


def _mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(float(fmean(values)), 3)


def linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute ordinary least-squares slope of ``ys`` with respect to ``xs``.

    Returns ``None`` when fewer than two points exist or ``xs`` has zero variance.
    """
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x_mean = fmean(xs)
    y_mean = fmean(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom == 0.0:
        return None
    numer = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    return float(numer / denom)


def summarize_drift(
    *,
    run_id: str,
    model: str,
    quantization_level: str | None,
    elapsed_seconds: Sequence[float],
    records: Sequence[RequestRecord],
    samples: Sequence[TelemetrySample],
) -> DriftSummary:
    """Quantify latency/throughput drift across sustained back-to-back iterations."""
    measured = [(t, r) for t, r in zip(elapsed_seconds, records, strict=True) if not r.is_warmup]
    iterations = len(measured)
    ok_pairs = [(t, r) for t, r in measured if r.success]
    succeeded = len(ok_pairs)
    failed = iterations - succeeded
    duration_s = round(max((t for t, _ in measured), default=0.0), 3)

    tok_pairs = [(t / 60.0, r.decode_tok_per_s) for t, r in ok_pairs if r.decode_tok_per_s]
    raw_slope = (
        linear_slope([p[0] for p in tok_pairs], [p[1] for p in tok_pairs])
        if len(tok_pairs) >= 2
        else None
    )
    slope_per_min = round(raw_slope, 3) if raw_slope is not None else None

    tok_vals = [r.decode_tok_per_s for _, r in ok_pairs if r.decode_tok_per_s is not None]
    ttft_vals = [r.ttft_ms for _, r in ok_pairs if r.ttft_ms is not None]
    q_size = max(1, len(tok_vals) // 4) if tok_vals else 0
    first_tok = _mean_or_none(tok_vals[:q_size]) if q_size else None
    last_tok = _mean_or_none(tok_vals[-q_size:]) if q_size else None
    change_pct = (
        round(((last_tok - first_tok) / first_tok) * 100.0, 2)
        if first_tok and last_tok is not None
        else None
    )

    tq_size = max(1, len(ttft_vals) // 4) if ttft_vals else 0
    first_ttft = _mean_or_none(ttft_vals[:tq_size]) if tq_size else None
    last_ttft = _mean_or_none(ttft_vals[-tq_size:]) if tq_size else None

    ram_peak_mb = round(max(s.ram_used_mb for s in samples), 2) if samples else None
    swap_values = [s.swap_used_mb for s in samples if s.swap_used_mb is not None]
    swap_delta_mb = round(swap_values[-1] - swap_values[0], 2) if len(swap_values) >= 2 else None

    return DriftSummary(
        run_id=run_id,
        model=model,
        quantization_level=quantization_level,
        iterations=iterations,
        succeeded=succeeded,
        failed=failed,
        duration_s=duration_s,
        tok_per_s_slope_per_min=slope_per_min,
        tok_per_s_first_q_mean=first_tok,
        tok_per_s_last_q_mean=last_tok,
        tok_per_s_change_pct=change_pct,
        ttft_first_q_ms=first_ttft,
        ttft_last_q_ms=last_ttft,
        ram_peak_mb=ram_peak_mb,
        swap_delta_mb=swap_delta_mb,
    )


def summarize_stage(
    stage: str,
    concurrency: int,
    records: Sequence[RequestRecord],
    samples: Sequence[TelemetrySample],
) -> StageSummary:
    """Aggregate measured (non-warmup) requests and telemetry for one stage.

    Failed requests are counted in ``failed`` and ``success_rate``, while latency
    percentiles are computed across successful requests only.
    """
    measured = [r for r in records if not r.is_warmup]
    total = len(measured)
    succeeded_records = [r for r in measured if r.success]
    succeeded = len(succeeded_records)
    failed = total - succeeded
    success_rate = round(succeeded / total, 4) if total else 0.0

    ttfts = [r.ttft_ms for r in succeeded_records if r.ttft_ms is not None]
    tpots = [r.tpot_ms for r in succeeded_records if r.tpot_ms is not None]
    toks = [r.decode_tok_per_s for r in succeeded_records if r.decode_tok_per_s is not None]
    e2es = [r.total_latency_ms for r in succeeded_records]

    ram_peak_mb = round(max(s.ram_used_mb for s in samples), 2) if samples else None
    cpu_mean = _mean_or_none([s.cpu_percent for s in samples])

    swap_values = [s.swap_used_mb for s in samples if s.swap_used_mb is not None]
    swap_delta_mb = round(swap_values[-1] - swap_values[0], 2) if len(swap_values) >= 2 else None

    return StageSummary(
        stage=stage,
        concurrency=concurrency,
        total_requests=total,
        succeeded=succeeded,
        failed=failed,
        success_rate=success_rate,
        ttft_p50_ms=percentile(ttfts, 50.0),
        ttft_p95_ms=percentile(ttfts, 95.0),
        tpot_mean_ms=_mean_or_none(tpots),
        decode_tok_per_s_mean=_mean_or_none(toks),
        e2e_p50_ms=percentile(e2es, 50.0),
        e2e_p95_ms=percentile(e2es, 95.0),
        e2e_p99_ms=percentile(e2es, 99.0),
        ram_peak_mb=ram_peak_mb,
        swap_delta_mb=swap_delta_mb,
        cpu_mean_percent=cpu_mean,
    )
