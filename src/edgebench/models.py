"""Pydantic data models shared across EdgeBench collectors, storage, and CLI."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class HostInfo(BaseModel):
    """Static and snapshot host hardware metadata recorded with each benchmark run."""

    os: str
    os_version: str
    arch: str
    cpu_brand: str
    cpu_cores_logical: int = Field(ge=1)
    ram_total_mb: float = Field(gt=0)
    swap_total_mb: float | None = Field(default=None, ge=0)
    swap_used_mb: float | None = Field(default=None, ge=0)
    python_version: str
    git_sha: str | None = None


class ModelInfo(BaseModel):
    """Metadata describing a model exposed by a local inference backend."""

    name: str
    digest: str | None = None
    size_bytes: int | None = Field(default=None, ge=0)
    family: str | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None
    context_length: int | None = Field(default=None, ge=1)


class TelemetrySample(BaseModel):
    """Point-in-time host utilization snapshot captured during a benchmark stage."""

    run_id: str
    stage: str
    ts_mono_ns: int
    cpu_percent: float = Field(ge=0)
    ram_used_mb: float = Field(ge=0)
    ram_available_mb: float = Field(ge=0)
    swap_used_mb: float | None = Field(default=None, ge=0)


class RequestRecord(BaseModel):
    """Timing and outcome record for a single inference request."""

    run_id: str
    stage: str
    prompt_id: str
    request_index: int = Field(ge=0)
    concurrency: int = Field(ge=1)
    is_warmup: bool = False
    success: bool
    error: str | None = None
    ttft_ms: float | None = Field(default=None, ge=0)
    tpot_ms: float | None = Field(default=None, ge=0)
    total_latency_ms: float = Field(ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    decode_tok_per_s: float | None = Field(default=None, ge=0)
    backend_load_ms: float | None = Field(default=None, ge=0)
    backend_eval_ms: float | None = Field(default=None, ge=0)


class EvalResult(BaseModel):
    """Outcome of a single deterministic micro-evaluation task."""

    run_id: str
    task_id: str
    category: str
    passed: bool
    reason: str
    latency_ms: float = Field(ge=0)
    response_preview: str = ""


class DriftSummary(BaseModel):
    """Sustained decode drift metrics across back-to-back iterations."""

    run_id: str
    model: str
    quantization_level: str | None = None
    iterations: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    failed: int = Field(ge=0)
    duration_s: float = Field(ge=0)
    tok_per_s_slope_per_min: float | None = None
    tok_per_s_first_q_mean: float | None = None
    tok_per_s_last_q_mean: float | None = None
    tok_per_s_change_pct: float | None = None
    ttft_first_q_ms: float | None = None
    ttft_last_q_ms: float | None = None
    ram_peak_mb: float | None = None
    swap_delta_mb: float | None = None


class StageSummary(BaseModel):
    """Aggregated latency, error-rate, and telemetry metrics for one benchmark stage."""

    stage: str
    concurrency: int = Field(ge=1)
    total_requests: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    failed: int = Field(ge=0)
    success_rate: float = Field(ge=0, le=1)
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    tpot_mean_ms: float | None = None
    decode_tok_per_s_mean: float | None = None
    e2e_p50_ms: float | None = None
    e2e_p95_ms: float | None = None
    e2e_p99_ms: float | None = None
    ram_peak_mb: float | None = None
    swap_delta_mb: float | None = None
    cpu_mean_percent: float | None = None


class BenchmarkRun(BaseModel):
    """Top-level metadata record for a completed or active benchmark sweep."""

    run_id: str
    started_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    backend: Literal["ollama"] = "ollama"
    backend_version: str | None = None
    model: str
    model_digest: str | None = None
    quantization_level: str | None = None
    host: HostInfo
    config_json: str
    notes: str = ""
