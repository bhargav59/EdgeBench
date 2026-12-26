"""Declarative benchmark suite configuration loader."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class SuiteConfig(BaseModel):
    """Configuration defining a reproducible multi-model EdgeBench run."""

    name: str
    models: list[str] = Field(min_length=1)
    concurrency_levels: list[int] = Field(default_factory=lambda: [1, 2], min_length=1)
    requests_per_stage: int = Field(default=6, ge=1)
    warmup_requests: int = Field(default=1, ge=0)
    max_tokens: int = Field(default=128, ge=1)
    eval_max_tokens: int = Field(default=96, ge=1)
    seed: int = 42
    temperature: float = Field(default=0.0, ge=0.0)
    cooldown_s: float = Field(default=3.0, ge=0.0)
    telemetry_interval_s: float = Field(default=0.25, gt=0.0)
    measure_cold_load: bool = True
    run_evals: bool = True
    think: bool | None = None
    notes: str = ""

    @field_validator("concurrency_levels")
    @classmethod
    def _validate_concurrency(cls, values: list[int]) -> list[int]:
        if any(v < 1 for v in values):
            raise ValueError("concurrency_levels must contain positive integers")
        return values


def load_suite_config(path: str | Path) -> SuiteConfig:
    """Load and validate a JSON suite configuration file."""
    raw = Path(path).read_text(encoding="utf-8")
    data = json.loads(raw)
    return SuiteConfig.model_validate(data)
