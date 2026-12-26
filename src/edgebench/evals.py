"""Deterministic micro-evaluation tasks and scorers (no LLM judge required)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

ScorerKind = Literal["exact_int", "contains_all", "json_keys_match"]
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_INT_RE = re.compile(r"-?\d+")


@dataclass(frozen=True)
class EvalTask:
    """Single deterministic verification task."""

    task_id: str
    category: str
    prompt: str
    scorer: ScorerKind
    expected: str | tuple[str, ...] | dict[str, str | int | float | bool]


DEFAULT_EVAL_TASKS: tuple[EvalTask, ...] = (
    EvalTask(
        task_id="arith_mul",
        category="math",
        prompt="Compute 17 * 19. Reply with only the integer.",
        scorer="exact_int",
        expected="323",
    ),
    EvalTask(
        task_id="arith_pow",
        category="math",
        prompt="Compute 2^10 - 37. Reply with only the integer.",
        scorer="exact_int",
        expected="987",
    ),
    EvalTask(
        task_id="littles_law",
        category="systems",
        prompt=(
            "A service handles 40 requests per second with 50 ms average latency. "
            "Using Little's Law, how many requests are in flight on average? "
            "Reply with only the integer."
        ),
        scorer="exact_int",
        expected="2",
    ),
    EvalTask(
        task_id="kv_mem_mb",
        category="systems",
        prompt=(
            "A buffer stores 1024 items of 512 bytes each. How many kilobytes (1 KB = 1024 bytes) "
            "does it occupy? Reply with only the integer."
        ),
        scorer="exact_int",
        expected="512",
    ),
    EvalTask(
        task_id="algo_big_o",
        category="cs",
        prompt="What is the worst-case time complexity of binary search on n sorted elements?",
        scorer="contains_all",
        expected=("log",),
    ),
    EvalTask(
        task_id="paging_tlb",
        category="cs",
        prompt=(
            "Name the CPU cache structure used to accelerate virtual-to-physical page "
            "address translation."
        ),
        scorer="contains_all",
        expected=("tlb",),
    ),
    EvalTask(
        task_id="logic_trans",
        category="logic",
        prompt=(
            "If all schedulers are deterministic and RoundRobin is a scheduler, "
            "is RoundRobin deterministic? Answer Yes or No only."
        ),
        scorer="contains_all",
        expected=("yes",),
    ),
    EvalTask(
        task_id="logic_converse",
        category="logic",
        prompt=(
            "If A implies B, and B is true, must A necessarily be true? Answer Yes or No only."
        ),
        scorer="contains_all",
        expected=("no",),
    ),
    EvalTask(
        task_id="json_extract_1",
        category="json",
        prompt=(
            "Extract name and port as strict JSON only (no markdown fences): "
            "'Service edgebench listens on port 8080.'"
        ),
        scorer="json_keys_match",
        expected={"name": "edgebench", "port": 8080},
    ),
    EvalTask(
        task_id="json_extract_2",
        category="json",
        prompt=(
            "Return strict JSON only (no markdown fences) with keys model and quant: "
            "'Running llama3 quantized to Q4_K_M.'"
        ),
        scorer="json_keys_match",
        expected={"model": "llama3", "quant": "Q4_K_M"},
    ),
)


def strip_thinking(text: str) -> str:
    """Remove optional ``<think>...</think>`` reasoning blocks before scoring."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def _extract_json_object(text: str) -> dict[str, object] | None:
    cleaned = strip_thinking(text)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def score_task(task: EvalTask, response_text: str) -> tuple[bool, str]:
    """Score ``response_text`` against ``task`` and return ``(passed, reason)``."""
    cleaned = strip_thinking(response_text)
    if not cleaned:
        return (False, "empty response after stripping thinking")

    if task.scorer == "exact_int":
        matches = _INT_RE.findall(cleaned.replace(",", ""))
        if not matches:
            return (False, f"no integer found in {cleaned[:60]!r}")
        expected_str = str(task.expected)
        actual = matches[-1]
        return (actual == expected_str, f"actual={actual}, expected={expected_str}")

    if task.scorer == "contains_all":
        assert isinstance(task.expected, tuple)
        lowered = cleaned.lower()
        missing = [token for token in task.expected if token.lower() not in lowered]
        if missing:
            return (False, f"missing tokens {missing}")
        return (True, "all required tokens present")

    if task.scorer == "json_keys_match":
        assert isinstance(task.expected, dict)
        obj = _extract_json_object(cleaned)
        if obj is None:
            return (False, f"invalid JSON in {cleaned[:80]!r}")
        for key, exp_val in task.expected.items():
            if key not in obj:
                return (False, f"missing key {key!r}")
            act_val = obj[key]
            if isinstance(exp_val, str):
                if not isinstance(act_val, str) or act_val.strip().lower() != exp_val.lower():
                    return (False, f"key {key!r}: actual={act_val!r}, expected={exp_val!r}")
            elif act_val != exp_val:
                return (False, f"key {key!r}: actual={act_val!r}, expected={exp_val!r}")
        return (True, "all JSON key/value checks passed")

    raise ValueError(f"Unsupported scorer: {task.scorer}")
