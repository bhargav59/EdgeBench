"""Async Ollama HTTP client for model discovery and streaming latency capture."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from edgebench.models import ModelInfo, RequestRecord

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_NS_PER_MS = 1_000_000.0
_NS_PER_S = 1_000_000_000.0


def _ns_to_ms(value: Any) -> float | None:
    if isinstance(value, (int, float)) and value >= 0:
        return round(float(value) / _NS_PER_MS, 3)
    return None


def _compute_decode_tok_per_s(
    output_tokens: int | None,
    eval_duration_ns: int | None,
    client_decode_ns: int | None,
) -> float | None:
    if not output_tokens or output_tokens <= 0:
        return None
    if eval_duration_ns and eval_duration_ns > 0:
        return round(output_tokens / (eval_duration_ns / _NS_PER_S), 3)
    if client_decode_ns and client_decode_ns > 0 and output_tokens > 1:
        return round((output_tokens - 1) / (client_decode_ns / _NS_PER_S), 3)
    return None


class OllamaClient:
    """Thin async client wrapping Ollama's local REST API."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout_s: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_s, connect=10.0),
        )

    async def __aenter__(self) -> OllamaClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP client when owned by this wrapper."""
        if self._owns_client:
            await self._client.aclose()

    async def health(self) -> tuple[bool, str | None]:
        """Return ``(ok, version)`` by querying ``/api/version``."""
        try:
            resp = await self._client.get("/api/version")
            resp.raise_for_status()
            payload = resp.json()
            version = payload.get("version") if isinstance(payload, dict) else None
            return (True, str(version) if version is not None else None)
        except (httpx.HTTPError, ValueError):
            return (False, None)

    async def list_models(self) -> list[ModelInfo]:
        """List locally pulled models from ``/api/tags``."""
        resp = await self._client.get("/api/tags")
        resp.raise_for_status()
        payload = resp.json()
        raw_models = payload.get("models", []) if isinstance(payload, dict) else []

        models: list[ModelInfo] = []
        for entry in raw_models:
            if not isinstance(entry, dict) or not entry.get("name"):
                continue
            details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
            models.append(
                ModelInfo(
                    name=str(entry["name"]),
                    digest=str(entry["digest"]) if entry.get("digest") else None,
                    size_bytes=int(entry["size"]) if isinstance(entry.get("size"), int) else None,
                    family=str(details["family"]) if details.get("family") else None,
                    parameter_size=(
                        str(details["parameter_size"]) if details.get("parameter_size") else None
                    ),
                    quantization_level=(
                        str(details["quantization_level"])
                        if details.get("quantization_level")
                        else None
                    ),
                    context_length=(
                        int(details["context_length"])
                        if isinstance(details.get("context_length"), int)
                        else None
                    ),
                )
            )
        return models

    async def unload_model(self, model: str) -> None:
        """Ask Ollama to evict ``model`` from memory using ``keep_alive=0``."""
        resp = await self._client.post(
            "/api/generate",
            json={"model": model, "prompt": "", "stream": False, "keep_alive": 0},
        )
        resp.raise_for_status()

    async def _generate_stream_impl(
        self,
        *,
        run_id: str,
        stage: str,
        prompt_id: str,
        request_index: int,
        concurrency: int,
        model: str,
        prompt: str,
        max_tokens: int = 128,
        seed: int = 42,
        temperature: float = 0.0,
        is_warmup: bool = False,
        keep_alive: str = "5m",
        think: bool | None = None,
        collect_text: bool = False,
    ) -> tuple[RequestRecord, str]:
        """Stream one generation request and optionally collect response text."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_predict": max_tokens,
            },
        }
        if think is not None:
            payload["think"] = think

        start_ns = time.perf_counter_ns()
        first_token_ns: int | None = None
        prompt_tokens: int | None = None
        output_tokens: int | None = None
        load_duration_ns: int | None = None
        eval_duration_ns: int | None = None
        chunk_tokens = 0
        error_msg: str | None = None
        response_parts: list[str] = []

        try:
            async with self._client.stream("POST", "/api/generate", json=payload) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace").strip()
                    error_msg = f"HTTP {resp.status_code}: {body[:200]}"
                else:
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError as exc:
                            error_msg = f"Malformed stream JSON: {exc}"
                            break

                        if not isinstance(event, dict):
                            error_msg = "Unexpected non-object JSON chunk from Ollama"
                            break

                        if event.get("error"):
                            error_msg = f"Ollama error: {event['error']}"
                            break

                        resp_chunk = event.get("response")
                        think_chunk = event.get("thinking")
                        emitted = bool(resp_chunk) or bool(think_chunk)
                        if emitted:
                            if first_token_ns is None:
                                first_token_ns = time.perf_counter_ns()
                            chunk_tokens += 1
                            if collect_text and isinstance(resp_chunk, str):
                                response_parts.append(resp_chunk)

                        if event.get("done"):
                            if isinstance(event.get("prompt_eval_count"), int):
                                prompt_tokens = event["prompt_eval_count"]
                            if isinstance(event.get("eval_count"), int):
                                output_tokens = event["eval_count"]
                            if isinstance(event.get("load_duration"), (int, float)):
                                load_duration_ns = int(event["load_duration"])
                            if isinstance(event.get("eval_duration"), (int, float)):
                                eval_duration_ns = int(event["eval_duration"])
        except httpx.TimeoutException as exc:
            error_msg = f"Timeout: {exc}"
        except httpx.HTTPError as exc:
            error_msg = f"HTTP error: {exc}"

        end_ns = time.perf_counter_ns()
        total_latency_ms = round((end_ns - start_ns) / _NS_PER_MS, 3)
        full_text = "".join(response_parts)

        if error_msg is not None:
            return (
                RequestRecord(
                    run_id=run_id,
                    stage=stage,
                    prompt_id=prompt_id,
                    request_index=request_index,
                    concurrency=concurrency,
                    is_warmup=is_warmup,
                    success=False,
                    error=error_msg,
                    total_latency_ms=total_latency_ms,
                    prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens,
                ),
                full_text,
            )

        resolved_output_tokens = output_tokens if output_tokens is not None else chunk_tokens
        if first_token_ns is None and resolved_output_tokens == 0:
            return (
                RequestRecord(
                    run_id=run_id,
                    stage=stage,
                    prompt_id=prompt_id,
                    request_index=request_index,
                    concurrency=concurrency,
                    is_warmup=is_warmup,
                    success=False,
                    error="Empty generation returned by backend",
                    total_latency_ms=total_latency_ms,
                    prompt_tokens=prompt_tokens,
                    output_tokens=0,
                ),
                full_text,
            )

        ttft_ms = (
            round((first_token_ns - start_ns) / _NS_PER_MS, 3)
            if first_token_ns is not None
            else None
        )
        client_decode_ns = (end_ns - first_token_ns) if first_token_ns is not None else None
        tpot_ms = (
            round((client_decode_ns / (resolved_output_tokens - 1)) / _NS_PER_MS, 3)
            if client_decode_ns is not None and resolved_output_tokens > 1
            else None
        )
        decode_tok_per_s = _compute_decode_tok_per_s(
            resolved_output_tokens,
            eval_duration_ns,
            client_decode_ns,
        )

        return (
            RequestRecord(
                run_id=run_id,
                stage=stage,
                prompt_id=prompt_id,
                request_index=request_index,
                concurrency=concurrency,
                is_warmup=is_warmup,
                success=True,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                total_latency_ms=total_latency_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=resolved_output_tokens,
                decode_tok_per_s=decode_tok_per_s,
                backend_load_ms=_ns_to_ms(load_duration_ns),
                backend_eval_ms=_ns_to_ms(eval_duration_ns),
            ),
            full_text,
        )

    async def generate_stream(
        self,
        *,
        run_id: str,
        stage: str,
        prompt_id: str,
        request_index: int,
        concurrency: int,
        model: str,
        prompt: str,
        max_tokens: int = 128,
        seed: int = 42,
        temperature: float = 0.0,
        is_warmup: bool = False,
        keep_alive: str = "5m",
        think: bool | None = None,
    ) -> RequestRecord:
        """Stream one generation request and measure TTFT, TPOT, and throughput.

        For reasoning models that emit ``thinking`` chunks before ``response`` text,
        TTFT marks the first non-empty generated token of either field so time to
        first token reflects actual generation start rather than final-answer delay.
        """
        record, _ = await self._generate_stream_impl(
            run_id=run_id,
            stage=stage,
            prompt_id=prompt_id,
            request_index=request_index,
            concurrency=concurrency,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            seed=seed,
            temperature=temperature,
            is_warmup=is_warmup,
            keep_alive=keep_alive,
            think=think,
            collect_text=False,
        )
        return record

    async def generate_eval(
        self,
        *,
        run_id: str,
        prompt_id: str,
        request_index: int,
        model: str,
        prompt: str,
        max_tokens: int = 96,
        seed: int = 42,
        temperature: float = 0.0,
        think: bool | None = None,
    ) -> tuple[RequestRecord, str]:
        """Run one micro-eval prompt and return ``(record, response_text)``."""
        return await self._generate_stream_impl(
            run_id=run_id,
            stage="eval",
            prompt_id=prompt_id,
            request_index=request_index,
            concurrency=1,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            seed=seed,
            temperature=temperature,
            is_warmup=True,
            think=think,
            collect_text=True,
        )
