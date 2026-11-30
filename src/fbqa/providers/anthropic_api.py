"""Anthropic Messages API with JSON-schema output (structured outputs)."""

import json
import time

import anthropic

from fbqa import config
from fbqa.llm import LLMError, LLMResult, cost_usd

_client: anthropic.Anthropic | None = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=4)  # SDK retries 429/5xx with backoff
    return _client


def call_json(model: str, system: str, user: str, schema: dict, effort: str, max_tokens: int) -> LLMResult:
    """Thinking is adaptive by default on current Claude models; `effort` controls how much."""
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    )
    t0 = time.perf_counter()
    if model in config.FALLBACK_MODELS:
        # If a safety classifier declines, the API re-runs the request on a fallback model.
        resp = client().beta.messages.create(
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
        )
    else:
        resp = client().messages.create(**kwargs)
    latency = time.perf_counter() - t0

    if resp.stop_reason == "refusal":
        raise LLMError(f"refusal: {getattr(resp, 'stop_details', None)}")
    if resp.stop_reason == "max_tokens":
        raise LLMError("cut off at max_tokens")
    text = "".join(b.text for b in resp.content if b.type == "text")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"invalid JSON: {e}: {text[:200]}") from e

    u = resp.usage
    served_by = resp.model if resp.model in config.PRICES else model
    cr = getattr(u, "cache_read_input_tokens", 0) or 0
    cw = getattr(u, "cache_creation_input_tokens", 0) or 0
    # Anthropic reports cached tokens separately from input_tokens; add them so that
    # input_tokens means "all input" for every provider.
    total_in = u.input_tokens + cr + cw
    return LLMResult(
        data=data,
        model=served_by,
        input_tokens=total_in,
        output_tokens=u.output_tokens,
        cache_read_tokens=cr,
        cache_write_tokens=cw,
        cost_usd=cost_usd(served_by, total_in, u.output_tokens, cache_read=cr,
                          cache_write=cw, cache_write_multiplier=1.25),
        latency_s=latency,
    )
