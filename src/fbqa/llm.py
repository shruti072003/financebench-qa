"""Thin wrapper around the Anthropic Messages API: JSON output, token usage, cost and latency.

Every call returns the same LLMResult, so the eval can add up cost and latency for any model.
"""

import json
import time
from dataclasses import asdict, dataclass

import anthropic

from fbqa import config

_client: anthropic.Anthropic | None = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=4)  # SDK retries 429/5xx with backoff
    return _client


class LLMError(Exception):
    """The call returned, but not with a usable answer (refusal, cut off, bad JSON)."""


@dataclass
class LLMResult:
    data: dict
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    latency_s: float

    def to_dict(self) -> dict:
        return asdict(self)


def cost_usd(model: str, inp: int, out: int, cache_read: int = 0, cache_write: int = 0) -> float:
    if model not in config.PRICES:
        return float("nan")  # unknown price: show NaN, never a silent zero
    p_in, p_out = config.PRICES[model]
    return (inp * p_in + out * p_out + cache_write * p_in * 1.25 + cache_read * p_in * 0.1) / 1e6


def call_json(model: str, system: str, user: str, schema: dict, effort: str = "medium",
              max_tokens: int = 16000) -> LLMResult:
    """One request whose reply must match `schema` (structured outputs).
    Thinking is adaptive by default on these models; `effort` controls how much it thinks."""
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
    return LLMResult(
        data=data,
        model=served_by,
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cache_read_tokens=cr,
        cache_write_tokens=cw,
        cost_usd=cost_usd(served_by, u.input_tokens, u.output_tokens, cr, cw),
        latency_s=latency,
    )
