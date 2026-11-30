"""OpenAI Chat Completions with strict JSON-schema output."""

import json
import time

from openai import OpenAI

from fbqa.llm import LLMError, LLMResult, cost_usd

_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(max_retries=4)  # reads OPENAI_API_KEY; retries 429/5xx with backoff
    return _client


def call_json(model: str, system: str, user: str, schema: dict, effort: str,
              max_tokens: int, schema_name: str) -> LLMResult:
    t0 = time.perf_counter()
    resp = client().chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        # strict=True: the reply is guaranteed to match the schema.
        response_format={"type": "json_schema",
                         "json_schema": {"name": schema_name, "schema": schema, "strict": True}},
        reasoning_effort=effort,
        # Reasoning tokens count against this limit too, so keep it generous.
        max_completion_tokens=max_tokens,
    )
    latency = time.perf_counter() - t0

    choice = resp.choices[0]
    if getattr(choice.message, "refusal", None):
        raise LLMError(f"refusal: {choice.message.refusal[:200]}")
    if choice.finish_reason == "length":
        raise LLMError("cut off at max_completion_tokens")
    text = choice.message.content or ""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"invalid JSON: {e}: {text[:200]}") from e

    u = resp.usage
    cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    return LLMResult(
        data=data,
        model=model,
        input_tokens=u.prompt_tokens,
        output_tokens=u.completion_tokens,  # includes reasoning tokens
        cache_read_tokens=cached,
        cache_write_tokens=0,  # OpenAI caches automatically, with no write charge
        cost_usd=cost_usd(model, u.prompt_tokens, u.completion_tokens, cache_read=cached),
        latency_s=latency,
    )
