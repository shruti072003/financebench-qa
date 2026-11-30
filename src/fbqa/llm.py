"""One interface for every model provider: send a prompt, get JSON back, plus tokens, cost and latency.

The pipeline and the eval call only `call_json`. The provider is chosen from the model
name, so comparing models is a config change, not a code change.
"""

from dataclasses import asdict, dataclass

from fbqa import config


class LLMError(Exception):
    """The call returned, but not with a usable answer (refusal, cut off, bad JSON)."""


@dataclass
class LLMResult:
    data: dict
    model: str
    input_tokens: int       # all input tokens, cached ones included
    output_tokens: int      # visible output + reasoning tokens (both are billed as output)
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    latency_s: float

    def to_dict(self) -> dict:
        return asdict(self)


def cost_usd(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0,
             cache_write: int = 0, cache_write_multiplier: float = 1.0) -> float:
    """input_tokens includes cache_read tokens; they are billed at the cached rate instead."""
    if model not in config.PRICES:
        return float("nan")  # unknown price: show NaN, never a silent zero
    p_in, p_cached, p_out = config.PRICES[model]
    uncached = input_tokens - cache_read
    return (uncached * p_in + cache_read * p_cached + cache_write * p_in * (cache_write_multiplier - 1)
            + output_tokens * p_out) / 1e6


def provider_for(model: str) -> str:
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    raise ValueError(f"no provider for model {model!r}")


def call_json(model: str, system: str, user: str, schema: dict, effort: str = "medium",
              max_tokens: int = 16000, schema_name: str = "response") -> LLMResult:
    """One request whose reply must match `schema` (structured outputs)."""
    if provider_for(model) == "openai":
        from fbqa.providers import openai_api
        return openai_api.call_json(model, system, user, schema, effort, max_tokens, schema_name)
    from fbqa.providers import anthropic_api
    return anthropic_api.call_json(model, system, user, schema, effort, max_tokens)
