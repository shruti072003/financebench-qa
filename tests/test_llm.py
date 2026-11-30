import math

import pytest

from fbqa.llm import cost_usd, provider_for


def test_provider_from_model_name():
    assert provider_for("gpt-5.6-luna") == "openai"
    assert provider_for("claude-haiku-5-5") == "anthropic"
    with pytest.raises(ValueError):
        provider_for("llama-3-8b")


def test_cost_openai_with_cached_input():
    # luna: $0.20 in, $0.02 cached, $1.20 out per 1M tokens
    c = cost_usd("gpt-5.6-luna", input_tokens=1_000_000, output_tokens=1_000_000, cache_read=500_000)
    assert math.isclose(c, 0.5 * 0.20 + 0.5 * 0.02 + 1.20)


def test_cost_anthropic_cache_write_costs_25_percent_more():
    # haiku: $0.10 in; writing 1M tokens to cache costs 1.25 x $0.10
    c = cost_usd("claude-haiku-5-5", 1_000_000, 0, cache_write=1_000_000, cache_write_multiplier=1.25)
    assert math.isclose(c, 0.125)


def test_unknown_model_cost_is_nan_not_zero():
    assert math.isnan(cost_usd("mystery-model", 10, 10))
