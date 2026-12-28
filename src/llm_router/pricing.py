"""Turn provider usage into `Usage`, and `Usage` into dollars.

Prices are configuration, never built in: providers change them, and a price table in code goes stale silently.
"""
from __future__ import annotations

import math
import sys
from dataclasses import fields
from decimal import Decimal

from .base import ModelSpec, Response, Usage

_PER = 1_000_000


def price(spec: ModelSpec, usage: Usage) -> float:
    """Cost in USD of `usage` at the prices of `spec` (zero for a model declared free)."""
    if spec.free:
        return 0.0
    cache_read = spec.input_per_m if spec.cache_read_per_m is None else spec.cache_read_per_m
    cache_write = spec.input_per_m if spec.cache_write_per_m is None else spec.cache_write_per_m
    reasoning = spec.output_per_m if spec.reasoning_per_m is None else spec.reasoning_per_m
    cost = (
        usage.input * spec.input_per_m
        + usage.cache_read * cache_read
        + usage.cache_write * cache_write
        + usage.output * spec.output_per_m
        + usage.reasoning * reasoning
    ) / _PER
    return min(cost, sys.float_info.max)   # a count can be too big to price: an endless cost could not be charged


def valid_reported(reported) -> bool:
    """A cost the provider reported that the router takes: a finite number, zero or more (a Decimal too)."""
    if isinstance(reported, Decimal) and not reported.is_finite():   # a Decimal NaN raises when it is compared
        return False
    # compared, not asked of math.isfinite: that raises on a whole number too big for a float
    return (isinstance(reported, (int, float, Decimal)) and not isinstance(reported, bool)
            and 0 <= reported <= sys.float_info.max)


def cost_of(spec: ModelSpec, response: Response) -> float:
    """The provider's own reported cost when it gave a valid one, otherwise table pricing."""
    if valid_reported(response.reported_cost):
        return float(response.reported_cost)
    return price(spec, response.usage)


def worst_case(spec: ModelSpec, messages: list[dict], room: int) -> float:
    """The most one call can cost: the input, estimated generously (three characters a token) at the highest
    input price (uncached, cache read or cache write), plus the whole output room at the highest output price.
    Zero for a model declared free."""
    if spec.free:
        return 0.0
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    input_tokens = chars // 3 + 8 * len(messages) + 8
    input_rate = max(spec.input_per_m, spec.cache_read_per_m or 0.0, spec.cache_write_per_m or 0.0)
    output_rate = max(spec.output_per_m, spec.reasoning_per_m or 0.0)
    return (input_tokens * input_rate + room * output_rate) / _PER


def _count(value) -> int | None:
    """A token count as a provider may write it: 12, 12.0, "12", "12.0", Decimal("12"). None when it is not a count:
    null, a label, true or false, a negative or endless number. The one reader of counts: what it does not read is
    not a count anywhere, so no count is ever taken for present and then read as zero."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
        if not math.isfinite(number) or number < 0:
            return None
        return value if isinstance(value, int) else int(number)
    except (TypeError, ValueError, OverflowError):
        return None


def _int(value) -> int:
    return _count(value) or 0


# The counts that price a reply, one path each. A count of cached tokens alone prices nothing: it is part of the prompt.
OPENAI_COUNTS = (("prompt_tokens",), ("completion_tokens",), ("total_tokens",),
                 ("completion_tokens_details", "reasoning_tokens"))
ANTHROPIC_COUNTS = (("input_tokens",), ("cache_read_input_tokens",), ("cache_creation_input_tokens",),
                    ("output_tokens",))
# Parts of the prompt: they price nothing on their own, but one that cannot be read changes the cost.
OPENAI_CACHE_COUNTS = (("prompt_tokens_details", "cached_tokens"), ("prompt_tokens_details", "cache_write_tokens"))


def _value(u: dict, path: tuple[str, ...]):
    """What a usage block holds at `path`, or None."""
    value = u
    for name in path:
        value = value.get(name) if isinstance(value, dict) else None
    return value


def has_counts(u: dict, paths: tuple[tuple[str, ...], ...]) -> bool:
    """Whether a usage block holds at least one of the counts named by `paths`; a cost, a time or a label is none."""
    return any(_count(_value(u, path)) is not None for path in paths)


def unreadable_counts(u: dict, paths: tuple[tuple[str, ...], ...]) -> list[str]:
    """The names, among `paths`, of the counts that are there and are not a count. Missing and None are not there."""
    return [".".join(path) for path in paths if _value(u, path) is not None and _count(_value(u, path)) is None]


def _table(value) -> dict:
    return value if isinstance(value, dict) else {}


def readable(usage: Usage) -> tuple[Usage, list[str]]:
    """`usage` with every field a number, and the names of the fields that were not one (read as zero)."""
    counts, bad = {}, []
    for f in fields(Usage):
        value = getattr(usage, f.name)
        count = _count(value)
        if count is None:
            bad.append(f.name)
        counts[f.name] = 0 if count is None else value if isinstance(value, (int, float)) else count
    if all(counts[name] is getattr(usage, name) for name in counts):
        return usage, bad
    return Usage(**counts), bad


def usage_from_openai(u: dict | None) -> Usage:
    """Usage of an OpenAI-compatible chat completion (OpenAI, OpenRouter, Gemini's compatible endpoint, ...).

    `completion_tokens` normally includes the reasoning tokens reported in `completion_tokens_details`. Some
    compatible endpoints leave them out, and some report thinking only in `total_tokens`: the total tells. What it
    has over prompt + completion was billed outside `completion_tokens`, and is counted as reasoning. With no total,
    more reasoning than completion tells the same: it cannot be inside.

    `prompt_tokens` includes the tokens read from the cache and written to it (`cached_tokens` and
    `cache_write_tokens` in `prompt_tokens_details`). Neither can take more of the prompt than is left.
    """
    if not u:
        return Usage()
    prompt = _int(u.get("prompt_tokens"))
    completion = _int(u.get("completion_tokens"))
    total = _int(u.get("total_tokens"))
    details = _table(u.get("prompt_tokens_details"))
    cached = min(_int(details.get("cached_tokens")), prompt)
    written = min(_int(details.get("cache_write_tokens")), prompt - cached)
    reasoning = _int(_table(u.get("completion_tokens_details")).get("reasoning_tokens"))
    outside = max(total - prompt - completion, 0)
    if not total and reasoning > completion:
        outside = reasoning
    reasoning = max(reasoning, outside)
    visible = max(completion + outside - reasoning, 0)
    return Usage(input=prompt - cached - written, cache_read=cached, cache_write=written, output=visible,
                 reasoning=reasoning)


def usage_from_anthropic(u: dict | None) -> Usage:
    """Usage of an Anthropic message: input is already net of the cache."""
    if not u:
        return Usage()
    return Usage(
        input=_int(u.get("input_tokens")),
        cache_read=_int(u.get("cache_read_input_tokens")),
        cache_write=_int(u.get("cache_creation_input_tokens")),
        output=_int(u.get("output_tokens")),
    )


def reported_cost(u: dict | None) -> float | None:
    """A cost the provider put in the usage block (OpenRouter does), or None when absent or not a valid number."""
    if not u or "cost" not in u or isinstance(u["cost"], bool):
        return None
    try:
        value = float(u["cost"])
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value >= 0 else None
