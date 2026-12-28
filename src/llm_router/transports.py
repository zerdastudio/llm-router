"""Transports: the only code that talks to a provider.

A transport is any async callable `(spec, api_key, messages, max_output_tokens) -> Response`. It raises
`TransportError` for an HTTP error, and lets anything else propagate: the router counts both as a failure of
that model and moves on.

The SDKs are imported only when a real transport is used, so the router, the tests and the demo need neither.
Their own automatic retries are switched off: retrying is the router's job, and every try shows in the ledger.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Any, Awaitable, Callable, Protocol

from .base import ModelSpec, Response, TransportError
from .pricing import (ANTHROPIC_COUNTS, OPENAI_CACHE_COUNTS, OPENAI_COUNTS, has_counts, reported_cost,
                      unreadable_counts, usage_from_anthropic, usage_from_openai)

log = logging.getLogger("llm_router")


class Transport(Protocol):
    def __call__(self, spec: ModelSpec, api_key: str, messages: list[dict],
                 max_output_tokens: int) -> Awaitable[Response]: ...


def _as_dict(obj: Any) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    dump = getattr(obj, "model_dump", None)
    return dump() if callable(dump) else {}


def _text_of(content: Any) -> str:
    """The text of a message's `content`: a string, or a list of pieces, whose text pieces are joined in order."""
    if isinstance(content, (list, tuple)):
        pieces = [_as_dict(piece) for piece in content]
        return "".join(p["text"] for p in pieces if p.get("type") == "text" and isinstance(p.get("text"), str))
    return content or ""


def _has_refusal(content: Any) -> bool:
    """Whether one of the pieces of a message's `content` is a refusal."""
    return isinstance(content, (list, tuple)) and any(_as_dict(p).get("type") == "refusal" for p in content)


def _warn_unreadable(warned: set[tuple[str, str]], key: str, names: list[str]) -> None:
    """Say which numbers of a reply could not be read: once for each model and name, not once a call."""
    for name in names:
        if (key, name) not in warned:
            warned.add((key, name))
            if name == "cost":
                log.warning("%s: the cost in the reply cannot be read; it is not used, and the call is priced from "
                            "the table (said once)", key)
            else:
                log.warning("%s: the count %s in the reply cannot be read; it is not used, so the recorded usage, and "
                            "a cost priced from the table, may be wrong (said once)", key, name)


def _retry_after(error: Exception) -> float | None:
    """The seconds a `retry-after` header asks for. It gives them as a number or as a date (HTTP allows both), which is
    read against the system's clock; a date already past, a number that is negative or not finite, or a text that is
    neither, says nothing (None)."""
    try:
        value = error.response.headers.get("retry-after")  # type: ignore[attr-defined]
    except AttributeError:
        return None
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        pass
    else:
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    try:
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:   # HTTP dates are GMT
            when = when.replace(tzinfo=timezone.utc)
        seconds = when.timestamp() - time.time()
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if seconds > 0 else None


def _status_error(error: Exception) -> TransportError | None:
    """An SDK error that carries an HTTP status, as a TransportError; None for anything else."""
    status = getattr(error, "status_code", None)
    if not isinstance(status, int):
        return None
    return TransportError(f"HTTP {status}: {type(error).__name__}", status=status, retry_after=_retry_after(error))


def _anthropic_system(messages: list[dict]) -> str | list:
    """The system messages as the `system` parameter: one text, or, when any of them is written as blocks, a list of
    blocks: theirs as they are (so each keeps its `cache_control`), and a text beside them made a block too."""
    contents = [m.get("content", "") for m in messages if m.get("role") == "system"]
    contents = [[c] if isinstance(c, dict) else c for c in contents if c is not None]   # a block on its own
    if not any(isinstance(c, (list, tuple)) for c in contents):
        return "\n\n".join(str(c) for c in contents)
    blocks: list = []
    for content in contents:
        for block in content if isinstance(content, (list, tuple)) else [str(content)]:
            if not isinstance(block, str):
                blocks.append(block)
            elif block.strip():   # a blank text block carries nothing
                blocks.append({"type": "text", "text": block})
    return blocks


class OpenAICompatTransport:
    """OpenAI's chat completions API, and every provider that copies it (OpenRouter, Gemini, DeepSeek, ...).

    `max_tokens_param`: OpenAI's newer models want `max_completion_tokens`; most compatible providers take
    `max_tokens`. `use_reported_cost`: trust a `cost` field in the usage block (OpenRouter sends one).
    """

    def __init__(self, base_url: str | None = None, *, max_tokens_param: str = "max_tokens",
                 use_reported_cost: bool = False, client_factory: Callable[[str, str | None], Any] | None = None):
        self.base_url = base_url or None
        self.max_tokens_param = max_tokens_param
        self.use_reported_cost = use_reported_cost
        self._factory = client_factory
        self._clients: dict[str, Any] = {}
        self._warned: set[tuple[str, str]] = set()   # (model, number) of the unreadable ones already said

    def _client(self, api_key: str):
        if api_key not in self._clients:
            if self._factory is not None:
                self._clients[api_key] = self._factory(api_key, self.base_url)
            else:
                from openai import AsyncOpenAI
                self._clients[api_key] = AsyncOpenAI(api_key=api_key, base_url=self.base_url, max_retries=0)
        return self._clients[api_key]

    async def __call__(self, spec: ModelSpec, api_key: str, messages: list[dict], max_output_tokens: int) -> Response:
        client = self._client(api_key)
        try:
            reply = await client.chat.completions.create(
                model=spec.model, messages=messages, **{self.max_tokens_param: max_output_tokens})
        except Exception as e:
            mapped = _status_error(e)
            if mapped is None:
                raise
            raise mapped from e
        choices = getattr(reply, "choices", None) or []
        message = getattr(choices[0], "message", None) if choices else None
        text = _text_of(getattr(message, "content", None))
        reason = getattr(choices[0], "finish_reason", None) if choices else None
        # content_filter: the provider withheld the answer, or stopped it halfway: about the request, not the model
        # error: a 200 whose generation broke off upstream
        # insufficient_system_resource: DeepSeek's word for the same
        finish = {"length": "length", "content_filter": "refusal", "error": "error",
                  "insufficient_system_resource": "error"}.get(reason, "stop")
        if getattr(message, "refusal", None) or _has_refusal(getattr(message, "content", None)):
            finish = "refusal"
        usage = _as_dict(getattr(reply, "usage", None))
        cost = reported_cost(usage) if self.use_reported_cost else None
        unread = unreadable_counts(usage, OPENAI_COUNTS + OPENAI_CACHE_COUNTS)
        if self.use_reported_cost and cost is None and usage.get("cost") is not None:
            unread.append("cost")
        _warn_unreadable(self._warned, spec.key, unread)
        # No token count in the reply: None, so the router warns that the call is priced at zero.
        return Response(text=text, usage=usage_from_openai(usage) if has_counts(usage, OPENAI_COUNTS) else None,
                        finish=finish, reported_cost=cost)


class AnthropicTransport:
    """Anthropic's messages API. System messages are moved to the `system` parameter, as the API wants.

    `base_url`: the address of a gateway or proxy that speaks the same API, without the final `/v1` (the SDK adds it).
    None: the SDK's own default. A `client_factory` gets the key only: the address of its client is its own choice.
    """

    def __init__(self, base_url: str | None = None, *, client_factory: Callable[[str], Any] | None = None):
        self.base_url = base_url or None
        self._factory = client_factory
        self._clients: dict[str, Any] = {}
        self._warned: set[tuple[str, str]] = set()   # (model, number) of the unreadable ones already said

    def _client(self, api_key: str):
        if api_key not in self._clients:
            if self._factory is not None:
                self._clients[api_key] = self._factory(api_key)
            else:
                from anthropic import AsyncAnthropic
                where = {"base_url": self.base_url} if self.base_url else {}
                self._clients[api_key] = AsyncAnthropic(api_key=api_key, max_retries=0, **where)
        return self._clients[api_key]

    async def __call__(self, spec: ModelSpec, api_key: str, messages: list[dict], max_output_tokens: int) -> Response:
        system = _anthropic_system(messages)
        rest = [m for m in messages if m.get("role") != "system"]
        kwargs = {"system": system} if system else {}
        try:
            reply = await self._client(api_key).messages.create(
                model=spec.model, messages=rest, max_tokens=max_output_tokens, **kwargs)
        except Exception as e:
            mapped = _status_error(e)
            if mapped is None:
                raise
            raise mapped from e
        blocks = getattr(reply, "content", None) or []
        text = "".join(getattr(b, "text", "") or "" for b in blocks if getattr(b, "type", None) == "text")
        stop = getattr(reply, "stop_reason", None)
        finish = {"max_tokens": "length", "model_context_window_exceeded": "context",
                  "refusal": "refusal"}.get(stop, "stop")
        usage = _as_dict(getattr(reply, "usage", None))
        _warn_unreadable(self._warned, spec.key, unreadable_counts(usage, ANTHROPIC_COUNTS))
        return Response(text=text, usage=usage_from_anthropic(usage) if has_counts(usage, ANTHROPIC_COUNTS) else None,
                        finish=finish)


@dataclass
class Delay:
    """A scripted step that waits `seconds`, then plays `then` (a Response or an exception)."""

    seconds: float
    then: Any = None


class FakeTransport:
    """A scripted provider for tests and demos: no network, no keys.

    `script` maps a model key to the list of things its calls return, in order: a `Response`, an exception to
    raise, or a `Delay`. The last item repeats once the others are used up.
    """

    def __init__(self, script: dict[str, list]):
        self.script = {key: list(steps) for key, steps in script.items()}
        self.calls: list[tuple[str, int]] = []

    async def __call__(self, spec: ModelSpec, api_key: str, messages: list[dict], max_output_tokens: int) -> Response:
        self.calls.append((spec.key, max_output_tokens))
        steps = self.script.get(spec.key)
        if not steps:
            raise AssertionError(f"no scripted answer for {spec.key!r}")
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if isinstance(step, Delay):
            await asyncio.sleep(step.seconds)
            step = step.then
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, Response):
            return step
        raise AssertionError(f"bad scripted step for {spec.key!r}: {step!r}")
