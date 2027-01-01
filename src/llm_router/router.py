"""The router: one request, one role, a chain of models tried in order."""
from __future__ import annotations

import asyncio
import contextvars
import copy
import logging
import math
import numbers
import sys
import time
from dataclasses import replace
from typing import Callable, Iterable

from .base import (GRADES, Attempt, BudgetExhausted, ChainExhausted, ModelSpec, Response, Result, TransportError,
                   UnknownRole, Usage, check_grade, has_usage)
from .budget import RoleBudget
from .limits import CLOSED, NO_PROBE, PROBE, CircuitBreaker, Clock, KeyPool, _asking_for
from .pricing import cost_of, readable, valid_reported, worst_case
from .transports import Transport

log = logging.getLogger("llm_router")


def cooldown_for(status: int | None) -> float | None:
    """Seconds a key rests after an HTTP error: rate limits and server errors (but not 501, which will not get
    better by waiting). None: the key does not rest."""
    if not isinstance(status, (int, float)):   # none, or a text from a transport of the user's: no status to go by
        return None
    if status == 429:
        return 30.0
    if 500 <= status <= 599 and status != 501:
        return 10.0
    return None


def _usable_wait(seconds) -> bool:
    """A retry-after the router follows: a finite number of seconds, zero or more."""
    return isinstance(seconds, numbers.Real) and not isinstance(seconds, bool) and 0 <= seconds <= sys.float_info.max


def estimate_tokens(messages: list[dict], room: int) -> int:
    """A rough count for the rate limiter: about four characters a token, plus the output room."""
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    return chars // 4 + 4 * len(messages) + room


def _describe(error: BaseException) -> str:
    """A short text for an error, even one whose own str() raises."""
    try:
        text = str(error)
    except Exception:
        text = "<unprintable>"
    return f"{type(error).__name__}: {text}"[:300]


def _own_copy(value):
    """A copy of the lists and dicts of a message, all the way down; what they hold (texts, objects) is shared."""
    if isinstance(value, dict):
        return {k: _own_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_own_copy(v) for v in value]
    return value


class _RaisedInside(Exception):
    """A CancelledError of the transport's own, kept apart from a cancellation of the request."""

    def __init__(self, original: BaseException):
        super().__init__(_describe(original))


class _TimedOut(Exception):
    """The router's own timeout, kept apart from a TimeoutError the transport raises."""


# Up to Python 3.12 an `asyncio.TaskGroup` with a failed child leaves `cancelling()` one too high on the task it ran in
_COUNT_IS_WRONG = sys.version_info < (3, 13)


def _from_anyio(e: asyncio.CancelledError) -> bool:
    return bool(e.args) and str(e.args[0]).startswith(("Cancelled by cancel scope", "Cancelled via cancel scope"))


# What cancels a task as a part of its own work, and is no request to stop it: of aiohttp, its timeouts only
_MACHINERY = ("asyncio.taskgroups", "asyncio.timeouts", "anyio", "aiohttp.helpers", "async_timeout")


def _by_machinery() -> bool:
    name = sys._getframe(2).f_globals.get("__name__") or ""
    return name in _MACHINERY or name.startswith(("anyio.", "async_timeout."))


class _Calling(asyncio.Task):
    """The task of a call, that knows who cancels it. `stops`: the cancellations, not taken back, of someone who wants
    it to end, not of a TaskGroup or a timeout at work inside it. `just_now`: one in this turn of the loop, or in the
    one before."""
    stops, just_now = 0, False

    def cancel(self, msg=None):
        ours = _by_machinery()
        taken = super().cancel(msg)
        if taken and not ours:   # a task that has ended refuses it
            self.stops += 1
            self.just_now = True
            loop = self.get_loop()
            loop.call_soon(loop.call_soon, self._later)
        return taken

    def uncancel(self):
        if not _by_machinery():
            self.stops = max(self.stops - 1, 0)
        return super().uncancel()

    def _later(self):
        self.just_now = False

    def pass_on(self):
        """A cancellation of the caller's. At the end of `asyncio.run`, or when a service stops, every task is
        cancelled at once, this one too: a second time would cut its cleanup."""
        if not self.just_now:
            super().cancel()


async def _end_cancelled(cause: BaseException | None = None):
    """Raise the caller's cancellation again, after someone took it. A scope of anyio knows its own by the message, and
    sends it again at the next turn of the loop: it comes out here, or a new one does."""
    await asyncio.sleep(0)
    raise asyncio.CancelledError() from cause


def _as_it_came(response):
    """A copy of the answer and of its usage, made before anything else can run: a transport may use the same objects
    again for its next answer, also one of a request at work at the same time."""
    if isinstance(response, Response):
        response = copy.copy(response)
        if isinstance(response.usage, Usage):   # what is not one is looked at later: it may not have a copy
            response.usage = copy.copy(response.usage)
    return response


async def _in_scope(scope, work):
    with scope:
        return await work()
    raise asyncio.CancelledError()   # the scope was cancelled, and took the CancelledError


async def _call_apart(transport: Transport, spec: ModelSpec, secret: str, messages: list[dict], room: int,
                      before: int):
    """`_call` where a TaskGroup of the transport's own can pass for a cancellation of the request. The transport runs
    in a task apart, so a cancellation that arrives here is the request's. What the request's own task gave the
    transport is kept:

    - each cancellation is passed on, if the task has not had it already. A scope of anyio repeats its own until the
      task ends, and spares a shielded cleanup, as that of the SDKs' connections: it cannot see a shield in another
      task, so the call has a scope of its own, and that one is cancelled;
    - what the transport writes in context variables is there for the caller;
    - a transport that cancels its own task cancels the request, whatever it makes of that cancellation."""
    clock = asyncio.timeout(spec.timeout)
    answer = []   # kept here too: a task cancelled in its very last step loses what it returns

    async def call():
        error = None
        try:
            async with clock:
                try:
                    answer.append(_as_it_came(await transport(spec, secret, messages, room)))
                    return answer[0]
                except Exception as e:   # kept: a TimeoutError out of the block is the router's own
                    error = e
        except TimeoutError as e:
            raise _TimedOut() from e
        raise error

    context = contextvars.copy_context()
    anyio = sys.modules.get("anyio")   # never imported here: without it, no scope of its can be around the request
    scope = anyio.CancelScope() if anyio else None
    calling = _Calling(_in_scope(scope, call) if scope else call(), context=context)
    cancelled = None
    while not calling.done():
        try:
            await asyncio.wait({calling})
        except asyncio.CancelledError as e:
            if scope and _from_anyio(e):
                scope.cancel()
            else:
                calling.pass_on()
            cancelled = cancelled or e
    for var, value in context.items():
        if var.get(calling) is not value:   # `calling`: a default that no variable holds
            var.set(value)
    error = None if calling.cancelled() else calling.exception()
    # cancelled, or asked and not delivered yet, or the transport cancelled its own task and did not take it back
    stopped = cancelled is not None or asyncio.current_task().cancelling() > before or calling.stops > 0
    if answer:
        return answer[0], stopped
    if stopped:
        if cancelled is None:
            await _end_cancelled(error)
        raise cancelled from error
    if calling.cancelled():
        if clock.expired():   # and the count, too high, kept the timeout from saying so
            raise _TimedOut()
        try:
            calling.result()
        except asyncio.CancelledError as e:
            raise _RaisedInside(e) from e
    raise error


async def _call(transport: Transport, spec: ModelSpec, secret: str, messages: list[dict], room: int, before: int):
    """One call, within the model's timeout: what the transport gave, and whether the request was cancelled meanwhile.

    It runs in the request's own task: a shield around the transport's cleanup (anyio's, in the SDKs' HTTP layer)
    holds only there. `cancelling()` counts the cancellations of that task, and `before` is its count when the request
    started. A new one is the request's, whatever the transport made of it, and an answer that came all the same is
    given back to be charged. A CancelledError with none new is a failure of this call. A transport that answers after
    its timeout has cancelled it has answered too.

    Up to Python 3.12 that count cannot be trusted: see `_call_apart`."""
    if _COUNT_IS_WRONG:
        return await _call_apart(transport, spec, secret, messages, room, before)
    task = asyncio.current_task()
    response = error = None
    try:
        async with asyncio.timeout(spec.timeout):
            try:
                response = _as_it_came(await transport(spec, secret, messages, room))
            except Exception as e:   # kept: a TimeoutError out of the block is the router's own
                error = e
    except TimeoutError as e:
        raise _TimedOut() from e
    except asyncio.CancelledError as e:
        if task.cancelling() > before:
            raise
        raise _RaisedInside(e) from e
    cancelled = task.cancelling() > before
    if error is not None:
        if cancelled:
            await _end_cancelled(error)
        raise error
    return response, cancelled


class Router:
    """Sends a request to the first model of a role's chain that gives a usable answer.

    A model is skipped when it fails in transit (error or timeout), when it answers with no text, or when it
    refuses; a text cut short moves on too, while another model remains. The breaker is read when a model's turn
    comes and again when its key is there, just before the call. Every call reserves its worst-case cost
    against the role's cap before it is sent; every priced response is charged, the discarded ones included.

    A role has either one chain (`chains`) or a premium and a standard chain (`grades`). The router serves the
    active grade (`set_grade`), or the one a call asks for; a request reads its chain once, when it starts. A grade
    chain left empty serves the role's other chain, and `warnings` says so.
    """

    def __init__(
        self,
        *,
        models: dict[str, ModelSpec],
        chains: dict[str, list[str]],
        budgets: dict[str, RoleBudget],
        pools: dict[str, KeyPool],
        transports: dict[str, Transport],
        fallback: Iterable[str] = (),
        max_chain: int = 5,
        breaker: CircuitBreaker | None = None,
        on_attempt: Callable[[Attempt], None] | None = None,
        clock: Clock = time.monotonic,
        grades: dict[str, dict[str, list[str]]] | None = None,
        grade: str = "standard",
    ):
        fallback = list(fallback)
        grades = grades or {}
        warnings: list[str] = []
        for role, chain in chains.items():
            if role not in budgets:
                raise ValueError(f"role {role!r} has no budget")
            for key in list(chain) + fallback:
                if key not in models:
                    raise ValueError(f"role {role!r} names an unknown model {key!r}")
        served: dict[str, dict[str, str]] = {}
        for role, pair in grades.items():
            if role in chains:
                raise ValueError(f"role {role!r} has both a chain and premium/standard chains; give one of the two")
            if role not in budgets:
                raise ValueError(f"role {role!r} has no budget")
            if set(pair) != set(GRADES):
                raise ValueError(f"role {role!r}: grades must give exactly a 'premium' and a 'standard' chain, "
                                 f"not {sorted(pair)!r}")
            for g in GRADES:
                for key in list(pair[g]) + fallback:
                    if key not in models:
                        raise ValueError(f"role {role!r} ({g}) names an unknown model {key!r}")
            served[role] = {g: g for g in GRADES}
            if not pair["premium"] and not pair["standard"]:
                warnings.append(f"role {role!r}: neither chain has a model; both grades serve the fallback only")
            for g, other in (("premium", "standard"), ("standard", "premium")):
                if not pair[g] and pair[other]:
                    served[role][g] = other
                    warnings.append(f"role {role!r}: the {g} chain has no model; {g} calls use the {other} chain")
        for spec in models.values():
            if spec.provider not in pools or spec.provider not in transports:
                raise ValueError(f"model {spec.key!r}: provider {spec.provider!r} has no keys or no transport")
        if max_chain < 1:
            raise ValueError("max_chain must be at least 1")
        self.models = models
        self.budgets = budgets
        self.pools = pools
        self.transports = transports
        self.breaker = breaker or CircuitBreaker(clock=clock)
        self.on_attempt = on_attempt
        self.max_chain = max_chain
        self._chains = {role: list(chain) for role, chain in chains.items()}
        self._grades = {role: {g: list(pair[g]) for g in GRADES} for role, pair in grades.items()}
        self._served = served
        self._grade = check_grade(grade)
        self._fallback = fallback
        self._clock = clock
        self._billed: set[str] = set()   # models declared free whose provider reported a cost: free no more
        self._unpriced: set[str] = set()   # models that wrote to the cache with no price for it: said once each
        # What was dropped or replaced, and why: the config loader adds its own warnings in front of these.
        self.warnings: list[str] = warnings
        for w in warnings:
            log.warning(w)

    @property
    def roles(self) -> list[str]:
        return list(self._chains) + list(self._grades)

    @property
    def grade(self) -> str:
        """The active grade: what a call on a role with premium and standard chains gets, unless it asks."""
        return self._grade

    def set_grade(self, grade: str) -> None:
        """Switch the active grade. Requests already started keep the chain they began with."""
        self._grade = check_grade(grade)

    def _resolve(self, role: str, grade: str | None) -> tuple[list[str], str | None]:
        """The chain a request on `role` gets, and the grade that serves it (None for a role without grades)."""
        if role in self._grades:
            asked = self._grade if grade is None else check_grade(grade)
            served = self._served[role][asked]
            return list(dict.fromkeys(self._grades[role][served] + self._fallback)), served
        if role not in self._chains:
            raise UnknownRole(role)
        if grade is not None:
            check_grade(grade)
        return list(dict.fromkeys(self._chains[role] + self._fallback)), None

    def chain_for(self, role: str, grade: str | None = None) -> list[str]:
        """The role's own models, then the shared fallback ones, without repeats. No filtering, no limit.

        For a role with premium and standard chains, the chain of `grade`, or of the active grade when None.
        """
        return self._resolve(role, grade)[0]

    def _record(self, attempts: list[Attempt], attempt: Attempt) -> None:
        attempts.append(attempt)
        if self.on_attempt is not None:
            try:
                self.on_attempt(attempt)
            except Exception as e:  # a broken ledger must not break the request
                log.warning("on_attempt callback failed: %s", _describe(e))

    def _in_service_on(self, cred, but: str) -> bool:
        """Whether a model other than `but`, of any role, uses this key and is in service: its breaker is closed, or
        open past its cooldown with its trial not taken. A model that no chain names is of no role."""
        chains = [self._fallback, *self._chains.values(), *(c for pair in self._grades.values() for c in pair.values())]
        named = {key for chain in chains for key in chain}
        return any(cred is c for key, spec in self.models.items()
                   if key != but and key in named and self.breaker.peek(key) is not None
                   for c in getattr(self.pools[spec.provider], "credentials", ()))   # a pool of the user's: maybe none

    def _spec(self, key: str) -> ModelSpec:
        """The model, without its `free` once its provider has reported a cost for it."""
        spec = self.models[key]
        return replace(spec, free=False) if spec.free and key in self._billed else spec

    def _ms(self, started: float) -> int:
        return max(int((self._clock() - started) * 1000), 0)

    async def complete(self, role: str, messages: list[dict], *, max_output_tokens: int | None = None,
                       grade: str | None = None) -> Result:
        """Answer one request. `grade` picks premium or standard for this call only; the active grade stays.
        `max_output_tokens` replaces the model's own output room (None or 0: the model's)."""
        # a negative or endless room (or NaN) would make the worst case small, or no number: the call would pass a cap
        # it does not fit
        if max_output_tokens is not None and not (0 <= max_output_tokens < math.inf
                                                  and max_output_tokens == int(max_output_tokens)):
            raise ValueError(f"max_output_tokens must be a whole number of tokens >= 1, not {max_output_tokens!r}")
        budget = self.budgets.get(role)
        if budget is None or (role not in self._chains and role not in self._grades):
            raise UnknownRole(role)
        # what is reserved is what is sent: the caller may change its messages while the request waits for a key
        messages = [_own_copy(m) for m in messages]
        # a task cancelled earlier may have gone on: that one is not of this request. One asked and not delivered yet (a
        # Ctrl-C while the caller was at work) is: it arrives here, before anything is sent
        if asyncio.current_task().cancelling():
            await asyncio.sleep(0)
        before = asyncio.current_task().cancelling()

        candidates, served = self._resolve(role, grade)   # read once: a later set_grade does not touch this request
        # if every model is cooling down when the request starts, it tries them anyway; otherwise each model's breaker
        # is read when its turn comes, so one that recovers in the meantime is tried
        forced = all(self.breaker.peek(key) is None for key in candidates)
        probes: dict[str, int | None] = {}   # the probes this request holds, by model, with their numbers

        attempts: list[Attempt] = []
        request_cost = 0.0
        saved: tuple[str, Response] | None = None   # the first truncated text, kept in case nothing better comes

        def result(key: str, response: Response, truncated: bool) -> Result:
            return Result(text=response.text, key=key, truncated=truncated, usage=response.usage,
                          request_cost=request_cost, role_spent=budget.spent, attempts=attempts, grade=served)

        try:
            called = 0   # at most max_chain models are called; one skipped, or without a free key, takes no place
            ahead = list(candidates)     # the models whose turn has not come yet
            refused: BudgetExhausted | None = None   # the cap stopped the walk with a model put off still to try
            put_off: list[str] = []      # skipped because the breaker opened during the wait for their key
            skipped: list[str] = []      # skipped because the breaker was open at their turn
            again = False                # the walk is on the models it had skipped...
            were_open = False            # ...and on the ones that were open at their turn
            while called < self.max_chain:
                if not ahead:
                    if called or not (put_off or skipped):
                        break
                    # nothing was called: try those, rather than nothing. First the ones put off, in service when their
                    # turn came; the others only if none of those could be called
                    were_open = not put_off
                    ahead, put_off, skipped = (put_off, [], skipped) if put_off else (skipped, [], [])
                    again = forced = True
                key = ahead.pop(0)
                # the breaker is read now, not when the request started: it may have opened, or its cooldown ended,
                # while the request was on an earlier model. The one trial is taken here, held until the request
                # ends with it
                verdict = self.breaker.admit(key, until_done=True)
                if verdict is None and not forced:   # open, or another request is trying it: skip it
                    skipped.append(key)
                    continue
                if verdict == PROBE:
                    probes[key] = self.breaker.probe_id(key)
                sent = False
                owed = False   # an empty answer has no verdict yet: its retry gives it, or it counts as a failure
                spec = self._spec(key)
                mine = probes.get(key, NO_PROBE)   # the breaker's verdicts below touch this request's trial only
                room = max_output_tokens or spec.max_output_tokens

                while True:   # again for one retry with more room, or when a free model turns out not to be
                    spec = self._spec(key)

                    def attempt(outcome: str, **kw) -> Attempt:
                        return Attempt(role=role, key=key, provider=spec.provider, model=spec.model,
                                       outcome=outcome, grade=served, **kw)

                    try:
                        if spec.free:
                            reservation = budget.reserve(role, 0.0, attempts, free=True)
                        else:
                            reservation = budget.reserve(role, worst_case(spec, messages, room), attempts)
                    except BudgetExhausted as e:
                        if owed:   # no retry after the empty answer: that answer is the model's verdict
                            self.breaker.failure(key, mine)
                        if again:   # tried after all: it is passed over
                            if not were_open:   # it was in service at its turn, so the cap is why the request ends
                                refused, skipped = refused or e, []
                            break
                        if saved is not None:
                            return result(*saved, truncated=True)
                        if called or not put_off:
                            raise
                        # the walk ends here, but a model put off may fit. Not one that was open at its turn: a full cap
                        # lasts hours, and each request would wait for a model that is down
                        refused, ahead, skipped = e, [], []
                        break
                    try:
                        pool = self.pools[spec.provider]
                        tokens = estimate_tokens(messages, room)
                        # a key that rests for this model only is passed over; not by a retry with more room, whose
                        # first try is paid and whose model answered
                        asking = _asking_for.set(None if sent else key)
                        try:
                            cred = await pool.acquire(tokens)
                        except asyncio.CancelledError:   # nothing was sent: the attempt cost nothing
                            if owed:   # as above
                                self.breaker.failure(key, mine)
                            self._record(attempts, attempt("cancelled", error="cancelled while waiting for a key"))
                            raise
                        finally:
                            _asking_for.reset(asking)
                        if (cred is not None and not sent
                                and getattr(cred, "model_cooldowns", {}).get(key, 0.0) > self._clock()):
                            # a pool of the user, whose own `acquire` does not pass over a key that rests for one model
                            pool.give_back(cred, tokens)
                            cred = None
                        if cred is None:
                            if owed:   # as above
                                self.breaker.failure(key, mine)
                            self._record(attempts, attempt("no_capacity", error="no key free within the wait limit"))
                            break

                        if spec.free and key in self._billed:   # billed during the wait: this call asks the cap too
                            pool.give_back(cred, tokens)
                            continue
                        if key in probes and not self.breaker.is_current(key, probes[key]):
                            # the breaker opened again after this trial was given (a late success closed it, a late
                            # failure opened it): a trial of an earlier opening is no leave to call, and it goes back
                            self.breaker.done(key, probes.pop(key))
                            mine = NO_PROBE
                        if key not in probes:   # it may have opened, or its cooldown ended, in the wait for the key
                            verdict = self.breaker.admit(key, until_done=True)
                            if verdict is None and not (sent or forced):   # skipped after all: the key gets its room
                                # back. A retry with more room goes ahead: its first try is paid, and nobody would
                                # resume it
                                pool.give_back(cred, tokens)
                                put_off.append(key)
                                break
                            if verdict == PROBE:
                                probes[key] = mine = self.breaker.probe_id(key)
                        if not sent:
                            sent, called = True, called + 1
                        # open when the call leaves, as its trial or not; a trial still held after a late success has
                        # closed the breaker is the call of a model in service
                        was_open = self.breaker.peek(key) != CLOSED

                        started = self._clock()
                        failed = dict(cost=None)
                        try:
                            response, cancelled = await _call(self.transports[spec.provider], spec, cred.secret,
                                                              messages, room, before)
                            if cancelled and not isinstance(response, Response):
                                await _end_cancelled()
                        except asyncio.CancelledError:
                            if owed:   # as above; a first try cancelled gives no verdict
                                self.breaker.failure(key, mine)
                            self._record(attempts, attempt("cancelled", error="cancelled while the call was in flight",
                                                           duration_ms=self._ms(started), **failed))
                            raise
                        except _TimedOut:
                            self.breaker.failure(key, mine)
                            self._record(attempts, attempt("timeout", error=f"no answer in {spec.timeout}s",
                                                           duration_ms=self._ms(started), **failed))
                            break
                        except TransportError as e:
                            rest = cooldown_for(e.status)
                            if rest is not None:
                                rest = e.retry_after if _usable_wait(e.retry_after) else rest
                                alone = getattr(pool, "cooldown_for_model", None)   # a pool of the user may not have it
                                if was_open and e.status != 429 and alone and self._in_service_on(cred, key):
                                    # sent while its breaker was open, as its trial or not: that model is down, and
                                    # the key serves another. It rests for this model only
                                    alone(cred, key, rest)
                                else:
                                    pool.cooldown(cred, rest)
                            self.breaker.failure(key, mine)
                            self._record(attempts, attempt("http_error", error=_describe(e),
                                                           duration_ms=self._ms(started), **failed))
                            break
                        except Exception as e:
                            self.breaker.failure(key, mine)
                            self._record(attempts, attempt("error", error=_describe(e),
                                                           duration_ms=self._ms(started), **failed))
                            break

                        if not isinstance(response, Response):
                            self.breaker.failure(key, mine)
                            self._record(attempts, attempt("bad_response", duration_ms=self._ms(started),
                                                           error=f"transport returned {type(response).__name__}",
                                                           **failed))
                            break
                        known = valid_reported(response.reported_cost)
                        if not has_usage(response):
                            if not (known and isinstance(response.usage, Usage)):
                                log.warning("%s: response without usage; priced at %s", key,
                                            "the cost it reported" if known else "zero")
                            response.usage = Usage()
                        # the mark of a usage left out stays in here, also when the transport filled it in later
                        if type(response.usage) is Usage:   # a subclass never has it
                            vars(response.usage).pop("_not_given", None)
                        response.usage, unread = readable(response.usage)
                        if unread:
                            log.warning("%s: usage with no valid count for %s; read as zero", key, ", ".join(unread))
                        cost = cost_of(spec, response)
                        if (response.usage.cache_write and spec.cache_write_per_m is None and not spec.free
                                and not valid_reported(response.reported_cost) and key not in self._unpriced):
                            self._unpriced.add(key)
                            log.warning("%s wrote %s tokens to the cache and has no cache_write_per_m: they are priced "
                                        "as plain input, and providers often charge more", key,
                                        response.usage.cache_write)
                        # the same tokens summed in another order differ by a float remainder, about 1e-16 of the sum:
                        # that is no excess. The tolerance is relative, so one token too many shows on any call
                        over = cost - reservation.amount
                        if over <= 0 or math.isclose(cost, reservation.amount, rel_tol=1e-12):
                            over = None
                        if spec.free and cost > 0:
                            if key not in self._billed:
                                self._billed.add(key)
                                log.warning("%s is declared free, but its provider reported a cost of $%.6f: "
                                            "it is charged, and from now on the cap limits this model like any other",
                                            key, cost)
                        elif over is not None:
                            log.warning("%s cost $%.6f, $%.6f more than the worst case reserved for it: the cap can "
                                        "be passed (are the prices in the config out of date?)",
                                        key, cost, over)
                        budget.settle(reservation, cost)
                        request_cost += cost
                        done = dict(usage=response.usage, cost=cost, duration_ms=self._ms(started),
                                    over_reserved=over)
                        if cancelled:   # the answer is paid, and nobody waits for it any more
                            if owed:   # as above
                                self.breaker.failure(key, mine)
                            self._record(attempts, attempt("cancelled", error="cancelled while the call was in flight",
                                                           **done))
                            await _end_cancelled()
                        if not isinstance(response.text, str):
                            response.text = ""

                        if response.finish == "refusal":
                            self.breaker.success(key, mine)   # the model answered: a refusal breaks a row of failures
                            self._record(attempts, attempt("refused", **done))
                            break
                        if response.finish == "error":   # the provider's generation broke off: its text is no answer
                            self.breaker.failure(key, mine)
                            self._record(attempts, attempt("error", error="the provider ended the answer with an error",
                                                           **done))
                            break
                        if not response.text.strip():
                            thought = response.usage.output + response.usage.reasoning > 0
                            ceiling = spec.output_ceiling
                            if response.finish == "length" and thought and ceiling and room < ceiling:
                                self._record(attempts, attempt("retry_more_room", **done))
                                room, owed = ceiling, True
                                continue
                            self.breaker.failure(key, mine)
                            self._record(attempts, attempt("empty", **done))
                            break
                        self.breaker.success(key, mine)   # a text, even one cut short: the model works
                        # is another model left to try? asked now, when the answer is here: the breaker may have
                        # changed while the call was in flight
                        last = called == self.max_chain or not any(
                            forced or self.breaker.peek(k) is not None for k in ahead)
                        truncated = response.finish in ("length", "context")
                        if truncated and not last:
                            self._record(attempts, attempt("truncated", **done))
                            saved = saved or (key, response)
                            break

                        self._record(attempts, attempt("truncated" if truncated else "ok", **done))
                        if truncated and saved is not None:   # cut short too: the first text cut short stays
                            return result(*saved, truncated=True)
                        return result(key, response, truncated)
                    finally:
                        budget.release(reservation)
                if key in probes:   # done with this model: a probe that got no verdict goes back at once
                    self.breaker.done(key, probes.pop(key))
        finally:
            for key, probe in probes.items():   # a probe that got no verdict goes back, so another request
                self.breaker.done(key, probe)    # can try; one that got a verdict, or expired, is not ours now

        if saved is not None:
            return result(*saved, truncated=True)
        if refused is not None:   # the ones put off gave no answer: the cap is why the walk stopped. The numbers are
            # those of the refusal: what other requests held then may have come back since
            raise BudgetExhausted(role, refused.spent, budget.cap, budget.resets_in(), needed=refused.needed,
                                  reserved=refused.reserved, attempts=attempts, window_s=budget.window_s)
        raise ChainExhausted(role, attempts)


__all__ = ["Router", "cooldown_for", "estimate_tokens"]
