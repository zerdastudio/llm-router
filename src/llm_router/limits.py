"""Local limits: per-key rate buckets, key cooldowns, and a circuit breaker per model.

All clocks are injectable, so the behaviour over time is tested without waiting.
"""
from __future__ import annotations

import asyncio
import math
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Awaitable, Callable

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]


# A wait shorter than this is no wait. The clock moves by a rounded amount, so after sleeping exactly the time asked
# for, a remainder too small to move the clock again could be left, and `acquire` would sleep for ever.
_NO_WAIT_S = 1e-6

# The model a call of `KeyPool.acquire` is for, set by the Router around it: `acquire(tokens)` keeps its one argument,
# so a pool that wraps or overrides it with that signature goes on working, and the keys that rest for that model only
# are still passed over. None: a call for no model in particular, which sees only the rests for everybody.
_asking_for: ContextVar[str | None] = ContextVar("llm_router_asking_for", default=None)


def _check_limits(rpm, tpm, rpd) -> None:
    """Only None means no limit: 0 does not, and a key that may never be used is a mistake."""
    for name, value in (("rpm", rpm), ("tpm", tpm), ("rpd", rpd)):
        if value is not None and not value >= 1:
            raise ValueError(f"{name} must be at least 1, or None for no limit, not {value!r}")


class TokenBucket:
    """`capacity` units per `per_seconds`, refilled continuously (not reset at a fixed hour)."""

    def __init__(self, capacity: float, per_seconds: float, clock: Clock):
        if not (capacity > 0 and per_seconds > 0):
            raise ValueError("a bucket needs a positive capacity and period")
        self.capacity = float(capacity)
        self.rate = capacity / per_seconds
        self.level = float(capacity)
        self._clock = clock
        self._last = clock()

    def _refill(self) -> None:
        now = self._clock()
        self.level = min(self.capacity, self.level + (now - self._last) * self.rate)
        self._last = now

    def wait_for(self, amount: float) -> float:
        """Seconds until `amount` is available: 0 now, inf if it never fits."""
        self._refill()
        if amount > self.capacity:
            return math.inf
        wait = (amount - self.level) / self.rate
        return wait if wait > _NO_WAIT_S else 0.0

    def take(self, amount: float) -> None:
        self._refill()
        self.level -= amount

    def give_back(self, amount: float) -> None:
        """Undo a `take` whose call was never sent."""
        self._refill()
        self.level = min(self.capacity, self.level + amount)


@dataclass
class Credential:
    name: str
    secret: str = field(repr=False)
    requests_minute: TokenBucket | None = None
    tokens_minute: TokenBucket | None = None
    requests_day: TokenBucket | None = None
    cooldown_until: float = 0.0
    # model key -> the time until which this key rests for that model only, the other models using it meanwhile
    model_cooldowns: dict[str, float] = field(default_factory=dict, repr=False)

    def _needs(self, tokens: int):
        return [(b, n) for b, n in ((self.requests_minute, 1), (self.tokens_minute, tokens), (self.requests_day, 1))
                if b is not None]

    def wait_for(self, tokens: int) -> float:
        return max((b.wait_for(n) for b, n in self._needs(tokens)), default=0.0)

    def take(self, tokens: int) -> None:
        for b, n in self._needs(tokens):
            b.take(n)

    def give_back(self, tokens: int) -> None:
        for b, n in self._needs(tokens):
            b.give_back(n)

    @classmethod
    def with_limits(cls, name: str, secret: str, rpm: int | None, tpm: int | None, rpd: int | None,
                    clock: Clock) -> "Credential":
        """A key with its own buckets: `rpm` and `tpm` per minute, `rpd` per day (None: no limit)."""
        _check_limits(rpm, tpm, rpd)
        return cls(name=name, secret=secret,
                   requests_minute=None if rpm is None else TokenBucket(rpm, 60, clock),
                   tokens_minute=None if tpm is None else TokenBucket(tpm, 60, clock),
                   requests_day=None if rpd is None else TokenBucket(rpd, 86400, clock))


class KeyPool:
    """The API keys of one provider, used in turn, each with its own limits.

    `acquire` reserves the estimated tokens before the call. When no key is free now, it waits for the earliest
    refill if that comes within `max_wait` seconds; it never waits out a cooldown after an error, and it gives up
    (returns None) instead of waiting longer. A key that rests for one model only (`cooldown_for_model`) is passed over,
    the same way, when the Router asks for a key for that model; the other models use it meanwhile.

    The limits belong to the key itself, not to its name: the same secret listed twice is one credential. Pools
    given the same `shared` dict (secret -> Credential) also share the credentials of the keys they have in common;
    a credential already in it keeps its own limits (the config loader puts there the strictest of each).
    """

    def __init__(self, provider: str, keys: list[tuple[str, str]], *, rpm: int | None = None,
                 tpm: int | None = None, rpd: int | None = None, max_wait: float = 10.0,
                 clock: Clock = time.monotonic, sleep: Sleep = asyncio.sleep,
                 shared: dict[str, Credential] | None = None):
        if not keys:
            raise ValueError(f"provider {provider!r} has no keys")
        _check_limits(rpm, tpm, rpd)   # also when a shared credential brings its own
        self.provider = provider
        self.max_wait = max_wait
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._next = 0
        made = {} if shared is None else shared
        self.credentials: list[Credential] = []
        for name, secret in keys:
            cred = made.get(secret)
            if cred is None:
                cred = made[secret] = Credential.with_limits(name, secret, rpm, tpm, rpd, clock)
            if not any(c is cred for c in self.credentials):
                self.credentials.append(cred)

    async def acquire(self, tokens: int) -> Credential | None:
        model = _asking_for.get()
        started, waited = self._clock(), 0.0
        while True:
            async with self._lock:
                now = self._clock()
                soonest = math.inf
                count = len(self.credentials)
                for i in range(count):
                    index = (self._next + i) % count
                    cred = self.credentials[index]
                    if cred.cooldown_until > now or cred.model_cooldowns.get(model, 0.0) > now:
                        continue
                    wait = cred.wait_for(tokens)
                    if wait == 0:
                        cred.take(tokens)
                        self._next = (index + 1) % count
                        return cred
                    soonest = min(soonest, wait)
            if soonest == math.inf or waited + soonest > self.max_wait:
                return None
            # Sleep outside the lock, so other requests can use keys that free up meanwhile.
            await self._sleep(soonest)
            # what passed, when it is more than what was asked: another wait counts from there. A key found free is
            # taken even so, since a sleep always ends a little late
            waited = max(waited + soonest, self._clock() - started)

    def give_back(self, cred: Credential, tokens: int) -> None:
        """Return what `acquire(tokens)` took from `cred`, for a call that was not sent after all."""
        cred.give_back(tokens)

    def cooldown(self, cred: Credential, seconds: float) -> None:
        cred.cooldown_until = max(cred.cooldown_until, self._clock() + max(seconds, 0.0))

    def cooldown_for_model(self, cred: Credential, model: str, seconds: float) -> None:
        """Rest the key for `seconds` for `model` only: the other models go on using it. `cooldown` is not called."""
        cred.model_cooldowns[model] = max(cred.model_cooldowns.get(model, 0.0), self._clock() + max(seconds, 0.0))


CLOSED, PROBE = "closed", "probe"


NO_PROBE = 0   # the probe number of a request that holds no probe: numbers start at 1


class CircuitBreaker:
    """Skips a model after `threshold` failures in a row, for `cooldown` seconds.

    When the cooldown is over the model gets one more chance, and only one: a single request may probe it while
    the others keep skipping it. A success closes the breaker, a failure opens it again straight away. A probe
    that ends without a verdict (the request was answered earlier in the chain, or cancelled) is handed back
    with `done`; one that is never handed back expires after another cooldown, unless it was taken with
    `admit(key, until_done=True)`, as the Router takes it: then it is held until its verdict or `done`, however
    long the call lasts. Each probe has a number (`probe_id`): `done`, `success` and `failure` given that number
    touch that probe only, never one another request holds (`NO_PROBE` is the number of a request that holds none).
    While the breaker is open, a failure given a number restarts the cooldown only when it is the verdict of the
    trial of this opening: one from any other call is counted, and leaves the end of the cooldown where it was.
    """

    def __init__(self, threshold: int = 3, cooldown: float = 60.0, clock: Clock = time.monotonic):
        if threshold < 1:
            raise ValueError("threshold must be at least 1")
        self.threshold = threshold
        self.cooldown = cooldown
        self._clock = clock
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}
        self._probing: dict[str, tuple[float, int, bool]] = {}   # key -> (when given, its number, expires)
        self._probes = 0

    def peek(self, key: str) -> str | None:
        """What `admit` would answer now, without taking the probe."""
        if self._failures.get(key, 0) < self.threshold:
            return CLOSED
        now = self._clock()
        if now - self._opened_at[key] < self.cooldown:
            return None
        probe = self._probing.get(key)
        if probe is not None and (not probe[2] or now - probe[0] < self.cooldown):
            return None
        return PROBE

    def admit(self, key: str, *, until_done: bool = False) -> str | None:
        """CLOSED: use it. PROBE: use it, as the one trial after a cooldown. None: skip it.
        With `until_done`, the trial does not expire: the caller must end it with success, failure or done."""
        verdict = self.peek(key)
        if verdict == PROBE:
            self._probes += 1
            self._probing[key] = (self._clock(), self._probes, not until_done)
        return verdict

    def allows(self, key: str) -> bool:
        return self.admit(key) is not None

    def probe_id(self, key: str) -> int | None:
        """The number of the probe the model is out on, or None."""
        probe = self._probing.get(key)
        return None if probe is None else probe[1]

    def is_current(self, key: str, probe: int | None) -> bool:
        """Whether the probe numbered `probe` is still a leave to call the model: it is held, and was given since the
        breaker last opened (or the breaker has closed since). A trial of an earlier opening is not. A trial taken
        without `until_done` that is past its time answers True too, until it ends or another trial is given, although
        the breaker would already give the trial to another request."""
        trial, opened = self._probing.get(key), self._opened_at.get(key)
        return trial is not None and trial[1] == probe and (opened is None or trial[0] > opened)

    def done(self, key: str, probe: int | None = None) -> None:
        """Hand back the model's probe; with `probe`, only if it is still that one."""
        if probe is None or self.probe_id(key) == probe:
            self._probing.pop(key, None)

    def failure(self, key: str, probe: int | None = None) -> None:
        """A failed call. With `probe`, a trial another request holds is left to it, and so is the cooldown."""
        # already open, and not by leave of a trial given since: a call sent before it opened, or one sent anyway
        # because every model was open. A failure without a number may be the trial's: it restarts the cooldown
        stray = probe is not None and key in self._opened_at and not self.is_current(key, probe)
        self.done(key, probe)
        self._failures[key] = self._failures.get(key, 0) + 1
        if self._failures[key] >= self.threshold and not stray:
            self._opened_at[key] = self._clock()

    def success(self, key: str, probe: int | None = None) -> None:
        """A model that answered: the breaker closes. With `probe`, a trial another request holds is left to it."""
        self.done(key, probe)
        self._failures.pop(key, None)
        self._opened_at.pop(key, None)

    def snapshot(self) -> dict[str, dict]:
        """Current state only, not a history: a model that recovered disappears from it."""
        return {key: {"failures": n, "open": key in self._opened_at} for key, n in self._failures.items()}
