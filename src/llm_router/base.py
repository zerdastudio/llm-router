"""Data shapes shared by the router, the transports and the ledger."""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field, fields

# The two positions of the grade switch: a role can give one chain for each, and the router serves the active one.
GRADES = ("premium", "standard")


def check_grade(grade: str) -> str:
    """Return `grade` if it is one of GRADES; raise ValueError otherwise."""
    if grade not in GRADES:
        raise ValueError(f"grade must be 'premium' or 'standard', not {grade!r}")
    return grade


@dataclass(frozen=True)
class ModelSpec:
    """One model, reached through one provider, with its prices in USD per million tokens.

    `key` is the name the router uses (in chains, the breaker and the ledger); `model` is the identifier sent to
    the provider. They can differ, so the same model can be registered twice, through two providers.
    """

    key: str
    provider: str
    model: str
    input_per_m: float = 0.0
    output_per_m: float = 0.0
    cache_read_per_m: float | None = None   # default: the input price
    cache_write_per_m: float | None = None  # default: the input price
    reasoning_per_m: float | None = None    # default: the output price
    timeout: float = 60.0
    max_output_tokens: int = 1024
    # Room for one retry when a model spends all its output tokens thinking and writes no text. None: no retry.
    output_ceiling: int | None = None
    # The calls cost nothing: priced at $0 whatever prices are given above, and never refused by a role's cap. When the
    # provider reports a cost above zero, that wins: it is charged, and the Router treats the model as not free from
    # then on.
    free: bool = False

    def __post_init__(self):
        for name in ("key", "provider", "model"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"model spec: {name} must be a non-empty string")
        where = f"model {self.key!r}"
        for name in ("input_per_m", "output_per_m", "cache_read_per_m", "cache_write_per_m", "reasoning_per_m"):
            value = getattr(self, name)
            if value is None and name not in ("input_per_m", "output_per_m"):
                continue
            if not _number(value) or value < 0:
                raise ValueError(f"{where}: {name} must be a number >= 0, not {value!r}")
        if not _number(self.timeout) or self.timeout <= 0:
            raise ValueError(f"{where}: timeout must be a number of seconds > 0, not {self.timeout!r}")
        if not _integer(self.max_output_tokens) or self.max_output_tokens < 1:
            raise ValueError(f"{where}: max_output_tokens must be an integer >= 1, not {self.max_output_tokens!r}")
        if self.output_ceiling is not None and (not _integer(self.output_ceiling)
                                                or self.output_ceiling < self.max_output_tokens):
            raise ValueError(f"{where}: output_ceiling must be an integer >= max_output_tokens, "
                             f"not {self.output_ceiling!r}")
        if not isinstance(self.free, bool):
            raise ValueError(f"{where}: free must be True or False, not {self.free!r}")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) <= sys.float_info.max


def _integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class Usage:
    """Tokens of one response, split the way providers bill them."""

    input: int = 0        # input not served from the cache
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0       # visible output
    reasoning: int = 0    # thinking tokens, billed as output by most providers

    @property
    def total(self) -> int:
        return self.input + self.cache_read + self.cache_write + self.output + self.reasoning


def _not_given() -> Usage:
    """The usage of a `Response` made without one: all zeros, and the router can tell it from zeros that were given."""
    usage = Usage()
    usage._not_given = True
    return usage


def has_usage(response: "Response") -> bool:
    """Whether the transport gave a usage: not None, and not the default left as it was (one filled in later is)."""
    usage = response.usage
    if not isinstance(usage, Usage):
        return False
    if not getattr(usage, "_not_given", False):
        return True
    # read one by one, not compared with `Usage()`: a transport can have written anything there, and False equals 0
    counts = [getattr(usage, f.name) for f in fields(Usage)]
    return not all(type(n) is int and n == 0 for n in counts)


@dataclass
class Response:
    """What a transport returns for one call."""

    text: str
    # None, or left out: the provider sent none (priced at zero, warned; left out beside a valid `reported_cost`, it is
    # not missed). `Usage()` says that it was zero.
    usage: Usage | None = field(default_factory=_not_given)
    # "stop" | "length" (cut short by the output room) | "context" (cut short by the context window: more room would
    # not help) | "refusal" | "error" (the provider answered, but its generation broke off)
    finish: str = "stop"
    reported_cost: float | None = None     # a cost the provider reported itself; wins over table pricing


@dataclass
class Attempt:
    """One try of one model, as the ledger records it."""

    role: str
    key: str
    provider: str
    model: str
    # ok | truncated | empty | refused | retry_more_room | http_error | timeout | error | no_capacity
    # | bad_response | cancelled
    outcome: str
    error: str | None = None
    usage: Usage = field(default_factory=Usage)
    # None means unknown: the call failed in transit, and the provider may still have billed it.
    cost: float | None = 0.0
    duration_ms: int = 0
    # How much the call cost beyond what was reserved for it (stale prices in the config); None when it fit.
    over_reserved: float | None = None
    # The grade whose chain served this request: None for a role without premium and standard chains.
    grade: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    text: str
    key: str                 # the model that answered
    truncated: bool          # True when the text was cut short and no later model did better
    usage: Usage             # the usage of the returned response only
    request_cost: float      # every priced response of this request, discarded ones included
    role_spent: float        # the role's spending in its current window, after this request
    attempts: list[Attempt]
    grade: str | None = None  # the grade whose chain served the request; None for a role without grades


class RouterError(Exception):
    """Base class of the errors the router raises on purpose."""


class UnknownRole(RouterError, LookupError):
    def __init__(self, role: str):
        super().__init__(f"unknown role {role!r}")
        self.role = role


class BudgetExhausted(RouterError, PermissionError):
    """The worst case of the next call does not fit in what the role has left. That call was not sent.

    `attempts` lists what this request did before it stopped (empty when it stopped before the first call).
    `resets_in` is None when no window is running; `window_s`, the length of the role's window (None: it has none),
    tells the text whether one can still start.
    """

    def __init__(self, role: str, spent: float, cap: float, resets_in: float | None, *, needed: float = 0.0,
                 reserved: float = 0.0, attempts: list | None = None, window_s: float | None = None):
        if resets_in is not None:
            reset = f"the window resets in {resets_in:.0f}s"
        elif window_s is None:
            reset = "the window resets never"
        else:
            reset = "no window is running: the next one starts with the next call accepted"
        held = f", ${reserved:.4f} held by requests in flight" if reserved else ""
        super().__init__(f"role {role!r} spent ${spent:.4f} of ${cap:.4f}{held}; the next call may cost up to "
                         f"${needed:.4f}; {reset}")
        self.role, self.spent, self.cap, self.resets_in = role, spent, cap, resets_in
        self.needed, self.reserved = needed, reserved
        self.attempts = attempts or []


class ChainExhausted(RouterError, RuntimeError):
    """Every model in the role's chain failed, and none left a usable (even truncated) text."""

    def __init__(self, role: str, attempts: list[Attempt]):
        tried = ", ".join(f"{a.key}:{a.outcome}" for a in attempts) or "nothing could be tried"
        super().__init__(f"role {role!r}: every model failed ({tried})")
        self.role, self.attempts = role, attempts


class TransportError(Exception):
    """A provider call that failed with an HTTP status (or none, for network errors)."""

    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after
