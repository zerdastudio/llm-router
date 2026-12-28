"""Build a Router from a TOML file.

Keys are never written in the file: each provider names the environment variables that hold them. A variable
that is missing or empty is skipped, with a warning; a provider left with no keys drops out, and so do its models,
from every chain, with a warning. A role left with no models is not registered. The warnings are on
`router.warnings`. The values are checked all the same, so a mistake does not wait for the day its key is set.

The rate limits belong to a key, not to a variable: two variables (or two providers) that hold the same key share
one set of buckets, with the strictest of the limits written for it (whatever the order of the providers).

A `clock` given to the loader is the clock of everything built here: the Router, the budget windows, the breaker, the
rate limits and the cooldowns. The wait for a key still sleeps in real time.

A role gives either `chain`, or `premium` and `standard` (both); `[router] grade` is the grade active at start.
"""
from __future__ import annotations

import logging
import math
import os
import re
import sys
import time
import tomllib
from datetime import date, time as time_of_day
from typing import Iterable, Mapping

from .base import GRADES, ModelSpec, check_grade
from .budget import RoleBudget
from .limits import CircuitBreaker, Credential, KeyPool
from .router import Router
from .transports import AnthropicTransport, OpenAICompatTransport, Transport

log = logging.getLogger("llm_router")

_PRICE_FIELDS = ("input_per_m", "output_per_m", "cache_read_per_m", "cache_write_per_m", "reasoning_per_m")
_ROLE_KEYS = ("chain", *GRADES, "budget_usd", "window_hours")
_FILE_KEYS = ("router", "providers", "models", "roles")
_ROUTER_KEYS = ("fallback", "budget_usd", "window_hours", "max_chain", "breaker_threshold", "breaker_cooldown", "grade")
_PROVIDER_KEYS = ("transport", "base_url", "api_key_env", "max_tokens_param", "use_reported_cost", "rpm", "tpm", "rpd",
                  "max_wait")
_MODEL_KEYS = ("provider", "model", *_PRICE_FIELDS, "free", "timeout", "max_output_tokens", "output_ceiling")
# values of another kind that say what they mean: still read so, with a warning
_READ_AS = {"fallback": (("", []),), "chain": (("", []),), "window_hours": (("", 0),), "free": ((0, False),),
            "use_reported_cost": ((0, False), (1, True))}


def _price(name: str, value, where: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= sys.float_info.max:
        raise ValueError(f"{where}: {name} must be a number >= 0, not {value!r}")
    return float(value)


def _number(value) -> float:
    """`value` as a float; NaN, which fails every range check, when it is not a number (true and false are not). One
    written as a string, from an environment variable say, is read as the number it is."""
    try:
        return math.nan if isinstance(value, bool) else float(value)
    except (TypeError, OverflowError, ValueError):
        return math.nan


def _require(ok: bool, where: str, name: str, rule: str, value) -> None:
    if not ok:
        raise ValueError(f"{where}: {name} must be {rule}, not {value!r}")


def _read_as(table: dict, where: str, warnings: list[str]) -> dict:
    """`table` with the values of `_READ_AS` replaced by what they are read as."""
    table = dict(table)
    for name, pairs in _READ_AS.items():
        for value, meant in pairs:
            if type(table.get(name)) is type(value) and table[name] == value:
                table[name] = meant
                warnings.append(f"{where}: {name} = {value!r} is read as {meant!r}: write it so")
                break
    return table


def _names(value) -> list[str] | None:
    """The names in a list, or in another sequence of strings; None for anything else. A string alone is not a list of
    names: it would be read letter by letter."""
    if isinstance(value, (str, Mapping)) or not isinstance(value, Iterable):
        return None
    names = list(value)
    return names if all(isinstance(name, str) for name in names) else None


def _shown(var: str) -> str:
    """The name of a variable that holds no key, as a message may show it: it may be the key itself, written in the
    place of the name, so one that does not look like a name is cut."""
    return repr(var) if re.fullmatch(r"[A-Z_][A-Z0-9_]*", var) else f"{var[:4]!r}... (cut: is it the key itself?)"


def _check_cap_and_window(table: dict, where: str) -> None:
    """`budget_usd` and `window_hours` as written under [router] or on a role."""
    cap = table.get("budget_usd")
    _require(cap is None or isinstance(cap, (int, float)) and 0 < _number(cap) < math.inf,
             where, "budget_usd", "a number of dollars > 0 (the cap)", cap)
    hours = table.get("window_hours")   # 0 and false: one window that never reopens
    _require(hours is None or hours is False or 0 <= _number(hours) < math.inf,
             where, "window_hours", "a number of hours > 0, or 0 or false for a window that never reopens", hours)


def _unknown_keys(table: dict, known: tuple[str, ...], where: str, what: str) -> list[str]:
    return [f"{where}: unknown key {k!r} ignored ({what} knows {', '.join(known)})" for k in table if k not in known]


def _model_list(value, where: str) -> list[str]:
    names = _names(value)
    if names is None:
        raise ValueError(f"{where} must be a list of model names, not {value!r}")
    return names


def _make_transport(name: str, conf: dict) -> Transport:
    kind = conf.get("transport", "openai")
    if kind == "openai":
        return OpenAICompatTransport(
            conf.get("base_url") or None,
            max_tokens_param=conf.get("max_tokens_param") or "max_tokens",
            use_reported_cost=bool(conf.get("use_reported_cost", False)),
        )
    if kind == "anthropic":
        return AnthropicTransport(conf.get("base_url") or None)
    raise ValueError(f"provider {name!r}: unknown transport {kind!r} (use 'openai' or 'anthropic')")


def load_router(path: str, *, env: Mapping[str, str] | None = None,
                transports: Mapping[str, Transport] | None = None, **router_kwargs) -> Router:
    """Read `path` and return a ready Router. `transports` overrides the transport of named providers; `grade`, if
    given, is the grade at start instead of the file's."""
    with open(path, "rb") as f:
        conf = tomllib.load(f)
    return build_router(conf, env=os.environ if env is None else env, transports=transports or {}, **router_kwargs)


def build_router(conf: dict, *, env: Mapping[str, str], transports: Mapping[str, Transport] | None = None,
                 **router_kwargs) -> Router:
    transports = dict(transports or {})
    warnings: list[str] = []
    settings = _read_as(conf.get("router", {}), "[router]", warnings)
    if "grades" in router_kwargs:
        raise ValueError("the premium and standard chains come from the file's roles, not from an argument")
    grade_arg = router_kwargs.pop("grade", None)
    clock = router_kwargs.setdefault("clock", time.monotonic)
    warnings += _unknown_keys(conf, _FILE_KEYS, "configuration", "the file")
    warnings += _unknown_keys(settings, _ROUTER_KEYS, "[router]", "it")
    for count in ("max_chain", "breaker_threshold"):
        value = settings.get(count, 1)
        _require(_number(value) >= 1 and _number(value).is_integer(), "[router]", count, "an integer >= 1", value)
    cooldown = settings.get("breaker_cooldown", 60)
    _require(_number(cooldown) >= 0, "[router]", "breaker_cooldown", "a number of seconds >= 0", cooldown)
    if settings.get("grade") is not None:
        try:
            check_grade(settings["grade"])
        except ValueError as e:
            raise ValueError(f"[router]: {e}") from None

    found: dict[str, tuple[dict, list[tuple[str, str]], tuple, float]] = {}   # provider -> its conf, keys, limits
    for name, p in conf.get("providers", {}).items():
        p = _read_as(p, f"provider {name!r}", warnings)
        warnings += _unknown_keys(p, _PROVIDER_KEYS, f"provider {name!r}", "a provider")
        for limit in ("rpm", "tpm", "rpd"):
            value = p.get(limit)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                raise ValueError(f"provider {name!r}: {limit} must be an integer >= 1, not {value!r}")
        max_wait = p.get("max_wait", 10.0)
        if (not isinstance(max_wait, (int, float)) or isinstance(max_wait, bool)
                or not 0 <= max_wait <= sys.float_info.max):
            raise ValueError(f"provider {name!r}: max_wait must be a number of seconds >= 0, not {max_wait!r}")
        if name not in transports and p.get("transport", "openai") not in ("openai", "anthropic"):
            raise ValueError(f"provider {name!r}: unknown transport {p.get('transport')!r} (use 'openai' or "
                             "'anthropic')")
        where = f"provider {name!r}"   # the next checks also hold for a transport passed in, which ignores them
        kind = p.get("transport")
        _require(kind is None or isinstance(kind, str), where, "transport", "a string", kind)
        url = p.get("base_url")   # or a URL object, which the SDK takes. An error says its type: it may hold a key
        if isinstance(url, (int, float, date, time_of_day, Iterable)) and not isinstance(url, str):
            raise ValueError(f"{where}: base_url must be a string, not a value of type {type(url).__name__}")
        param = p.get("max_tokens_param")
        _require(param is None or isinstance(param, str), where, "max_tokens_param", "a string", param)
        _require(param not in ("model", "messages"), where, "max_tokens_param",
                 "the name of the output limit, not of another argument of the call", param)
        reported = p.get("use_reported_cost")
        _require(reported is None or isinstance(reported, bool), where, "use_reported_cost", "true or false", reported)
        if kind == "anthropic" and name not in transports:
            for setting in ("max_tokens_param", "use_reported_cost"):
                if p.get(setting):
                    warnings.append(f"{where}: {setting} does nothing with transport = 'anthropic'")
            if str(url or "").rstrip("/").endswith("/v1"):
                warnings.append(f"{where}: base_url ends in /v1, and the anthropic SDK adds /v1 itself: calls go to "
                                "/v1/v1/messages; write it without")
        written = p.get("api_key_env", [])
        names = [written] if isinstance(written, str) else _names(written)
        if names is None:   # the value is not shown: it may hold the key itself
            raise ValueError(f"{where}: api_key_env must be a variable name or a list of variable names, all strings, "
                             f"not this value of type {type(written).__name__}")
        keys: list[tuple[str, str]] = []
        for var in names:
            secret = env.get(var, "").strip()   # a key copied with a newline is the same key
            if not secret:
                if len(names) > 1:
                    state = "empty" if var in env else "missing"
                    warnings.append(f"provider {name!r}: key variable {_shown(var)} is {state}; skipped")
                continue
            same = next((v for v, k in keys if k == secret), None)
            if same is not None:
                warnings.append(f"provider {name!r}: {var!r} holds the same key as {same!r}; one key, one set of "
                                "limits")
                continue
            keys.append((var, secret))
        if not keys:
            tried = ", ".join(map(_shown, names)) or "api_key_env"
            warnings.append(f"provider {name!r}: no key in {tried}; its models are skipped")
            continue
        found[name] = (p, keys, (p.get("rpm"), p.get("tpm"), p.get("rpd")), float(max_wait))

    # One credential per key, with the strictest of each limit written for it by any provider (None: no limit).
    holders: dict[str, list[tuple[str, str, tuple]]] = {}   # secret -> (provider, variable, its limits)
    for name, (_, keys, limits, _) in found.items():
        for var, secret in keys:
            holders.setdefault(secret, []).append((name, var, limits))
    credentials: dict[str, Credential] = {}
    for secret, held in holders.items():
        strictest = tuple(min((h[2][i] for h in held if h[2][i] is not None), default=None) for i in range(3))
        credentials[secret] = Credential.with_limits(held[0][1], secret, *strictest, clock=clock)
        first = held[0]
        for name, var, limits in held[1:]:
            declared = "" if limits == first[2] else (f"; {first[0]!r} declares {first[2]!r}, {name!r} "
                                                     f"{limits!r}")
            warnings.append(f"provider {name!r}: {var!r} holds a key provider {first[0]!r} uses too; one set of "
                            f"limits for both, the strictest of each: rpm, tpm, rpd = {strictest!r}{declared}")

    pools: dict[str, KeyPool] = {}
    chosen_transports: dict[str, Transport] = {}
    for name, (p, keys, limits, max_wait) in found.items():
        pools[name] = KeyPool(name, keys, rpm=limits[0], tpm=limits[1], rpd=limits[2], max_wait=max_wait,
                              clock=clock, shared=credentials)
        given = transports.get(name)   # a transport can be falsy (one with a length, say): only None is no transport
        chosen_transports[name] = _make_transport(name, p) if given is None else given

    models: dict[str, ModelSpec] = {}
    for key, m in conf.get("models", {}).items():
        where = f"model {key!r}"
        m = _read_as(m, where, warnings)
        provider = m.get("provider")
        warnings += _unknown_keys(m, _MODEL_KEYS, where, "a model")
        _require(provider is None or isinstance(provider, str), where, "provider", "a provider name", provider)
        if provider not in conf.get("providers", {}):
            warnings.append(f"{where}: unknown provider {provider!r}; skipped")
            continue
        prices = {f: _price(f, m.get(f), where) for f in _PRICE_FIELDS}
        free = m.get("free")
        _require(free is None or isinstance(free, bool), where, "free", "true or false", free)
        free = bool(free)
        if not free and (prices["input_per_m"] is None or prices["output_per_m"] is None):
            raise ValueError(f"{where}: input_per_m and output_per_m are required (the cap reserves each call's "
                             "worst case from them); for a model that really costs nothing, write free = true")
        spec = ModelSpec(
            key=key, provider=provider, model=m.get("model", key),
            input_per_m=prices["input_per_m"] or 0.0, output_per_m=prices["output_per_m"] or 0.0,
            cache_read_per_m=prices["cache_read_per_m"], cache_write_per_m=prices["cache_write_per_m"],
            reasoning_per_m=prices["reasoning_per_m"],
            timeout=m.get("timeout", 60.0), max_output_tokens=m.get("max_output_tokens", 1024),
            output_ceiling=m.get("output_ceiling"), free=free,
        )
        if provider in pools:   # checked either way: a mistake shows now, not on the day the key is set
            models[key] = spec
            if free:
                ignored = "; the prices written for it are ignored" if any(prices.values()) else ""
                warnings.append(f"{where} is declared free: its calls cost $0 and the cap never limits them{ignored} "
                                "(until its provider reports a cost: that is charged, and then the cap limits it)")
            elif prices["input_per_m"] == 0 and prices["output_per_m"] == 0:
                priced = [f for f in _PRICE_FIELDS if prices[f]]
                can = (f"the cap counts only the tokens priced by {', '.join(priced)}, and a cost its provider reports"
                       if priced else
                       "its calls reserve and cost $0, so the cap does not limit how many are sent; it refuses "
                       "them only once the role's spending (other models', or a cost the provider reports) has "
                       "passed it")
                warnings.append(f"{where}: input_per_m and output_per_m are 0 without free = true: {can}")

    def usable(keys: list[str], where: str) -> list[str]:
        kept = [k for k in keys if k in models]
        for k in keys:
            if k not in models:
                warnings.append(f"{where}: model {k!r} is not available; dropped")
        return kept

    fallback = usable(_model_list(settings.get("fallback", []), "[router]: fallback"), "fallback")
    grade = check_grade(grade_arg if grade_arg is not None else settings.get("grade", "standard"))
    chains: dict[str, list[str]] = {}
    grades: dict[str, dict[str, list[str]]] = {}
    budgets: dict[str, RoleBudget] = {}
    for role, r in conf.get("roles", {}).items():
        r = _read_as(r, f"role {role!r}", warnings)
        warnings += _unknown_keys(r, _ROLE_KEYS, f"role {role!r}", "a role")
        # the cap and the window are checked first, so a role left without models by a missing key is checked too
        _check_cap_and_window(r, f"role {role!r}")
        _check_cap_and_window({k: v for k, v in settings.items() if k not in r}, "[router]")   # the ones it inherits
        hours = r.get("window_hours", settings.get("window_hours", 24))
        window = None if not hours or _number(hours) == 0 else float(hours) * 3600
        cap = r.get("budget_usd", settings.get("budget_usd"))
        if cap is None:
            raise ValueError(f"role {role!r}: no budget_usd (set it on the role or under [router])")
        try:
            budget = RoleBudget(cap, window, clock=clock)
        except ValueError as e:
            raise ValueError(f"role {role!r}: {e}") from None
        given = [g for g in GRADES if g in r]
        if given:
            if "chain" in r:
                raise ValueError(f"role {role!r}: give either chain or premium and standard, not both")
            if len(given) != len(GRADES):
                raise ValueError(f"role {role!r}: a role with grades gives both premium and standard, not only "
                                 f"{given[0]}")
            lists = {g: _model_list(r[g], f"role {role!r}: {g}") for g in GRADES}
            for g in GRADES:
                if not lists[g]:
                    raise ValueError(f"role {role!r}: the {g} chain is written empty; name at least one model")
            pair = {g: usable(lists[g], f"role {role!r} ({g})") for g in GRADES}
            if not any(pair.values()) and not fallback:
                warnings.append(f"role {role!r}: no model left; not registered")
                continue
        else:
            chain = usable(_model_list(r.get("chain", []), f"role {role!r}: chain"), f"role {role!r}")
            if not chain and not fallback:
                warnings.append(f"role {role!r}: no model left; not registered")
                continue
        if given:
            grades[role] = pair
        else:
            chains[role] = chain
        budgets[role] = budget

    if not chains and not grades:
        raise ValueError("no role could be registered: " + "; ".join(warnings))
    if "grade" in settings and not grades:
        warnings.append("[router] grade is set, but no role has premium and standard chains: it changes nothing")

    for w in warnings:   # logged before the router's own, which they explain
        log.warning(w)
    used = {models[k].provider for k in models}
    router = Router(
        models=models, chains=chains, budgets=budgets,
        pools={p: pools[p] for p in used}, transports={p: chosen_transports[p] for p in used},
        fallback=fallback, max_chain=int(_number(settings.get("max_chain", 5))),
        breaker=CircuitBreaker(int(_number(settings.get("breaker_threshold", 3))),
                               float(settings.get("breaker_cooldown", 60)), clock=clock),
        grades=grades, grade=grade,
        **router_kwargs,
    )
    router.warnings = warnings + router.warnings   # the router's own (a grade chain replaced) after the loader's
    return router
