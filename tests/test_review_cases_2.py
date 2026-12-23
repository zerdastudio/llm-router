"""The cases of the second external review (of 2.1.0): the budget window, the half-open breaker, keys, usage."""
import asyncio
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from helpers import OK, FakeClock, make_router, ok, run

from llm_router import (AnthropicTransport, BudgetExhausted, ChainExhausted, CircuitBreaker, Delay, KeyPool,
                        ModelSpec, OpenAICompatTransport, Response, RoleBudget, TransportError, Usage)
from llm_router.config import build_router
from llm_router.limits import NO_PROBE
from llm_router.pricing import worst_case

MSG = [{"role": "user", "content": "hello"}]


# --- the budget window ---------------------------------------------------------------------------------------

def test_a_call_that_ends_after_its_window_opens_the_next_one():
    clock = FakeClock()
    budget = RoleBudget(1.0, 100, clock=clock)
    held = budget.reserve("r", 1.0)
    clock.advance(150)                    # the call comes back after the window it was reserved in
    budget.settle(held, 0.6)
    assert budget.resets_in() == pytest.approx(100)   # its cost opened a window: it was None ("never") in 2.1.0
    with pytest.raises(BudgetExhausted):
        budget.reserve("r", 0.5)
    clock.advance(100)
    budget.reserve("r", 0.5)              # and that window ends like any other


def test_a_role_is_not_locked_by_a_slow_call_across_the_window():
    clock = FakeClock()
    router, _, _ = make_router({"a": [Delay(0, ok())]}, chain=("a",), cap=0.012, window=100, clock=clock)

    async def slow(spec, key, messages, room):
        clock.advance(150)
        return ok()
    router.transports["p-a"] = slow
    run(router.complete("r", MSG))       # worst case ~$0.0103 of $0.012, settles after the window
    clock.advance(10_000)
    assert run(router.complete("r", MSG)).key == "a"


def test_nothing_stays_reserved_once_every_call_has_ended():
    budget = RoleBudget(1.0, None)
    first, second = budget.reserve("r", 0.1), budget.reserve("r", 0.2)
    budget.release(first)
    budget.release(second)
    assert budget.reserved == 0           # 2.8e-17 in 2.1.0
    budget.release(second)                # releasing twice changes nothing
    assert budget.reserved == 0 and budget._held == 0


def test_the_worst_case_counts_the_cache_read_price_too():
    spec = ModelSpec("a", "p", "m", input_per_m=1.0, output_per_m=1.0, cache_read_per_m=30.0)
    dear = ModelSpec("a", "p", "m", input_per_m=30.0, output_per_m=1.0)
    assert worst_case(spec, MSG, 10) == worst_case(dear, MSG, 10)


# --- the circuit breaker -------------------------------------------------------------------------------------

def _half_open(router, clock, key):
    router.breaker.failure(key)   # threshold 1: open
    clock.advance(60)             # cooldown over: one trial free


def _two_roles(script, chains, clock, max_chain=5, **spec_overrides):
    every = tuple(dict.fromkeys(key for chain in chains.values() for key in chain))   # every role's models
    router, _, _ = make_router(script, chain=every, clock=clock, threshold=1, max_chain=max_chain, cap=100.0,
                               **spec_overrides)
    for role, chain in chains.items():
        router._chains[role] = list(chain)
        router.budgets[role] = RoleBudget(100.0, None, clock=clock)
    return router


def test_a_request_takes_no_probe_for_a_model_past_max_chain():
    async def go():
        clock = FakeClock()
        gate = asyncio.Event()
        router = _two_roles({}, {"r": ("a", "m"), "s": ("m", "b")}, clock, max_chain=1)

        async def a(spec, key, messages, room):
            await gate.wait()
            return ok("A")

        async def m(spec, key, messages, room):
            return ok("M")
        router.transports.update({"p-a": a, "p-m": m})
        _half_open(router, clock, "m")
        r = asyncio.create_task(router.complete("r", MSG))   # may call only `a` (max_chain 1), and waits there
        await asyncio.sleep(0.01)
        served = await router.complete("s", MSG)            # meanwhile m's one trial must be free for `s`
        gate.set()
        await r
        return served.key
    assert run(go()) == "m"


def test_the_probe_is_taken_when_the_model_is_called_not_when_the_request_starts():
    async def go():
        clock = FakeClock()
        gate = asyncio.Event()
        router = _two_roles({}, {"r": ("a", "m"), "s": ("m", "b")}, clock)

        async def a(spec, key, messages, room):   # `r` is answered by `a`, after a while: it never calls m
            await gate.wait()
            return ok("A")

        async def m(spec, key, messages, room):
            return ok("M")

        async def b(spec, key, messages, room):
            raise TransportError("b down", status=400)
        router.transports.update({"p-a": a, "p-m": m, "p-b": b})
        _half_open(router, clock, "m")
        r = asyncio.create_task(router.complete("r", MSG))
        await asyncio.sleep(0.01)
        served = await router.complete("s", MSG)
        gate.set()
        assert (await r).key == "a"
        return served.key
    assert run(go()) == "m"


def test_a_request_does_not_call_a_model_another_request_is_trying():
    async def go():
        clock = FakeClock()
        x_gate, m_gate = asyncio.Event(), asyncio.Event()
        state = {"x": 0, "m_now": 0, "m_most": 0}

        async def x(spec, key, messages, room):   # A's first model: fails after a long time
            state["x"] += 1
            if state["x"] == 1:
                await x_gate.wait()
            raise TransportError("x down", status=400)

        async def m(spec, key, messages, room):
            state["m_now"] += 1
            state["m_most"] = max(state["m_most"], state["m_now"])
            try:
                await m_gate.wait()
                return ok("M")
            finally:
                state["m_now"] -= 1
        router = _two_roles({}, {"r": ("x", "m"), "s": ("m",)}, clock)
        router.transports.update({"p-x": x, "p-m": m})
        _half_open(router, clock, "m")
        a = asyncio.create_task(router.complete("r", MSG))   # A: m was half-open when A started, A is on x
        await asyncio.sleep(0.01)
        b = asyncio.create_task(router.complete("s", MSG))   # B: takes m's trial and waits on it
        await asyncio.sleep(0.01)
        x_gate.set()                                         # A moves on to m: B holds the trial, A skips m
        await asyncio.sleep(0.01)
        m_gate.set()
        await asyncio.gather(a, b, return_exceptions=True)
        return state["m_most"]
    assert run(go()) == 1


def test_an_old_probe_does_not_hand_back_a_newer_one():
    clock = FakeClock()
    breaker = CircuitBreaker(threshold=1, cooldown=60, clock=clock)
    breaker.failure("m")
    clock.advance(60)
    assert breaker.admit("m") == "probe"
    old = breaker.probe_id("m")
    clock.advance(60)                     # the old probe expired: a new request takes a new one
    assert breaker.admit("m") == "probe"
    breaker.done("m", old)                # the old request ends: it must not free the new probe
    assert breaker.admit("m") is None
    breaker.done("m", breaker.probe_id("m"))
    assert breaker.admit("m") == "probe"


def test_a_request_whose_probe_expired_does_not_free_the_next_one():
    async def go():
        clock = FakeClock()
        x_release, m_release = asyncio.Event(), asyncio.Event()
        m_state = {"calls": 0, "now": 0, "most": 0}
        x_calls = []

        async def x(spec, key, messages, room):   # the first call waits, then answers; later ones fail
            x_calls.append(1)
            if len(x_calls) == 1:
                await x_release.wait()
                return ok("X")
            raise RuntimeError("x down")

        async def m(spec, key, messages, room):   # the first call fails; later ones hang until released
            m_state["calls"] += 1
            if m_state["calls"] == 1:
                raise RuntimeError("m down")
            m_state["now"] += 1
            m_state["most"] = max(m_state["most"], m_state["now"])
            try:
                await m_release.wait()
                return ok("M")
            finally:
                m_state["now"] -= 1

        router, _, _ = make_router({}, chain=("x", "m"), clock=clock, threshold=1, cap=100.0)
        router._chains["warm"] = ["m"]
        router.budgets["warm"] = RoleBudget(100.0, None, clock=clock)
        router.transports.update({"p-x": x, "p-m": m})
        with pytest.raises(ChainExhausted):
            await router.complete("warm", MSG)                  # m fails: its breaker opens
        clock.advance(60)
        a = asyncio.create_task(router.complete("r", MSG))     # A: takes m's probe, waits on x
        await asyncio.sleep(0.01)
        clock.advance(60)                                       # A's probe expires
        b = asyncio.create_task(router.complete("r", MSG))     # B: x fails, B probes m and waits
        await asyncio.sleep(0.01)
        x_release.set()
        assert (await a).key == "x"                             # A ends without using its (expired) probe
        c = asyncio.create_task(router.complete("r", MSG))     # C: x fails; m is B's probe, so C must skip it
        await asyncio.sleep(0.01)
        m_release.set()
        await asyncio.gather(b, c, return_exceptions=True)
        return m_state["most"]
    assert run(go()) == 1


def test_any_answer_ends_a_row_of_failures():
    down = TransportError("down", status=400)   # a 400 does not rest the key, so `a` is called every time
    for answer, outcome in ((Response("half", OK, finish="length"), "truncated"),
                            (Response("", OK, finish="refusal"), "refused")):
        router, _, _ = make_router({"a": [down, down, answer, down], "b": [ok("B")]}, threshold=3)
        seen = [run(router.complete("r", MSG)).attempts[0].outcome for _ in range(4)]
        assert seen == ["http_error", "http_error", outcome, "http_error"]
        assert router.breaker.snapshot() == {"a": {"failures": 1, "open": False}}


def test_a_probe_answered_cut_short_closes_the_breaker():
    clock = FakeClock()
    router, _, _ = make_router({"a": [Response("half", OK, finish="length")], "b": [ok("B")]}, clock=clock,
                               threshold=1)
    router.breaker.failure("a")
    clock.advance(60)
    run(router.complete("r", MSG))
    assert router.breaker.snapshot() == {}


# --- the request ---------------------------------------------------------------------------------------------

def test_a_request_cancelled_while_waiting_for_a_key_is_in_the_ledger():
    seen = []

    async def go():
        router, _, clock = make_router({"a": [ok()]}, chain=("a",), rpm=1, on_attempt=seen.append)
        await router.complete("r", MSG)
        router.pools["p-a"].max_wait = 120                            # the router waits for the next refill...
        router.pools["p-a"]._sleep = lambda s: asyncio.sleep(3600)   # ...and that wait does not end in this test
        task = asyncio.create_task(router.complete("r", MSG))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return router
    router = run(go())
    assert [a.outcome for a in seen] == ["ok", "cancelled"]
    assert seen[1].cost == 0 and "waiting for a key" in seen[1].error
    assert router.budgets["r"].reserved == 0


def test_when_the_last_text_is_cut_short_too_the_first_one_is_kept():
    router, _, _ = make_router({"a": [Response("first", OK, finish="length")],
                                "b": [Response("second", OK, finish="length")]}, chain=("a", "b"))
    result = run(router.complete("r", MSG))
    assert (result.key, result.text, result.truncated) == ("a", "first", True)
    assert [a.outcome for a in result.attempts] == ["truncated", "truncated"]


@pytest.mark.parametrize("which", ["openai", "anthropic"])
def test_a_reply_without_usage_is_priced_at_zero_with_a_warning(which, caplog):
    if which == "openai":
        reply = NS(choices=[NS(message=NS(content="an answer", refusal=None), finish_reason="stop")], usage=None)

        async def create(**kw):
            return reply
        transport = OpenAICompatTransport(client_factory=lambda k, u: NS(chat=NS(completions=NS(create=create))))
    else:
        reply = NS(content=[NS(type="text", text="an answer")], stop_reason="end_turn", usage=None)

        async def create(**kw):
            return reply
        transport = AnthropicTransport(client_factory=lambda k: NS(messages=NS(create=create)))
    router, _, _ = make_router({}, chain=("a",))
    router.transports["p-a"] = transport
    with caplog.at_level("WARNING", logger="llm_router"):
        result = run(router.complete("r", MSG))
    assert result.text == "an answer" and result.request_cost == 0
    assert any("without usage" in r.getMessage() for r in caplog.records)


# --- keys and configuration ----------------------------------------------------------------------------------

def test_one_secret_listed_twice_is_one_key_with_one_set_of_limits():
    clock = FakeClock()
    pool = KeyPool("p", [("A", "same"), ("B", "same")], rpm=1, max_wait=0, clock=clock)
    assert len(pool.credentials) == 1
    assert run(pool.acquire(1)) is not None and run(pool.acquire(1)) is None


CONF = """
[router]
budget_usd = 1.0

[providers.one]
api_key_env = ["KEY_A", "KEY_B", "KEY_C", "KEY_D"]
rpm = 1
max_wait = 0

[providers.two]
api_key_env = "KEY_E"
max_tokens_param = "max_completion_tokens"
rpm = 1
max_wait = 0

[models.a]
provider = "one"
input_per_m = 1.0
output_per_m = 1.0

[models.b]
provider = "two"
input_per_m = 1.0
output_per_m = 1.0

[roles.r]
chain = ["a"]

[roles.s]
chain = ["b"]
"""


def test_the_same_key_in_two_variables_or_two_providers_shares_its_limits():
    import tomllib
    env = {"KEY_A": "sk-same", "KEY_B": "", "KEY_D": "sk-same", "KEY_E": "sk-same"}
    script = {"a": [ok("A")], "b": [ok("B")]}
    from llm_router import FakeTransport
    fake = FakeTransport(script)
    router = build_router(tomllib.loads(CONF), env=env, transports={"one": fake, "two": fake})
    joined = " | ".join(router.warnings)
    assert "'KEY_B' is empty" in joined and "'KEY_C' is missing" in joined
    assert "'KEY_D' holds the same key as 'KEY_A'" in joined
    assert "'KEY_E' holds a key provider 'one' uses too" in joined
    assert len(router.pools["one"].credentials) == 1
    assert router.pools["one"].credentials[0] is router.pools["two"].credentials[0]
    assert run(router.complete("r", MSG)).key == "a"
    with pytest.raises(ChainExhausted):        # rpm = 1 for the one real key, whichever provider asks
        run(router.complete("s", MSG))


def test_a_provider_without_keys_is_still_checked():
    import tomllib
    keyless = CONF.index("[providers.one]"), CONF.index("[providers.two]")   # `one` has no key in this env
    for old, bad, error in (("rpm = 1", "rpm = 0", "rpm must be an integer"),
                            ("max_wait = 0", "max_wait = -1", "max_wait"),
                            ("rpm = 1", 'rpm = 1\ntransport = "bogus"', "unknown transport")):
        text = CONF[:keyless[0]] + CONF[keyless[0]:keyless[1]].replace(old, bad) + CONF[keyless[1]:]
        assert bad in text
        with pytest.raises(ValueError, match=error):
            build_router(tomllib.loads(text), env={"KEY_E": "sk-two"})
    model_a = '[models.a]\nprovider = "one"\n'
    conf = tomllib.loads(CONF.replace(model_a, model_a + "timeout = -5\n"))
    with pytest.raises(ValueError, match="timeout"):
        build_router(conf, env={"KEY_E": "sk-two"})
    conf = tomllib.loads(CONF.replace(model_a + "input_per_m = 1.0\n", model_a))
    with pytest.raises(ValueError, match="input_per_m and output_per_m are required"):
        build_router(conf, env={"KEY_E": "sk-two"})


def _shared_key(order, env_value="sk-shared"):
    providers = {"one": {"api_key_env": "KEY", "max_wait": 0},
                 "two": {"api_key_env": "KEY", "rpm": 1, "max_wait": 0}}
    conf = {"router": {"budget_usd": 10.0},
            "providers": {name: providers[name] for name in order},
            "models": {"a": {"provider": "one", "input_per_m": 1.0, "output_per_m": 1.0},
                       "b": {"provider": "two", "input_per_m": 1.0, "output_per_m": 1.0}},
            "roles": {"r": {"chain": ["a"]}, "s": {"chain": ["b"]}}}
    from llm_router import FakeTransport
    fake = FakeTransport({"a": [ok("A")], "b": [ok("B")]})
    return build_router(conf, env={"KEY": env_value}, transports={"one": fake, "two": fake}), fake


@pytest.mark.parametrize("order", [("one", "two"), ("two", "one")])
def test_a_shared_key_keeps_the_strictest_limit_whatever_the_order(order):
    router, fake = _shared_key(order)
    for role in ("r", "s", "r", "s"):
        try:
            run(router.complete(role, MSG))
        except ChainExhausted:
            pass
    assert len(fake.calls) == 1             # rpm = 1 is written for this key: one call in the minute
    warning = [w for w in router.warnings if "uses too" in w]
    assert len(warning) == 1 and "(1, None, None)" in warning[0]


def test_the_shared_key_warning_names_the_limits_in_force_and_the_declared_ones():
    conf = {"router": {"budget_usd": 10.0},
            "providers": {"one": {"api_key_env": "KEY", "rpm": 1},
                          "two": {"api_key_env": "KEY", "rpm": 5, "tpm": 1000}},
            "models": {"a": {"provider": "one", "input_per_m": 1.0, "output_per_m": 1.0},
                       "b": {"provider": "two", "input_per_m": 1.0, "output_per_m": 1.0}},
            "roles": {"r": {"chain": ["a"]}, "s": {"chain": ["b"]}}}
    router = build_router(conf, env={"KEY": "sk"}, transports={"one": ok, "two": ok})
    (warning,) = [w for w in router.warnings if w.startswith("provider 'two'")]
    assert "(1, 1000, None)" in warning and "(1, None, None)" in warning and "(5, 1000, None)" in warning


def test_a_key_with_a_trailing_newline_is_the_same_key():
    router, fake = _shared_key(("two", "one"), env_value="sk-shared\n")
    assert router.pools["one"].credentials[0].secret == "sk-shared"
    assert router.pools["one"].credentials[0] is router.pools["two"].credentials[0]


@pytest.mark.parametrize("env", [{"KEY_A": "sk-a", "KEY_B": ""}, {"KEY_A": "sk-a"}])
def test_with_two_key_variables_the_skipped_one_is_reported(env):
    conf = {"router": {"budget_usd": 10.0}, "providers": {"one": {"api_key_env": ["KEY_A", "KEY_B"]}},
            "models": {"a": {"provider": "one", "input_per_m": 1.0, "output_per_m": 1.0}},
            "roles": {"r": {"chain": ["a"]}}}
    router = build_router(conf, env=env, transports={"one": ok})
    assert any("'KEY_B' is" in w for w in router.warnings)


def test_a_window_rolled_while_calls_are_in_flight_has_an_end():
    clock = FakeClock(0.0)
    budget = RoleBudget(1.0, 100, clock=clock)
    first = budget.reserve("r", 0.45)
    clock.advance(90)
    second = budget.reserve("r", 0.45)
    clock.t = 150.0                     # the window ends with both calls in flight
    with pytest.raises(BudgetExhausted) as refused:
        budget.reserve("r", 0.5)
    assert refused.value.resets_in == pytest.approx(100)   # "never" in 2.1.1's first draft
    clock.t = 250.0
    budget.settle(first, 0.45)
    clock.t = 260.0
    budget.settle(second, 0.45)
    with pytest.raises(BudgetExhausted) as refused:
        budget.reserve("r", 0.45)
    assert refused.value.resets_in == pytest.approx(250 + 100 - 260)   # the late costs opened a window at 250
    clock.t = 251.0 + 100
    budget.reserve("r", 0.45)


def test_reserved_never_drops_below_what_open_calls_hold():
    budget = RoleBudget(10.0, None)
    held = [budget.reserve("r", a) for a in (0.1, 0.2, 0.3, 0.7)]
    with pytest.raises(BudgetExhausted):
        budget.reserve("r", 50.0)                     # a refusal is not an open reservation
    for i, reservation in enumerate(held[:-1]):
        budget.release(reservation)
        assert budget.reserved >= sum((0.1, 0.2, 0.3, 0.7)[i + 1:]) - 1e-12
    budget.settle(held[-1], 0.35)
    assert budget.reserved == 0


def test_a_cap_filled_exactly_still_takes_the_last_call():
    budget = RoleBudget(0.3, None)
    for _ in range(3):
        budget.settle(budget.reserve("r", 0.1), 0.1)
    assert budget.spent == pytest.approx(0.3)


def test_a_full_answer_after_a_text_cut_short_wins():
    full = Response("FULL", Usage(input=20, output=7))
    router, _, _ = make_router({"a": [Response("half", OK, finish="length")], "b": [full]})
    result = run(router.complete("r", MSG))
    assert (result.key, result.text, result.truncated, result.usage) == ("b", "FULL", False, full.usage)


def test_the_first_text_cut_short_comes_back_with_its_own_usage():
    first = Usage(input=10, output=5)
    router, _, _ = make_router({"a": [Response("first", first, finish="length")],
                                "b": [Response("second", Usage(input=20, output=7), finish="length")]})
    result = run(router.complete("r", MSG))
    assert result.usage == first
    assert result.request_cost == pytest.approx(sum(a.cost for a in result.attempts))


def test_a_usage_block_of_nulls_is_no_usage():
    nulls = {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
    reply = NS(choices=[NS(message=NS(content="an answer", refusal=None), finish_reason="stop")], usage=nulls)

    async def create(**kw):
        return reply
    transport = OpenAICompatTransport(client_factory=lambda k, u: NS(chat=NS(completions=NS(create=create))))
    assert run(transport(ModelSpec("k", "p", "m"), "key", MSG, 10)).usage is None
    reply = NS(content=[NS(type="text", text="x")], stop_reason="end_turn",
               usage={"input_tokens": None, "output_tokens": None})

    async def create_anthropic(**kw):
        return reply
    transport = AnthropicTransport(client_factory=lambda k: NS(messages=NS(create=create_anthropic)))
    assert run(transport(ModelSpec("k", "p", "m"), "key", MSG, 10)).usage is None


def test_no_usage_but_a_reported_cost_is_charged_and_said_so(caplog):
    router, _, _ = make_router({"a": [Response("x", None, reported_cost=0.5)]}, chain=("a",))
    with caplog.at_level("WARNING", logger="llm_router"):
        result = run(router.complete("r", MSG))
    assert result.request_cost == 0.5
    assert any("priced at the cost it reported" in r.getMessage() for r in caplog.records)


def test_a_probe_with_no_verdict_goes_back_as_soon_as_the_request_moves_on():
    async def go():
        clock = FakeClock()
        gate = asyncio.Event()
        router = _two_roles({}, {"r": ("m", "b"), "s": ("m", "c")}, clock)
        router.breaker = CircuitBreaker(threshold=1, cooldown=600, clock=clock)
        for name in ("p-m", "p-b", "p-c"):
            router.pools[name] = KeyPool(name, [("k", "s")], rpm=1, max_wait=0, clock=clock, sleep=clock.sleep)

        async def m(spec, key, messages, room):
            return ok("M")

        async def b(spec, key, messages, room):   # `r` waits here after m had no free key
            await gate.wait()
            return ok("B")

        async def c(spec, key, messages, room):
            raise TransportError("c down", status=400)
        router.transports.update({"p-m": m, "p-b": b, "p-c": c})
        router.breaker.failure("m")
        clock.advance(600)                                   # m is half-open
        router.pools["p-m"].credentials[0].take(1)           # and its one key has no request left this minute
        r = asyncio.create_task(router.complete("r", MSG))   # r takes m's trial, finds no key, moves on to b
        await asyncio.sleep(0.01)
        clock.advance(60)                                    # the key has room again; r is still on b
        served = await router.complete("s", MSG)            # m's trial went back when r left m: s gets it
        gate.set()
        first = await r
        return [a.outcome for a in first.attempts], served.key
    assert run(go()) == (["no_capacity", "ok"], "m")


# --- the second round on 2.1.1 -------------------------------------------------------------------------------

def _gated(state, name, gate, then):
    """A transport that counts its calls in flight, waits for `gate`, then plays `then` (a text or an error)."""
    async def call(spec, key, messages, room):
        state[name] = state.get(name, 0) + 1
        state[name + "_now"] = state.get(name + "_now", 0) + 1
        state[name + "_most"] = max(state.get(name + "_most", 0), state[name + "_now"])
        try:
            await gate.wait()
            if isinstance(then, Exception):
                raise then
            return ok(then)
        finally:
            state[name + "_now"] -= 1
    return call


def test_a_model_skipped_on_the_way_takes_no_place_in_max_chain():
    async def go():
        clock, state = FakeClock(), {}
        x_gate, m_gate, free = asyncio.Event(), asyncio.Event(), asyncio.Event()
        free.set()
        router = _two_roles({}, {"r": ("x", "m", "z"), "s": ("m",)}, clock, max_chain=2)
        router.transports.update({"p-x": _gated(state, "x", x_gate, TransportError("x down", status=400)),
                                  "p-m": _gated(state, "m", m_gate, "M"), "p-z": _gated(state, "z", free, "Z")})
        _half_open(router, clock, "m")
        a = asyncio.create_task(router.complete("r", MSG))   # A: on x, with m half-open further on
        await asyncio.sleep(0.01)
        b = asyncio.create_task(router.complete("s", MSG))   # B: takes m's trial and waits on it
        await asyncio.sleep(0.01)
        x_gate.set()                                         # x fails: A skips m, and z is still within max_chain
        try:
            served = await asyncio.wait_for(a, 5)
        finally:
            m_gate.set()
            await asyncio.gather(b, return_exceptions=True)
        return served.key, state.get("m"), state.get("z")
    assert run(go()) == ("z", 1, 1)                          # 2.1.1 round 2: ChainExhausted, z never called


def test_a_trial_longer_than_the_cooldown_is_still_the_only_one():
    async def go():
        clock, state = FakeClock(), {}
        m_gate, free = asyncio.Event(), asyncio.Event()
        free.set()
        router = _two_roles({}, {"r": ("m", "b")}, clock, m={"timeout": 120})
        slow = _gated(state, "m", m_gate, "M")

        async def m(spec, key, messages, room):
            clock.advance(61)                                # the trial lasts longer than the 60 s cooldown
            return await slow(spec, key, messages, room)
        router.transports.update({"p-m": m, "p-b": _gated(state, "b", free, "B")})
        _half_open(router, clock, "m")
        a = asyncio.create_task(router.complete("r", MSG))
        await asyncio.sleep(0.01)
        try:
            second = await asyncio.wait_for(router.complete("r", MSG), 5)   # the trial is still out: m is skipped
        finally:
            m_gate.set()
            await asyncio.gather(a, return_exceptions=True)
        return second.key, state["m_most"]
    assert run(go()) == ("b", 1)


def test_the_breaker_is_read_again_just_before_each_call():
    async def go():
        clock, state = FakeClock(), {}
        x_gate, free = asyncio.Event(), asyncio.Event()
        free.set()
        router = _two_roles({}, {"r": ("x", "m", "b"), "s": ("m",)}, clock)
        router.transports.update({"p-x": _gated(state, "x", x_gate, TransportError("x down", status=400)),
                                  "p-m": _gated(state, "m", free, TransportError("m down", status=400)),
                                  "p-b": _gated(state, "b", free, "B")})
        a = asyncio.create_task(router.complete("r", MSG))   # A starts with m closed, and waits on x
        await asyncio.sleep(0.01)
        with pytest.raises(ChainExhausted):
            await router.complete("s", MSG)                  # meanwhile m fails: its breaker opens
        x_gate.set()
        served = await a
        return served.key, state["m"]
    assert run(go()) == ("b", 1)                             # A does not call the open model


def test_a_verdict_leaves_alone_a_trial_another_request_holds():
    clock = FakeClock()
    breaker = CircuitBreaker(threshold=1, cooldown=60, clock=clock)
    breaker.failure("m")
    clock.advance(60)
    assert breaker.admit("m", until_done=True) == "probe"
    trial = breaker.probe_id("m")
    breaker.failure("m", NO_PROBE)        # a request that holds no trial fails on m: the trial stays out
    clock.advance(600)                    # and a trial taken until done does not expire
    assert breaker.peek("m") is None and breaker.probe_id("m") == trial
    breaker.failure("m", trial)           # its own verdict ends it
    clock.advance(60)
    assert breaker.admit("m") == "probe"


def test_a_success_elsewhere_does_not_free_a_trial_still_in_flight():
    clock = FakeClock()
    breaker = CircuitBreaker(threshold=1, cooldown=60, clock=clock)
    breaker.failure("m")
    clock.advance(60)
    assert breaker.admit("m", until_done=True) == "probe"   # B is out on m's trial
    breaker.success("m", NO_PROBE)        # A, which holds none, is answered by m: the breaker closes
    breaker.failure("m", NO_PROBE)        # C fails on m: it opens again
    clock.advance(60)
    assert breaker.peek("m") is None      # B's trial is still in flight: no second one


def test_a_refused_reservation_holds_nothing():
    budget = RoleBudget(1.0, None)
    first, second = budget.reserve("r", 0.1), budget.reserve("r", 0.2)
    with pytest.raises(BudgetExhausted):
        budget.reserve("r", 0.8)
    budget.release(first)
    budget.release(second)
    assert budget.reserved == 0           # a refusal counted as held would leave 2.8e-17 here
    assert budget._held == 0


def test_a_cap_is_not_passed_by_more_than_a_rounding():
    budget = RoleBudget(1.0, None)
    with pytest.raises(BudgetExhausted):
        budget.reserve("r", 1.0001)


@pytest.mark.parametrize("which, usage", [
    ("openai", {"prompt_tokens": None, "completion_tokens": None, "prompt_tokens_details": {"cached_tokens": None}}),
    ("anthropic", {"input_tokens": None, "output_tokens": None, "service_tier": "standard"}),
    ("openai", {"prompt_tokens": None, "completion_tokens": None, "cached": True}),
])
def test_a_usage_block_with_no_count_anywhere_is_no_usage(which, usage):
    assert _transport_usage(which, usage) is None


@pytest.mark.parametrize("which, usage", [("openai", {"prompt_tokens": 0, "completion_tokens": 0}),
                                          ("anthropic", {"input_tokens": 0, "output_tokens": 0})])
def test_a_usage_block_of_zeros_is_a_usage(which, usage):
    assert isinstance(_transport_usage(which, usage), Usage)


def _transport_usage(which, usage):
    if which == "openai":
        reply = NS(choices=[NS(message=NS(content="an answer", refusal=None), finish_reason="stop")], usage=usage)

        async def create(**kw):
            return reply
        transport = OpenAICompatTransport(client_factory=lambda k, u: NS(chat=NS(completions=NS(create=create))))
    else:
        reply = NS(content=[NS(type="text", text="x")], stop_reason="end_turn", usage=usage)

        async def create(**kw):
            return reply
        transport = AnthropicTransport(client_factory=lambda k: NS(messages=NS(create=create)))
    return run(transport(ModelSpec("k", "p", "m"), "key", MSG, 10)).usage


@pytest.mark.parametrize("reported", [-1.0, float("nan"), "0.5", True])
def test_no_usage_and_a_cost_the_router_does_not_take_is_said_to_be_zero(reported, caplog):
    router, _, _ = make_router({"a": [Response("x", None, reported_cost=reported)]}, chain=("a",))
    with caplog.at_level("WARNING", logger="llm_router"):
        result = run(router.complete("r", MSG))
    assert result.request_cost == 0
    assert any("priced at zero" in r.getMessage() for r in caplog.records)


def test_a_transport_passed_in_needs_no_known_kind():
    conf = {"router": {"budget_usd": 10.0},
            "providers": {"one": {"api_key_env": "KEY", "transport": "my-own", "max_wait": 0}},
            "models": {"a": {"provider": "one", "input_per_m": 1.0, "output_per_m": 1.0}},
            "roles": {"r": {"chain": ["a"]}}}
    from llm_router import FakeTransport
    router = build_router(conf, env={"KEY": "sk"}, transports={"one": FakeTransport({"a": [ok("A")]})})
    assert run(router.complete("r", MSG)).key == "a"
    with pytest.raises(ValueError, match="unknown transport"):
        build_router(conf, env={"KEY": "sk"})


def test_a_text_cut_short_moves_on_to_a_model_that_came_back_during_the_call():
    async def go():
        clock, state = FakeClock(), {}
        x_gate, m_gate, z_gate = asyncio.Event(), asyncio.Event(), asyncio.Event()
        router = _two_roles({}, {"r": ("x", "m", "z"), "s": ("z",)}, clock)

        async def m(spec, key, messages, room):
            await m_gate.wait()
            return Response("M", Usage(input=1, output=1), finish="length")
        router.transports.update({"p-x": _gated(state, "x", x_gate, TransportError("x down", status=400)),
                                  "p-m": m, "p-z": _gated(state, "z", z_gate, "Z")})
        _half_open(router, clock, "z")
        a = asyncio.create_task(router.complete("r", MSG))   # A: on x, with z half-open further on
        await asyncio.sleep(0.01)
        b = asyncio.create_task(router.complete("s", MSG))   # B: takes z's trial and waits on it
        await asyncio.sleep(0.01)
        x_gate.set()                                         # A moves on to m while z is still B's trial
        await asyncio.sleep(0.01)
        z_gate.set()
        await b                                              # z answers B: its breaker closes
        m_gate.set()                                         # then m answers A, cut short
        served = await asyncio.wait_for(a, 5)
        return served.key, served.text, served.truncated
    assert run(go()) == ("z", "Z", False)                    # 2.1.1 round 3: ("m", "M", True)


@pytest.mark.parametrize("which, usage", [
    ("openai", {"prompt_tokens": "10", "completion_tokens": "5"}),
    ("openai", {"prompt_tokens": Decimal("10"), "completion_tokens": Decimal("5")}),
    ("anthropic", {"input_tokens": "10", "output_tokens": "5"}),
])
def test_counts_written_as_strings_are_counts(which, usage):
    assert _transport_usage(which, usage).input == 10


def test_a_cost_written_as_a_string_with_null_counts_is_taken():
    usage = {"prompt_tokens": None, "completion_tokens": None, "cost": "0.002"}
    reply = NS(choices=[NS(message=NS(content="an answer", refusal=None), finish_reason="stop")], usage=usage)

    async def create(**kw):
        return reply
    transport = OpenAICompatTransport(use_reported_cost=True,
                                      client_factory=lambda k, u: NS(chat=NS(completions=NS(create=create))))
    assert run(transport(ModelSpec("k", "p", "m"), "key", MSG, 10)).reported_cost == pytest.approx(0.002)
