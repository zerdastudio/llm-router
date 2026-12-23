"""The cases of the third external review (of a draft of 2.1.1). Each cure has a test that failed on that draft; the
tests under "guards" hold what a cure must not break."""
import asyncio
import json
import sys
import time
from decimal import Decimal
from email.utils import formatdate
from types import SimpleNamespace as NS

import pytest

from helpers import OK, FakeClock, make_router, ok, run

from llm_router import (AnthropicTransport, Attempt, BudgetExhausted, ChainExhausted, Delay, FakeTransport, JsonlLedger,
                        KeyPool, ModelSpec, OpenAICompatTransport, Response, RoleBudget, TransportError, Usage,
                        build_router, price, summarize)
from llm_router.pricing import usage_from_openai, worst_case

MSG = [{"role": "user", "content": "hello"}]
SPEC = ModelSpec("k", "p", "m", input_per_m=1.0, output_per_m=10.0)
DOWN = TransportError("down", status=400)   # a 400 does not rest the key


def outcomes(result):
    return [(a.key, a.outcome) for a in result.attempts]


def openai(reply=None, error=None, **kw):
    async def create(**_):
        if error is not None:
            raise error
        return reply
    return OpenAICompatTransport(client_factory=lambda k, u: NS(chat=NS(completions=NS(create=create))), **kw)


def openai_reply(text="an answer", finish="stop", usage=None):
    return NS(choices=[NS(message=NS(content=text, refusal=None), finish_reason=finish)], usage=usage)


def anthropic(reply):
    async def create(**_):
        return reply
    return AnthropicTransport(client_factory=lambda k: NS(messages=NS(create=create)))


# --- the chain and the breaker -------------------------------------------------------------------------------

def test_a_model_without_a_free_key_takes_no_place_in_max_chain():
    router, fake, _ = make_router({"a": [ok("A")], "b": [ok("B")]}, max_chain=1, rpm=1)
    router.pools["p-a"].max_wait = 0
    run(router.pools["p-a"].acquire(1))                      # a's one request of this minute is gone
    result = run(router.complete("r", MSG))
    assert outcomes(result) == [("a", "no_capacity"), ("b", "ok")]
    assert [key for key, _ in fake.calls] == ["b"]


def test_max_chain_still_limits_the_calls_sent():            # guard: a retry with more room is the same model
    thinking = Response("", Usage(input=1, reasoning=5), finish="length")
    router, fake, _ = make_router({"a": [thinking], "b": [DOWN], "c": [ok("C")]}, chain=("a", "b", "c"), max_chain=2,
                                  a={"max_output_tokens": 10, "output_ceiling": 20})
    with pytest.raises(ChainExhausted):
        run(router.complete("r", MSG))
    assert [key for key, _ in fake.calls] == ["a", "a", "b"]


def test_a_model_whose_cooldown_ends_during_the_request_is_tried():
    clock = FakeClock()
    router, _, _ = make_router({"b": [ok("B")]}, clock=clock, threshold=1)

    async def slow_failure(spec, key, messages, room):
        clock.advance(20)
        raise DOWN
    router.transports["p-a"] = slow_failure
    router.breaker.failure("b")
    clock.advance(50)                                        # 10 s of b's cooldown are left when the request starts
    assert run(router.complete("r", MSG)).key == "b"
    assert router.breaker.snapshot() == {"a": {"failures": 1, "open": True}}


def test_a_model_still_cooling_down_is_not_tried():          # guard
    router, fake, _ = make_router({"a": [DOWN], "b": [ok("B")]}, threshold=1)
    router.breaker.failure("b")
    with pytest.raises(ChainExhausted):
        run(router.complete("r", MSG))
    assert [key for key, _ in fake.calls] == ["a"]


@pytest.mark.parametrize("chain", [("a",), ("a", "b")])
def test_a_paid_first_try_gets_its_retry_though_the_breaker_opened_meanwhile(chain):   # guard, from the final review
    router, _, _ = make_router({}, chain=chain, threshold=3, a={"max_output_tokens": 10, "output_ceiling": 20})
    rooms = []

    async def transport(spec, secret, messages, room):
        if messages[0]["content"] != "think":
            await asyncio.sleep(0)
            raise DOWN
        rooms.append((spec.key, room))
        if len(rooms) == 1:
            while router.breaker.peek("a") is not None:   # the other requests fail while this call is in flight
                await asyncio.sleep(0)
            return Response("", Usage(input=5, reasoning=10), finish="length")
        return ok("A")

    router.transports["p-a"] = router.transports["p-b"] = transport

    async def together():
        others = [router.complete("r", MSG) for _ in range(3)]
        return (await asyncio.gather(router.complete("r", [{"role": "user", "content": "think"}]), *others,
                                     return_exceptions=True))[0]

    result = asyncio.run(asyncio.wait_for(together(), 5))
    assert rooms == [("a", 10), ("a", 20)]
    assert outcomes(result) == [("a", "retry_more_room"), ("a", "ok")]


def _waits_for_a_key(during, **kw):
    """Models a and b; the key of a frees up after a wait of one second, and `during(router, clock)` runs in it."""
    clock = FakeClock()
    router, fake, _ = make_router({"a": [ok("A")], "b": [ok("B")]}, clock=clock, threshold=1, **kw)

    async def sleep(seconds):
        clock.advance(seconds)
        during(router, clock)
    pool = router.pools["p-a"] = KeyPool("p-a", [("k", "s")], rpm=60, clock=clock, sleep=sleep)
    pool.credentials[0].requests_minute.take(60)
    return router, fake, pool


def test_the_breaker_is_read_again_after_the_wait_for_a_key():
    router, fake, pool = _waits_for_a_key(lambda r, clock: r.breaker.failure("a"))
    result = run(router.complete("r", MSG))
    assert outcomes(result) == [("b", "ok")] and [key for key, _ in fake.calls] == ["b"]
    assert router.budgets["r"].reserved == 0


def test_a_call_not_sent_gives_its_key_the_room_back():      # guard: the skip must not eat the key's limits
    router, _, pool = _waits_for_a_key(lambda r, clock: r.breaker.failure("a"))
    run(router.complete("r", MSG))
    assert pool.credentials[0].requests_minute.wait_for(1) == 0


def test_the_trial_that_comes_due_during_the_wait_is_taken_and_ended():   # guard
    def during(router, clock):
        router.breaker.failure("a")
        clock.advance(60)                                    # opened, and its cooldown is over already
    router, _, _ = _waits_for_a_key(during)
    trials = []

    async def a(spec, key, messages, room):
        trials.append(router.breaker.peek("a"))              # None: the one trial is out, and it is ours
        return ok("A")
    router.transports["p-a"] = a
    assert run(router.complete("r", MSG)).key == "a"
    assert trials == [None] and router.breaker.snapshot() == {}
    assert router.breaker.probe_id("a") is None              # ended with the answer, not left out for ever


def test_when_every_model_is_open_the_wait_for_a_key_does_not_stop_the_call():   # guard
    router, fake, _ = _waits_for_a_key(lambda r, clock: None, chain=("a",))
    router.breaker.failure("a")
    assert run(router.complete("r", MSG)).key == "a"


def test_a_request_never_ends_without_a_call_because_its_only_model_opened():   # guard, from the critique of the cures
    router, fake, pool = _waits_for_a_key(lambda r, clock: r.breaker.failure("a"), chain=("a",))
    assert outcomes(run(router.complete("r", MSG))) == [("a", "ok")] and len(fake.calls) == 1
    assert pool.credentials[0].requests_minute.wait_for(1) > 0   # one room given back, one taken


@pytest.mark.parametrize("why", ["open", "no key"])
def test_a_model_put_off_is_tried_when_the_others_cannot_be(why):   # guard
    router, fake, _ = _waits_for_a_key(lambda r, clock: r.breaker.failure("a"))
    if why == "open":
        router.breaker.failure("b")
    else:
        router.pools["p-b"] = KeyPool("p-b", [("k", "s")], rpm=1, max_wait=0, clock=FakeClock())
        router.pools["p-b"].credentials[0].take(1)
    assert run(router.complete("r", MSG)).key == "a"
    assert [key for key, _ in fake.calls] == ["a"] and router.budgets["r"].reserved == 0


def _cheap_then_dear(during, script):
    """Models a and b; a opens while the request waits for its key, and b does not fit under the cap."""
    router, fake, _ = _waits_for_a_key(during, cap=0.02)
    fake.script.update(script)
    router.models["b"] = ModelSpec("b", "p-b", "m", input_per_m=1.0, output_per_m=100.0)
    return router, fake


def test_a_model_put_off_is_tried_when_the_cap_stops_the_next_one():   # guard, from the critique of the cures
    router, fake = _cheap_then_dear(lambda r, clock: r.breaker.failure("a"), {})
    assert run(router.complete("r", MSG)).key == "a"
    assert [key for key, _ in fake.calls] == ["a"] and router.budgets["r"].reserved == 0


def test_the_cap_still_ends_the_walk_with_a_model_put_off():   # guard: c would fit, and is not reached, as ever
    router, fake, _ = _waits_for_a_key(lambda r, clock: r.breaker.failure("a"), chain=("a", "b", "c"), cap=0.02)
    router.models["b"] = ModelSpec("b", "p-b", "m", input_per_m=1.0, output_per_m=100.0)
    fake.script.update({"a": [DOWN], "c": [ok("C")]})
    with pytest.raises(BudgetExhausted):
        run(router.complete("r", MSG))
    assert [key for key, _ in fake.calls] == ["a"]


def test_when_the_model_put_off_fails_too_the_cap_is_the_reason_given():   # guard
    router, fake = _cheap_then_dear(lambda r, clock: r.breaker.failure("a"), {"a": [DOWN]})
    with pytest.raises(BudgetExhausted) as refused:
        run(router.complete("r", MSG))
    assert [(a.key, a.outcome) for a in refused.value.attempts] == [("a", "http_error")]
    assert refused.value.needed > 0.02 and [key for key, _ in fake.calls] == ["a"]


def test_a_model_put_off_is_not_tried_once_another_was_called():   # guard
    router, fake, _ = _waits_for_a_key(lambda r, clock: r.breaker.failure("a"))
    fake.script["b"] = [DOWN]
    with pytest.raises(ChainExhausted):
        run(router.complete("r", MSG))
    assert [key for key, _ in fake.calls] == ["b"]


def test_a_cancellation_inside_the_transport_is_a_failure_of_that_model():
    async def broken(spec, key, messages, room):
        shared = asyncio.get_running_loop().create_future()   # say, a connection shared with others, closed by them
        shared.cancel()
        await shared
    router, _, _ = make_router({"b": [ok("B")]})
    router.transports["p-a"] = broken
    result = run(router.complete("r", MSG))
    assert outcomes(result) == [("a", "error"), ("b", "ok")]
    assert "CancelledError" in result.attempts[0].error and result.attempts[0].cost is None
    assert router.breaker.snapshot()["a"]["failures"] == 1


@pytest.mark.parametrize("how", ["cancel", "wait_for", "from the ledger"])
def test_a_real_cancellation_still_ends_the_request(how):    # guard
    async def go():
        router, fake, _ = make_router({"b": [ok("B")]}, chain=("x", "a", "b"))
        seen = []

        async def fails(spec, key, messages, room):
            raise DOWN

        async def hangs(spec, key, messages, room):
            await asyncio.sleep(30)

        def ledger(attempt):
            seen.append((attempt.key, attempt.outcome))
            if how == "from the ledger" and attempt.key == "x":
                asyncio.current_task().cancel()              # delivered at the next await, inside a's call
        router.transports.update({"p-x": fails, "p-a": hangs})
        router.on_attempt = ledger
        if how == "wait_for":
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(router.complete("r", MSG), 0.02)
        else:
            task = asyncio.create_task(router.complete("r", MSG))
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert fake.calls == [] and seen == [("x", "http_error"), ("a", "cancelled")]
        assert router.budgets["r"].reserved == 0 and "a" not in router.breaker.snapshot()
    run(go())


# --- the cap -------------------------------------------------------------------------------------------------

def test_role_spent_is_the_spending_of_the_current_window():
    clock = FakeClock()
    router, _, _ = make_router({"a": [Response("half", OK, finish="length")]}, window=60.0, clock=clock)

    async def slow_failure(spec, key, messages, room):
        clock.advance(100)                                   # the window ends during this call
        raise DOWN
    router.transports["p-b"] = slow_failure
    result = run(router.complete("r", MSG))
    assert result.text == "half" and result.request_cost > 0
    assert result.role_spent == router.budgets["r"].spent == 0


def test_a_cost_added_after_the_window_ended_opens_the_next_one():
    clock = FakeClock()
    budget = RoleBudget(1.0, 100, clock=clock)
    budget.add(0.1)
    clock.advance(150)                                       # that window is over, and nothing has looked since
    budget.add(0.9)
    assert budget.spent == pytest.approx(0.9) and budget.resets_in() == pytest.approx(100)
    with pytest.raises(BudgetExhausted):
        budget.reserve("r", 0.5)


def test_spent_can_still_be_set_by_hand():                   # guard: it was a plain attribute
    budget = RoleBudget(1.0, None)
    budget.spent = 0.8
    with pytest.raises(BudgetExhausted):
        budget.reserve("r", 0.5)


@pytest.mark.parametrize("room", [-1, -1000, float("nan")])
def test_a_negative_output_room_is_refused_before_any_call(room):
    router, fake, _ = make_router({"a": [ok()]}, cap=0.0101)
    with pytest.raises(ValueError, match="max_output_tokens"):
        run(router.complete("r", MSG, max_output_tokens=room))
    assert fake.calls == [] and router.budgets["r"].reserved == 0


@pytest.mark.parametrize("room", [None, 0])
def test_no_output_room_given_is_the_room_of_the_model(room):   # guard
    router, fake, _ = make_router({"a": [ok()]})
    run(router.complete("r", MSG, max_output_tokens=room))
    assert fake.calls == [("a", 1024)]


def _free_conf(**model):
    return {"providers": {"p": {"api_key_env": "K"}},
            "models": {"own": {"provider": "p", "free": True, **model},
                       "paid": {"provider": "p", "input_per_m": 1.0, "output_per_m": 10.0}},
            "roles": {"r": {"premium": ["paid"], "standard": ["own"], "budget_usd": 0.0105}}}


def test_a_free_model_with_prices_costs_nothing():
    fake = FakeTransport({"own": [ok()]})
    router = build_router(_free_conf(input_per_m=1.0, output_per_m=10.0), env={"K": "s"}, transports={"p": fake})
    for _ in range(20):                                      # $0.002 each at the prices written: past the cap by far
        assert run(router.complete("r", MSG)).request_cost == 0
    (said,) = [w for w in router.warnings if "declared free" in w]
    assert "prices written for it are ignored" in said


def test_a_full_cap_does_not_refuse_a_free_model():
    fake = FakeTransport({"own": [ok("free")], "paid": [Response("paid", OK, reported_cost=0.02)]})
    router = build_router(_free_conf(), env={"K": "s"}, transports={"p": fake})
    run(router.complete("r", MSG, grade="premium"))          # the reported cost takes the role past its cap
    assert run(router.complete("r", MSG)).text == "free"
    with pytest.raises(BudgetExhausted):                     # guard: the cap still stops the model that is paid
        run(router.complete("r", MSG, grade="premium"))


def test_a_cost_reported_for_a_free_model_is_charged():      # guard: it is real money
    fake = FakeTransport({"own": [Response("x", OK, reported_cost=0.01)]})
    router = build_router(_free_conf(), env={"K": "s"}, transports={"p": fake})
    assert run(router.complete("r", MSG)).role_spent == pytest.approx(0.01)


def _free_router(steps, *, rpm=None, **spec):
    """A model declared free, in two roles with a cap of $0.10 each."""
    router, fake, clock = make_router({"a": steps}, chain=("a",), cap=0.10, rpm=rpm)
    router.models["a"] = ModelSpec("a", "p-a", "m", free=True, **spec)
    router._chains["s"] = ["a"]
    router.budgets["s"] = RoleBudget(0.10, None, clock=clock)
    return router, fake, clock


def _until_refused(router, role="r", most=100):
    for sent in range(most):
        try:
            run(router.complete(role, MSG))
        except BudgetExhausted:
            return sent
    return most


def test_a_free_model_that_reports_a_cost_is_back_under_the_cap(caplog):   # guard, from the critique of the cures
    router, fake, _ = _free_router([Response("x", OK, reported_cost=0.05)])
    with caplog.at_level("WARNING", logger="llm_router"):
        assert _until_refused(router) == 3                   # as before `free` was let through: $0.15, not $5.00
    assert router.budgets["r"].spent == pytest.approx(0.15)
    assert sum("declared free, but" in r.getMessage() for r in caplog.records) == 1


def test_a_free_model_billed_in_one_role_is_under_the_cap_of_the_others():   # guard
    router, fake, _ = _free_router([Response("x", OK, reported_cost=0.05), ok()])
    router.budgets["s"].add(0.2)                             # the cap of s is passed already
    assert run(router.complete("s", MSG)).text == "x"        # free so far: not refused, and it reports a cost
    with pytest.raises(BudgetExhausted):
        run(router.complete("s", MSG))
    assert run(router.complete("r", MSG)).text == "fine"     # r has room


def test_a_free_model_billed_in_a_role_is_refused_by_the_full_cap_of_another():   # guard
    router, _, _ = _free_router([Response("x", OK, reported_cost=0.05), ok()])
    router.budgets["s"].add(0.2)
    run(router.complete("r", MSG))
    with pytest.raises(BudgetExhausted):
        run(router.complete("s", MSG))


@pytest.mark.parametrize("reported", [0.0, None, -1.0, float("nan")])
def test_a_free_model_that_reports_no_cost_is_never_refused(reported):
    router, fake, _ = _free_router([Response("x", OK, reported_cost=reported)])
    router.budgets["r"].add(0.2)                             # past the cap
    assert _until_refused(router) == 100 and router.budgets["r"].spent == pytest.approx(0.2)


def test_the_prices_written_for_a_free_model_count_once_it_is_billed():   # guard
    router, _, _ = _free_router([Response("x", OK, reported_cost=0.01), ok()], input_per_m=1.0, output_per_m=10.0)
    assert run(router.complete("r", MSG)).request_cost == pytest.approx(0.01)
    assert run(router.complete("r", MSG)).request_cost == pytest.approx(0.002)


def test_a_retry_after_the_first_cost_asks_the_cap():        # guard
    thinking = Response("", Usage(input=1, reasoning=5), finish="length", reported_cost=0.2)
    router, fake, _ = _free_router([thinking], max_output_tokens=10, output_ceiling=20)
    with pytest.raises(BudgetExhausted):
        run(router.complete("r", MSG))
    assert len(fake.calls) == 1


def test_calls_that_wait_for_a_key_ask_the_cap_when_the_model_is_billed_meanwhile():   # guard
    router, fake, clock = _free_router([Delay(0.001, Response("x", OK, reported_cost=0.2))], rpm=1)
    pool = router.pools["p-a"]
    pool.max_wait = 1000

    async def sleep(seconds):
        await asyncio.sleep(0.01)
        clock.advance(seconds)
    pool._sleep = sleep

    async def go():
        return await asyncio.gather(*(router.complete("r", MSG) for _ in range(5)), return_exceptions=True)
    got = run(go())
    assert len(fake.calls) == 1 and sum(isinstance(g, BudgetExhausted) for g in got) == 4
    assert router.budgets["r"].reserved == 0
    assert pool.credentials[0].requests_minute.wait_for(1) == 0   # the calls not sent gave their room back


def test_prices_of_zero_without_free_do_not_pass_a_full_cap():   # guard: only `free` is let through
    router, fake, _ = make_router({"a": [Response("x", OK, reported_cost=2.0)]}, chain=("a",))
    router.models["a"] = ModelSpec("a", "p-a", "m")
    run(router.complete("r", MSG))
    with pytest.raises(BudgetExhausted):
        run(router.complete("r", MSG))


def test_a_free_spec_is_priced_at_zero_by_hand_too():
    spec = ModelSpec("m", "p", "m", input_per_m=1.0, output_per_m=10.0, free=True)
    assert price(spec, OK) == 0 and worst_case(spec, MSG, 100) == 0
    with pytest.raises(ValueError, match="free"):
        ModelSpec("m", "p", "m", free="yes")


# --- what a reply says ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [None, "The first step is to"])
def test_a_reply_stopped_by_the_content_filter_is_a_refusal(text):
    usage = {"prompt_tokens": 10, "completion_tokens": 5}
    router, _, _ = make_router({"b": [ok("B")]}, threshold=1)
    router.transports["p-a"] = openai(openai_reply(text, "content_filter", usage))
    result = run(router.complete("r", MSG))
    assert outcomes(result) == [("a", "refused"), ("b", "ok")]
    assert result.attempts[0].cost > 0 and router.breaker.snapshot() == {}


def test_a_generation_that_broke_off_is_a_failure_and_is_charged():
    usage = {"prompt_tokens": 1000, "completion_tokens": 100}
    router, _, _ = make_router({"b": [ok("B")]})
    router.transports["p-a"] = openai(openai_reply("The three causes are: fir", "error", usage))
    result = run(router.complete("r", MSG))
    assert outcomes(result) == [("a", "error"), ("b", "ok")] and result.text == "B"
    assert result.attempts[0].cost == pytest.approx(0.002)
    assert router.breaker.snapshot()["a"]["failures"] == 1


def test_an_anthropic_text_cut_by_the_context_window_is_cut_short():
    reply = NS(content=[NS(type="text", text="The answer is")], stop_reason="model_context_window_exceeded",
               usage={"input_tokens": 10, "output_tokens": 5})
    router, _, _ = make_router({"b": [ok("B")]})
    router.transports["p-a"] = anthropic(reply)
    assert outcomes(run(router.complete("r", MSG))) == [("a", "truncated"), ("b", "ok")]


def test_an_empty_reply_cut_by_the_context_window_gets_no_retry_with_more_room():   # guard
    reply = NS(content=[], stop_reason="model_context_window_exceeded",
               usage={"input_tokens": 1000, "output_tokens": 100})
    router, _, _ = make_router({"b": [ok("B")]}, cap=0.1, a={"max_output_tokens": 1000, "output_ceiling": 50000})
    router.transports["p-a"] = anthropic(reply)
    assert outcomes(run(router.complete("r", MSG))) == [("a", "empty"), ("b", "ok")]


# --- usage ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("number", ["1000.0", "1e3", 1000.0, Decimal("1000.0"), "1000", 1000])
def test_a_count_is_read_however_it_is_written(number):
    usage = run(openai(openai_reply(usage={"prompt_tokens": number, "completion_tokens": "100.0"}))(
        SPEC, "key", MSG, 10)).usage
    assert usage == Usage(input=1000, output=100)
    reply = NS(content=[], stop_reason="end_turn", usage={"input_tokens": number, "output_tokens": "100.0"})
    assert run(anthropic(reply)(SPEC, "key", MSG, 10)).usage == Usage(input=1000, output=100)


@pytest.mark.parametrize("other", [{"cost": 0.25}, {"total_time": 0.41}, {"prompt_tokens": "n/a", "queue": "0.2"},
                                   {"prompt_tokens_details": {"cached_tokens": 50}}, {"completion_tokens": "nan"}])
def test_a_usage_block_with_numbers_but_no_count_is_no_usage(other, caplog):
    router, _, _ = make_router({}, chain=("a",))
    router.transports["p-a"] = openai(openai_reply(usage={"prompt_tokens": None, "completion_tokens": None, **other}))
    with caplog.at_level("WARNING", logger="llm_router"):
        result = run(router.complete("r", MSG))
    assert result.request_cost == 0 and any("without usage" in r.getMessage() for r in caplog.records)


def test_a_reported_cost_without_counts_is_still_taken():    # guard
    t = openai(openai_reply(usage={"prompt_tokens": None, "cost": 0.25}), use_reported_cost=True)
    reply = run(t(SPEC, "key", MSG, 10))
    assert (reply.usage, reply.reported_cost) == (None, 0.25)


@pytest.mark.parametrize("completion, reasoning, total, visible, thought", [
    (100, 300, 1400, 100, 300),    # thinking beside the completion: 1000 + 100 + 300
    (400, 300, 1400, 100, 300),    # thinking inside it, as OpenAI counts
    (400, 300, None, 100, 300),    # no total: inside
    (100, 0, 1400, 100, 300),      # thinking only in the total
    (100, 100, 1400, 100, 300),    # more beside than the number given: all of it is billed
    (400, 300, 1500, 200, 300),    # partly beside: the counts add up to the total, 1000 + 200 + 300
])
def test_the_total_says_where_the_thinking_was_counted(completion, reasoning, total, visible, thought):
    usage = usage_from_openai({"prompt_tokens": 1000, "completion_tokens": completion, "total_tokens": total,
                               "completion_tokens_details": {"reasoning_tokens": reasoning}})
    assert (usage.input, usage.output, usage.reasoning) == (1000, visible, thought)


@pytest.mark.parametrize("bad", [None, "many", float("nan"), -5])
def test_a_usage_with_a_field_that_is_no_count_does_not_break_the_request(bad, caplog):
    seen = []
    router, _, _ = make_router({"a": [Response("A", Usage(input=bad, output=100))]}, on_attempt=seen.append)
    with caplog.at_level("WARNING", logger="llm_router"):
        result = run(router.complete("r", MSG))
    assert result.text == "A" and result.request_cost == pytest.approx(0.001)
    assert [a.usage for a in seen] == [Usage(input=0, output=100)]
    assert any("no valid count for input" in r.getMessage() for r in caplog.records)


def test_a_reply_used_twice_without_usage_warns_twice(caplog):
    reply = Response("hi", None)
    router, _, _ = make_router({"a": [reply]}, chain=("a",))
    with caplog.at_level("WARNING", logger="llm_router"):
        for _ in range(3):
            run(router.complete("r", MSG))
    assert sum("without usage" in r.getMessage() for r in caplog.records) == 3
    assert reply.usage is None                               # the transport's object is left as it was


# --- keys, limits and the ledger -----------------------------------------------------------------------------

class RateLimited(Exception):
    status_code = 429

    def __init__(self, retry_after):
        self.response = NS(headers={"retry-after": retry_after})


def _rest_after(retry_after):
    router, _, clock = make_router({}, chain=("a",))
    router.transports["p-a"] = openai(error=RateLimited(retry_after))
    with pytest.raises(ChainExhausted):
        run(router.complete("r", MSG))
    return router.pools["p-a"].credentials[0].cooldown_until - clock()


def test_a_retry_after_given_as_a_date_is_followed():
    assert _rest_after(formatdate(time.time() + 600, usegmt=True)) == pytest.approx(600, abs=5)


@pytest.mark.parametrize("text", ["soon", "", formatdate(time.time() - 600, usegmt=True)],
                         ids=["text", "empty", "past date"])
def test_a_retry_after_that_says_nothing_leaves_the_usual_rest(text):   # guard
    assert _rest_after(text) == 30


@pytest.mark.parametrize("name", ["rpm", "tpm", "rpd"])
def test_a_limit_of_zero_is_refused_not_unlimited(name):
    with pytest.raises(ValueError, match=name):
        KeyPool("p", [("k", "s")], **{name: 0})
    shared = {"s": KeyPool("q", [("k", "s")]).credentials[0]}
    with pytest.raises(ValueError, match=name):              # also when the key brings its own limits
        KeyPool("p", [("k", "s")], shared=shared, **{name: 0})


@pytest.mark.parametrize("start", [0.0, 1000.0, 1.7e9])
def test_the_wait_for_a_key_ends_on_a_clock_moved_by_its_own_sleeps(start):
    clock, sleeps = FakeClock(start), []

    async def sleep(seconds):
        sleeps.append(seconds)
        assert len(sleeps) < 500, "acquire() does not end"
        clock.advance(seconds)

    async def go():
        for rpm in (6, 7, 9, 11, 13, 60):
            pool = KeyPool("p", [("k", "s")], rpm=rpm, max_wait=60, clock=clock, sleep=sleep)
            for _ in range(rpm * 3):
                assert await pool.acquire(1) is not None
    run(go())


def test_an_error_text_with_half_a_surrogate_pair_keeps_its_row(tmp_path):
    path = tmp_path / "attempts.jsonl"
    text = "cut \ud83d, byte \udcff, whole \U0001f600"
    router, _, _ = make_router({"a": [TransportError(text, status=400)], "b": [ok("B")]},
                               on_attempt=JsonlLedger(str(path)))
    run(router.complete("r", MSG))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["outcome"] for r in rows] == ["http_error", "ok"] and text in rows[0]["error"]
    assert len(summarize(str(path))) == 2


def test_a_plain_row_is_written_as_before(tmp_path):         # guard: only lone surrogates are escaped
    path = tmp_path / "attempts.jsonl"
    JsonlLedger(str(path))(Attempt("r", "k", "p", "m", "error", error="perch\u00e9 \\ud83d"))
    assert "perch\u00e9" in path.read_text(encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["error"] == "perch\u00e9 \\ud83d"


# --- the loader ----------------------------------------------------------------------------------------------

def _conf(**role):
    return {"providers": {"on": {"api_key_env": "ON", "rpm": 1, "max_wait": 0}, "off": {"api_key_env": "OFF"}},
            "router": {"breaker_threshold": 1},
            "models": {"a": {"provider": "on", "input_per_m": 1.0, "output_per_m": 1.0},
                       "b": {"provider": "off", "input_per_m": 1.0, "output_per_m": 1.0}},
            "roles": {"r": {"chain": ["a"], "budget_usd": 1.0, "window_hours": 1}, "later": {"chain": ["b"], **role}}}


@pytest.mark.parametrize("role, error", [({"budget_usd": -5}, "cap"), ({}, "budget_usd"),
                                         ({"budget_usd": 1.0, "window_hours": -1}, "window")])
def test_a_role_without_keys_has_its_cap_and_window_checked(role, error):
    with pytest.raises(ValueError, match=f"'later'.*{error}"):
        build_router(_conf(**role), env={"ON": "k"})


def test_the_clock_given_to_the_loader_moves_everything():
    clock = FakeClock()
    router = build_router(_conf(budget_usd=1.0), env={"ON": "k"}, clock=clock,
                          transports={"on": FakeTransport({"a": [Response("A", OK, reported_cost=1.0)]})})
    assert run(router.complete("r", MSG)).key == "a"         # the cap is full, the key's one request is gone
    router.breaker.failure("a")
    assert router.breaker.peek("a") is None
    router.pools["on"].cooldown(router.pools["on"].credentials[0], 1800)
    clock.advance(3600)
    assert router.breaker.peek("a") == "probe"
    assert router.budgets["r"].spent == 0
    assert run(router.complete("r", MSG)).key == "a"         # and the key has room again


@pytest.mark.parametrize("url", ["https://gateway.example.invalid", None])
def test_the_anthropic_client_gets_the_base_url_of_the_file(url, monkeypatch):
    made = []

    class AsyncAnthropic:
        def __init__(self, **kw):
            made.append(kw)

            async def create(**_):
                return NS(content=[NS(type="text", text="hi")], stop_reason="end_turn",
                          usage={"input_tokens": 1, "output_tokens": 1})
            self.messages = NS(create=create)
    monkeypatch.setitem(sys.modules, "anthropic", NS(AsyncAnthropic=AsyncAnthropic))
    conf = _conf(budget_usd=1.0)
    conf["providers"]["on"]["transport"] = "anthropic"
    if url:
        conf["providers"]["on"]["base_url"] = url
    run(build_router(conf, env={"ON": "gateway-key"}).complete("r", MSG))
    expected = {"api_key": "gateway-key", "max_retries": 0}
    assert made == [{**expected, "base_url": url} if url else expected]


@pytest.mark.parametrize("url, warned", [("https://gw.example.invalid/v1/", True),
                                         ("https://gw.example.invalid", False)])
def test_an_anthropic_base_url_that_ends_in_v1_is_reported(url, warned):
    conf = _conf(budget_usd=1.0)
    conf["providers"]["on"].update(transport="anthropic", base_url=url)
    assert any("/v1/v1" in w for w in build_router(conf, env={"ON": "k"}).warnings) is warned
