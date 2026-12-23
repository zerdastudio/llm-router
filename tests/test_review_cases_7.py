"""The defects of the walk along the chain left open in 2.1.1 (D23, D29, D31, D35, and E1). Each test fails on 2.1.1;
what a cure must not break is checked inside the test of that cure."""
import asyncio
import logging

import pytest

from helpers import FakeClock, make_router, ok, run

from llm_router import (BudgetExhausted, ChainExhausted, CircuitBreaker, KeyPool, ModelSpec, Response, TransportError,
                        Usage)
from llm_router.limits import NO_PROBE
from llm_router.pricing import worst_case

MSG = [{"role": "user", "content": "hello"}]
DOWN = TransportError("down", status=400)   # a 400 does not rest the key


def outcomes(attempts):
    return [(a.key, a.outcome) for a in attempts]


def called(fake):
    return [key for key, _ in fake.calls]


def no_key(router, *keys):
    """The one key of these models has no request left, and the pool does not wait."""
    for key in keys:
        pool = router.pools[f"p-{key}"] = KeyPool(f"p-{key}", [("k", "s")], rpm=1, max_wait=0, clock=FakeClock())
        pool.credentials[0].take(1)


# --- D23: a late failure and the cooldown --------------------------------------------------------------------

def _open_at_zero(threshold=1):
    clock = FakeClock()
    breaker = CircuitBreaker(threshold, 60, clock=clock)
    for _ in range(threshold):
        breaker.failure("m", NO_PROBE)
    return breaker, clock


@pytest.mark.parametrize("late", [59, 60, 200])
def test_a_late_failure_does_not_move_the_end_of_the_cooldown(late):
    breaker, clock = _open_at_zero(threshold=3)
    clock.advance(late)
    breaker.failure("m", NO_PROBE)                          # of a call sent before the breaker opened
    clock.advance(max(60 - late, 0))
    assert breaker.admit("m", until_done=True) == "probe"
    breaker.failure("m", breaker.probe_id("m"))             # the trial fails: open again, for a whole cooldown
    clock.advance(59)
    assert breaker.peek("m") is None
    clock.advance(1)
    assert breaker.peek("m") == "probe"


def test_a_late_failure_during_the_trial_leaves_the_trial_and_the_cooldown_alone():
    breaker, clock = _open_at_zero()
    clock.advance(60)
    assert breaker.admit("m", until_done=True) == "probe"
    trial = breaker.probe_id("m")
    clock.advance(5)
    breaker.failure("m", NO_PROBE)
    assert breaker.probe_id("m") == trial and breaker.peek("m") is None
    breaker.done("m", trial)                                # the trial goes back without a verdict: another may try
    assert breaker.peek("m") == "probe"


def test_a_trial_of_an_earlier_opening_is_a_late_failure_too():   # sibling
    breaker, clock = _open_at_zero()
    clock.advance(60)
    assert breaker.admit("m", until_done=True) == "probe"
    old = breaker.probe_id("m")
    breaker.success("m", NO_PROBE)                          # a call sent before is answered: the breaker closes
    clock.advance(10)
    breaker.failure("m", NO_PROBE)                          # and opens again, with the old trial still in flight
    clock.advance(59)
    breaker.failure("m", old)
    clock.advance(1)
    assert breaker.peek("m") == "probe"


def test_a_call_sent_before_the_breaker_opened_fails_late_and_the_trial_comes_on_time():
    async def go():
        router, _, clock = make_router({"b": [ok("B")] * 9})
        gate, sent = asyncio.Event(), []

        async def a(spec, key, messages, room):
            sent.append(clock())
            if len(sent) == 1:
                await gate.wait()
            if len(sent) <= 4:
                raise DOWN
            return ok("A")
        router.transports["p-a"] = a
        slow = asyncio.create_task(router.complete("r", MSG))
        await asyncio.sleep(0)
        for _ in range(3):
            await router.complete("r", MSG)                 # three failures: open for 60 s
        clock.advance(59)
        gate.set()
        await slow
        clock.advance(1)
        return (await router.complete("r", MSG)).key
    assert run(go()) == "a"


def test_a_call_sent_because_every_model_is_open_does_not_move_the_cooldown_either():   # sibling
    router, fake, clock = make_router({"a": [DOWN, DOWN, ok("A")]}, chain=("a",), threshold=1)
    for _ in range(2):                                      # the second, at 30 s, is sent with the breaker open
        with pytest.raises(ChainExhausted):
            run(router.complete("r", MSG))
        clock.advance(30)
    assert router.breaker.peek("a") == "probe"
    assert run(router.complete("r", MSG)).key == "a" and router.breaker.snapshot() == {}


def test_a_call_sent_anyway_after_the_cooldown_ended_is_the_trial():   # what the test above must not bring
    router, fake, clock = make_router({"a": [DOWN]}, chain=("a",), threshold=1)
    router.breaker.failure("a")
    clock.advance(59)
    pool = router.pools["p-a"] = KeyPool("p-a", [("k", "s")], rpm=30, clock=clock, sleep=clock.sleep)
    pool.credentials[0].requests_minute.take(30)            # a wait of 2 s: the cooldown ends meanwhile
    seen = []

    async def a(spec, key, messages, room):
        seen.append((clock(), router.breaker.probe_id("a")))
        raise DOWN
    router.transports["p-a"] = a
    start = clock()
    with pytest.raises(ChainExhausted):
        run(router.complete("r", MSG))
    assert seen == [(start + 2, 1)]
    assert router.breaker.probe_id("a") is None and router.breaker.peek("a") is None   # open again
    clock.advance(59)
    assert router.breaker.peek("a") is None
    clock.advance(1)
    assert router.breaker.peek("a") == "probe"


# --- D29: nothing was called, and the breaker was skipping models --------------------------------------------

@pytest.mark.parametrize("chain", [("a", "m"), ("m", "a")])
def test_the_open_models_are_tried_when_the_one_in_service_has_no_key(chain):
    router, fake, _ = make_router({"m": [ok("M")]}, chain=chain, threshold=1)
    no_key(router, "a")
    router.breaker.failure("m")
    result = run(router.complete("r", MSG))
    assert outcomes(result.attempts) == [("a", "no_capacity"), ("m", "ok")] and called(fake) == ["m"]
    assert router.budgets["r"].reserved == 0


def test_every_open_model_is_tried_in_chain_order_when_nothing_was_called():
    router, fake, _ = make_router({"m": [DOWN], "n": [ok("N")]}, chain=("m", "a", "n"), threshold=1)
    no_key(router, "a")
    router.breaker.failure("m")
    router.breaker.failure("n")
    assert run(router.complete("r", MSG)).key == "n" and called(fake) == ["m", "n"]


def test_the_open_models_stay_skipped_once_one_in_service_was_called():
    router, fake, _ = make_router({"m": [ok("M")], "a": [DOWN]}, chain=("m", "x", "a"), threshold=1)
    no_key(router, "x")
    router.breaker.failure("m")
    with pytest.raises(ChainExhausted):
        run(router.complete("r", MSG))
    assert called(fake) == ["a"]


@pytest.mark.parametrize("opened, seconds", [("", 0), ("m", 0), ("m", 60), ("am", 0)])
def test_the_cap_ends_the_walk_for_the_models_after_it_whatever_their_breaker(opened, seconds):
    # guard: passes on 2.1.1 too. Trying the open ones here would make `m` answer while its breaker is open, and not
    # before it opened nor once its cooldown is over
    router, fake, clock = make_router({"a": [ok("A")], "m": [ok("M")]}, chain=("a", "m"), threshold=1, cap=0.02)
    _dear(router, "a")
    for key in opened:
        router.breaker.failure(key)
    clock.advance(seconds)
    with pytest.raises(BudgetExhausted):
        run(router.complete("r", MSG))
    assert called(fake) == [] and router.budgets["r"].reserved == 0


def test_a_model_on_trial_elsewhere_is_tried_too_and_its_trial_left_alone():
    router, fake, clock = make_router({"m": [DOWN]}, chain=("a", "m"), threshold=1)
    no_key(router, "a")
    router.breaker.failure("m")
    clock.advance(60)
    assert router.breaker.admit("m", until_done=True) == "probe"   # another request holds the trial
    trial = router.breaker.probe_id("m")
    with pytest.raises(ChainExhausted):
        run(router.complete("r", MSG))
    assert called(fake) == ["m"] and router.breaker.probe_id("m") == trial


# --- D31: a reservation filled exactly -----------------------------------------------------------------------

def _priced(usage, cap=10.0, reported=None, **prices):
    router, _, _ = make_router({"a": [Response("A", usage, reported_cost=reported)]}, chain=("a",), cap=cap)
    router.models["a"] = spec = ModelSpec("a", "p-a", "m", **prices)
    return run(router.complete("r", MSG)).attempts[0].over_reserved, worst_case(spec, MSG, spec.max_output_tokens)


def test_a_reservation_filled_exactly_is_not_passed(caplog):
    caplog.set_level(logging.WARNING, "llm_router")
    prices = dict(input_per_m=0.15, output_per_m=0.6)
    for thinking in range(1025):                            # 17 tokens in, as the worst case counts MSG
        over, _ = _priced(Usage(input=17, output=1024 - thinking, reasoning=thinking), **prices)
        assert over is None, thinking
    assert not caplog.records
    over, _ = _priced(Usage(input=18, output=1024), **prices)   # one token more is an excess
    assert over == pytest.approx(0.15e-6) and len(caplog.records) == 1


def test_an_excess_is_said_however_small_the_call():
    tiny = dict(input_per_m=1e-6, output_per_m=1e-6, max_output_tokens=1)
    exact, held = _priced(Usage(input=17, output=1), reported=1.8e-11 * (1 + 4e-16), **tiny)
    assert exact is None and held == pytest.approx(1.8e-11, rel=1e-9)
    over, _ = _priced(Usage(input=18, output=1), **tiny)
    assert over == pytest.approx(1e-12)


# --- D35: an empty answer whose retry cannot be made ---------------------------------------------------------

THOUGHT = Response("", Usage(input=5, reasoning=10), finish="length")


def _thinker(script, room=1000, **kw):
    """Model a spends its room of 10 tokens thinking; its retry asks for `room`."""
    kw.setdefault("threshold", 1)
    return make_router(script, a={"max_output_tokens": 10, "output_ceiling": room}, b={"max_output_tokens": 10}, **kw)


def one_request_a_minute(router, max_wait, sleep=None):
    clock = FakeClock()
    router.pools["p-a"] = KeyPool("p-a", [("k", "s")], rpm=1, max_wait=max_wait, clock=clock,
                                  sleep=sleep or clock.sleep)


def test_an_empty_answer_counts_when_its_retry_finds_no_key():
    router, _, _ = _thinker({"a": [THOUGHT], "b": [ok("B")]}, threshold=3)
    one_request_a_minute(router, max_wait=0)
    result = run(router.complete("r", MSG))
    assert outcomes(result.attempts) == [("a", "retry_more_room"), ("a", "no_capacity"), ("b", "ok")]
    assert router.breaker.snapshot()["a"]["failures"] == 1
    router, fake, _ = _thinker({"a": [THOUGHT, THOUGHT], "b": [ok("B")]}, threshold=3)
    run(router.complete("r", MSG))                          # with a key the retry is made, and is empty too: still one
    assert called(fake) == ["a", "a", "b"]
    assert router.breaker.snapshot()["a"]["failures"] == 1


def test_an_empty_answer_counts_when_its_retry_does_not_fit_the_cap():
    router, fake, _ = _thinker({"a": [THOUGHT]}, cap=0.001)
    with pytest.raises(BudgetExhausted) as refused:
        run(router.complete("r", MSG))
    assert outcomes(refused.value.attempts) == [("a", "retry_more_room")] and len(fake.calls) == 1
    assert router.breaker.snapshot()["a"] == {"failures": 1, "open": True}


def test_an_empty_answer_counts_when_the_cap_ends_the_request_with_a_text_kept():
    router, _, _ = _thinker({"b": [Response("cut", Usage(input=5, output=10), finish="length")], "a": [THOUGHT]},
                            chain=("b", "a"), cap=0.001)
    result = run(router.complete("r", MSG))
    assert (result.key, result.truncated) == ("b", True)
    assert router.breaker.snapshot() == {"a": {"failures": 1, "open": True}}


def test_an_empty_answer_counts_when_the_request_is_cancelled_before_its_retry():   # sibling
    async def go():
        router, _, _ = _thinker({"a": [THOUGHT]})
        waiting = asyncio.Event()

        async def sleep(seconds):
            waiting.set()
            await asyncio.Event().wait()
        one_request_a_minute(router, max_wait=60, sleep=sleep)
        request = asyncio.create_task(router.complete("r", MSG))
        await waiting.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        return router.breaker.snapshot(), router.budgets["r"].reserved
    assert run(go()) == ({"a": {"failures": 1, "open": True}}, 0)


def test_an_empty_answer_counts_when_the_request_is_cancelled_during_its_retry():   # and a first try does not
    async def go(answers):
        router, _, _ = _thinker({})
        calls, waiting = [], asyncio.Event()

        async def a(spec, key, messages, room):
            calls.append(room)
            if len(calls) <= answers:
                return THOUGHT
            waiting.set()
            await asyncio.Event().wait()
        router.transports["p-a"] = a
        request = asyncio.create_task(router.complete("r", MSG))
        await waiting.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        return calls, router.breaker.snapshot(), router.budgets["r"].reserved
    assert run(go(1)) == ([10, 1000], {"a": {"failures": 1, "open": True}}, 0)
    assert run(go(0)) == ([10], {}, 0)


def test_a_trial_answered_empty_opens_the_breaker_again_when_its_retry_cannot_be_made():
    router, _, clock = _thinker({"a": [THOUGHT], "b": [ok("B")]})
    one_request_a_minute(router, max_wait=0)
    router.breaker.failure("a")
    clock.advance(60)
    assert run(router.complete("r", MSG)).key == "b"
    assert router.breaker.probe_id("a") is None and router.breaker.peek("a") is None
    clock.advance(60)
    assert router.breaker.peek("a") == "probe"


# --- E1: the cap stops one of the models tried after all -----------------------------------------------------

def _dear(router, *keys):
    for key in keys:
        router.models[key] = ModelSpec(key, f"p-{key}", "m", input_per_m=1.0, output_per_m=100.0)


def _both_open_during_their_wait(script, chain=("a", "c")):
    """a and c open while the request waits for their keys, and others spend: then a does not fit any more, c does."""
    router, fake, clock = make_router(script, chain=chain, threshold=1, cap=0.15)
    _dear(router, "a")
    for key in "ac":
        async def sleep(seconds, key=key):
            clock.advance(seconds)
            router.breaker.failure(key)
            if key == "c":
                router.budgets["r"].add(0.1)
        router.pools[f"p-{key}"] = KeyPool(f"p-{key}", [("k", "s")], rpm=60, clock=clock, sleep=sleep)
        router.pools[f"p-{key}"].credentials[0].requests_minute.take(60 if key == "a" else 62)   # c waits after a
    return router, fake


def test_the_second_model_put_off_is_tried_when_the_cap_stops_the_first():
    router, fake = _both_open_during_their_wait({"c": [ok("C")]})
    assert run(router.complete("r", MSG)).key == "c" and called(fake) == ["c"]
    assert router.budgets["r"].reserved == 0


def test_when_the_second_model_put_off_fails_the_cap_is_the_reason_given():
    router, fake = _both_open_during_their_wait({"c": [DOWN]})
    with pytest.raises(BudgetExhausted) as refused:
        run(router.complete("r", MSG))
    assert outcomes(refused.value.attempts) == [("c", "http_error")] and called(fake) == ["c"]
    assert refused.value.needed == pytest.approx(0.102417)   # what a asked for


def test_an_open_model_is_tried_when_the_cap_stops_the_one_before_it():   # sibling: skipped on their turn, not put off
    router, fake, _ = make_router({"n": [ok("N")]}, chain=("a", "m", "n"), threshold=1, cap=0.02)
    _dear(router, "m")
    no_key(router, "a")
    router.breaker.failure("m")
    router.breaker.failure("n")
    assert run(router.complete("r", MSG)).key == "n" and called(fake) == ["n"]


def test_an_open_model_that_does_not_fit_is_passed_over_also_after_a_call():
    router, fake, _ = make_router({"n": [DOWN], "p": [ok("P")]}, chain=("a", "m", "n", "o", "p"), threshold=1, cap=0.02)
    _dear(router, "m", "o")
    no_key(router, "a")
    for key in "mnop":
        router.breaker.failure(key)
    assert run(router.complete("r", MSG)).key == "p"        # m does not fit, n is called and fails, o does not fit
    assert called(fake) == ["n", "p"]
