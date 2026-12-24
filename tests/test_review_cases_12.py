"""A key rests only for the model that is down, and three branches of the walk that no test tried. Each test fails on
the tree that was given, but the ones marked guard: those fail on a fault put into it on purpose, said in each."""
import asyncio

import pytest

from helpers import FakeClock, ok, run
from test_review_cases_7 import MSG, called
from test_review_cases_10 import during_the_wait, resting, two_roles

from llm_router import (ChainExhausted, CircuitBreaker, FakeTransport, KeyPool, ModelSpec, Response, RoleBudget, Router,
                        TransportError, Usage)
from llm_router.limits import NO_PROBE

FAILS = TransportError("down", status=500)
THOUGHT = Response("", Usage(input=10, reasoning=100), finish="length")


def key_of(router, provider="p", index=0):
    return router.pools[provider].credentials[index]


def rests_for(router, clock, model, provider="p", index=0):
    """Whether the key rests for `model` only (the tree that was given had no such rest)."""
    return getattr(key_of(router, provider, index), "model_cooldowns", {}).get(model, 0.0) > clock()


# --- a key rests for the model that is down, and only for it ---------------------------------------------------

@pytest.mark.parametrize("retry_after, rest", [(None, 10.0), (30, 30.0), (0, 0.0), (float("nan"), 10.0)])
def test_a_model_called_while_open_rests_the_key_for_itself_only(retry_after, rest):
    """Every model of `broken` is open, so `down` is tried anyway: its 5xx rests the key for `down` only, for as long as
    it would have rested for everybody. `good` uses it at once; `down` is not called with it until the rest is over."""
    router, fake, clock = two_roles({"down": [TransportError("down", status=503, retry_after=retry_after)],
                                     "good": [ok()]})
    router.breaker.failure("down")
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == ["down"] and not resting(router, clock)
    assert key_of(router).model_cooldowns == {"down": clock() + rest}
    assert run(router.complete("sound", MSG)).key == "good"
    if rest:
        clock.advance(rest - 1)
        with pytest.raises(ChainExhausted) as e:
            run(router.complete("broken", MSG))
        assert called(fake) == ["down", "good"] and [a.outcome for a in e.value.attempts] == ["no_capacity"]
    clock.advance(1)
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake)[-1] == "down" and len(called(fake)) == 3


def test_the_trial_that_fails_rests_the_key_for_its_model_with_the_retry_after():
    router, fake, clock = two_roles({"down": [TransportError("down", status=502, retry_after=120)], "good": [ok()]})
    router.breaker.failure("down")
    clock.advance(60)
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert not resting(router, clock) and key_of(router).model_cooldowns == {"down": clock() + 120}
    assert run(router.complete("sound", MSG)).key == "good"
    clock.advance(60)                             # the trial is due again, and the key still rests for `down`
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == ["down", "good"] and router.breaker.probe_id("down") is None


def test_the_model_that_is_down_takes_another_key_of_the_pool():
    """Two keys: each 5xx rests the one it was sent on, for `down` only. With none left, `down` is passed over; `good`
    has both meanwhile."""
    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    router.pools["p"] = pool = KeyPool("p", [("k1", "s1"), ("k2", "s2")], max_wait=0, clock=clock)
    router.breaker.failure("down")
    for _ in range(2):
        with pytest.raises(ChainExhausted):
            run(router.complete("broken", MSG))
    assert called(fake) == ["down", "down"]
    assert [c.model_cooldowns for c in pool.credentials] == [{"down": clock() + 10}] * 2
    with pytest.raises(ChainExhausted) as e:
        run(router.complete("broken", MSG))
    assert called(fake) == ["down", "down"] and e.value.attempts[0].outcome == "no_capacity"
    assert run(router.complete("sound", MSG)).key == run(router.complete("sound", MSG)).key == "good"


def test_a_key_that_rests_for_the_model_is_not_waited_for_and_gives_it_no_room():
    """`down` has one key, which rests for it, and the pool may wait: `acquire` gives up at once, and takes nothing from
    the key, whose one request of the minute is left to `good`."""
    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    router.pools["p"] = pool = KeyPool("p", [("k", "s")], rpm=1, max_wait=3600, clock=clock, sleep=clock.sleep)
    router.breaker.failure("down")
    pool.cooldown_for_model(pool.credentials[0], "down", 30)
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == [] and clock() == 1000.0
    assert run(router.complete("sound", MSG)).key == "good"


def test_a_key_shared_between_pools_rests_for_the_model_in_both():
    """`down` (provider `p`) and `good` (provider `q`) have the same key, one credential in two pools."""
    clock = FakeClock()
    shared = {}
    models = {"down": ModelSpec("down", "p", "m-down", input_per_m=1.0, output_per_m=1.0),
              "good": ModelSpec("good", "q", "m-good", input_per_m=1.0, output_per_m=1.0)}
    pools = {p: KeyPool(p, [("k", "same")], max_wait=0, clock=clock, shared=shared) for p in "pq"}
    fake = FakeTransport({"down": [FAILS], "good": [ok()]})
    router = Router(models=models, chains={"broken": ["down"], "sound": ["good"]},
                    budgets={r: RoleBudget(1.0, clock=clock) for r in ("broken", "sound")}, pools=pools,
                    transports={"p": fake, "q": fake}, breaker=CircuitBreaker(1, 60, clock=clock), clock=clock)
    router.breaker.failure("down")
    for _ in range(2):
        with pytest.raises(ChainExhausted):
            run(router.complete("broken", MSG))
    assert run(router.complete("sound", MSG)).key == "good"
    assert called(fake) == ["down", "good"] and pools["q"].credentials[0].model_cooldowns == {"down": clock() + 10}


def test_a_pool_whose_acquire_has_one_argument_still_passes_the_key_over():
    """A subclass of the user's, with the signature `acquire(tokens)` of 2.1.2, still knows whom the key is for."""
    seen = []

    class Counting(KeyPool):
        async def acquire(self, tokens):
            seen.append(tokens)
            return await super().acquire(tokens)

    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    router.pools["p"] = Counting("p", [("k", "s")], max_wait=0, clock=clock)
    router.breaker.failure("down")
    for _ in range(2):
        with pytest.raises(ChainExhausted):
            run(router.complete("broken", MSG))
    assert run(router.complete("sound", MSG)).key == "good"
    assert called(fake) == ["down", "good"] and len(seen) == 3


def test_a_retry_with_more_room_is_not_dropped_by_a_rest_for_its_model():
    """The first try thinks through its room and is paid; while the retry waits for its key, another request rests the
    key for `down`. The retry goes ahead: it is not dropped for a rest of that kind."""
    router, fake, clock = two_roles({"down": [THOUGHT, ok("D")], "good": [ok()]},
                                    down=dict(max_output_tokens=100, output_ceiling=400))
    waits = []

    def second_wait_rests():
        waits.append(1)
        if len(waits) == 2:
            router.pools["p"].cooldown_for_model(key_of(router), "down", 30)
    during_the_wait(router, "p", second_wait_rests)
    assert run(router.complete("broken", MSG)).key == "down"
    assert fake.calls == [("down", 100), ("down", 400)]


def test_a_rest_for_a_model_ends_with_the_acquire_that_set_who_asks():
    # guard: who asks is set only around the router's own acquire; a call of the user's asks for nobody (a fault that
    # leaves it set would hand out, or refuse, keys by the last model a request asked for)
    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    router.breaker.failure("down")
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert run(router.pools["p"].acquire(1)) is key_of(router)

    async def inside():   # in the same task as a request that has ended
        with pytest.raises(ChainExhausted):
            await router.complete("broken", MSG)
        return await router.pools["p"].acquire(1)
    assert run(inside()) is key_of(router)


def test_a_trial_held_after_a_late_success_closed_the_breaker_rests_the_key_for_everybody():
    # guard: the request holds the trial of `down`, and a late success closes the breaker while it waits for the key:
    # the call leaves with the breaker closed. A fault that takes the trial for an open model rests the key for `down`
    # only
    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    router.breaker.failure("down")
    clock.advance(60)
    during_the_wait(router, "p", lambda: router.breaker.success("down", NO_PROBE))
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == ["down"] and resting(router, clock) and not rests_for(router, clock, "down")


def test_a_pool_without_a_rest_for_one_model_rests_the_key_for_everybody():
    """A pool of the user's, built before 2.1.3, has `cooldown(cred, seconds)` only: the request does not break, and the
    key rests for everybody, as it would without a model in service (the tree that was given left it alone)."""
    class Old(KeyPool):
        def cooldown(self, cred, seconds):
            super().cooldown(cred, seconds)
        cooldown_for_model = None

    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    router.pools["p"] = Old("p", [("k", "s")], max_wait=0, clock=clock)
    router.breaker.failure("down")
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == ["down"] and resting(router, clock)


def test_a_429_of_a_model_called_while_open_still_rests_the_key_for_everybody():
    # guard: the rest for one model is for a 5xx only
    router, fake, clock = two_roles({"down": [TransportError("busy", status=429, retry_after=5)], "good": [ok()]})
    router.breaker.failure("down")
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert resting(router, clock) and not rests_for(router, clock, "down")


# --- a trial of an earlier opening, held by a request that cannot skip the model (old_trial_sent_or_forced) ----

def _old_trial_held(branch, later):
    """`down` and `good`, of role `sound`, share the key of `p`; threshold 1, cooldown 60. The request holds a trial of
    `down` and cannot skip it: its retry with more room is due (`sent`), or every model was open when it started
    (`forced`, with `x` of provider `px` before it). While it waits for the key of `down`, a late success closes the
    breaker and a late failure opens it again; `later` seconds pass after that."""
    if branch == "sent":
        router, fake, clock = two_roles({"down": [THOUGHT, FAILS], "good": [ok()]},
                                        down=dict(max_output_tokens=100, output_ceiling=400))
        router.breaker.failure("down")
        clock.advance(60)
        when = 2
    else:
        router, fake, clock = two_roles({"down": [FAILS], "x": [TransportError("x", status=400)], "good": [ok()]},
                                        broken=("x", "down"))
        router.pools["p-x"].credentials[0].requests_minute = None
        router.breaker.failure("down")
        clock.advance(30)
        router.breaker.failure("x")
        during_the_wait(router, "p-x", lambda: clock.advance(30))   # the trial of `down` is due at its turn
        when = 1
    waits = []

    def reopen():
        waits.append(1)
        if len(waits) == when:
            clock.advance(1)
            router.breaker.success("down", NO_PROBE)
            router.breaker.failure("down", NO_PROBE)
            clock.advance(later)
    during_the_wait(router, "p", reopen)
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    return router, fake, clock


@pytest.mark.parametrize("branch", ["sent", "forced"])
def test_an_old_trial_that_cannot_be_skipped_is_sent_as_an_open_model(branch):
    """Inside the new cooldown the model is called as an open one, not as its trial: no trial is left out, the key
    rests for `down` only (2.1.3: it was left alone), and the new cooldown ends when it should."""
    router, fake, clock = _old_trial_held(branch, later=0)
    assert called(fake)[-1] == "down" and router.breaker.probe_id("down") is None
    assert rests_for(router, clock, "down") and not resting(router, clock)
    opened = clock()   # the late failure opened it again, and the clock has not moved since
    clock.t = opened + 59
    assert router.breaker.peek("down") is None
    clock.t = opened + 60
    assert router.breaker.peek("down") == "probe"


@pytest.mark.parametrize("branch", ["sent", "forced"])
def test_an_old_trial_that_cannot_be_skipped_gives_way_to_the_trial_of_this_opening(branch):
    """The new cooldown is over when the key is there: the call is the trial of this opening, its failure opens the
    breaker for a whole cooldown, and the key rests for `down` only (2.1.3: it rested for everybody)."""
    router, fake, clock = _old_trial_held(branch, later=60)
    assert called(fake)[-1] == "down" and router.breaker.probe_id("down") is None
    assert router.breaker.peek("down") is None
    assert rests_for(router, clock, "down") and not resting(router, clock)
    clock.advance(59)
    assert router.breaker.peek("down") is None
    clock.advance(1)
    assert router.breaker.peek("down") == "probe"


# --- whether the model was open is read when the call leaves (open_is_read_when_the_call_leaves) ---------------

def _breaker_moves_in_flight(open_when_it_leaves):
    """`down` fails with a 500; while its call is in flight a late verdict of another request moves its breaker."""
    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    seen = {}

    async def transport(spec, secret, messages, room):
        if spec.key == "good":
            return ok()
        seen["leaves"] = router.breaker.peek("down")
        clock.advance(2)
        if open_when_it_leaves:
            router.breaker.success("down", NO_PROBE)
        else:
            router.breaker.failure("down", NO_PROBE)
        seen["fails"] = router.breaker.peek("down")
        raise FAILS
    router.transports["p"] = transport
    if open_when_it_leaves:
        router.breaker.failure("down")
        clock.advance(5)
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    return router, clock, seen


def test_a_model_in_service_when_its_call_leaves_rests_the_key_for_everybody():
    # guard: a fault that reads the breaker when the 5xx comes back sees it open, and rests the key for `down` only
    router, clock, seen = _breaker_moves_in_flight(False)
    assert seen == {"leaves": "closed", "fails": None}
    assert resting(router, clock) and not rests_for(router, clock, "down")


def test_a_model_open_when_its_call_leaves_rests_the_key_for_itself_only():
    """A fault that reads the breaker when the 5xx comes back sees it closed, and rests the key for everybody."""
    router, clock, seen = _breaker_moves_in_flight(True)
    assert seen == {"leaves": None, "fails": "closed"}
    assert rests_for(router, clock, "down") and not resting(router, clock)


# --- a trial given in the same instant the breaker opened again (same_instant) ---------------------------------

def test_a_trial_given_in_the_instant_the_breaker_opens_again_is_no_leave_to_call():
    # guard: the trial of `down` is given at 1060; while the request waits for its key, with the clock still, a late
    # success closes the breaker and a late failure opens it again at 1060. A fault that takes a trial given in the
    # same instant as one of this opening (`>=` for `>` in is_current) calls `down` inside the new cooldown
    router, fake, clock = two_roles({"down": [ok("D")], "b": [ok("B")]}, broken=("down", "b"))
    router.breaker.failure("down")
    clock.advance(60)

    def reopen_now():
        router.breaker.success("down", NO_PROBE)
        router.breaker.failure("down", NO_PROBE)
    during_the_wait(router, "p", reopen_now)
    assert run(router.complete("broken", MSG)).key == "b" and called(fake) == ["b"]
    assert router.breaker.probe_id("down") is None and router.breaker.peek("down") is None


def test_the_one_who_asks_is_kept_apart_between_requests_at_once():
    """Requests at once each ask for their own model: `down` does not get the key that rests for it, and `good`, asking
    at the same time, is not refused it."""
    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    router.breaker.failure("down")
    key_of(router).model_cooldowns["down"] = clock() + 30

    async def both():
        return await asyncio.gather(router.complete("broken", MSG), router.complete("sound", MSG),
                                    return_exceptions=True)
    lost, answered = run(both())
    assert isinstance(lost, ChainExhausted) and answered.key == "good" and called(fake) == ["good"]
