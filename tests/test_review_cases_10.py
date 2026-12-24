"""The two defects of the walk left open in 2.1.2: a model called while its breaker is open rested a key that a model in
service uses too, and a trial of an earlier opening was a leave to call. Each test fails on 2.1.2, but the ones marked
guard."""
import pytest

from helpers import FakeClock, ok, run
from test_review_cases_7 import DOWN, MSG, called

from llm_router import (ChainExhausted, CircuitBreaker, FakeTransport, KeyPool, ModelSpec, Response, RoleBudget, Router,
                        TransportError, Usage)
from llm_router.limits import NO_PROBE

SHARED = ("down", "good")   # the models on the one key of provider `p`


def two_roles(script, broken=("down",), sound=("good",), **spec_overrides):
    """Role `broken` and role `sound`. The models in SHARED use one key; any other has a provider and a key of its own,
    with no request left (`busy`) or free."""
    clock = FakeClock()
    models = {k: ModelSpec(k, "p" if k in SHARED else f"p-{k}", f"m-{k}", input_per_m=1.0, output_per_m=10.0,
                           **spec_overrides.get(k, {})) for k in {*broken, *sound}}
    pools = {m.provider: KeyPool(m.provider, [("k", "s-" + m.provider)], rpm=1, max_wait=0, clock=clock)
             for m in models.values()}
    if "busy" in models:
        pools["p-busy"].credentials[0].take(1)
    fake = FakeTransport(script)
    router = Router(models=models, chains={"broken": list(broken), "sound": list(sound)},
                    budgets={role: RoleBudget(1.0, 3600.0, clock=clock) for role in ("broken", "sound")},
                    pools=pools, transports={m.provider: fake for m in models.values()},
                    breaker=CircuitBreaker(1, 60, clock=clock), clock=clock)
    pools["p"].credentials[0].requests_minute = None   # the shared key has no rate limit: only a rest stops it
    return router, fake, clock


def resting(router, clock):
    return router.pools["p"].credentials[0].cooldown_until > clock()


def during_the_wait(router, provider, then):
    """Run `then` while the request waits for a key of `provider`, each time it does."""
    acquire = router.pools[provider].acquire

    async def wait(tokens):
        then()
        return await acquire(tokens)
    router.pools[provider].acquire = wait


# --- a model called while its breaker is open ----------------------------------------------------------------

@pytest.mark.parametrize("status, neighbour, rests", [
    (500, "in service", False), (503, "in service", False),
    (429, "in service", True), (500, "open", True), (500, "none", True)])   # the last three: guards
def test_a_model_open_in_a_request_of_its_own_spares_a_key_a_model_in_service_uses(status, neighbour, rests):
    """Case 1: every model of `broken` is open, so it is tried anyway."""
    router, fake, clock = two_roles({"down": [TransportError("down", status=status)], "good": [ok()]})
    router.breaker.failure("down")
    if neighbour == "open":
        router.breaker.failure("good")
    if neighbour == "none":
        del router.models["good"]
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == ["down"] and resting(router, clock) is rests
    for _ in range(5 * (not rests)):   # the rounds of case 1, inside the cooldown
        clock.advance(10)
        with pytest.raises(ChainExhausted):
            run(router.complete("broken", MSG))
        assert run(router.complete("sound", MSG)).key == "good"


def test_a_model_in_service_that_fails_rests_a_key_another_one_in_service_uses():
    # guard: the first round of case 1, where `down` is not open yet. A 5xx of a model in service rests its key
    router, fake, clock = two_roles({"down": [TransportError("down", status=500)], "good": [ok()]})
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == ["down"] and resting(router, clock)


def test_the_trial_rests_the_key_for_its_model_only():
    """After its cooldown the model is called as its trial. A 5xx of the trial rests the key for that model only (2.1.3;
    this test said the opposite before): `good` uses it at once, and the breaker opens again."""
    router, fake, clock = two_roles({"down": [TransportError("down", status=500)], "good": [ok()]})
    router.breaker.failure("down")
    clock.advance(60)
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == ["down"] and not resting(router, clock) and router.breaker.peek("down") is None
    assert router.pools["p"].credentials[0].model_cooldowns == {"down": clock() + 10}
    assert run(router.complete("sound", MSG)).key == "good"


def test_a_model_put_off_and_tried_after_all_spares_the_key():
    """`down` is in service at its turn and opens while the request waits for its key; `busy` has no key, so `down` is
    tried after all, open."""
    router, fake, clock = two_roles({"down": [TransportError("down", status=500)], "good": [ok()]},
                                    broken=("down", "busy"))
    during_the_wait(router, "p", lambda: router.breaker.failure("down"))
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == ["down"] and not resting(router, clock)


def test_a_retry_with_more_room_sent_while_open_spares_the_key():
    """The first try of `down` thinks through all its room; the breaker opens before the retry has its key. The retry
    goes ahead, paid already, while the breaker is open."""
    thought = Response("", Usage(input=10, reasoning=100), finish="length")
    router, fake, clock = two_roles({"down": [thought, TransportError("down", status=500)], "good": [ok()]},
                                    down=dict(max_output_tokens=100, output_ceiling=400))
    waits = []

    def second_wait_opens():
        waits.append(1)
        if len(waits) == 2:
            router.breaker.failure("down")
    during_the_wait(router, "p", second_wait_opens)
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert fake.calls == [("down", 100), ("down", 400)] and not resting(router, clock)


def test_a_model_open_at_its_turn_and_closed_at_the_call_rests_the_key():
    """`down` is open at its turn and tried after all, because `busy` has no key; a late success closes it while the
    request waits for its key: when it is called, it is in service."""
    router, fake, clock = two_roles({"down": [TransportError("down", status=500)], "good": [ok()]},
                                    broken=("down", "busy"))
    router.breaker.failure("down")
    during_the_wait(router, "p", lambda: router.breaker.success("down"))
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == ["down"] and resting(router, clock)


# --- a trial of an earlier opening ---------------------------------------------------------------------------

def _trial_then_reopened(router, clock, later=0.0):
    """While the request that holds the trial of `down` waits for its key the first time, a late success closes the
    breaker and a late failure, a second after, opens it again; `later` seconds pass after that."""
    waits = []

    def reopen():
        waits.append(1)
        if len(waits) > 1:
            return
        clock.advance(1)
        router.breaker.success("down", NO_PROBE)
        router.breaker.failure("down", NO_PROBE)
        clock.advance(later)
    router.breaker.failure("down")
    clock.advance(60)
    during_the_wait(router, "p", reopen)
    return clock() + 1   # when it opens again


def test_a_trial_of_an_earlier_opening_is_no_leave_to_call():
    """Case 2: the request skips the model, gives the old trial back, and the new cooldown runs whole."""
    router, fake, clock = two_roles({"down": [ok("D")], "b": [ok("B")]}, broken=("down", "b"))
    opened = _trial_then_reopened(router, clock)
    result = run(router.complete("broken", MSG))
    assert result.key == "b" and called(fake) == ["b"]
    assert router.breaker.probe_id("down") is None
    clock.t = opened + 59
    assert router.breaker.peek("down") is None
    clock.t = opened + 60
    assert router.breaker.peek("down") == "probe"


def test_a_trial_of_an_earlier_opening_gives_way_to_the_trial_of_this_one():
    """The new cooldown ends during the wait: the request takes the new trial, and its failure opens the breaker again
    for a whole cooldown."""
    router, fake, clock = two_roles({"down": [DOWN], "b": [ok("B")]}, broken=("down", "b"))
    _trial_then_reopened(router, clock, later=60)
    result = run(router.complete("broken", MSG))
    assert result.key == "b" and called(fake) == ["down", "b"]
    failed = clock()
    assert router.breaker.probe_id("down") is None
    clock.t = failed + 59
    assert router.breaker.peek("down") is None
    clock.t = failed + 60
    assert router.breaker.peek("down") == "probe"


def test_a_trial_of_an_earlier_opening_tried_after_all_is_no_trial():
    """`b` is open too, so `down`, put off, is tried after all: not as its trial. Its 5xx moves neither the end of the
    cooldown nor the key that `good`, of role `sound`, uses."""
    router, fake, clock = two_roles({"down": [TransportError("down", status=500)], "b": [ok("B")], "good": [ok()]},
                                    broken=("down", "b"))
    opened = _trial_then_reopened(router, clock)
    router.breaker.failure("b")
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert called(fake) == ["down"] and not resting(router, clock)
    assert router.breaker.probe_id("down") is None
    clock.t = opened + 60
    assert router.breaker.peek("down") == "probe"


def test_a_trial_of_this_opening_held_over_the_wait_is_still_a_leave():
    # guard: the trial is the request's own, so the breaker reads None for it; it is not read again
    router, fake, clock = two_roles({"down": [ok("D")], "b": [ok("B")]}, broken=("down", "b"))
    router.breaker.failure("down")
    clock.advance(60)
    during_the_wait(router, "p", lambda: clock.advance(5))
    assert run(router.complete("broken", MSG)).key == "down"
    assert router.breaker.snapshot() == {} and router.breaker.probe_id("down") is None


def test_the_breaker_tells_a_trial_of_this_opening():
    clock = FakeClock()
    breaker = CircuitBreaker(1, 60, clock=clock)
    breaker.failure("m")
    clock.advance(60)
    breaker.admit("m", until_done=True)
    trial = breaker.probe_id("m")
    assert breaker.is_current("m", trial) and not breaker.is_current("m", trial + 1)
    assert not breaker.is_current("m", NO_PROBE) and not breaker.is_current("n", trial)
    clock.advance(1)
    breaker.success("m", NO_PROBE)              # a late success: closed, and the trial still held
    assert breaker.is_current("m", trial)
    breaker.failure("m", NO_PROBE)              # a late failure: open again, after the trial was given
    assert not breaker.is_current("m", trial)
    clock.advance(60)
    breaker.failure("m", trial)                 # the verdict of the old trial: counted, and no new cooldown
    assert breaker.peek("m") == "probe"
