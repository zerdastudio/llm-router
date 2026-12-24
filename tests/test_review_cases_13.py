"""The rest of a key for one model, where no test looked: who is in service, a second look after a wait, a shorter rest,
and a pool of one's own that chooses its keys itself. The last fails without its cure; the others fail on a fault put in
on purpose."""
import pytest

from helpers import ok, run
from test_review_cases_7 import MSG, called
from test_review_cases_10 import resting, two_roles
from test_review_cases_12 import FAILS, key_of

from llm_router import ChainExhausted, KeyPool


def broken(router):
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))


def test_a_model_past_its_cooldown_that_waits_for_its_trial_is_in_service():
    """`good` is open past its cooldown and nobody holds its trial: a 5xx of `down` leaves it the key."""
    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    router.breaker.failure("good")
    run(clock.sleep(61))
    router.breaker.failure("down")
    broken(router)
    assert not resting(router, clock) and key_of(router).model_cooldowns == {"down": clock() + 10}
    assert run(router.complete("sound", MSG)).key == "good"


def test_a_key_that_rests_for_the_model_is_passed_over_after_a_wait_too():
    """`down` waits for room on `k2`; when it looks again, `k1`, which rests for it, is still passed over."""
    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    router.pools["p"] = pool = KeyPool("p", [("k1", "s1"), ("k2", "s2")], rpm=1, max_wait=120, clock=clock,
                                       sleep=clock.sleep)
    k1, k2 = pool.credentials
    k2.take(1)
    pool.cooldown_for_model(k1, "down", 600)
    router.breaker.failure("down")
    broken(router)
    assert called(fake) == ["down"] and k1.wait_for(1) == 0 and k2.wait_for(1) > 0


def test_a_shorter_rest_does_not_end_a_longer_one_of_the_same_model():
    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    pool = router.pools["p"]
    pool.cooldown_for_model(key_of(router), "down", 30)
    pool.cooldown_for_model(key_of(router), "down", 5)
    assert key_of(router).model_cooldowns == {"down": clock() + 30}


def test_a_pool_that_picks_its_keys_itself_does_not_give_a_key_that_rests_for_the_model():
    class Mine(KeyPool):
        async def acquire(self, tokens):
            for cred in self.credentials:
                if cred.cooldown_until <= self._clock() and cred.wait_for(tokens) == 0:
                    cred.take(tokens)
                    return cred

    router, fake, clock = two_roles({"down": [FAILS], "good": [ok()]})
    router.pools["p"] = Mine("p", [("k", "s")], rpm=2, clock=clock)
    router.breaker.failure("down")
    broken(router)
    broken(router)
    assert called(fake) == ["down"]
    assert run(router.complete("sound", MSG)).key == "good"
