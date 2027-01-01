"""Cases of the review of 2.1.5. Each fails there, but the ones marked guard; the ones marked 3.11 and 3.12 fail on
those two Pythons only."""
import asyncio
import random
from decimal import Decimal

import pytest

from helpers import OK, FakeClock, make_router, ok, run
from llm_router import BudgetExhausted, KeyPool, Response, RoleBudget, TransportError, Usage
from test_review_cases_14 import rows
from test_review_cases_15 import router_with
from test_review_cases_7 import MSG


# --- a key put to rest while requests wait for it --------------------------------------------------------------

async def waiting(*pools, tokens=1):
    """An `acquire` on each pool, each asleep."""
    tasks = [asyncio.create_task(pool.acquire(tokens)) for pool in pools]
    await asyncio.sleep(0.01)
    assert not any(t.done() for t in tasks)
    return tasks


async def ended(task):
    done, _ = await asyncio.wait({task}, timeout=0.3)
    if not done:
        task.cancel()
        await asyncio.wait({task})
        return "still waiting"
    return task.result() and task.result().name


def empty(pool, *names):
    for cred in pool.credentials:
        if cred.name in names:
            cred.take(1)


def test_a_request_in_the_queue_goes_on_when_the_key_is_put_to_rest():
    async def go():
        router, _, _ = make_router({"b": [ok("B")]})
        pool = router.pools["p-a"] = KeyPool("p-a", [("k", "s")], rpm=1, max_wait=61)
        sent, answer = asyncio.Event(), asyncio.Event()

        async def busy(*_):
            sent.set()
            await answer.wait()
            raise TransportError("busy", status=429, retry_after=120)
        router.transports["p-a"] = busy
        first = asyncio.create_task(router.complete("r", MSG))
        await sent.wait()
        queued = [asyncio.create_task(router.complete("r", MSG)) for _ in range(3)]
        await asyncio.sleep(0.01)
        assert len(pool.credentials[0]._waits) == 3
        answer.set()
        done, _ = await asyncio.wait({first, *queued}, timeout=1)
        assert len(done) == 4
        assert [rows(t.result().attempts) for t in queued] == [[("a", "no_capacity"), ("b", "ok")]] * 3
        assert pool.credentials[0]._waits == set()
    run(go())


def test_the_rest_reaches_the_waits_of_every_pool_that_shares_the_key():
    async def go():
        shared = {}
        one, two = (KeyPool(n, [("k", "s")], rpm=1, max_wait=61, shared=shared) for n in "ab")
        empty(one, "k")
        wait, = await waiting(two)
        one.cooldown(one.credentials[0], 120)
        assert await ended(wait) is None
    run(go())


def test_a_rest_for_one_model_ends_the_wait_of_who_asks_for_it_only():
    from llm_router.limits import _asking_for

    async def go():
        pool = KeyPool("p", [("k", "s")], rpm=1, max_wait=61)
        empty(pool, "k")
        waits = []
        for model in ("a", "b"):
            asking = _asking_for.set(model)
            waits += await waiting(pool)
            _asking_for.reset(asking)
        pool.cooldown_for_model(pool.credentials[0], "a", 120)
        assert [await ended(w) for w in waits] == [None, "still waiting"]
        assert pool.credentials[0]._waits == set()   # a wait that is cancelled leaves nothing either
    run(go())


def test_the_wait_goes_on_for_another_key_and_keeps_its_limit():    # guard
    """`near` frees up first and is put to rest: `far` is waited for, within the same `max_wait`."""
    async def go(max_wait):
        pool = KeyPool("p", [("near", "1"), ("far", "2")], rpm=600, max_wait=max_wait)   # a request each 0.1 seconds
        for cred, left in zip(pool.credentials, (0.5, 0.0)):
            cred.requests_minute.level = left
        wait, = await waiting(pool)
        pool.cooldown(pool.credentials[0], 120)
        return await ended(wait)
    assert run(go(5)) == "far"
    assert run(go(0.06)) is None


def test_the_time_waited_before_a_wake_up_counts():
    """`near` frees up in 50 seconds and `far` in 60, and the wait may last 55. At 30 `near` is put to rest."""
    async def go():
        clock = FakeClock()
        pool = KeyPool("p", [("near", "1"), ("far", "2")], rpm=1, max_wait=55, clock=clock)
        for cred, left in zip(pool.credentials, (1 / 6, 0.0)):
            cred.requests_minute.level = left
        wait, = await waiting(pool)
        clock.advance(30)
        pool.cooldown(pool.credentials[0], 120)
        assert await ended(wait) is None
    run(go())


@pytest.mark.parametrize("seed", range(20))
def test_a_wait_that_was_let_in_is_not_refused_for_a_remainder(seed):    # guard
    """The key frees up after exactly `max_wait`. Another key put to rest wakes the request: what is left still fits."""
    rnd = random.Random(seed)

    async def go():
        clock = FakeClock(rnd.uniform(0, 1e5))
        pool = KeyPool("p", [("k", "1"), ("down", "2")], rpm=1, max_wait=60, clock=clock)
        empty(pool, "k", "down")
        pool.credentials[1].take(1)
        wait, = await waiting(pool)
        for _ in range(5):
            clock.advance(rnd.uniform(0, 10))
            pool.cooldown(pool.credentials[1], 1000)
            await asyncio.sleep(0.001)
            assert not wait.done()
        wait.cancel()
        await asyncio.wait({wait})
    run(go())


@pytest.mark.parametrize("rest, got", [(0.03, "k"), (5, None)])
def test_a_rest_that_ends_before_the_key_has_room_does_not_end_the_wait(rest, got):    # guard: a draft of 2.1.6 failed
    async def go():
        pool = KeyPool("p", [("k", "s")], rpm=600, max_wait=5)   # a request each 0.1 seconds
        pool.credentials[0].requests_minute.level = 0.0
        wait, = await waiting(pool)
        pool.cooldown(pool.credentials[0], rest)
        assert await ended(wait) == got
    run(go())


def test_the_first_wait_never_passes_the_limit_not_even_by_little():    # guard: a draft of 2.1.6 failed
    clock = FakeClock(0.0)
    pool = KeyPool("p", [("k", "s")], rpm=6, max_wait=10 - 5e-7, clock=clock, sleep=clock.sleep)
    pool.credentials[0].requests_minute.level = 0.0
    assert run(pool.acquire(1)) is None and clock() == 0


@pytest.mark.parametrize("rest", [0, 9])
def test_who_was_let_in_to_wait_keeps_its_place_after_an_ordinary_timer_too(rest):
    """`b` frees up first, and another request takes it. `a` has room after exactly `max_wait`, rested by then."""
    clock = FakeClock(100.0)
    pool = KeyPool("p", [("a", "1"), ("b", "2")], rpm=6, max_wait=10, clock=clock)
    a, b = pool.credentials
    a.requests_minute.level, b.requests_minute.level = 0.0, 0.998

    async def sleep(seconds):
        if clock() == 100.0:
            if rest:
                pool.cooldown(a, rest)
            clock.advance(seconds)
            b.take(1)
        else:
            clock.advance(seconds)
    pool._sleep = sleep
    got = run(pool.acquire(1))
    assert got is a and clock() == pytest.approx(110)


def test_a_sleep_of_your_own_is_called_as_before():    # guard
    clock, asked = FakeClock(), []

    async def sleep(seconds):
        asked.append((seconds, asyncio.current_task()))
        pool.cooldown(pool.credentials[0], 120)
        clock.advance(seconds)
    pool = KeyPool("p", [("k", "s")], rpm=1, max_wait=61, clock=clock, sleep=sleep)
    empty(pool, "k")

    async def go():
        assert await pool.acquire(1) is None   # the rest is seen when the sleep ends
        assert asked == [(pytest.approx(60), asyncio.current_task())]
    run(go())


def test_a_rest_after_the_loop_of_a_wait_was_closed_breaks_nothing():    # guard
    pool = KeyPool("p", [("k", "s")], rpm=1, max_wait=61)
    empty(pool, "k")
    loop = asyncio.new_event_loop()
    wait = loop.create_task(pool.acquire(1))
    loop.run_until_complete(asyncio.sleep(0.01))
    loop.close()
    pool.cooldown(pool.credentials[0], 1)
    assert not wait.done()
    wait._log_destroy_pending = False


# --- the budget window ---------------------------------------------------------------------------------------

LOOKS = [lambda b: b.spent, lambda b: b.resets_in(), lambda b: b.is_open()]


@pytest.mark.parametrize("look", [None, *LOOKS])
@pytest.mark.parametrize("fails", [False, True])
def test_the_next_window_starts_when_the_first_ends_whoever_looks(look, fails):
    clock = FakeClock(0.0)
    budget = RoleBudget(1.0, 10, clock=clock)
    held = budget.reserve("r", 1.0)
    for at in (10.0, 12.0, 20.0):   # the call is in flight over two ends
        clock.t = at
        if look:
            look(budget)
    clock.t = 25.0
    if fails:
        budget.release(held)
    else:
        budget.settle(held, 1.0)
    clock.t = 29.0
    assert budget.resets_in() == (None if fails else 1.0) and budget.is_open() == fails   # nothing spent: no window
    clock.t = 30.0
    budget.reserve("r", 1.0)


@pytest.mark.parametrize("looks", [(), (0.1,), (0.1, 0.25, 0.3, 0.5)])
@pytest.mark.parametrize("start", [0.0, 7.3])
def test_where_a_window_ends_does_not_depend_on_a_float_remainder(looks, start):    # guard: a draft of 2.1.6 failed
    clock = FakeClock(start)
    budget = RoleBudget(1.0, 0.1, clock=clock)
    held = budget.reserve("r", 1.0)
    for at in looks:
        clock.t = start + at
        assert budget.spent == 0
    clock.t = start + 0.5
    assert budget.resets_in() == pytest.approx(0.1)
    budget.settle(held, 1.0)
    clock.t = start + 0.55
    with pytest.raises(BudgetExhausted):
        budget.reserve("r", 1.0)
    assert budget.resets_in() == pytest.approx(0.05)


def test_a_window_too_short_for_the_clock_keeps_its_costs_until_the_clock_moves():    # guard: a draft of 2.1.6 failed
    clock = FakeClock(1e6)
    budget = RoleBudget(1.0, 1e-11, clock=clock)
    held = [budget.reserve("r", 0.6), budget.reserve("r", 0.4)]
    for reservation in held:
        budget.settle(reservation, reservation.amount)
    with pytest.raises(BudgetExhausted):
        budget.reserve("r", 0.25)
    clock.advance(1)
    budget.reserve("r", 1.0)


def test_calls_that_fail_after_their_window_leave_no_window_running():
    clock = FakeClock(0.0)
    budget = RoleBudget(1.0, 100, clock=clock)
    held = [budget.reserve("r", 0.1), budget.reserve("r", 0.1)]
    clock.t = 105.0
    budget.release(held[0])
    assert budget.resets_in() == 95.0
    budget.settle(held[1], 0.0)
    assert budget.resets_in() is None
    clock.t = 199.0
    budget.settle(budget.reserve("r", 0.6), 0.6)
    clock.t = 201.0
    with pytest.raises(BudgetExhausted):
        budget.reserve("r", 0.6)


@pytest.mark.parametrize("seed", range(30))
def test_looking_at_a_budget_never_changes_it(seed):
    """Two budgets with the same calls; one is also looked at, at random moments."""
    rnd, clock, unit = random.Random(seed), FakeClock(0.0), (1, 0.1)[seed % 2]
    plain, looked = (RoleBudget(4.0, 8 * unit, clock=clock) for _ in range(2))
    held = []
    for _ in range(300):
        clock.advance(rnd.choice([0, 0, 1, 3, 8, 20]) * unit)
        act = rnd.random()
        if act < 0.35:
            rnd.choice(LOOKS)(looked)
        elif act < 0.65:
            got = []
            for budget in (plain, looked):
                try:
                    got.append(budget.reserve("r", 1.0))
                except BudgetExhausted as e:
                    got.append((e.spent, e.resets_in))
            if isinstance(got[0], tuple):
                assert got[0] == got[1]
            else:
                held.append(got)
        elif held:
            pair, cost = held.pop(rnd.randrange(len(held))), rnd.choice([None, 0.5, 1.0])
            for budget, reservation in zip((plain, looked), pair):
                if cost is None:
                    budget.release(reservation)
                else:
                    budget.settle(reservation, cost)
    assert (plain.spent, plain.reserved, plain.resets_in()) == (looked.spent, looked.reserved, looked.resets_in())


# --- an answer without usage ---------------------------------------------------------------------------------

def warned(response, caplog):
    caplog.clear()
    router, _, _ = make_router({"a": [response]}, chain=("a",))
    result = run(router.complete("r", MSG))
    return [r.getMessage() for r in caplog.records], result


@pytest.mark.parametrize("response, says", [
    (Response("x"), "priced at zero"), (Response("x", reported_cost=-1), "priced at zero")])
def test_a_response_made_without_usage_is_said(response, says, caplog):
    (text,), result = warned(response, caplog)
    assert "without usage" in text and says in text and result.usage == Usage()


@pytest.mark.parametrize("bad", [Decimal("sNaN"), False, "x"])
def test_a_bad_count_written_in_the_default_usage_is_named(bad, caplog):    # guard: a draft of 2.1.6 failed
    response = Response("x", reported_cost=0.001)
    response.usage.output = bad
    (text,), result = warned(response, caplog)
    assert "no valid count for output" in text and result.request_cost == 0.001


def test_a_cost_reported_without_tokens_is_not_warned_about(caplog):    # guard
    texts, result = warned(Response("x", reported_cost=0.001), caplog)
    assert texts == [] and result.request_cost == 0.001


def test_zeros_that_were_given_are_a_usage(caplog):    # guard
    assert warned(Response("x", Usage()), caplog)[0] == []


def test_the_default_usage_filled_in_later_is_a_usage(caplog):    # guard
    response = Response("x")
    assert response.usage == Usage()
    response.usage.output = 100
    texts, result = warned(response, caplog)
    assert texts == [] and result.request_cost == pytest.approx(0.001)


# --- what a transport does with its objects, and with its task -----------------------------------------------

@pytest.mark.parametrize("same", ["usage", "response"])
def test_an_object_used_again_at_the_same_time_does_not_mix_two_calls(same):    # 3.11 and 3.12
    usage, seen = Usage(), []
    response = Response("", usage)
    router, _, _ = make_router({}, chain=("a",), on_attempt=seen.append)

    async def transport(spec, key, messages, room):
        text = messages[0]["content"]
        usage.output = len(text)
        if same == "usage":
            return Response(text, usage)
        response.text = text
        return response
    router.transports["p-a"] = transport

    async def go():
        return await asyncio.gather(*(router.complete("r", [{"role": "user", "content": "x" * n}]) for n in (1, 9, 5)))
    got = run(go())
    assert [(r.text, r.usage.output) for r in got] == [("x" * n, n) for n in (1, 9, 5)]
    assert sorted(a.usage.output for a in seen) == [1, 5, 9]
    assert router.budgets["r"].spent == pytest.approx(15 * 10 / 1e6)


@pytest.mark.parametrize("makes_of_it, paid", [("an answer", 0.002), ("an error", 0), ("nothing yet", 0.002)])
def test_a_transport_that_cancels_its_own_task_and_goes_on_cancels_the_request(makes_of_it, paid):    # 3.11 and 3.12
    async def go():
        async def transport(*_):
            asyncio.current_task().cancel()
            if makes_of_it != "nothing yet":   # answers before the cancellation is delivered
                try:
                    await asyncio.sleep(1)
                except asyncio.CancelledError:
                    if makes_of_it == "an error":
                        raise ConnectionError("closed") from None
            return Response("half", OK, finish="length")
        router, fake, seen = router_with(transport)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(router.complete("r", MSG))
        assert fake.calls == [] and rows(seen) == [("a", "cancelled")]
        assert router.budgets["r"].spent == paid and seen[0].cost == (paid or None)
    run(go())


def test_a_cancellation_taken_back_in_the_last_step_does_not_lose_the_answer():    # 3.11 and 3.12
    async def go():
        async def transport(*_):
            asyncio.current_task().cancel()
            asyncio.current_task().uncancel()
            return ok("A")
        router, fake, _ = router_with(transport)
        result = await asyncio.create_task(router.complete("r", MSG))
        assert (result.text, fake.calls, router.budgets["r"].spent) == ("A", [], 0.002)
    run(go())


def test_a_cancellation_that_comes_after_the_answer_is_refused():    # guard: a draft of 2.1.6 failed
    """What the transport left behind cancels its task when it has just ended."""
    async def go():
        async def transport(*_):
            task = asyncio.current_task()
            if task is not request:   # from 3.13 on it is the request's own
                asyncio.get_running_loop().call_soon(task.cancel)
            return ok("A")
        router, _, _ = router_with(transport)
        request = asyncio.create_task(router.complete("r", MSG))
        assert (await request).text == "A"
    run(go())


def test_a_cancellation_taken_back_before_a_failed_task_group_is_not_of_the_request():    # guard
    """Up to Python 3.12 the group leaves the count of cancellations at one, and that one is not the transport's."""
    from test_review_cases_15 import group_fails_and_is_dealt_with

    async def go():
        async def transport(*_):
            asyncio.current_task().cancel()
            try:
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                asyncio.current_task().uncancel()
            await group_fails_and_is_dealt_with()
            return ok("A")
        router, _, _ = router_with(transport)
        assert (await router.complete("r", MSG)).text == "A"
    run(go())
