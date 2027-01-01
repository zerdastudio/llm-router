"""Lines of 2.1.6 that no other test holds: most of these pass on 2.1.5 too. Then the cases of the last review, that
a draft of 2.1.6 failed."""
import asyncio
import random
import sys
import threading
import time
from types import MappingProxyType, SimpleNamespace

import pytest

from llm_router import BudgetExhausted, ModelSpec, Response, Router, TransportError, Usage
from llm_router.budget import RoleBudget
from llm_router.limits import Credential, KeyPool, _end

old = pytest.mark.skipif(sys.version_info >= (3, 13), reason="the transport has a task of its own up to 3.12")


def two_keys(max_wait=5.0):
    """Two keys with no room for about a second and a half."""
    pool = KeyPool("p", [("one", "1"), ("two", "2")], rpm=40, max_wait=max_wait)
    for cred in pool.credentials:
        cred.take(1)
        cred.requests_minute.level = 0.0
    return pool


async def rest_while_it_waits(pool, rest):
    waiting = asyncio.ensure_future(pool.acquire(1))
    await asyncio.sleep(0.02)
    started = asyncio.get_running_loop().time()
    rest()
    got = await asyncio.wait_for(waiting, 10)
    return got, asyncio.get_running_loop().time() - started


def test_a_wait_looks_again_whichever_key_goes_to_rest():
    async def main():
        pool = two_keys()
        pool.cooldown(pool.credentials[0], 60)   # the wait counts on the second only
        return await rest_while_it_waits(pool, lambda: pool.cooldown(pool.credentials[1], 60))
    got, took = asyncio.run(main())
    assert got is None and took < 0.5


def test_a_key_put_to_rest_from_another_thread_wakes_who_waits():
    async def main():
        pool = two_keys()

        def rest():
            time.sleep(0.05)   # the loop is asleep by now
            for cred in pool.credentials:
                pool.cooldown(cred, 60)
        return await rest_while_it_waits(pool, lambda: threading.Thread(target=rest).start())
    got, took = asyncio.run(main())
    assert got is None and took < 0.5


def test_a_wait_that_ends_leaves_no_timer_and_two_wakes_are_one():
    async def main():
        errors = []
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _, context: errors.append(context))
        pool = two_keys()
        got, _ = await rest_while_it_waits(pool, lambda: [pool.cooldown(c, 60) for c in pool.credentials * 2])
        await asyncio.sleep(0)
        return got, errors, [t for t in getattr(loop, "_scheduled", [])
                             if t._callback is _end and not t.cancelled()]
    got, errors, timers = asyncio.run(main())
    assert got is None and errors == [] and timers == []


def test_the_first_window_lasts_even_if_its_only_call_fails():
    now = [0.0]
    budget = RoleBudget(1.0, 100.0, clock=lambda: now[0])
    budget.release(budget.reserve("r", 0.5))
    now[0] = 40.0
    assert budget.resets_in() == 60.0


def test_a_window_never_starts_after_the_time_it_is_read():
    for seed in range(3000):
        r = random.Random(seed)
        now = [r.choice([0.0, 1e3, 1e6]) * r.random()]
        width = r.choice([0.1, 0.3, 0.7, 1.1, 1 / 3])
        budget = RoleBudget(1.0, width, clock=lambda: now[0])
        budget.reserve("r", 0.1)
        first = now[0]
        now[0] = first + r.randrange(1, 400) * width   # on a border, where the division can be one off
        assert 0 < budget.resets_in() <= width * (1 + 1e-6), (seed, first, width)


async def ask(transport, timeout=30.0):
    router = Router(models={"m": ModelSpec("m", "p", "m", 1, 1, timeout=timeout), "n": ModelSpec("n", "q", "n", 1, 1)},
                    chains={"r": ["m", "n"]}, budgets={"r": RoleBudget(1.0)}, transports={"p": transport, "q": second},
                    pools={"p": KeyPool("p", [("k", "1")]), "q": KeyPool("q", [("k", "2")])})
    return await router.complete("r", [{"role": "user", "content": "hi"}])


async def second(*_):
    return Response("second", Usage(1, output=1))


def cancel_from_outside():
    """As a library would: neither a TaskGroup nor a timeout of asyncio."""
    asyncio.current_task().cancel()


@old
def test_a_timeout_inside_does_not_take_back_the_stop_of_somebody_else():
    async def transport(*_):
        cancel_from_outside()
        try:
            await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
        try:
            async with asyncio.timeout(0.01):
                await asyncio.sleep(1)
        except TimeoutError:
            pass
        return Response("paid", Usage(1, output=1))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(ask(transport))


@old
def test_a_stop_of_the_caller_long_after_one_of_the_transport_is_passed_on():
    async def main():
        async def transport(*_):
            cancel_from_outside()
            try:
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                asyncio.current_task().uncancel()
            await asyncio.sleep(3)
            return Response("late", Usage(1, output=1))
        request = asyncio.ensure_future(ask(transport))
        await asyncio.sleep(0.05)
        started = asyncio.get_running_loop().time()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        return asyncio.get_running_loop().time() - started
    assert asyncio.run(main()) < 1


@old
def test_an_uncancel_with_nothing_to_take_back_hides_no_later_stop():
    async def transport(*_):
        asyncio.current_task().uncancel()
        cancel_from_outside()
        try:
            await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
        return Response("paid", Usage(1, output=1))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(ask(transport))


# --- the last review ---------------------------------------------------------------------------------------------

@old
@pytest.mark.parametrize("module", ["aiohttp.helpers", "async_timeout", "async_timeout._impl"])
def test_an_old_timeout_of_a_library_is_an_error_of_that_model(module):
    """It cancels the task, makes a TimeoutError of it, and does not take the cancellation back."""
    async def transport(*_):
        names = {"__name__": module, "task": asyncio.current_task()}   # who calls `cancel` is a function of the library
        exec("def expire(): task.cancel()", names)
        asyncio.get_running_loop().call_later(0.01, names["expire"])
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            raise TimeoutError from None
    got = asyncio.run(ask(transport))
    assert got.text == "second" and [a.outcome for a in got.attempts] == ["error", "ok"]


@old
@pytest.mark.parametrize("module", ["aiohttp.web", "aiohttp.web_protocol", "async_timeout_adapter"])
def test_a_stop_by_a_library_that_is_not_its_timeout_cancels_the_request(module):
    async def transport(*_):
        names = {"__name__": module, "task": asyncio.current_task()}
        exec("def stop(): task.cancel()", names)
        asyncio.get_running_loop().call_later(0.01, names["stop"])
        try:
            await asyncio.sleep(5)
        finally:
            raise RuntimeError("closed")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(ask(transport))


def test_a_usage_of_your_own_with_a_read_only_dict_does_not_lose_a_paid_answer():
    class Frozen(Usage):
        @property
        def __dict__(self):
            return MappingProxyType(super().__dict__)

        def __copy__(self):
            return Frozen(self.input, output=self.output)

    async def transport(*_):
        return Response("paid", Frozen(3, output=2), reported_cost=0.25)
    got = asyncio.run(ask(transport))
    assert (got.text, got.usage.output, got.role_spent) == ("paid", 2, 0.25)


@pytest.mark.parametrize("usage", [MappingProxyType({"prompt_tokens": 3}), (n for n in (1, 2)), {}.values()])
def test_a_usage_that_cannot_be_copied_does_not_lose_a_paid_answer(usage):
    async def transport(*_):
        return Response("paid", usage, reported_cost=0.25)
    got = asyncio.run(ask(transport))
    assert (got.text, got.role_spent, got.usage) == ("paid", 0.25, Usage())


@pytest.mark.parametrize("fill, cost", [(0, 0.01), (3, None), (3, 0.01), (0, None)])
def test_the_mark_of_a_usage_left_out_stays_inside(fill, cost):
    async def transport(*_):
        response = Response("text", reported_cost=cost)
        response.usage.output = fill
        return response
    got = asyncio.run(ask(transport))
    for usage in (got.usage, got.attempts[0].usage):
        assert vars(usage) == vars(Usage(output=fill)) and Usage(**vars(usage)) == usage


class Plain:
    """A credential of the user's own, with what 2.1.5 asked of it."""
    name, secret, cooldown_until = "own", "s", 0.0

    def __init__(self):
        self.model_cooldowns, self.room_at = {}, time.monotonic() + 0.05

    def wait_for(self, tokens):
        return max(self.room_at - time.monotonic(), 0.0)

    def take(self, tokens):
        pass

    give_back = take


class Half(Credential):
    """A subclass of the library's that does not call its `__init__`."""
    __init__, wait_for, take, give_back = Plain.__init__, Plain.wait_for, Plain.take, Plain.give_back
    name, secret, cooldown_until = "own", "s", 0.0


class Named(Plain):
    """With names that the library could have used for its own."""
    waiting = property(lambda self: {"somebody"})

    def wake(self, reason):
        raise AssertionError("it is not the library's to call")


class Private(Plain):
    """With the very name that the library uses."""
    waiting = Named.waiting

    def __init__(self):
        super().__init__()
        self._waits = {"somebody"}


class ReadOnly(Credential):
    waiting = Named.waiting
    wake = Named.wake


@pytest.mark.parametrize("make", [Named, Private, lambda: ReadOnly("k", "s")])
def test_the_names_of_your_own_credential_are_yours(make):
    async def main():
        pool = KeyPool("p", [("k", "s")])
        cred, = pool.credentials = [make()]
        waiting = asyncio.ensure_future(pool.acquire(1))
        await asyncio.sleep(0.01)
        assert isinstance(cred, Credential) or getattr(cred, "_waits", {"somebody"}) == {"somebody"}
        assert await waiting is cred
        pool.cooldown(cred, 60)
        pool.cooldown_for_model(cred, "m", 60)
        assert cred.waiting == {"somebody"} and getattr(cred, "_waits", None) in (None, set(), {"somebody"})
        assert await pool.acquire(1) is None
    asyncio.run(main())


def test_a_wait_may_sign_up_while_the_key_is_put_to_rest():
    """From another thread, say: here it does so each time that `cooldown` looks at one."""
    pool = KeyPool("p", [("k", "s")])
    waits = pool.credentials[0]._waits

    class Crowd:
        @property
        def __class__(self):
            waits.add(object())
            return Crowd
    waits.update([Crowd(), Crowd()])
    pool.cooldown(pool.credentials[0], 60)
    assert len(waits) == 4


@pytest.mark.parametrize("kind", [Plain, Half])
def test_a_credential_of_your_own_waits_and_rests(kind):
    async def main():
        pool = KeyPool("p", [("k", "s")])
        pool.credentials = [kind()]
        assert await pool.acquire(1) is pool.credentials[0]
        pool.cooldown_for_model(pool.credentials[0], "m", 60)
        pool.cooldown(pool.credentials[0], 60)
        assert await pool.acquire(1) is None
    asyncio.run(main())


def test_a_key_with_only_a_cooldown_can_get_a_429():
    class Vault(KeyPool):
        mine = SimpleNamespace(name="vault", secret="s", cooldown_until=0.0)

        async def acquire(self, tokens):
            return self.mine if self.mine.cooldown_until <= self._clock() else None

    async def busy(*_):
        raise TransportError("busy", status=429)
    router = Router(models={"m": ModelSpec("m", "p", "m"), "n": ModelSpec("n", "q", "n")}, chains={"r": ["m", "n"]},
                    budgets={"r": RoleBudget(1.0)}, transports={"p": busy, "q": second},
                    pools={"p": Vault("p", [("k", "1")]), "q": KeyPool("q", [("k", "2")])})
    assert asyncio.run(router.complete("r", [{"role": "user", "content": "hi"}])).text == "second"


def test_a_window_that_ends_while_a_call_settles_is_read_once():
    now, readings = [0.0], iter(())
    budget = RoleBudget(1.0, 10.0, clock=lambda: next(readings, now[0]))
    held = budget.reserve("r", 1.0)
    now[0], readings = 19.0, iter([9.99])
    budget.settle(held, 1.0)
    now[0] = 20.0
    budget.reserve("r", 1.0)   # the cost went into the window that had just ended, or into the one up to 20


def test_a_cost_that_cannot_be_charged_frees_its_reservation():
    budget = RoleBudget(1.0)
    with pytest.raises(OverflowError):
        budget.settle(budget.reserve("r", 0.75), 10 ** 400)
    budget.reserve("r", 0.75)


def test_a_release_that_nobody_saw_coming_changes_nothing():
    """A call that ends without a cost after its window, with and without another still held."""
    for another in (False, True):
        now = [0.0]
        budget = RoleBudget(1.0, 10.0, clock=lambda: now[0])
        held = [budget.reserve("r", 0.5) for _ in range(1 + another)]
        now[0] = 15.0
        budget.release(held[0])
        now[0] = 16.0
        assert budget.resets_in() == (4.0 if another else None)
        budget.add(1.0)
        now[0] = 19.0
        with pytest.raises(BudgetExhausted):
            budget.reserve("r", 0.5)


@pytest.mark.parametrize("read", ["the same time", "a little later"])
def test_a_rest_that_ends_with_the_wait_does_not_end_it(read):
    """At any time of the clock: the two differ by a float remainder, or by the time between two reads."""
    async def main(start):
        now = [start]
        pool = KeyPool("p", [("k", "s")], rpm=6, max_wait=10, clock=lambda: now[0])
        cred, = pool.credentials
        cred.requests_minute.level = 0.0
        waiting = asyncio.ensure_future(pool.acquire(1))
        await asyncio.sleep(0)
        if read == "a little later":   # the clock moves between what the bucket reads and what the pool reads
            def later():
                now[0] += 0.001
                return now[0]
            cred.requests_minute._clock = later
        pool.cooldown(cred, 10 if read == "the same time" else 9.9999)
        for _ in range(4):
            await asyncio.sleep(0)
        stays = not waiting.done()
        waiting.cancel()
        return stays
    assert all(asyncio.run(main(100 + n / 10)) for n in range(200))


def let_in(start, rest, room):
    """An `acquire` that waits for a key with room in `room` seconds; woken at once by a rest of `rest`. What it
    gets, and for how long the key still had to rest then."""
    now = [start]

    class Scripted(KeyPool):
        pauses = 0

        async def _pause(self, seconds):
            self.pauses += 1
            if self.pauses == 1:
                self.credentials[0].requests_minute.level = 1 - room / 10
                self.cooldown(self.credentials[0], rest)
                return True
            now[0] += seconds
            return False
    pool = Scripted("p", [("k", "s")], rpm=6, max_wait=10, clock=lambda: now[0])
    pool.credentials[0].requests_minute.level = 0.0
    got = asyncio.run(pool.acquire(1))
    return got, pool.credentials[0].cooldown_until - now[0]


def test_a_key_that_rests_until_it_has_room_is_taken_when_it_has_rested():
    for n in range(300):
        got, left = let_in(100 + n / 10, 10, 10)
        assert got and left <= 0, n
    got, left = let_in(100.0, 5 + 5e-7, 5)   # the same moment, or nearly: waited for, and not taken before
    assert got and left <= 0
    assert let_in(100.0, 7, 5)[0] is None    # a rest that lasts longer is not waited for, even within `max_wait`


@pytest.mark.parametrize("early", [5e-7, 5e-10])
@pytest.mark.parametrize("woken", [True, False])
def test_who_stays_for_a_key_gets_it_even_if_woken_just_before(early, woken):
    """The room and the rest end together, at 110; a notice, or a timer served a little early, comes just before."""
    now = [100.0]

    class Scripted(KeyPool):
        asked = []

        async def _pause(self, seconds):
            self.asked = [*self.asked, seconds]
            if len(self.asked) == 1:
                self.cooldown(self.credentials[0], 10)
                return True
            now[0] += seconds - (early if len(self.asked) == 2 else 0)
            return woken and len(self.asked) == 2
    pool = Scripted("p", [("k", "s")], rpm=6, max_wait=10, clock=lambda: now[0])
    pool.credentials[0].requests_minute.level = 0.0
    assert asyncio.run(pool.acquire(1)) is pool.credentials[0]
    assert now[0] >= pool.credentials[0].cooldown_until and len(pool.asked) == 3


def test_a_key_is_never_taken_while_it_rests_not_even_by_little():
    assert let_in(100.0, 0.0, 0.0)[0]
    assert let_in(100.0, 5e-7, 0.0)[0] is None
    assert let_in(100.0, 2e-6, 0.0)[0] is None


def test_many_rests_of_a_key_wake_each_wait_once():
    async def main():
        pool = two_keys()
        waits = [asyncio.ensure_future(pool.acquire(1)) for _ in range(20)]
        await asyncio.sleep(0.01)
        loop, woken = asyncio.get_running_loop(), []
        real = loop.call_soon_threadsafe
        loop.call_soon_threadsafe = lambda *a: (woken.append(a), real(*a))[1]
        for _ in range(50):
            pool.cooldown(pool.credentials[0], 0.0)
        del loop.call_soon_threadsafe
        for wait in waits:
            wait.cancel()
        await asyncio.wait(waits)
        return len(woken)
    assert asyncio.run(main()) == 20
