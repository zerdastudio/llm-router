"""An `asyncio.TaskGroup` that fails inside a transport. Up to Python 3.12 it leaves `cancelling()` one too high on the
task it ran in, and 2.1.4 took that for a cancellation of the request. There, each test fails on 2.1.4 but the ones
marked guard. The guards keep what a transport had when it ran in the task of the request, on every Python."""
import asyncio
import contextvars

import pytest

from helpers import make_router, ok, run
from test_review_cases_7 import MSG
from test_review_cases_14 import rows


async def group_fails():
    async def one():
        await asyncio.sleep(0.001)
        raise ConnectionError("503")
    async with asyncio.TaskGroup() as group:
        group.create_task(one())


async def group_fails_and_is_dealt_with():
    try:
        await group_fails()
    except* ConnectionError:
        pass


def router_with(transport, **a):
    seen = []
    router, fake, _ = make_router({"b": [ok("B")]}, on_attempt=seen.append, a=a)
    router.transports["p-a"] = transport
    return router, fake, seen


def test_a_task_group_that_fails_in_the_transport_is_a_failure_of_that_model():
    async def go():
        async def transport(*_):
            await group_fails()
        router, _, _ = router_with(transport)
        result = await router.complete("r", MSG)
        assert result.key == "b" and rows(result.attempts) == [("a", "error"), ("b", "ok")]
        assert "ExceptionGroup" in result.attempts[0].error and asyncio.current_task().cancelling() == 0
    run(go())


def test_an_answer_after_a_failed_task_group_is_the_answer():
    async def go():
        async def transport(*_):
            await group_fails_and_is_dealt_with()
            return ok("A")
        router, fake, _ = router_with(transport)
        result = await router.complete("r", MSG)
        assert (result.text, fake.calls, router.budgets["r"].spent) == ("A", [], 0.002)
    run(go())


def test_a_request_of_the_transport_cancelled_after_a_failed_task_group_is_a_failure_of_that_model():
    async def go():
        async def transport(*_):
            await group_fails_and_is_dealt_with()
            inner = asyncio.ensure_future(asyncio.sleep(30))
            asyncio.get_running_loop().call_soon(inner.cancel)
            await inner
        router, _, _ = router_with(transport)
        assert rows((await router.complete("r", MSG)).attempts) == [("a", "error"), ("b", "ok")]
    run(go())


def test_a_timeout_after_a_failed_task_group_is_a_timeout():
    async def go():
        async def transport(*_):
            await group_fails_and_is_dealt_with()
            await asyncio.sleep(30)
        router, _, _ = router_with(transport, timeout=0.02)
        assert rows((await router.complete("r", MSG)).attempts) == [("a", "timeout"), ("b", "ok")]
    run(go())


@pytest.mark.parametrize("paid", [False, True])
@pytest.mark.parametrize("when", ["before", "during", "after"])
def test_a_cancellation_around_a_failed_task_group_ends_the_request(when, paid):    # guard
    async def go():
        reached = asyncio.Event()

        async def transport(*_):
            try:
                if when == "before":
                    reached.set()
                    await asyncio.sleep(30)
                async with asyncio.TaskGroup() as group:
                    async def one():
                        if when == "during":
                            reached.set()
                            await asyncio.sleep(0.01)
                        raise ConnectionError("503")

                    async def two():
                        try:
                            await asyncio.sleep(30)
                        finally:
                            await asyncio.sleep(0.02)
                    group.create_task(two())
                    group.create_task(one())
            except (asyncio.CancelledError, ExceptionGroup):
                if when == "after":
                    reached.set()
                    try:
                        await asyncio.sleep(30)
                    except asyncio.CancelledError:
                        if not paid:
                            raise
                elif not paid:
                    raise
            return ok("late")
        router, fake, seen = router_with(transport)
        task = asyncio.create_task(router.complete("r", MSG))
        await reached.wait()
        await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert fake.calls == [] and rows(seen) == [("a", "cancelled")] and len(asyncio.all_tasks()) == 1
        assert seen[0].cost == (0.002 if paid else None) and router.budgets["r"].reserved == 0
    run(go())


def test_what_a_transport_writes_in_a_context_variable_is_there_for_the_caller():    # guard
    kept, new = contextvars.ContextVar("kept"), contextvars.ContextVar("new", default=None)

    async def go():
        async def transport(*_):
            assert kept.get() == "the caller's"
            kept.set("the transport's")
            new.set("trace 1")
            return ok("A")
        router, _, _ = router_with(transport)
        kept.set("the caller's")
        await router.complete("r", MSG)
        assert (kept.get(), new.get()) == ("the transport's", "trace 1")
    run(go())


def test_a_transport_that_cancels_its_own_task_cancels_the_request():    # guard
    async def go():
        async def transport(*_):
            asyncio.current_task().cancel()
            await asyncio.sleep(1)
        router, fake, seen = router_with(transport)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(router.complete("r", MSG))
        assert fake.calls == [] and rows(seen) == [("a", "cancelled")]
    run(go())


@pytest.mark.parametrize("closes", ["after the scope", "after the timeout"])
def test_a_shielded_cleanup_is_not_cut_by_a_scope_that_ends(closes):    # guard
    """The scope ends while the call works, or while it closes after its own timeout."""
    anyio = pytest.importorskip("anyio")

    async def go():
        log = []

        async def transport(*_):
            try:
                await asyncio.sleep(30)
            finally:
                with anyio.CancelScope(shield=True):
                    await asyncio.sleep(0.05)
                    log.append("closed")
        router, fake, _ = router_with(transport, timeout=30 if closes == "after the scope" else 0.01)
        with anyio.move_on_after(0.03) as scope:
            await router.complete("r", MSG)
        assert log == ["closed"]
        if closes == "after the scope":   # the other may have gone on to b, that answers at once
            assert scope.cancelled_caught and fake.calls == []
        assert asyncio.current_task().cancelling() == 0
    run(go())


def test_a_second_cancellation_reaches_a_cleanup_that_hangs():    # guard
    async def go():
        async def transport(*_):
            try:
                await asyncio.sleep(30)
            finally:
                await asyncio.sleep(30)
        router, _, _ = router_with(transport)
        task = asyncio.create_task(router.complete("r", MSG))
        for _ in range(2):
            await asyncio.sleep(0.01)
            task.cancel()
        done, _ = await asyncio.wait({task}, timeout=2)
        assert done and task.cancelled() and len(asyncio.all_tasks()) == 1
    run(go())


@pytest.mark.parametrize("by_hand", [False, True])
def test_a_program_that_ends_does_not_cut_the_cleanup_of_a_call(by_hand):    # guard
    """Every task is cancelled at once. In which order changes from run to run."""
    for _ in range(12):
        log = []

        async def go():
            async def transport(*_):
                try:
                    await asyncio.sleep(30)
                finally:
                    await asyncio.sleep(0.005)
                    log.append("closed")
            asyncio.create_task(router_with(transport)[0].complete("r", MSG))
            await asyncio.sleep(0.002)
            if by_hand:
                others = asyncio.all_tasks() - {asyncio.current_task()}
                for task in others:
                    task.cancel()
                await asyncio.wait(others)
        run(go())
        assert log == ["closed"]


def test_a_cancellation_in_the_same_turn_as_the_failure_of_a_task_group_ends_the_request():    # guard
    """Up to Python 3.12 the group swallows it, and the transport goes on; the request ends all the same."""
    async def go():
        async def transport(*_):
            async def one():
                task.cancel()
                raise ConnectionError("503")
            try:
                async with asyncio.TaskGroup() as group:
                    group.create_task(one())
            except* ConnectionError:
                pass
            await asyncio.sleep(0.02)
            raise ConnectionError("503")
        router, fake, seen = router_with(transport)
        task = asyncio.create_task(router.complete("r", MSG))
        await asyncio.wait({task}, timeout=2)
        assert task.cancelled() and fake.calls == [] and rows(seen) == [("a", "cancelled")]
    run(go())


def test_a_cancellation_that_the_transport_takes_back_is_not_of_the_request():    # guard
    async def go():
        async def transport(*_):
            asyncio.current_task().cancel()
            try:
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                asyncio.current_task().uncancel()
            inner = asyncio.ensure_future(asyncio.sleep(30))
            asyncio.get_running_loop().call_soon(inner.cancel)
            await inner
        router, _, _ = router_with(transport)
        assert rows((await router.complete("r", MSG)).attempts) == [("a", "error"), ("b", "ok")]
    run(go())


@pytest.mark.parametrize("timeout", [30, 0.005])
def test_a_scope_of_anyio_ends_a_cleanup_that_hangs(timeout):    # guard
    """One without a shield. The scope cancels again at every turn, until the call has ended."""
    anyio = pytest.importorskip("anyio")

    async def go():
        async def transport(*_):
            try:
                await asyncio.sleep(30)
            finally:
                await asyncio.sleep(30)
        router, _, _ = router_with(transport, timeout=timeout)

        async def in_a_scope():
            with anyio.move_on_after(0.01) as scope:
                await router.complete("r", MSG)
            return scope.cancelled_caught
        call = asyncio.create_task(in_a_scope())
        done, _ = await asyncio.wait({call}, timeout=2)
        assert done and call.result() and len(asyncio.all_tasks()) == 1
    run(go())


@pytest.mark.parametrize("answers", [False, True])
@pytest.mark.parametrize("around", ["anyio", "asyncio"])
def test_a_timeout_around_the_request_catches_a_cancellation_that_the_transport_took(around, answers):
    """The transport makes it an error of its own, or answers all the same. A scope of anyio catches only its own
    CancelledError, not a new one. On 2.1.4 this fails too, with anyio, on every Python; with asyncio: guard."""
    anyio = pytest.importorskip("anyio") if around == "anyio" else None

    async def go():
        async def transport(*_):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                if not answers:
                    raise ConnectionError("closed") from None
            return ok("late")
        router, fake, seen = router_with(transport)

        async def request():
            if anyio:
                with anyio.move_on_after(0.01) as scope:
                    await router.complete("r", MSG)
                return scope.cancelled_caught
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.01):
                    await router.complete("r", MSG)
            return True
        task = asyncio.create_task(request())
        await asyncio.wait({task}, timeout=2)
        assert not task.cancelled() and task.result() and task.cancelling() == 0
        assert fake.calls == [] and rows(seen) == [("a", "cancelled")]
        assert router.budgets["r"].spent == (0.002 if answers else 0) and router.budgets["r"].reserved == 0
    run(go())


def test_a_ctrl_c_in_the_transport_gets_out():    # guard
    async def go():
        async def transport(*_):
            raise KeyboardInterrupt()
        await router_with(transport)[0].complete("r", MSG)
    with pytest.raises(KeyboardInterrupt):
        run(go())
