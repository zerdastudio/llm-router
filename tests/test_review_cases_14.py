"""The review of 2.1.3 after its release. Each test fails on 2.1.3, but the ones marked guard."""
import asyncio
import datetime
import json
import math
import sys
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from helpers import OK, FakeClock, make_router, ok, run
from test_review_cases_7 import MSG
from test_review_cases_8 import conf
from test_review_cases_10 import resting, two_roles

from llm_router import (BudgetExhausted, ChainExhausted, KeyPool, ModelSpec, OpenAICompatTransport, Response,
                        RoleBudget, TransportError, Usage, build_router, summarize)
from llm_router.pricing import cost_of, price, usage_from_openai

DOWN = TransportError("down", status=503)


def rows(attempts):
    return [(a.key, a.outcome) for a in attempts]


# --- the call: who was cancelled ----------------------------------------------------------------------------

def aborted(_):
    raise TransportError("connection aborted")


def another(_):
    raise RuntimeError("closed")


@pytest.mark.parametrize("makes_of_it, paid", [(aborted, None), (another, None), (lambda _: ok("too late"), 0.002),
                                               (lambda _: None, None)])
def test_a_cancelled_request_ends_whatever_the_transport_makes_of_the_cancellation(makes_of_it, paid):
    async def go():
        seen = []
        router, fake, _ = make_router({"b": [ok("B")]}, on_attempt=seen.append)

        async def hangs(*_):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError as e:
                return makes_of_it(e)

        router.transports["p-a"] = hangs
        task = asyncio.create_task(router.complete("r", MSG))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert fake.calls == [] and rows(seen) == [("a", "cancelled")] and seen[0].cost == paid
        assert router.budgets["r"].spent == (paid or 0)
        assert router.budgets["r"].reserved == 0 and router.breaker.snapshot() == {}
    run(go())


def test_a_timeout_around_the_request_ends_it_too():
    async def go():
        router, fake, _ = make_router({"b": [ok("B")]})

        async def hangs(*_):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                raise TransportError("connection aborted")

        router.transports["p-a"] = hangs
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await router.complete("r", MSG)
        assert fake.calls == []
    run(go())


async def _an_inner_call_is_cancelled(*_):
    inner = asyncio.ensure_future(asyncio.sleep(30))
    asyncio.get_running_loop().call_soon(inner.cancel)
    await inner


@pytest.mark.parametrize("cancelled_before", [True, False])
def test_a_cancellation_inside_the_transport_is_a_failure_of_that_model(cancelled_before):
    """Also in a task that was cancelled once, before the request, and went on: `cancelling()` still counts that one.
    The other: guard."""
    async def go():
        if cancelled_before:
            asyncio.current_task().cancel()
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                pass
        router, _, _ = make_router({"b": [ok("B")]})
        router.transports["p-a"] = _an_inner_call_is_cancelled
        result = await router.complete("r", MSG)
        assert result.key == "b" and rows(result.attempts) == [("a", "error"), ("b", "ok")]
    run(go())


@pytest.mark.parametrize("cancelled_before", [False, True])
def test_a_cancellation_asked_before_the_request_and_not_delivered_yet_ends_it(cancelled_before):    # guard
    """As a Ctrl-C while the caller prepares its messages. Also in a task that went on after an earlier one."""
    async def go():
        router, fake, _ = make_router({"a": [ok("A")], "b": [ok("B")]})
        task = asyncio.current_task()
        if cancelled_before:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await router.complete("r", MSG)
        assert fake.calls == [] and router.budgets["r"].reserved == router.budgets["r"].spent == 0
    run(go())


def test_an_answer_in_the_same_turn_as_the_cancellation_is_charged():
    async def go():
        seen, given = [], []
        router, _, _ = make_router({"b": [ok("B")]}, on_attempt=seen.append)
        gate = asyncio.get_running_loop().create_future()

        async def answers(*_):
            await gate
            given.append(task.cancel())   # the cancellation is there, and the answer goes out all the same
            return ok()

        router.transports["p-a"] = answers
        task = asyncio.create_task(router.complete("r", MSG))
        await asyncio.sleep(0.01)
        gate.set_result(None)
        with pytest.raises(asyncio.CancelledError):
            await task
        assert given == [True] and rows(seen) == [("a", "cancelled")]
        assert seen[0].cost == router.budgets["r"].spent == 0.002 and router.budgets["r"].reserved == 0
    run(go())


@pytest.mark.skipif(sys.version_info < (3, 13), reason="in a task of its own there: see test_review_cases_15")
def test_the_transport_runs_in_the_task_of_the_request():    # guard
    """The shield of an anyio scope, around the cleanup of the SDKs' connections, holds only there."""
    async def go():
        router, _, _ = make_router({}, chain=("a",))
        tasks = []

        async def transport(*_):
            tasks.append(asyncio.current_task())
            return ok()

        router.transports["p-a"] = transport
        await router.complete("r", MSG)
        assert tasks == [asyncio.current_task()]
    run(go())


def test_a_shielded_cleanup_ends_inside_a_cancelled_anyio_scope():    # guard
    anyio = pytest.importorskip("anyio")

    async def go():
        router, _, _ = make_router({}, chain=("a",))
        log = []

        async def transport(*_):
            try:
                await asyncio.sleep(30)
            finally:
                with anyio.CancelScope(shield=True):
                    await asyncio.sleep(0.02)
                    log.append("closed")

        router.transports["p-a"] = transport
        with anyio.move_on_after(0.01) as scope:
            await router.complete("r", MSG)
        assert log == ["closed"] and scope.cancelled_caught
    run(go())


def test_a_scope_or_a_timeout_that_ends_inside_the_transport_does_not_cancel_the_request():    # guard
    async def with_asyncio():
        try:
            async with asyncio.timeout(0.005):
                await asyncio.sleep(30)
        except TimeoutError:
            pass

    async def with_anyio():
        with pytest.importorskip("anyio").move_on_after(0.005):
            await asyncio.sleep(30)

    async def go(inner):
        router, _, _ = make_router({}, chain=("a",))

        async def transport(*_):
            await inner()
            return ok()

        router.transports["p-a"] = transport
        assert (await router.complete("r", MSG)).key == "a"
    for inner in (with_asyncio, with_anyio):
        run(go(inner))


def test_the_request_waits_for_the_transport_to_clean_up():    # guard
    """After a cancellation, a second one included, and after a timeout: no call is left running behind the request."""
    async def go(how):
        ended = []
        router, _, _ = make_router({"b": [ok("B")]}, a=dict(timeout=0.01 if how == "timeout" else 30))

        async def slow_to_close(*_):
            try:
                await asyncio.sleep(30)
            finally:
                try:
                    await asyncio.sleep(0.02)
                finally:
                    ended.append(True)

        router.transports["p-a"] = slow_to_close
        task = asyncio.create_task(router.complete("r", MSG))
        if how != "timeout":
            await asyncio.sleep(0.01)
            task.cancel()
            if how == "twice":
                await asyncio.sleep(0.005)
                task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert rows((await task).attempts) == [("a", "timeout"), ("b", "ok")]
        assert ended == [True] and len(asyncio.all_tasks()) == 1
    for how in ("once", "twice", "timeout"):
        run(go(how))


def test_a_request_cancelled_while_a_timed_out_call_closes_ends():    # guard
    async def go():
        router, fake, _ = make_router({"b": [ok("B")]}, a=dict(timeout=0.01))

        async def slow_to_close(*_):
            try:
                await asyncio.sleep(30)
            finally:
                await asyncio.sleep(0.05)

        router.transports["p-a"] = slow_to_close
        task = asyncio.create_task(router.complete("r", MSG))
        await asyncio.sleep(0.03)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert fake.calls == [] and router.budgets["r"].reserved == 0
    run(go())


def test_an_answer_that_comes_after_the_timeout_all_the_same_is_used():    # guard
    """It is paid: calling another model would pay twice."""
    async def go():
        router, fake, _ = make_router({"b": [ok("B")]}, a=dict(timeout=0.01))

        async def gives_what_it_has(*_):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                return ok("so far")

        router.transports["p-a"] = gives_what_it_has
        result = await router.complete("r", MSG)
        assert result.text == "so far" and rows(result.attempts) == [("a", "ok")] and fake.calls == []
    run(go())


def test_a_transport_error_that_is_also_a_timeout_keeps_its_status():
    class Both(TransportError, TimeoutError):
        pass

    router, _, clock = make_router({"a": [Both("slow down", status=429, retry_after=120)], "b": [ok()]})
    result = run(router.complete("r", MSG))
    assert rows(result.attempts) == [("a", "http_error"), ("b", "ok")]
    assert router.pools["p-a"].credentials[0].cooldown_until == clock() + 120


@pytest.mark.parametrize("status", ["503", "429", "down", object()])
def test_a_status_that_is_not_a_number_does_not_end_the_request(status):
    router, _, clock = make_router({"a": [TransportError("down", status=status)], "b": [ok()]})
    result = run(router.complete("r", MSG))
    assert rows(result.attempts) == [("a", "http_error"), ("b", "ok")]
    assert router.breaker.snapshot()["a"]["failures"] == 1
    assert router.pools["p-a"].credentials[0].cooldown_until <= clock()


# --- the keys -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("named", [None, "chain", "grade", "fallback"])
def test_a_model_that_no_chain_names_is_not_in_service(named):
    """`idle` is on the key of `down`. Only when a chain names it does the key rest for `down` alone; the last three:
    guards."""
    router, _, clock = two_roles({"down": [DOWN], "good": [ok()]})
    router.breaker.failure("good")   # out of service, so only `idle` can be
    router.models["idle"] = ModelSpec("idle", "p", "idle")
    if named == "chain":
        router._chains["other"] = ["idle"]
    elif named == "grade":
        router._grades["other"] = {"premium": ["idle"], "standard": ["down"]}
    elif named == "fallback":
        router._chains["other"], router._fallback = [], ["idle"]
    router.breaker.failure("down")
    with pytest.raises(ChainExhausted):
        run(router.complete("broken", MSG))
    assert resting(router, clock) is (named is None)


def test_a_pool_without_credentials_does_not_break_a_request_on_another_provider():
    class Own:
        def __init__(self, pool):
            self._pool = pool
            self.acquire, self.give_back, self.cooldown = pool.acquire, pool.give_back, pool.cooldown

    router, _, _ = make_router({"a": [DOWN], "b": [ok()]}, threshold=1)
    router.pools["p-b"] = Own(router.pools["p-b"])
    for _ in range(2):   # the second time `a` is open, and tried as its trial
        assert rows(run(router.complete("r", MSG)).attempts)[-1] == ("b", "ok")
        run(router._clock.sleep(61))


@pytest.mark.parametrize("late, taken, sleeps, got", [(50, True, 1, None), (50, False, 1, "k"), (0, True, 2, "k")])
def test_a_late_wake_up_counts_in_the_wait_for_a_key(late, taken, sleeps, got):
    """The key frees up in 60 seconds, and the wait may last 125. The last two: guards. A key that is free at the
    wake-up is taken, and a second wait that fits is made."""
    clock, asked = FakeClock(), []

    async def sleep(seconds):
        asked.append(seconds)
        clock.advance(seconds + 10 * late * (len(asked) == 1))
        if taken and len(asked) == 1:
            assert pool.credentials[0].wait_for(1) == 0
            pool.credentials[0].take(1)

    pool = KeyPool("p", [("k", "s")], rpm=1, max_wait=125, clock=clock, sleep=sleep)
    pool.credentials[0].take(1)
    cred = run(pool.acquire(1))
    assert (cred and cred.name) == got and len(asked) == sleeps


# --- what is reserved -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("change", ["a message added", "a text replaced", "a block changed"])
def test_what_is_reserved_is_what_is_sent(change):
    """The caller changes its messages while the request waits for a key."""
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    before = json.dumps(messages)
    router, _, _ = make_router({"a": [ok()]}, chain=("a",))
    acquire, sent = router.pools["p-a"].acquire, []

    async def meanwhile(tokens):
        if change == "a message added":
            messages.append({"role": "user", "content": "x" * 10_000})
        elif change == "a text replaced":
            messages[0]["content"] = "x" * 10_000
        else:
            messages[0]["content"][0]["text"] = "x" * 10_000
        return await acquire(tokens)

    async def transport(spec, key, got, room):
        sent.append(json.dumps(got))
        return ok()

    router.pools["p-a"].acquire, router.transports["p-a"] = meanwhile, transport
    run(router.complete("r", messages))
    assert sent == [before]


def test_what_a_message_holds_is_not_copied():    # guard
    """Only its lists and dicts are: an object of the user's, that cannot be copied, goes to the transport as it is."""
    block, got = object(), []
    router, _, _ = make_router({"a": [ok()]}, chain=("a",))

    async def transport(spec, key, messages, room):
        got.extend(messages[0]["content"])
        return ok()

    router.transports["p-a"] = transport
    run(router.complete("r", [{"role": "user", "content": (block,)}]))
    assert got[0] is block


@pytest.mark.parametrize("room", [math.inf, 0.5, 1.5])
def test_a_room_that_is_not_a_whole_number_is_refused(room):
    router, fake, _ = make_router({"a": [ok()]}, chain=("a",), a=dict(reasoning_per_m=0.0))
    with pytest.raises(ValueError, match="max_output_tokens"):
        run(router.complete("r", MSG, max_output_tokens=room))
    assert fake.calls == []


@pytest.mark.parametrize("room", [None, 0, 7, 7.0])
def test_a_whole_room_is_taken_as_before(room):    # guard
    router, fake, _ = make_router({"a": [ok()]}, chain=("a",))
    run(router.complete("r", MSG, max_output_tokens=room))
    assert fake.calls == [("a", room or 1024)]


def test_a_budget_does_not_hold_what_is_not_a_number():
    budget = RoleBudget(1.0)
    with pytest.raises(ValueError):
        budget.reserve("r", math.nan)
    assert budget.reserved == 0


def test_the_tolerance_of_the_cap_does_not_make_it_endless():
    budget = RoleBudget(sys.float_info.max)
    budget.add(1e308)
    with pytest.raises(BudgetExhausted):
        budget.reserve("r", 1e308)


# --- what is charged ------------------------------------------------------------------------------------------

def test_a_cost_too_big_for_a_float_is_charged():
    router, _, _ = make_router({"a": [Response("fine", Usage(output=10 ** 308))]}, chain=("a",))
    router.models["a"] = ModelSpec("a", "p-a", "m", input_per_m=1.0, output_per_m=1e9)
    router.budgets["r"].cap = 1e12
    result = run(router.complete("r", MSG))
    assert result.role_spent == result.request_cost == result.attempts[0].cost == sys.float_info.max
    with pytest.raises(BudgetExhausted):
        run(router.complete("r", MSG))


@pytest.mark.parametrize("reported, charged", [(Decimal("0.5"), 0.5), (Decimal("NaN"), None),
                                               (Decimal("Infinity"), None), (Decimal("-1"), None)])
def test_a_cost_reported_as_a_decimal_is_read(reported, charged):
    """The last three, which are no cost: guards."""
    spec = ModelSpec("m", "p", "m", input_per_m=1.0, output_per_m=1.0)
    cost = cost_of(spec, Response("fine", OK, reported_cost=reported))
    assert isinstance(cost, float) and cost == (price(spec, OK) if charged is None else charged)


@pytest.mark.parametrize("completion, reasoning, total, output", [
    (100, 300, None, 100), (100, 300, 1400, 100),   # the total says the same; it was already read so
    (300, 100, None, 200), (300, 300, None, 0), (100, 300, 1100, 0)])
def test_more_reasoning_than_completion_is_beside_it(completion, reasoning, total, output):
    """All but the first: guards."""
    usage = usage_from_openai({"prompt_tokens": 1000, "completion_tokens": completion, "total_tokens": total,
                               "completion_tokens_details": {"reasoning_tokens": reasoning}})
    assert (usage.output, usage.reasoning) == (output, reasoning)


def test_an_attempt_keeps_its_own_usage():
    """A transport that uses one Usage object again for its next answer does not change the rows already made."""
    one, seen = Usage(), []
    router, _, _ = make_router({}, chain=("a",), on_attempt=seen.append)

    async def transport(*_):
        one.output += 10
        return Response("fine", one)

    router.transports["p-a"] = transport
    for _ in range(2):
        run(router.complete("r", MSG))
    assert [a.usage.output for a in seen] == [10, 20]


# --- what the reply says --------------------------------------------------------------------------------------

def reply(content, reason="stop"):
    message = NS(content=content, refusal=None)

    async def create(**_):
        return NS(choices=[NS(message=message, finish_reason=reason)],
                  usage={"prompt_tokens": 1, "completion_tokens": 1})
    transport = OpenAICompatTransport(client_factory=lambda *_: NS(chat=NS(completions=NS(create=create))))
    return run(transport(ModelSpec("m", "p", "m"), "k", MSG, 10))


def test_a_refusal_written_as_a_piece_is_a_refusal():
    assert reply([{"type": "refusal", "refusal": "no"}]).finish == "refusal"
    assert reply([{"type": "text", "text": "yes"}]).finish == "stop"


def test_an_answer_deepseek_interrupted_is_not_an_answer():
    assert reply("The total is", "insufficient_system_resource").finish == "error"


# --- the ledger -----------------------------------------------------------------------------------------------

GOOD = '{"provider": "p", "model": "m", "outcome": "ok", "cost": 0.5, "duration_ms": 100}'


@pytest.mark.parametrize("bad", ['"cost": NaN', '"cost": Infinity', '"cost": 1' + "0" * 400, '"cost": true',
                                 '"duration_ms": NaN', '"duration_ms": Infinity', '"duration_ms": 1' + "0" * 400,
                                 '"duration_ms": true', '"x": ' + "[" * 100_000 + "]" * 100_000])
def test_a_line_that_cannot_be_summed_is_left_out(tmp_path, caplog, bad):
    path = tmp_path / "a.jsonl"
    path.write_text(f'{GOOD}\n{{"provider": "p", "model": "m", "outcome": "ok", {bad}}}\n{GOOD}\n')
    (row,) = summarize(str(path))
    assert (row["attempts"], row["cost_usd"], row["avg_ok_ms"]) == (2, 1.0, 100) and "line 2" in caplog.text


def test_a_sum_too_big_for_a_float_does_not_stop_the_summary(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text((GOOD.replace("100", "1.7e308") + "\n") * 3)
    assert summarize(str(path))[0]["ok"] == 3


# --- the configuration ----------------------------------------------------------------------------------------

def provider(**settings):
    c = conf()
    c["providers"]["p"].update(settings)
    return c


@pytest.mark.parametrize("given", [None, "one with a length"])
def test_a_given_transport_is_used_even_when_it_is_empty(given):
    """None is no transport: the provider's own is made, as before (guard)."""
    class Recorder(list):
        async def __call__(self, *_):
            return ok()

    mine = None if given is None else Recorder()
    router = build_router(conf(), env={"K": "s"}, transports={"p": mine})
    used = router.transports["p"]
    assert isinstance(used, OpenAICompatTransport) if given is None else used is mine


@pytest.mark.parametrize("name", ["model", "messages"])
def test_the_output_limit_cannot_have_the_name_of_another_argument(name):
    with pytest.raises(ValueError, match="max_tokens_param"):
        build_router(provider(max_tokens_param=name), env={"K": "s"})


@pytest.mark.parametrize("url", [datetime.date(2026, 12, 27), datetime.datetime(2026, 12, 27), datetime.time(9, 30)])
def test_a_date_is_not_an_address(url):
    with pytest.raises(ValueError, match="base_url"):
        build_router(provider(base_url=url), env={"K": "s"})


def test_the_address_with_v1_is_said_without_a_key_too():
    c = provider(base_url="https://gw.example.com/v1", transport="anthropic")
    c["providers"]["q"] = {"api_key_env": "K"}
    c["models"]["other"] = dict(c["models"][next(iter(c["models"]))], provider="q")
    c["router"] = {**c.get("router", {}), "fallback": ["other"]}
    c["providers"]["p"]["api_key_env"] = "NOT_SET"
    assert sum("/v1/v1/messages" in w for w in build_router(c, env={"K": "s"}).warnings) == 1


HUGE = 10 ** 400


@pytest.mark.parametrize("field", ["input_per_m", "timeout"])
def test_a_number_too_big_for_a_float_is_refused_by_name(field):
    c = conf()
    next(iter(c["models"].values()))[field] = HUGE
    with pytest.raises(ValueError, match=field):
        build_router(c, env={"K": "s"})


def test_a_wait_too_big_for_a_float_is_refused_by_name():
    with pytest.raises(ValueError, match="max_wait"):
        build_router(provider(max_wait=HUGE), env={"K": "s"})
