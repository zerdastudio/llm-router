"""The grade switch: a premium and a standard chain per role, an active grade, and a grade per call."""
import asyncio
import json
import os
import tempfile

import pytest

from helpers import FakeClock, ok, run

from llm_router import (CircuitBreaker, FakeTransport, JsonlLedger, KeyPool, ModelSpec, RoleBudget, Router,
                        TransportError, summarize)
from llm_router.config import build_router

MSG = [{"role": "user", "content": "hello"}]


def graded_router(transport, *, premium=("p1", "p2"), standard=("s1", "s2"), fallback=(), chains=None, grade="standard",
                  on_attempt=None):
    clock = FakeClock()
    chains = chains or {}
    keys = set(premium) | set(standard) | set(fallback) | {k for c in chains.values() for k in c}
    models = {k: ModelSpec(k, f"p-{k}", f"model-{k}", input_per_m=1.0, output_per_m=10.0) for k in keys}
    pools = {m.provider: KeyPool(m.provider, [(f"{m.provider}-0", "secret")], clock=clock, sleep=clock.sleep)
             for m in models.values()}
    roles = ["r"] + list(chains)
    return Router(
        models=models, chains=chains, grades={"r": {"premium": list(premium), "standard": list(standard)}},
        budgets={role: RoleBudget(1.0, 3600.0, clock=clock) for role in roles},
        pools=pools, transports={m.provider: transport for m in models.values()}, fallback=fallback,
        breaker=CircuitBreaker(3, 60, clock=clock), on_attempt=on_attempt, clock=clock, grade=grade,
    )


def answers_with_own_key():
    return FakeTransport({k: [ok(k)] for k in ("p1", "p2", "s1", "s2", "a", "f")})


# 1. The switch: the same role answers from the active grade's chain.
def test_switch_changes_the_chain():
    router = graded_router(answers_with_own_key())
    first = run(router.complete("r", MSG))
    assert (first.key, first.grade, router.grade) == ("s1", "standard", "standard")
    router.set_grade("premium")
    second = run(router.complete("r", MSG))
    assert (second.key, second.grade, router.grade) == ("p1", "premium", "premium")
    assert [a.grade for a in second.attempts] == ["premium"]


# 2. A grade for one call only: the active grade does not move.
def test_grade_of_one_call():
    router = graded_router(answers_with_own_key())
    result = run(router.complete("r", MSG, grade="premium"))
    assert (result.key, result.grade) == ("p1", "premium")
    assert router.grade == "standard"
    assert run(router.complete("r", MSG)).key == "s1"


# 3. Two concurrent calls with different grades do not touch each other.
def test_concurrent_calls_keep_their_grades():
    from llm_router import Delay
    transport = FakeTransport({"p1": [Delay(0.01, ok("p1"))], "s1": [Delay(0.01, ok("s1"))]})
    router = graded_router(transport)

    async def both():
        return await asyncio.gather(router.complete("r", MSG, grade="premium"),
                                    router.complete("r", MSG, grade="standard"))

    prem, std = run(both())
    assert (prem.key, prem.grade, [a.grade for a in prem.attempts]) == ("p1", "premium", ["premium"])
    assert (std.key, std.grade, [a.grade for a in std.attempts]) == ("s1", "standard", ["standard"])


# 4. A switch in the middle of a request does not change that request: its next model comes from the grade it
# started with. A router that read the grade again before each model would answer with p2 here.
def test_switch_during_a_request_keeps_its_chain():
    started, release = asyncio.Event(), asyncio.Event()

    async def transport(spec, api_key, messages, room):
        if spec.key == "s1":
            started.set()
            await release.wait()
            raise TransportError("down", status=500)
        return ok(spec.key)

    router = graded_router(transport)

    async def scenario():
        task = asyncio.create_task(router.complete("r", MSG))
        await started.wait()
        router.set_grade("premium")
        release.set()
        return await task

    result = run(scenario())
    assert [(a.key, a.outcome, a.grade) for a in result.attempts] == [("s1", "http_error", "standard"),
                                                                      ("s2", "ok", "standard")]
    assert (result.key, result.grade, router.grade) == ("s2", "standard", "premium")


# 5. A role with one chain is the same in both grades, and its grade in the ledger is None.
def test_role_with_one_chain_ignores_the_grade():
    router = graded_router(answers_with_own_key(), chains={"c": ["a"]})
    router.set_grade("premium")
    result = run(router.complete("c", MSG, grade="standard"))
    assert (result.key, result.grade, [a.grade for a in result.attempts]) == ("a", None, [None])
    assert router.chain_for("c", "premium") == router.chain_for("c", "standard") == ["a"]
    assert sorted(router.roles) == ["c", "r"]


CONF = {
    "router": {"budget_usd": 1.0},
    "providers": {"one": {"api_key_env": "ONE_KEY"}, "two": {"api_key_env": "TWO_KEY"}},
    "models": {
        "big": {"provider": "one", "input_per_m": 3, "output_per_m": 15},
        "small": {"provider": "two", "input_per_m": 0.1, "output_per_m": 0.4},
    },
    "roles": {"review": {"premium": ["big"], "standard": ["small"]}},
}


def fake_providers():
    return {"one": FakeTransport({"big": [ok("big")]}), "two": FakeTransport({"small": [ok("small")]})}


# 6. A grade chain left empty at load serves the other chain; the ledger names the chain that served.
def test_empty_grade_chain_serves_the_other_one():
    lines = []
    router = build_router(CONF, env={"TWO_KEY": "k2"}, transports=fake_providers(), on_attempt=lines.append)
    assert any("review" in w and "premium chain has no model" in w for w in router.warnings)
    assert any("provider 'one'" in w for w in router.warnings)   # the loader's own warning stays, in front
    result = run(router.complete("review", MSG, grade="premium"))
    assert (result.key, result.grade) == ("small", "standard")
    assert [(a.key, a.grade) for a in lines] == [("small", "standard")]
    assert router.chain_for("review", "premium") == ["small"]


def test_config_grade_at_start():
    conf = dict(CONF, router={"budget_usd": 1.0, "grade": "premium"})
    router = build_router(conf, env={"ONE_KEY": "k1", "TWO_KEY": "k2"}, transports=fake_providers())
    assert router.grade == "premium"
    assert run(router.complete("review", MSG)).key == "big"
    assert router.warnings == []


def test_config_grade_without_graded_roles_warns():
    conf = dict(CONF, router={"budget_usd": 1.0, "grade": "premium"}, roles={"plain": {"chain": ["small"]}})
    router = build_router(conf, env={"TWO_KEY": "k2"}, transports=fake_providers())
    assert any("changes nothing" in w for w in router.warnings)


# 7. What the loader, the constructor and the switch refuse.
@pytest.mark.parametrize("role, words", [
    ({"chain": ["small"], "premium": ["big"], "standard": ["small"]}, "not both"),
    ({"premium": ["big"]}, "not only premium"),
    ({"standard": ["small"]}, "not only standard"),
])
def test_loader_refuses_a_bad_role(role, words):
    conf = dict(CONF, roles={"review": role})
    with pytest.raises(ValueError, match=words):
        build_router(conf, env={"ONE_KEY": "k1", "TWO_KEY": "k2"}, transports=fake_providers())


def test_loader_refuses_an_unknown_grade():
    conf = dict(CONF, router={"budget_usd": 1.0, "grade": "gold"})
    with pytest.raises(ValueError, match="'gold'"):
        build_router(conf, env={"ONE_KEY": "k1", "TWO_KEY": "k2"}, transports=fake_providers())


def test_switch_and_call_refuse_an_unknown_grade():
    transport = answers_with_own_key()
    router = graded_router(transport, chains={"c": ["a"]})
    with pytest.raises(ValueError, match="'gold'"):
        router.set_grade("gold")
    for role in ("r", "c"):
        with pytest.raises(ValueError, match="'gold'"):
            run(router.complete(role, MSG, grade="gold"))
        with pytest.raises(ValueError, match="'gold'"):
            router.chain_for(role, "gold")
    assert router.grade == "standard"
    assert transport.calls == []   # refused before any call


def test_constructor_checks_the_grade_chains():
    with pytest.raises(ValueError, match="unknown model 'ghost'"):
        Router(models={}, chains={}, grades={"r": {"premium": ["ghost"], "standard": []}},
               budgets={"r": RoleBudget(1.0, None)}, pools={}, transports={})
    spec = ModelSpec("m", "p", "m")
    common = dict(models={"m": spec}, budgets={"r": RoleBudget(1.0, None)}, pools={"p": KeyPool("p", [("k", "s")])},
                  transports={"p": answers_with_own_key()})
    with pytest.raises(ValueError, match="exactly a 'premium' and a 'standard'"):
        Router(chains={}, grades={"r": {"premium": ["m"]}}, **common)
    with pytest.raises(ValueError, match="both a chain and premium/standard"):
        Router(chains={"r": ["m"]}, grades={"r": {"premium": ["m"], "standard": ["m"]}}, **common)
    with pytest.raises(ValueError, match="grade must be"):
        Router(chains={}, grades={"r": {"premium": ["m"], "standard": ["m"]}}, grade="gold", **common)


# The shared fallback goes after a grade chain, without repeats.
def test_fallback_after_the_grade_chain():
    router = graded_router(answers_with_own_key(), premium=("p1", "f"), standard=("s1",), fallback=("f",))
    assert router.chain_for("r", "premium") == ["p1", "f"]
    assert router.chain_for("r", "standard") == ["s1", "f"]
    assert router.chain_for("r") == ["s1", "f"]


# 8. The JSON Lines ledger writes the grade; a summary still reads a file written before the field existed.
def test_ledger_writes_the_grade_and_reads_old_files():
    path = os.path.join(tempfile.mkdtemp(prefix="llm-router-grade-"), "attempts.jsonl")
    router = graded_router(answers_with_own_key(), on_attempt=JsonlLedger(path))
    run(router.complete("r", MSG, grade="premium"))
    with open(path, encoding="utf-8") as f:
        row = json.loads(f.readline())
    assert (row["key"], row["grade"]) == ("p1", "premium")
    old = {k: v for k, v in row.items() if k != "grade"}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(old) + "\n")
    summary = summarize(path)
    assert [(s["model"], s["attempts"], s["ok"]) for s in summary] == [("model-p1", 2, 2)]


# Valkyrie's review of the 2.1 code: what a role writes outside the rule, and the loader's arguments and log.
def test_unknown_role_keys_are_reported():
    conf = dict(CONF, router={"budget_usd": 1.0, "fallback": ["small"]},
                roles={"review": {"Premium": ["big"], "Standard": ["small"], "grade": "premium"}})
    router = build_router(conf, env={"ONE_KEY": "k1", "TWO_KEY": "k2"}, transports=fake_providers())
    unknown = [w for w in router.warnings if "unknown key" in w]
    assert [w.split("unknown key ")[1].split(" ")[0] for w in unknown] == ["'Premium'", "'Standard'", "'grade'"]


def test_a_grade_chain_written_empty_is_refused():
    conf = dict(CONF, roles={"review": {"premium": [], "standard": ["small"]}})
    with pytest.raises(ValueError, match="premium chain is written empty"):
        build_router(conf, env={"ONE_KEY": "k1", "TWO_KEY": "k2"}, transports=fake_providers())


def test_loader_takes_a_grade_argument():
    router = build_router(CONF, env={"ONE_KEY": "k1", "TWO_KEY": "k2"}, transports=fake_providers(), grade="premium")
    assert router.grade == "premium"
    with pytest.raises(ValueError, match="'gold'"):
        build_router(CONF, env={"ONE_KEY": "k1", "TWO_KEY": "k2"}, transports=fake_providers(), grade="gold")
    with pytest.raises(ValueError, match="come from the file"):
        build_router(CONF, env={"ONE_KEY": "k1", "TWO_KEY": "k2"}, transports=fake_providers(), grades={})


def test_log_gives_the_cause_before_the_effect(caplog):
    with caplog.at_level("WARNING", logger="llm_router"):
        build_router(CONF, env={"TWO_KEY": "k2"}, transports=fake_providers())
    messages = [r.getMessage() for r in caplog.records]
    cause = next(i for i, m in enumerate(messages) if "provider 'one'" in m)
    effect = next(i for i, m in enumerate(messages) if "premium chain has no model" in m)
    assert cause < effect


def test_both_chains_empty_with_fallback_warns():
    conf = dict(CONF, router={"budget_usd": 1.0, "fallback": ["small"]},
                models=dict(CONF["models"], other={"provider": "one", "input_per_m": 1, "output_per_m": 2}),
                roles={"review": {"premium": ["big"], "standard": ["other"]}})
    router = build_router(conf, env={"TWO_KEY": "k2"}, transports=fake_providers())
    assert any("neither chain has a model" in w for w in router.warnings)
    result = run(router.complete("review", MSG, grade="premium"))
    assert (result.key, result.grade) == ("small", "premium")
