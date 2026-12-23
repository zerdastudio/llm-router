"""Defects open after 2.1.1: the printed ledger table, a torn ledger line, and when a budget window resets."""
import logging

import pytest

from helpers import FakeClock, make_router, ok, run

from llm_router import Attempt, BudgetExhausted, JsonlLedger, KeyPool, RoleBudget, TransportError, summarize
from llm_router.ledger import main as ledger_main

MSG = [{"role": "user", "content": "hi"}]


# --- D28: the ledger table ------------------------------------------------------------------------------------

def test_long_names_are_printed_whole_and_the_columns_stay_aligned(tmp_path, capsys):
    path = str(tmp_path / "l.jsonl")
    models = ["meta-llama/llama-3.3-70b-instruct", "meta-llama/llama-3.3-70b-instruct:free", "small"]
    for model in models:
        JsonlLedger(path)(Attempt("r", "k", "openrouter", model, "ok", cost=0.01, duration_ms=100))
    assert ledger_main([path]) == 0
    header, *lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == sorted("openrouter/" + m for m in models)
    end = header.index("known $") + len("known $")   # where the right-aligned cost column ends
    assert [line[end - 8:end] for line in lines] == ["0.010000"] * 3


# --- D34: a torn line ------------------------------------------------------------------------------------------

def written(path, model: str) -> None:
    JsonlLedger(str(path))(Attempt("r", "k", "p", model, "ok", cost=0.01))


@pytest.mark.parametrize("torn", [b'{"ts": 1.0, "role": "r", "ke', b'{"ts": 1.0, "error": "perch\xc3'],
                         ids=["between characters", "inside a character"])
def test_a_row_written_after_a_torn_line_is_read_back(tmp_path, caplog, torn):
    path = tmp_path / "l.jsonl"
    written(path, "before")
    with open(path, "ab") as f:
        f.write(torn)
    written(path, "after")
    with caplog.at_level(logging.WARNING, logger="llm_router"):
        rows = summarize(str(path))
    assert [(r["model"], r["attempts"]) for r in rows] == [("after", 1), ("before", 1)]
    [warning] = caplog.messages
    assert "line 2 cannot be read" in warning


def test_a_ledger_that_ends_in_a_torn_line_can_still_be_summarized(tmp_path, caplog):
    path = tmp_path / "l.jsonl"
    written(path, "before")
    with open(path, "ab") as f:
        f.write(b'{"ts": 1.0, "ro')
    with caplog.at_level(logging.WARNING, logger="llm_router"):
        [row] = summarize(str(path))
    assert row["model"] == "before" and len(caplog.messages) == 1


# --- D27: "resets never" ----------------------------------------------------------------------------------------

def refusal(budget: RoleBudget, amount: float) -> str:
    with pytest.raises(BudgetExhausted) as info:
        budget.reserve("r", amount)
    assert info.value.resets_in is None
    return str(info.value)


def test_a_window_that_has_not_started_does_not_reset_never():
    text = refusal(RoleBudget(1.0, 3600, clock=FakeClock()), 1.5)
    assert "never" not in text and "no window is running" in text


def test_a_window_that_has_ended_does_not_reset_never():
    clock = FakeClock()
    budget = RoleBudget(1.0, 3600, clock=clock)
    budget.settle(budget.reserve("r", 0.5), 0.5)
    clock.advance(4000)
    text = refusal(budget, 1.5)
    assert "never" not in text and "no window is running" in text


def test_the_routers_own_refusal_does_not_say_never_after_the_window_ended():
    """The cap refuses `b` while `a`, skipped after the wait for its key, is still to be tried; `a`'s call then
    outlasts the window and fails, so the router raises with no window running."""
    clock = FakeClock()
    router, fake, _ = make_router({"a": [], "b": [ok()]}, clock=clock, window=100.0, threshold=1)

    class OpensDuringTheWait(KeyPool):
        async def acquire(self, tokens):
            router.breaker.failure("a")
            return await super().acquire(tokens)

    router.pools["p-a"] = OpensDuringTheWait("p-a", [("k", "s")], clock=clock, sleep=clock.sleep)
    budget = router.budgets["r"]
    reserve = budget.reserve

    seen: list[int] = []

    async def slow_failure(spec, key, messages, room):
        clock.advance(200)
        raise TransportError("boom")

    def refuse_second(role, amount, attempts=None, **kw):   # the second reservation, `b`'s, does not fit
        seen.append(1)
        return reserve(role, 2.0 if len(seen) == 2 else amount, attempts, **kw)

    budget.reserve = refuse_second
    router.transports["p-a"] = slow_failure
    with pytest.raises(BudgetExhausted) as info:
        run(router.complete("r", MSG))
    assert [(a.key, a.outcome) for a in info.value.attempts] == [("a", "http_error")]
    assert info.value.resets_in is None
    assert "never" not in str(info.value) and "no window is running" in str(info.value)
