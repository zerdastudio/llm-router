"""The review of 2.1.2 before its release. Each test fails on the tree that was reviewed, but the ones marked guard."""
import logging
from collections import deque
from types import SimpleNamespace as NS

import pytest

from helpers import make_router, ok, run
from test_review_cases_6 import sent_to_anthropic, text
from test_review_cases_7 import DOWN, MSG, _dear, called, no_key
from test_review_cases_8 import conf

from llm_router import (Attempt, BudgetExhausted, ChainExhausted, FakeTransport, JsonlLedger, ModelSpec,
                        OpenAICompatTransport, Response, TransportError, Usage, build_router, summarize)

KEY = "sk-proj-FAKE-1234567890"


def build(c, **kw):
    return build_router(c, env={"K": "s"}, **kw)


# --- the cap and the models that are down --------------------------------------------------------------------

@pytest.mark.parametrize("dear, opened", [("a", "m"), ("ab", "ma")])
def test_with_the_cap_full_a_model_that_is_down_is_not_called_by_every_request(dear, opened):
    router, fake, _ = make_router({"m": [DOWN], "a": [ok()], "b": [ok()]}, chain=("m", "a", "b"), threshold=1, cap=0.02)
    _dear(router, *dear)
    for key in opened:
        router.breaker.failure(key)
    for _ in range(5):
        with pytest.raises(BudgetExhausted):
            run(router.complete("r", MSG))
    assert called(fake) == [] and router.budgets["r"].reserved == 0


def test_the_error_has_the_numbers_of_the_refusal():
    """`b` does not fit while another request holds money; `a`, put off, is then tried and fails, and in the
    meantime the money has come back. The error says why `b` did not fit."""
    router, _, _ = make_router({"a": [DOWN], "b": [ok()]}, threshold=1, cap=0.03)
    # it fits alone, not beside the other request
    router.models["b"] = ModelSpec("b", "p-b", "m", input_per_m=1.0, output_per_m=100.0, max_output_tokens=250)
    budget = router.budgets["r"]
    held = budget.reserve("r", 0.01)
    acquire = router.pools["p-a"].acquire

    async def opens_during_the_wait(tokens):
        router.breaker.failure("a")
        return await acquire(tokens)

    async def fails_after_the_other_ended(*_):
        budget.release(held)
        raise DOWN

    router.pools["p-a"].acquire = opens_during_the_wait
    router.transports["p-a"] = fails_after_the_other_ended
    with pytest.raises(BudgetExhausted) as e:
        run(router.complete("r", MSG))
    e = e.value
    assert [a.key for a in e.attempts] == ["a"] and budget.reserved == 0
    assert e.reserved == pytest.approx(0.01) and e.spent + e.reserved + e.needed > e.cap


@pytest.mark.parametrize("script, calls", [({"dear": [ok()]}, []), ({"mid": [DOWN], "dear": [ok()]}, ["mid"]),
                                           ({"mid": [DOWN], "dear": [ok()], "last": [ok("L")]}, ["mid", "last"])])
def test_the_cap_is_not_blamed_when_a_key_was_missing(script, calls):
    """The model in service has no free key; of the open ones tried after all, `dear` does not fit under the cap."""
    router, fake, _ = make_router({**script, "cheap": [ok()]}, chain=(*script, "cheap"), threshold=1, cap=0.05)
    _dear(router, "dear")
    no_key(router, "cheap")
    for key in script:
        router.breaker.failure(key)
    if "last" in calls:
        assert run(router.complete("r", MSG)).key == "last"
    else:
        with pytest.raises(ChainExhausted):
            run(router.complete("r", MSG))
    assert called(fake) == calls and router.budgets["r"].reserved == 0


@pytest.mark.parametrize("status, neighbour, rests", [
    (500, "in service", False), (503, "in service", False), (429, "in service", True), (500, "open", True),
    (500, "none", True)])   # the last three: guards
def test_a_model_that_is_down_does_not_rest_a_key_another_one_needs(status, neighbour, rests):
    """`down`, open, is tried after all because `good` has no free key. `other`, of another role, is on its key."""
    router, fake, clock = make_router({"down": [TransportError("down", status=status)], "good": [ok()]},
                                      chain=("down", "good"), threshold=1)
    if neighbour != "none":
        router.models["other"] = ModelSpec("other", "p-down", "m", input_per_m=1.0, output_per_m=1.0)
        router._chains["another role"] = ["other"]
    no_key(router, "good")
    router.breaker.failure("down")
    if neighbour == "open":
        router.breaker.failure("other")
    with pytest.raises(ChainExhausted):
        run(router.complete("r", MSG))
    assert called(fake) == ["down"]
    assert (router.pools["p-down"].credentials[0].cooldown_until > clock()) is rests


# --- a key is never shown ------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [{"K": KEY}, [KEY, 5]])
def test_the_error_about_key_variables_does_not_show_them(value):
    c = conf()
    c["providers"]["p"]["api_key_env"] = value
    with pytest.raises(ValueError, match="^provider 'p': api_key_env must be ") as e:
        build(c)
    assert KEY not in str(e.value)


@pytest.mark.parametrize("written", [KEY, [KEY], [KEY, "K"], "gsk_FAKE1234567890"])
def test_a_key_written_in_place_of_its_variable_is_not_shown(written, caplog):
    c = conf()
    c["providers"]["q"] = {"api_key_env": "K"}
    c["providers"]["p"]["api_key_env"] = written
    c["models"]["b"] = {**c["models"]["a"], "provider": "q"}
    c["roles"]["r"]["chain"] = ["a", "b"]
    with caplog.at_level(logging.DEBUG, "llm_router"):
        said = " ".join(build(c).warnings) + caplog.text
    key = written if isinstance(written, str) else written[0]
    assert key not in said and f"{key[:4]!r}... (cut: is it the key itself?)" in said


def test_a_variable_that_is_not_set_is_still_named():   # guard
    c = conf()
    c["providers"]["p"]["api_key_env"] = ["K", "OPENAI_API_KEY_2"]
    assert build(c).warnings == ["provider 'p': key variable 'OPENAI_API_KEY_2' is missing; skipped"]


# --- the ledger ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("line", [
    "{}", "null", "12", '["a"]', '{"provider": "p", "model": "m"}', '{"provider": 5, "model": "m", "outcome": "ok"}',
    '{"provider": "p", "model": "m", "outcome": "ok", "cost": "0.1"}',
    '{"provider": "p", "model": "m", "outcome": "ok", "duration_ms": null}'])
def test_a_line_that_is_json_but_not_an_attempt_is_left_out(line, tmp_path, caplog):
    path = str(tmp_path / "attempts.jsonl")
    good = Attempt("r", "k", "p", "m", "ok", cost=0.5)
    JsonlLedger(path)(good)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    JsonlLedger(path)(good)
    (row,) = summarize(path)
    assert (row["attempts"], row["ok"], row["cost_usd"]) == (2, 2, 1.0)
    assert "line 2 cannot be read, left out of the summary: it is not an attempt" in caplog.text


# --- cache writes with no price ------------------------------------------------------------------------------

def test_cache_writes_with_no_price_are_said_once_a_model(caplog):
    written = Response("fine", Usage(input=10, cache_write=2000, output=5))
    router, _, _ = make_router({"a": [written]})
    assert run(router.complete("r", MSG)).request_cost == pytest.approx((2010 * 1.0 + 5 * 10.0) / 1e6)
    run(router.complete("r", MSG))
    assert caplog.text.count("a wrote 2000 tokens to the cache and has no cache_write_per_m") == 1


@pytest.mark.parametrize("response, price", [
    (Response("fine", Usage(input=10, cache_write=2000, output=5)), 1.25),
    (Response("fine", Usage(input=10, cache_write=2000, output=5), reported_cost=0.001), None),
    (Response("fine", Usage(input=10, output=5)), None)])
def test_nothing_is_said_when_the_price_is_known_or_nothing_was_written(response, price, caplog):
    # guard
    router, _, _ = make_router({"a": [response]}, a={"cache_write_per_m": price})
    run(router.complete("r", MSG))
    assert "cache" not in caplog.text


# --- configurations that worked and still do -----------------------------------------------------------------

@pytest.mark.parametrize("table, key, value, meant", [
    ("router", "fallback", "", []), ("role", "chain", "", []), ("router", "window_hours", "", 0),
    ("role", "window_hours", "", 0), ("model", "free", 0, False), ("provider", "use_reported_cost", 0, False),
    ("provider", "use_reported_cost", 1, True)])
def test_a_value_that_says_what_it_means_is_read_with_a_warning(table, key, value, meant):
    c = conf()
    if key == "chain":
        c["router"]["fallback"] = ["a"]
    where, target = {"router": ("[router]", c["router"]), "provider": ("provider 'p'", c["providers"]["p"]),
                     "model": ("model 'a'", c["models"]["a"]), "role": ("role 'r'", c["roles"]["r"])}[table]
    target[key] = value
    router = build(c)
    assert router.warnings == [f"{where}: {key} = {value!r} is read as {meant!r}: write it so"]
    assert target[key] == value and type(target[key]) is type(value)   # the caller's own table is left as it was
    if key == "window_hours":
        assert router.budgets["r"].window_s is None
    if key == "use_reported_cost":
        assert router.transports["p"].use_reported_cost is meant


def test_an_empty_max_tokens_param_is_the_default():
    c = conf()
    c["providers"]["p"]["max_tokens_param"] = ""
    router = build(c)
    assert router.transports["p"].max_tokens_param == "max_tokens" and router.warnings == []


@pytest.mark.parametrize("value", [deque(["a"]), {"a": 1}.keys()])
def test_a_list_of_models_can_be_any_sequence_of_names(value):
    c = conf()
    c["router"]["fallback"] = c["roles"]["r"]["chain"] = value
    assert build(c).chain_for("r") == ["a"]


def test_a_url_object_goes_to_the_sdk_as_it_is():
    class Url:
        def __str__(self):
            return "https://gateway.example/v1"

    c, url = conf(), Url()
    c["providers"]["p"]["base_url"] = url
    router = build(c)
    assert router.transports["p"].base_url is url and router.warnings == []


def test_numbers_written_as_strings_are_read_in_every_form():
    c = conf()
    c["router"].update(max_chain="3.0", breaker_threshold="2.0", window_hours="0")
    router = build(c)
    assert (router.max_chain, router.breaker.threshold, router.budgets["r"].window_s) == (3, 2, None)


@pytest.mark.parametrize("key, value", [("use_reported_cost", True), ("max_tokens_param", "max_completion_tokens")])
def test_a_setting_the_anthropic_transport_does_not_use_is_said(key, value):
    c = conf()
    c["providers"]["p"].update({"transport": "anthropic", key: value})
    assert build(c).warnings == [f"provider 'p': {key} does nothing with transport = 'anthropic'"]
    assert build(c, transports={"p": FakeTransport({"a": [ok()]})}).warnings == []


# --- what a provider or a caller writes in another shape -----------------------------------------------------

@pytest.mark.parametrize("details", ["n/a", [{"cached_tokens": 1}], 7])
@pytest.mark.parametrize("field", ["prompt_tokens_details", "completion_tokens_details"])
def test_usage_details_that_are_not_a_table_do_not_lose_a_paid_answer(field, details):
    async def create(**_):
        return NS(choices=[NS(message=NS(content="good"), finish_reason="stop")],
                  usage={"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100, field: details})

    transport = OpenAICompatTransport(client_factory=lambda key, url: NS(chat=NS(completions=NS(create=create))))
    result = run(build(conf(), transports={"p": transport}).complete("r", MSG))
    assert result.text == "good" and result.request_cost == pytest.approx(1100 / 1e6)


def test_a_system_block_on_its_own_and_texts_in_a_list_reach_anthropic_as_blocks():
    block = text("Be brief.", cache_control={"type": "ephemeral"})
    assert sent_to_anthropic(block)["system"] == [block]
    assert sent_to_anthropic(["Be brief.", "", "\n", "Be kind."])["system"] == [text("Be brief."), text("Be kind.")]
