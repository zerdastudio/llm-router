"""Odd answers of the providers. Each test fails on the tree that was given, but the ones marked guard."""
import logging
from types import SimpleNamespace as NS

import pytest

from helpers import run

from llm_router import AnthropicTransport, ModelSpec, OpenAICompatTransport, Response, Usage
from llm_router.pricing import cost_of, reported_cost, valid_reported

SPEC = ModelSpec("k", "p", "model-x", input_per_m=1.0, output_per_m=2.0)
MSG = [{"role": "user", "content": "hi"}]
GOOD = {"prompt_tokens": 1000, "completion_tokens": 100}
HUGE = 10 ** 400


def openai(usage=None, content="fine", **kw):
    async def create(**_):
        return NS(choices=[NS(message=NS(content=content), finish_reason="stop")], usage=usage)

    client = NS(chat=NS(completions=NS(create=create)))
    return OpenAICompatTransport(client_factory=lambda key, url: client, **kw)


def anthropic(usage):
    async def create(**_):
        return NS(content=[NS(type="text", text="fine")], stop_reason="end_turn", usage=usage)

    return AnthropicTransport(client_factory=lambda key: NS(messages=NS(create=create)))


def ask(transport, spec=SPEC):
    return run(transport(spec, "key", MSG, 10))


def said(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


# --- content written as pieces -------------------------------------------------------------------------------

def test_text_pieces_are_joined_in_order_and_the_others_left_out():
    pieces = [{"type": "text", "text": "fi"}, {"type": "image_url", "image_url": {"url": "x"}},
              {"type": "thinking", "text": "hmm"}, {"type": "text", "text": None},
              NS(model_dump=lambda: {"type": "text", "text": "ne"})]
    assert ask(openai(content=pieces)).text == "fine"


@pytest.mark.parametrize("content", [[], [{"type": "image_url"}]])   # [] is a guard
def test_pieces_without_text_are_an_empty_text(content):
    assert ask(openai(content=content)).text == ""


def test_pieces_given_as_a_tuple_are_joined_too():
    # guard: a fault that takes only a list for pieces returns the tuple itself as the text
    pieces = ({"type": "text", "text": "fi"}, {"type": "image_url"},
              NS(model_dump=lambda: {"type": "text", "text": "ne"}))
    assert ask(openai(content=pieces)).text == "fine"


# --- a reported cost that cannot be read ---------------------------------------------------------------------

def test_a_cost_too_big_for_a_float_is_not_taken():
    assert reported_cost({"cost": HUGE}) is None
    assert not valid_reported(HUGE)
    assert cost_of(SPEC, Response("x", Usage(input=1000), reported_cost=HUGE)) == pytest.approx(0.001)


@pytest.mark.parametrize("cost", [HUGE, -5, "nan", float("inf"), "1,000", True, False])   # False: a guard
def test_an_unreadable_cost_is_said_once_and_the_table_prices_the_call(cost, caplog):
    transport = openai({**GOOD, "cost": cost}, use_reported_cost=True)
    for _ in range(3):
        reply = ask(transport)
        assert (reply.text, reply.reported_cost) == ("fine", None)
    assert len(said(caplog)) == 1 and "cost" in said(caplog)[0]


# --- a count that cannot be read -----------------------------------------------------------------------------

@pytest.mark.parametrize("count", ["1,000", -5, "nan", float("nan"), HUGE, True])
def test_an_unreadable_count_is_said_once_and_is_not_guessed(count, caplog):
    transport = openai({**GOOD, "prompt_tokens": count})
    for _ in range(3):
        assert ask(transport).usage == Usage(output=100)
    assert len(said(caplog)) == 1 and "prompt_tokens" in said(caplog)[0]


@pytest.mark.parametrize("table, name", [("prompt_tokens_details", "cached_tokens"),
                                         ("prompt_tokens_details", "cache_write_tokens"),
                                         ("completion_tokens_details", "reasoning_tokens")])
def test_an_unreadable_count_in_the_details_is_said(table, name, caplog):
    ask(openai({**GOOD, table: {name: "1,000"}}))
    assert len(said(caplog)) == 1 and f"{table}.{name}" in said(caplog)[0]


def test_one_warning_for_each_model_and_each_number(caplog):
    transport = openai({"prompt_tokens": -1, "completion_tokens": -1})
    other = ModelSpec("other", "p", "model-y")
    for spec in (SPEC, other, SPEC, other):
        ask(transport, spec)
    assert len(said(caplog)) == 4


@pytest.mark.parametrize("name", ["input_tokens", "output_tokens", "cache_read_input_tokens",
                                  "cache_creation_input_tokens"])
def test_anthropic_says_an_unreadable_count_once(name, caplog):
    transport = anthropic({"input_tokens": 10, "output_tokens": 5, name: "1,000"})
    ask(transport)
    ask(transport)
    assert len(said(caplog)) == 1 and name in said(caplog)[0]


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": None, "cost": None},
                                   {**GOOD, "prompt_tokens": "1000", "completion_tokens": 100.0},
                                   {**GOOD, "prompt_tokens_details": None}])
def test_missing_or_readable_numbers_are_not_warned_about(usage, caplog):    # guard
    ask(openai(usage, use_reported_cost=True))
    ask(anthropic(usage))
    assert said(caplog) == []


def test_a_cost_that_is_not_asked_for_is_not_read(caplog):    # guard
    assert ask(openai({**GOOD, "cost": -5})).reported_cost is None
    assert said(caplog) == []
