"""The transport and pricing defects D20, D22 and D36. Each cure has a test that fails without it."""
from types import SimpleNamespace as NS

import pytest

from helpers import make_router, ok, run

from llm_router import AnthropicTransport, ModelSpec, OpenAICompatTransport, TransportError, Usage, price
from llm_router.pricing import usage_from_openai

SPEC = ModelSpec("k", "p", "model-x")
USER = {"role": "user", "content": "hi"}


def sent_to_anthropic(*contents):
    """What AnthropicTransport hands the SDK for these system messages, followed by a user message."""
    sent = {}

    async def create(**kw):
        sent.update(kw)
        return NS(content=[NS(type="text", text="ok")], stop_reason="end_turn", usage=None)

    transport = AnthropicTransport(client_factory=lambda key: NS(messages=NS(create=create)))
    run(transport(SPEC, "k", [{"role": "system", "content": c} for c in contents] + [USER], 8))
    assert sent["messages"] == [USER]
    return sent


def text(value, **extra):
    return {"type": "text", "text": value, **extra}


# --- D20: system messages written as blocks ------------------------------------------------------------------

def test_system_blocks_reach_anthropic_as_blocks_with_their_cache_control():
    blocks = [text("Long rules.", cache_control={"type": "ephemeral"}), text("Be brief.")]
    assert sent_to_anthropic(blocks)["system"] == blocks


def test_system_texts_and_blocks_together_keep_their_order():
    blocks = [text("B", cache_control={"type": "ephemeral"})]
    assert sent_to_anthropic("A", blocks, "", "C")["system"] == [text("A"), *blocks, text("C")]
    assert blocks == [text("B", cache_control={"type": "ephemeral"})]   # the caller's list is left as it came


def test_system_blocks_given_as_a_tuple_are_blocks_too():
    assert sent_to_anthropic((text("A"),))["system"] == [text("A")]


def test_a_system_message_with_no_content_is_not_sent_as_the_word_none():
    assert "system" not in sent_to_anthropic(None)
    assert sent_to_anthropic("A", None)["system"] == "A"


def test_an_empty_list_of_system_blocks_sends_no_system():
    assert "system" not in sent_to_anthropic([])


# --- D22: cache writes of an OpenAI-compatible endpoint ------------------------------------------------------

def written(prompt, cached, write):
    return {"prompt_tokens": prompt, "completion_tokens": 10, "total_tokens": prompt + 10,
            "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": write}}


@pytest.mark.parametrize("write_price,cost", [(3.75, 0.02565), (None, 0.02115)])
def test_openai_cache_writes_are_counted_and_priced(write_price, cost):
    async def create(**kw):
        return NS(choices=[NS(message=NS(content="hi", refusal=None), finish_reason="stop")],
                  usage=written(10000, 3000, 6000))

    client = NS(chat=NS(completions=NS(create=create)))
    transport = OpenAICompatTransport(client_factory=lambda key, url: client)
    spec = ModelSpec("k", "p", "m", input_per_m=3.0, output_per_m=15.0, cache_read_per_m=0.0,
                     cache_write_per_m=write_price)
    usage = run(transport(spec, "k", [USER], 8)).usage
    assert usage == Usage(input=1000, cache_read=3000, cache_write=6000, output=10)
    assert price(spec, usage) == pytest.approx(cost)


@pytest.mark.parametrize("cached,write,read,stored", [(800, 900, 800, 200), (0, 5000, 0, 1000)])
def test_openai_cache_counts_that_do_not_add_up_count_no_token_twice(cached, write, read, stored):
    usage = usage_from_openai(written(1000, cached, write))
    assert usage == Usage(input=0, cache_read=read, cache_write=stored, output=10)


# --- D36: a retry-after that is not a finite number >= 0 -----------------------------------------------------

class RateLimited(Exception):
    status_code = 429

    def __init__(self, retry_after):
        super().__init__("429")
        self.response = NS(headers={"retry-after": retry_after})


@pytest.mark.parametrize("header", ["NaN", "inf", "-inf", "Infinity", "1e999", "-5"])
def test_a_retry_after_header_that_is_no_wait_is_read_as_not_given(header):
    async def create(**kw):
        raise RateLimited(header)

    client = NS(chat=NS(completions=NS(create=create)))
    with pytest.raises(TransportError) as info:
        run(OpenAICompatTransport(client_factory=lambda key, url: client)(SPEC, "k", [USER], 8))
    assert info.value.retry_after is None


@pytest.mark.parametrize("given", [float("nan"), float("inf"), float("-inf"), -5.0, 10 ** 400, "7", True])
def test_a_transport_of_your_own_with_no_usable_wait_leaves_the_usual_rest(given):
    error = TransportError("busy", status=429, retry_after=given)
    router, _, clock = make_router({"a": [error, ok("A")]}, chain=("a",))
    with pytest.raises(Exception, match="every model failed"):
        run(router.complete("r", [USER]))
    (cred,) = router.pools["p-a"].credentials
    assert cred.cooldown_until == clock() + 30.0
