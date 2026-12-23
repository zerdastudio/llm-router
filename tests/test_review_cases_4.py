"""The configuration defects left open in 2.1.1 (D30, D32, D37). Each cure has a test that fails on 2.1.1."""
import os
import tomllib

import pytest

from helpers import ok, run

from llm_router import FakeTransport, build_router

MSG = [{"role": "user", "content": "hello"}]
EXAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "router.example.toml")


def conf():
    return {"router": {"budget_usd": 1.0},
            "providers": {"p": {"api_key_env": "K"}},
            "models": {k: {"provider": "p", "input_per_m": 1.0, "output_per_m": 1.0} for k in ("a", "b")},
            "roles": {"r": {"chain": ["a"]}}}


def build(c, **env):
    return build_router(c, env=env or {"K": "s"}, transports={"p": FakeTransport({"a": [ok()], "b": [ok()]})})


# --- D30: prices of 0 and 0 without free ---------------------------------------------------------------------

def test_prices_of_zero_without_free_are_accepted_with_a_warning():
    c = conf()
    c["models"]["a"].update(input_per_m=0, output_per_m=0)
    router = build(c)
    (said,) = router.warnings
    assert said.startswith("model 'a'") and "cap does not limit how many are sent" in said and "passed it" in said
    assert run(router.complete("r", MSG)).request_cost == 0


@pytest.mark.parametrize("field", ["cache_read_per_m", "cache_write_per_m", "reasoning_per_m"])
def test_prices_of_zero_beside_another_price_say_what_the_cap_counts(field):
    c = conf()
    c["models"]["a"].update({"input_per_m": 0, "output_per_m": 0, field: 2.0})
    (said,) = build(c).warnings
    assert f"the cap counts only the tokens priced by {field}" in said and "does not limit" not in said


# --- D32: names the loader does not know ---------------------------------------------------------------------

@pytest.mark.parametrize("path,where", [(("router",), "[router]"), (("providers", "p"), "provider 'p'"),
                                        (("models", "a"), "model 'a'")])
def test_a_misspelt_setting_is_named(path, where):
    c = conf()
    table = c
    for step in path:
        table = table[step]
    table["RPM"] = 1
    (said,) = build(c).warnings
    assert said.startswith(f"{where}: unknown key 'RPM' ignored")


@pytest.mark.parametrize("name,value", [("routers", {"max_chain": 1}), ("max_chain", 1)])
def test_an_unknown_top_level_table_or_key_is_named(name, value):
    (said,) = build(dict(conf(), **{name: value})).warnings
    assert said.startswith(f"configuration: unknown key {name!r} ignored")


def test_misspelt_settings_are_named_for_what_gets_skipped_too():
    c = conf()
    c["providers"]["off"] = {"api_key_env": "OFF", "Rpm": 1}
    c["models"]["x"] = {"provder": "p"}
    text = " | ".join(build(c).warnings)
    assert "'Rpm'" in text and "'provder'" in text


def test_the_error_for_a_file_with_no_role_names_the_misspelt_table():
    c = conf()
    c["role"] = c.pop("roles")
    with pytest.raises(ValueError, match="unknown key 'role'"):
        build(c)


def test_every_known_name_and_the_example_give_no_unknown_name_warning():
    with open(EXAMPLE, "rb") as f:
        example = tomllib.load(f)
    env = {"OPENAI_API_KEY": "x", "ANTHROPIC_API_KEY": "y", "OPENROUTER_API_KEY": "z"}
    assert build_router(example, env=env).warnings == []
    c = conf()
    c["router"].update(fallback=["b"], window_hours=1, max_chain=2, breaker_threshold=2, breaker_cooldown=5,
                       grade="premium")
    c["providers"]["p"].update(transport="openai", base_url="https://example.invalid", max_tokens_param="max_tokens",
                               use_reported_cost=True, rpm=1, tpm=100, rpd=10, max_wait=1)
    c["models"]["a"].update(model="m", cache_read_per_m=1, cache_write_per_m=1, reasoning_per_m=1, free=False,
                            timeout=5, max_output_tokens=10, output_ceiling=20)
    c["roles"] = {"r": {"premium": ["a"], "standard": ["b"], "budget_usd": 1, "window_hours": 1}}
    assert build_router(c, env={"K": "s"}).warnings == []
    # guard above: passes on 2.1.1 too. What fails there is that one misspelt name among all these is now said.
    c["models"]["a"]["time_out"] = 5
    assert ["'time_out'" in w for w in build_router(c, env={"K": "s"}).warnings] == [True]


def test_the_example_with_a_misspelt_name_warns_about_that_name_only():
    with open(EXAMPLE, "rb") as f:
        example = tomllib.load(f)
    example["providers"]["openai"]["RPM"] = 1
    env = {"OPENAI_API_KEY": "x", "ANTHROPIC_API_KEY": "y", "OPENROUTER_API_KEY": "z"}
    (said,) = build_router(example, env=env).warnings
    assert "'RPM'" in said


# --- D37: a list of models written as a string ---------------------------------------------------------------

@pytest.mark.parametrize("key", ["chain", "premium", "standard"])
@pytest.mark.parametrize("value", ["a", "ab"])
def test_a_role_list_written_as_a_string_is_refused(key, value):
    c = conf()
    c["roles"]["r"] = {"chain": value} if key == "chain" else {"premium": ["a"], "standard": ["b"], key: value}
    with pytest.raises(ValueError, match=f"role 'r': {key} must be a list of model names"):
        build(c)


@pytest.mark.parametrize("value", ["a", "ab"])
def test_a_fallback_written_as_a_string_is_refused(value):
    c = conf()
    c["router"]["fallback"] = value
    with pytest.raises(ValueError, match=r"\[router\]: fallback must be a list of model names"):
        build(c)
