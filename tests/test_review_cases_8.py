"""Values of the wrong kind that the loader took without a word. Each test here fails on the tree before the cure."""
from decimal import Decimal

import pytest

from helpers import ok

from llm_router import FakeTransport, build_router

NAN, INF = float("nan"), float("inf")


def conf():
    return {"router": {"budget_usd": 1.0},
            "providers": {"p": {"api_key_env": "K"}},
            "models": {"a": {"provider": "p", "input_per_m": 1.0, "output_per_m": 1.0}},
            "roles": {"r": {"chain": ["a"]}}}


def build(c, **kw):
    kw.setdefault("transports", {"p": FakeTransport({"a": [ok()]})})
    return build_router(c, env={"K": "s"}, **kw)


def refused(table, key, value, **kw):
    """Write `key = value` in `table` and check that the error names the table, the key and the value."""
    c = conf()
    where, target = {"router": ("[router]", c["router"]), "provider": ("provider 'p'", c["providers"]["p"]),
                     "model": ("model 'a'", c["models"]["a"]), "role": ("role 'r'", c["roles"]["r"])}[table]
    target[key] = value
    with pytest.raises(ValueError) as e:
        build(c, **kw)
    said = str(e.value)
    assert said.startswith(f"{where}: {key} must be ") and said.endswith(f", not {value!r}"), said


# --- [router] and roles: the money ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [True, "a day", [], {}, ["a"]])
@pytest.mark.parametrize("table", ["router", "role"])
def test_a_window_that_is_not_a_number_of_hours_is_refused(table, value):
    refused(table, "window_hours", value)


@pytest.mark.parametrize("table", ["router", "role"])
def test_the_ways_to_write_a_window_still_work_beside_the_refusal(table):
    for hours, seconds in ((0, None), (0.0, None), (False, None), (None, None), (1, 3600), (0.5, 1800),
                           (Decimal("24"), 86400), ("24", 86400)):
        c = conf()
        (c["router"] if table == "router" else c["roles"]["r"])["window_hours"] = hours
        assert build(c).budgets["r"].window_s == seconds, hours
    refused(table, "window_hours", True)


@pytest.mark.parametrize("value", [-1, NAN, INF])
@pytest.mark.parametrize("table", ["router", "role"])
def test_a_window_out_of_range_is_named_as_written(table, value):
    refused(table, "window_hours", value)


@pytest.mark.parametrize("key,value", [("window_hours", True), ("budget_usd", "1"), ("budget_usd", -1)])
def test_a_router_default_is_checked_where_a_role_inherits_it(key, value):
    c = conf()
    c["router"][key] = value
    c["roles"]["own"] = {"chain": ["a"], "budget_usd": 2, "window_hours": 1}
    with pytest.raises(ValueError, match=rf"^\[router\]: {key} must be "):
        build(c)
    del c["roles"]["r"]                                     # nobody inherits it now: it stops nothing, as on 2.1.1
    assert build(c).budgets["own"].cap == 2


@pytest.mark.parametrize("value", [True, "1", 0, NAN])
@pytest.mark.parametrize("table", ["router", "role"])
def test_a_bad_cap_is_named_by_its_key(table, value):
    refused(table, "budget_usd", value)


# --- [router]: counts, cooldown, grade, fallback -------------------------------------------------------------

@pytest.mark.parametrize("value", [2.9, "2.9", True, "five", 0, None, INF, []])
@pytest.mark.parametrize("key", ["max_chain", "breaker_threshold"])
def test_a_count_that_is_not_a_whole_number_is_refused(key, value):
    refused("router", key, value)


def test_a_count_written_as_a_string_or_with_a_zero_after_the_point_still_works_beside_the_refusal():
    for value in ("5", 5.0, Decimal("5")):
        c = conf()
        c["router"].update(max_chain=value, breaker_threshold=value)
        router = build(c)
        assert (router.max_chain, router.breaker.threshold) == (5, 5)
    refused("router", "max_chain", "5.5")


@pytest.mark.parametrize("value", [-5, NAN, True, False, "a minute", None, []])
def test_a_cooldown_that_is_not_a_number_of_seconds_is_refused(value):
    refused("router", "breaker_cooldown", value)


def test_whole_and_decimal_cooldowns_still_work_beside_the_refusal():
    for value in (0, 45, 1.5, INF, Decimal("5"), "60"):
        c = conf()
        c["router"]["breaker_cooldown"] = value
        assert build(c).breaker.cooldown == float(value)
    refused("router", "breaker_cooldown", -0.5)


@pytest.mark.parametrize("value", ["gold", 5, ""])
def test_the_grade_of_the_file_is_checked_when_an_argument_replaces_it(value):
    c = conf()
    c["router"]["grade"] = value
    with pytest.raises(ValueError, match=rf"^\[router\]: grade must be .*, not {value!r}$"):
        build(c, grade="premium")


@pytest.mark.parametrize("value", [[1], [["a"]], ["a", None]])
def test_a_fallback_holding_something_else_than_names_is_refused(value):
    c = conf()
    c["router"]["fallback"] = value
    with pytest.raises(ValueError, match=r"^\[router\]: fallback must be a list of model names, not "):
        build(c)


@pytest.mark.parametrize("key", ["chain", "premium", "standard"])
def test_a_role_list_holding_something_else_than_names_is_refused(key):
    c = conf()
    c["roles"]["r"] = {"chain": ["a"]} if key == "chain" else {"premium": ["a"], "standard": ["a"]}
    c["roles"]["r"][key] = ["a", 1]
    with pytest.raises(ValueError, match=rf"^role 'r': {key} must be a list of model names, not \['a', 1\]$"):
        build(c)


# --- providers -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["false", "true", 2, "", []])
def test_use_reported_cost_must_be_true_or_false(value):
    refused("provider", "use_reported_cost", value)
    refused("provider", "use_reported_cost", value, transports={})


@pytest.mark.parametrize("value", [False, 0, 5, ["https://x.invalid"], {}])
def test_a_base_url_that_is_not_a_string_is_refused(value):
    c = conf()
    c["providers"]["p"]["base_url"] = value
    with pytest.raises(ValueError, match=rf"^provider 'p': base_url must be .* type {type(value).__name__}$"):
        build(c)


@pytest.mark.parametrize("value", [True, 5, [], False])
def test_a_max_tokens_param_that_is_not_a_name_is_refused(value):
    refused("provider", "max_tokens_param", value)
    refused("provider", "max_tokens_param", value, transports={})


@pytest.mark.parametrize("value", [True, 5, []])
def test_a_transport_that_is_not_a_string_is_refused_even_when_one_is_passed_in(value):
    refused("provider", "transport", value)


@pytest.mark.parametrize("value", [{"K": 1}, ["K", 1], b"K", 5, True, None])
def test_key_variables_that_are_not_names_are_refused(value):
    c = conf()
    c["providers"]["p"]["api_key_env"] = value
    with pytest.raises(ValueError, match=rf"^provider 'p': api_key_env must be .* type {type(value).__name__}\b"):
        build(c)


def test_every_way_to_name_the_key_variables_still_works_beside_the_refusal():
    for value in ("K", ["K"], ("K",), {"K"}, {"K": 1}.keys(), (name for name in ["K"])):
        c = conf()
        c["providers"]["p"]["api_key_env"] = value
        assert [cred.name for cred in build(c).pools["p"].credentials] == ["K"]
    c["providers"]["p"]["api_key_env"] = {"K": 1}
    with pytest.raises(ValueError, match="api_key_env must be "):
        build(c)


def test_settings_left_as_none_from_python_still_work_beside_the_refusal():
    c = conf()
    c["providers"]["p"].update(base_url=None, max_tokens_param=None, use_reported_cost=None)
    c["models"]["a"]["free"] = None
    router = build(c, transports={})
    transport = router.transports["p"]
    assert (transport.base_url, transport.max_tokens_param, transport.use_reported_cost) == (None, "max_tokens", False)
    assert router.models["a"].free is False
    refused("provider", "use_reported_cost", "false")


# --- models --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["true", "false", 1, ""])
def test_free_must_be_true_or_false(value):
    refused("model", "free", value)


@pytest.mark.parametrize("value", [["p"], {}])
def test_a_provider_name_that_is_not_a_string_is_refused(value):
    refused("model", "provider", value)
