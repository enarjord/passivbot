"""Static strategy tables are derived once per native spec; config is never cached."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from config import strategy_spec
from config.strategy import build_runtime_strategy_side
from config.strategy_spec import (
    get_strategy_defaults,
    get_strategy_param_keys,
    get_strategy_spec,
    strategy_defaults_view,
)
from live.planner_inputs import strategy_params_to_rust_dict

KINDS = ["trailing_martingale", "ema_anchor"]


@pytest.fixture(autouse=True)
def require_real_passivbot_rust_module():
    import passivbot_rust as pbr

    if getattr(pbr, "__is_stub__", False):
        pytest.skip("strategy tables require the compiled Rust strategy registry")


def _uncached(fn, *args, **kwargs):
    saved = dict(strategy_spec._param_keys_cache), dict(strategy_spec._defaults_cache)
    strategy_spec._param_keys_cache.clear()
    strategy_spec._defaults_cache.clear()
    try:
        return fn(*args, **kwargs)
    finally:
        strategy_spec._param_keys_cache.clear()
        strategy_spec._defaults_cache.clear()
        strategy_spec._param_keys_cache.update(saved[0])
        strategy_spec._defaults_cache.update(saved[1])


@pytest.mark.parametrize("kind", KINDS)
def test_tables_hit_for_one_spec_and_rebuild_when_spec_cache_is_replaced(kind):
    keys = get_strategy_param_keys(kind)
    view = strategy_defaults_view(kind)
    assert get_strategy_param_keys(kind.upper()) is keys
    assert strategy_defaults_view(f" {kind} ") is view

    get_strategy_spec.cache_clear()
    try:
        rebuilt_keys = get_strategy_param_keys(kind)
        rebuilt_view = strategy_defaults_view(kind)
        assert rebuilt_keys is not keys and rebuilt_keys == keys
        assert rebuilt_view is not view and rebuilt_view == view
    finally:
        get_strategy_spec.cache_clear()


def test_tables_follow_a_replaced_spec_source(monkeypatch):
    kind = "trailing_martingale"
    real = deepcopy(get_strategy_spec(kind))
    param = next(row for row in real["parameters"] if row["side"] == "long")
    param["default"] = 12345.5
    monkeypatch.setattr(strategy_spec, "get_strategy_spec", lambda _kind: real)
    path = param["config_path"][2:]
    node = get_strategy_defaults(kind)["long"]
    for part in path:
        node = node[part]
    assert node == 12345.5
    assert ".".join(path) in get_strategy_param_keys(kind)


@pytest.mark.parametrize("kind", KINDS)
def test_returned_defaults_cannot_mutate_the_shared_table(kind):
    original = deepcopy(strategy_defaults_view(kind))
    copied = get_strategy_defaults(kind)
    built = build_runtime_strategy_side({}, strategy_kind=kind, pside="long")
    for tree in (copied["long"], built):
        for key in list(tree):
            tree[key] = "mutated"
    copied["short"].clear()
    assert strategy_defaults_view(kind) == original
    assert get_strategy_defaults(kind) == original
    assert build_runtime_strategy_side({}, strategy_kind=kind, pside="long") == original["long"]


def _live_bot(kind):
    defaults = get_strategy_defaults(kind)
    return SimpleNamespace(
        config={
            "bot": {
                "portfolio": {"strategy_kind": kind},
                "long": {"strategy": {kind: deepcopy(defaults["long"])}},
                "short": {"strategy": {kind: deepcopy(defaults["short"])}},
            }
        },
        coin_overrides={},
    )


def _first_float_path(tree, prefix=()):
    for key, value in tree.items():
        if isinstance(value, dict):
            found = _first_float_path(value, (*prefix, key))
            if found:
                return found
        elif isinstance(value, float):
            return (*prefix, key)
    return None


def _set(tree, path, value):
    for part in path[:-1]:
        tree = tree.setdefault(part, {})
    tree[path[-1]] = value


@pytest.mark.parametrize("kind", KINDS)
def test_planner_strategy_inputs_observe_every_config_mutation(kind):
    bot = _live_bot(kind)
    symbol = "A/USDT:USDT"
    path = _first_float_path(bot.config["bot"]["long"]["strategy"][kind])
    assert path is not None

    def check():
        result = strategy_params_to_rust_dict(bot, "long", symbol)
        assert result == _uncached(strategy_params_to_rust_dict, bot, "long", symbol)
        node = result
        for part in path:
            node = node[part]
        return node

    base = check()
    _set(bot.config["bot"]["long"]["strategy"][kind], path, base + 1.0)
    assert check() == base + 1.0

    bot.coin_overrides[symbol] = {"bot": {"long": {"strategy": {kind: {}}}}}
    _set(bot.coin_overrides[symbol]["bot"]["long"]["strategy"][kind], path, base + 2.0)
    assert check() == base + 2.0

    bot.coin_overrides = {}
    assert check() == base + 1.0

    bot.config = deepcopy(bot.config)
    _set(bot.config["bot"]["long"]["strategy"][kind], path, base + 3.0)
    assert check() == base + 3.0

    result = strategy_params_to_rust_dict(bot, "long", symbol)
    _set(result, path, -1.0)
    assert check() == base + 3.0
