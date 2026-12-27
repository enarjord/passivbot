"""Only frozen, one-to-one venue aliases can bind a prepared pin to a shorter column."""

from copy import deepcopy

import pytest

import utils
from backtest import _get_backtest_coin_override, build_backtest_payload
from backtest_universe import effective_backtest_data_coins
from config.overrides import parse_overrides
from config.universe import set_side_universe_sources
from optimization.gpu.coin_parameters import build_coin_override_parameters
from optimization.warmup import compute_optimizer_per_coin_warmup_minutes, refresh_optimizer_source_bindings
from tools.gpu_parity import build_parser, fixture_inputs
from warmup_utils import compute_backtest_warmup_minutes, compute_per_coin_warmup_minutes


async def prepared_market(monkeypatch, key, venue, quote, *, suite=False, missing_side=None):
    config, candles, markets, btc, timestamps = fixture_inputs(
        build_parser().parse_args(["--fixture", "ema_anchor", "--coins", "1", "--bars", "128"])
    )
    config["backtest"].update(exchanges=[venue], coins={venue: ["PEPE"]})
    config["bot"]["portfolio"]["warmup"]["activation_span_fraction"] = 0.0
    approvals = {"long": [key], "short": [key] if suite else []}
    if missing_side:
        approvals[missing_side].append("NOTLISTED")
    set_side_universe_sources(config, "approved_coins", approvals)
    patch = {"bot": {"long": {"entry_cooldown": {
        "base_duration_minutes": 37.0, "max_duration_minutes": 60.0,
        "weights_minutes": {"adverse_directionality": 1.0},
    }}}}
    config["coin_overrides"] = {key: patch}

    # Parsing precedes market loading. Another venue can retain the literal base.
    _, labels = utils._build_coin_symbol_maps(
        {f"{key}/USDT:USDT": {"base": key, "swap": True}}, "USDT", exchange="gateio",
    )
    monkeypatch.setattr(utils, "_load_symbol_to_coin_map", lambda: labels)
    run = parse_overrides(config, verbose=False)
    assert run["coin_overrides"] == {key: patch}
    symbol = f"{key}/{quote}:{quote}"
    market = {"base": key, "swap": True, "symbol": symbol}
    if venue == "hyperliquid":
        market["baseName"] = key
    aliases, _ = utils._build_coin_symbol_maps({symbol: market}, quote, exchange=venue)
    monkeypatch.setattr(utils, "_load_coin_to_symbol_map", lambda exchange: aliases)
    await utils.format_approved_ignored_coins(
        run, [venue], verbose=False, prefer_backtest_coin_source_keys=True,
    )
    refresh_optimizer_source_bindings(run)
    assert "PEPE" in effective_backtest_data_coins(run)
    markets["PEPE"] = markets.pop("COIN00")
    markets["PEPE"].update(symbol=symbol, exchange=venue)
    monkeypatch.setattr(utils, "_load_coin_to_symbol_map", lambda exchange: {})
    monkeypatch.setattr(utils, "_load_symbol_to_coin_map", lambda: {})

    return run, candles, markets, btc, timestamps, symbol, patch


@pytest.mark.asyncio
@pytest.mark.parametrize("key,venue,quote", [("1000PEPE", "binance", "USDT"), ("kPEPE", "hyperliquid", "USDC")])
async def test_prepared_alias_uses_frozen_single_market_for_payload_and_history(monkeypatch, key, venue, quote):
    run, candles, markets, btc, timestamps, symbol, patch = await prepared_market(monkeypatch, key, venue, quote)
    assert compute_backtest_warmup_minutes(run) == 1201
    for compute in (compute_per_coin_warmup_minutes, compute_optimizer_per_coin_warmup_minutes):
        minutes = compute(run)
        assert minutes["PEPE"] == minutes[key] == 1201
    payload = build_backtest_payload(candles, markets, run, venue, btc, timestamps)
    assert payload.bot_params_list[0]["long"]["risk_entry_cooldown_minutes"] == 37.0
    _, encoded = build_coin_override_parameters(
        config=run, mss=markets, exchange=venue, coins=["PEPE"], payload=payload,
        side="long", strategy_kind="ema_anchor",
    )
    assert encoded["exact_overrides"] == [patch]
    assert _get_backtest_coin_override(run, markets, "combined", "PEPE") == patch
    for metadata in ({"exchange": "bitunix", "symbol": symbol}, {"exchange": venue, "symbol": "PEPE/USDT:USDT"}):
        assert _get_backtest_coin_override(run, {"PEPE": metadata}, "combined", "PEPE") == {}
    assert _get_backtest_coin_override(run, {**markets, key: {}}, venue, "PEPE") == {}

    conflict = deepcopy(run)
    conflict["coin_overrides"]["PEPE"] = {"bot": {"long": {"wallet_exposure_limit_ratio": 0.0}}}
    with pytest.raises(ValueError, match="conflicting coin_overrides"):
        _get_backtest_coin_override(conflict, markets, venue, "PEPE")


@pytest.mark.parametrize("unavailable", [True, False])
def test_side_alias_facts_must_agree_without_dataset_symbol(monkeypatch, unavailable):
    monkeypatch.setattr(utils, "_load_coin_to_symbol_map", lambda exchange: {})
    from config.universe import PreparedMarketAliases, materialize_side_universe_sources

    def facts(symbol):
        if unavailable and symbol == "PEPE/USDT:USDT":
            return PreparedMarketAliases((("binance", (), ()),), ("binance",))
        labels = (("1000PEPE", (symbol,)), ("PEPE", (symbol,)))
        return PreparedMarketAliases((("binance", labels, ((symbol, "1000PEPEUSDT"),)),))

    config = {"bot": {}, "coin_overrides": {"1000PEPE": {"bot": {"long": {}}}}}
    materialize_side_universe_sources(
        config, "approved_coins", {"long": ["PEPE"], "short": ["PEPE"]},
        market_aliases={"long": facts("1000PEPE/USDT:USDT"), "short": facts("PEPE/USDT:USDT")},
    )
    assert _get_backtest_coin_override(config, {}, "binance", "PEPE") == {}


def test_rms_uses_literal_prepared_columns_for_venue_selection(monkeypatch):
    from warmup_utils import _rms_policy_keys

    symbol = "1000PEPE/USDT:USDT"
    monkeypatch.setattr(utils, "_load_coin_to_symbol_map", lambda venue: {
        "PEPE": [symbol], "1000PEPE": [symbol], symbol: [symbol],
    })
    config = {"backtest": {"coins": {"binance": ["1000PEPE"], "bitunix": ["PEPE"]}}}
    key = f"binance::{symbol}"
    assert _rms_policy_keys(config, {"1000PEPE"}, {key: {}}, {}) == {key}
    assert _rms_policy_keys(config, {"PEPE"}, {key: {}}, {}) == {"__default__"}


@pytest.mark.asyncio
@pytest.mark.parametrize("key,venue,quote", [("1000PEPE", "binance", "USDT"), ("kPEPE", "hyperliquid", "USDC")])
async def test_worker_projection_preserves_alias_pin(monkeypatch, key, venue, quote):
    from optimization.gpu.datasets import PreparedGpuDataset
    from optimization.native_datasets import _worker_config
    from shared_arrays import SharedArraySpec

    run, candles, markets, btc, timestamps, _, patch = await prepared_market(monkeypatch, key, venue, quote)
    dataset = PreparedGpuDataset(
        config=run, markets=markets, exchange=venue, candle_coins=["PEPE"],
        hlcvs=SharedArraySpec("candles", candles.shape, candles.dtype.str),
        btc=SharedArraySpec("btc", btc.shape, btc.dtype.str),
        timestamps=SharedArraySpec("timestamps", timestamps.shape, timestamps.dtype.str),
        metrics=("cagr_fraction_strategy_equity",),
    )
    execution = dataset.execution_config()
    registered = dataset.with_config(_worker_config(execution))
    for runtime in (execution, registered.execution_config()):
        assert compute_per_coin_warmup_minutes(runtime).get("PEPE") == 1201
        payload = build_backtest_payload(candles, markets, runtime, venue, btc, timestamps)
        assert payload.bot_params_list[0]["long"]["risk_entry_cooldown_minutes"] == 37.0
        _, encoded = build_coin_override_parameters(
            config=runtime, mss=markets, exchange=venue, coins=["PEPE"], payload=payload,
            side="long", strategy_kind="ema_anchor",
        )
        assert encoded["exact_overrides"] == [patch]
    assert dataset.policy_config()["coin_overrides"] == {key: patch}


@pytest.mark.asyncio
async def test_suite_preload_retains_alias_history(monkeypatch):
    from config.universe import require_side_universe_sources
    from suite_runner import SuiteScenario, _config_for_dataset_coins, _preload_config, apply_scenario

    run, *_ = await prepared_market(monkeypatch, "1000PEPE", "binance", "USDT", suite=True)
    run["backtest"]["coins"] = {}
    scenario = SuiteScenario("one", None, None, ["PEPE"], [])
    master = _preload_config(run, ["PEPE", "OTHER"], [])
    scenario_cfg, columns = apply_scenario(run, scenario, ["PEPE"], [], ["binance"], {"PEPE"})
    assert columns == ["PEPE"]
    restricted = _config_for_dataset_coins(master, [scenario])
    assert effective_backtest_data_coins(restricted) == ["PEPE"]
    for selected in (master, restricted, scenario_cfg):
        assert compute_backtest_warmup_minutes(selected) == 1201
        assert compute_per_coin_warmup_minutes(selected)["PEPE"] == 1201

    # A replacement outside the prepared markets needs its own permissions.
    other, _ = apply_scenario(
        run, SuiteScenario("other", None, None, ["OTHER"], []),
        ["PEPE", "OTHER"], [], ["binance"], {"PEPE", "OTHER"},
    )
    for members in require_side_universe_sources(other, "approved_coins").values():
        assert members == ["OTHER"]
        assert members.market_aliases is None


@pytest.mark.asyncio
async def test_separate_dataset_columns_cover_ccxt_venue_names(monkeypatch):
    from backtest_universe import prepared_override_aliases

    run, *_ = await prepared_market(monkeypatch, "1000PEPE", "binance", "USDT")
    run["backtest"]["coins"] = {"binanceusdm": ["PEPE", "1000PEPE"]}
    assert not list(prepared_override_aliases(run))


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
async def test_unrelated_missing_market_cannot_invalidate_confirmed_pair(monkeypatch, side):
    run, _, markets, _, _, _, patch = await prepared_market(
        monkeypatch, "1000PEPE", "binance", "USDT", missing_side=side,
    )
    assert _get_backtest_coin_override(run, markets, "binance", "PEPE") == patch
    assert compute_backtest_warmup_minutes(run) == 1201
    run["backtest"].update(exchanges=["binance", "bybit"], coins={"combined": ["PEPE", "NOTLISTED"]})
    markets["NOTLISTED"] = {"exchange": "bybit", "symbol": "NOTLISTED/USDT:USDT"}
    assert _get_backtest_coin_override(run, markets, "combined", "PEPE") == patch
    assert _get_backtest_coin_override(run, markets, "combined", "NOTLISTED") == {}


@pytest.mark.asyncio
async def test_mixed_scenario_keeps_known_alias_and_admits_new_market(monkeypatch):
    from config.universe import (
        approval_allows_coin, filter_prepared_approvals, materialize_universe_snapshot,
        require_side_universe_sources, runtime_universe_snapshot,
    )
    from suite_runner import SuiteScenario, apply_scenario, _prepare_scenario_universes

    run, _, markets, _, _, _, patch = await prepared_market(
        monkeypatch, "1000PEPE", "binance", "USDT", suite=True,
    )
    coins = ["PEPE", "BTC"]
    scenario = SuiteScenario("mixed", None, None, coins, [])
    kwargs = dict(master_coins=coins, master_ignored=[], available_exchanges=["binance"])
    contexts = _prepare_scenario_universes(run, [scenario], **kwargs)
    for context in (None, contexts["mixed"]):
        cfg, _ = apply_scenario(run, scenario, **kwargs, available_coins=set(coins), prepared_universe=context)
        assert _get_backtest_coin_override(cfg, markets, "binance", "PEPE") == patch
        assert compute_backtest_warmup_minutes(cfg) == 1201
        members = require_side_universe_sources(cfg, "approved_coins")["long"]
        assert approval_allows_coin(members, "BTC", exchange="binance", market_symbol="BTC/USDT:USDT")
        assert not approval_allows_coin(members, "OTHER", exchange="binance", market_symbol="OTHER/USDT:USDT")

        # Dataset registration narrows the approval ceiling to the exchange columns.
        snapshot = runtime_universe_snapshot(cfg, available_coins=coins, available_exchanges=("binance",))
        restored = materialize_universe_snapshot(cfg, snapshot)
        filter_prepared_approvals(restored)
        for side in require_side_universe_sources(restored, "approved_coins").values():
            assert set(side.available_members) == set(side) == set(coins)
        assert _get_backtest_coin_override(restored, markets, "binance", "PEPE") == patch


@pytest.mark.asyncio
@pytest.mark.parametrize("with_override", [False, True])
@pytest.mark.parametrize("ignored", [[], ["DOGE/USDT:USDT"]])
async def test_replacement_routes_do_not_control_scenario_permissions(monkeypatch, with_override, ignored):
    from suite_runner import SuiteScenario, apply_scenario, _prepare_scenario_universes

    run, candles, markets, btc, timestamps, _, patch = await prepared_market(
        monkeypatch, "1000PEPE", "binance", "USDT", suite=True,
    )
    if not with_override:
        run["coin_overrides"] = {}
    coins = ["PEPE", "BTC"]
    scenario = SuiteScenario("mixed", None, None, coins, ignored, coin_sources={"BTC": "bybit"})
    kwargs = dict(master_coins=coins, master_ignored=[], available_exchanges=["binance", "bybit"])
    contexts = _prepare_scenario_universes(run, [scenario], **kwargs)
    for context in (None, contexts["mixed"]):
        cfg, columns = apply_scenario(
            run, scenario, **kwargs, available_coins=set(coins), prepared_universe=context,
        )
        assert set(columns) == set(coins)
        assert _get_backtest_coin_override(cfg, markets, "binance", "PEPE") == (patch if with_override else {})
        cfg["backtest"]["coins"] = {"combined": ["BTC"]}
        rows = {"BTC": dict(markets["PEPE"], exchange="bybit", symbol="BTC/USDT:USDT")}
        payload = build_backtest_payload(candles, rows, cfg, "combined", btc, timestamps)
        assert payload.bot_params_list[0]["long"]["wallet_exposure_limit_ratio"] == -1.0
