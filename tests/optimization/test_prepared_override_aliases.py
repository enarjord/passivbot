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


@pytest.mark.asyncio
@pytest.mark.parametrize("key,venue,quote", [("1000PEPE", "binance", "USDT"), ("kPEPE", "hyperliquid", "USDC")])
async def test_prepared_alias_uses_frozen_single_market_for_payload_and_history(monkeypatch, key, venue, quote):
    config, candles, markets, btc, timestamps = fixture_inputs(
        build_parser().parse_args(["--fixture", "ema_anchor", "--coins", "1", "--bars", "128"])
    )
    config["backtest"].update(exchanges=[venue], coins={venue: ["PEPE"]})
    config["bot"]["portfolio"]["warmup"]["activation_span_fraction"] = 0.0
    set_side_universe_sources(config, "approved_coins", {"long": [key], "short": []})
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
    assert effective_backtest_data_coins(run) == ["PEPE"]
    markets["PEPE"] = markets.pop("COIN00")
    markets["PEPE"].update(symbol=symbol, exchange=venue)
    monkeypatch.setattr(utils, "_load_coin_to_symbol_map", lambda exchange: {})
    monkeypatch.setattr(utils, "_load_symbol_to_coin_map", lambda: {})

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


def test_side_alias_facts_must_agree_without_dataset_symbol():
    from config.universe import PreparedMarketAliases, materialize_side_universe_sources

    def facts(symbol):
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
