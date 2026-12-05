"""
Tests that pin `build_backtest_payload` as a pure function over its `mss`
argument (i.e. it must not mutate the caller's dict) and that the fix for
the re-entrance bug documented in
docs/plans/2026-04-11-build-backtest-payload-mss-mutation-design.md holds.

Synthetic fixtures, millisecond runtime. Deliberately do NOT call
`execute_backtest` — the Rust engine is invariant under the refactor, and
these tests need to run in a tight loop when the refactor lands.
"""
from config.universe import set_side_universe_sources

from copy import deepcopy

import numpy as np
import pytest

import backtest
from backtest import (
    _apply_market_settings_override,
    _validate_hlcvs_valid_windows,
    build_backtest_payload,
)
from config.schema import get_expanded_config_prototype
from ohlcv_utils import aggregate_hlcvs
import utils


def _base_config(candle_interval_minutes: int = 1) -> dict:
    cfg = get_expanded_config_prototype()
    cfg["backtest"]["exchanges"] = ["binance"]
    cfg["backtest"]["coins"] = {"binance": ["BTC"]}
    cfg["backtest"]["candle_interval_minutes"] = candle_interval_minutes
    cfg["backtest"]["filter_by_min_effective_cost"] = False
    cfg["backtest"]["start_date"] = "2021-01-01"
    cfg["backtest"]["end_date"] = "2021-01-02"
    cfg["backtest"]["maker_fee_override_fraction"] = None
    cfg["backtest"]["taker_fee_override_fraction"] = None
    cfg['bot']["portfolio"]['warmup']['activation_span_fraction'] = 0.0
    cfg['bot']["portfolio"]['warmup']['max_minutes'] = None
    cfg['bot']["portfolio"]['hedge_mode'] = False
    return cfg


def _base_mss(start_ts: int) -> dict:
    return {
        "BTC": {
            "qty_step": 0.001,
            "price_step": 0.1,
            "min_qty": 0.0,
            "min_cost": 0.0,
            "c_mult": 1.0,
            "maker": 0.0002,
            "taker": 0.0005,
            "exchange": "binance",
        },
        "__meta__": {
            "requested_start_ts": int(start_ts),
            "requested_start_date": "2021-01-01",
            "warmup_minutes_requested": 0,
        },
    }


def _synthetic_1m_hlcvs(n_minutes: int, start_ts: int):
    """Return (hlcvs, btc_usd_prices, timestamps) for `n_minutes` of 1-min data."""
    timestamps = np.arange(
        start_ts, start_ts + n_minutes * 60_000, 60_000, dtype=np.int64
    )
    hlcvs = np.zeros((n_minutes, 1, 4), dtype=np.float64)
    for i in range(n_minutes):
        base = 100.0 + (i % 10) * 0.1
        hlcvs[i, 0, 0] = base + 0.5  # high
        hlcvs[i, 0, 1] = base - 0.5  # low
        hlcvs[i, 0, 2] = base        # close
        hlcvs[i, 0, 3] = 1.0         # volume
    btc_usd_prices = np.full(n_minutes, 20_000.0, dtype=np.float64)
    return hlcvs, btc_usd_prices, timestamps


def test_build_backtest_payload_keeps_per_side_approved_coin_universe():
    start_ts = 1609459200000
    n_minutes = 60
    coins = ["COIN1", "COIN2", "COIN3", "COIN4"]
    config = _base_config(candle_interval_minutes=1)
    for side in ("long", "short"):
        config["bot"][side]["enabled"] = True
    config["backtest"]["coins"] = {"binance": coins}
    set_side_universe_sources(config, 'approved_coins', {
        "long": ["COIN1", "COIN2", "COIN3"],
        "short": ["COIN1", "COIN2", "COIN3", "COIN4"],
    })
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    config["bot"]["long"]["risk"]["total_wallet_exposure_limit_ratio"] = 1.0
    config["bot"]["long"]["risk"]["max_positions"] = 3
    config["bot"]["short"]["risk"]["total_wallet_exposure_limit_ratio"] = 1.0
    config["bot"]["short"]["risk"]["max_positions"] = 4
    mss = {
        coin: {
            "qty_step": 0.001,
            "price_step": 0.1,
            "min_qty": 0.0,
            "min_cost": 0.0,
            "c_mult": 1.0,
            "maker": 0.0002,
            "taker": 0.0005,
            "exchange": "binance",
        }
        for coin in coins
    }
    mss["__meta__"] = {
        "requested_start_ts": int(start_ts),
        "requested_start_date": "2021-01-01",
        "warmup_minutes_requested": 0,
    }
    timestamps = np.arange(
        start_ts, start_ts + n_minutes * 60_000, 60_000, dtype=np.int64
    )
    hlcvs = np.ones((n_minutes, len(coins), 4), dtype=np.float64)
    btc_usd_prices = np.full(n_minutes, 20_000.0, dtype=np.float64)

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc_usd_prices, timestamps)
    coin4_idx = payload.backtest_params["coins"].index("COIN4")

    assert payload.bot_params_list[coin4_idx]["long"]["wallet_exposure_limit_ratio"] == 0.0
    assert payload.bot_params_list[coin4_idx]["short"]["wallet_exposure_limit_ratio"] != 0.0
    assert payload.bot_params_list[coin4_idx]["long"]["entry_eligible"] is False
    assert payload.bot_params_list[coin4_idx]["short"]["entry_eligible"] is True


def test_market_settings_overrides_match_exact_and_alias_keys(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    markets = {
        "BTC/USDT:USDT": {
            "id": "BTCUSDT",
            "swap": True,
            "linear": True,
            "active": True,
            "base": "BTC",
        }
    }
    utils.create_coin_symbol_map_cache("bitget", markets, verbose=False)
    overrides = {
        "global": {"BTCUSDT": {"c_mult": 2.0}},
        "by_exchange": {"bitget": {"BTCUSDT": {"maker": 0.001}}},
    }

    result = _apply_market_settings_override(
        "BTC",
        "bitget",
        {"exchange": "bitget", "c_mult": 1.0, "maker": 0.0002},
        overrides,
    )

    assert result["c_mult"] == 2.0
    assert result["maker"] == 0.001


def test_market_settings_override_alias_matches_active_exact_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    markets = {
        "BTC/USDT:USDT": {
            "id": "BTCUSDT",
            "swap": True,
            "linear": True,
            "active": True,
            "base": "BTC",
        }
    }
    utils.create_coin_symbol_map_cache("bitget", markets, verbose=False)

    result = _apply_market_settings_override(
        "BTCUSDT",
        "bitget",
        {"exchange": "bitget", "c_mult": 1.0},
        {"global": {"BTC": {"c_mult": 3.0}}, "by_exchange": {}},
    )

    assert result["c_mult"] == 3.0


def test_market_settings_override_rejects_conflicting_direct_aliases(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    markets = {
        "BTC/USDT:USDT": {
            "id": "BTCUSDT",
            "swap": True,
            "linear": True,
            "active": True,
            "base": "BTC",
        }
    }
    utils.create_coin_symbol_map_cache("bitget", markets, verbose=False)

    with pytest.raises(ValueError, match="conflicting backtest.market_settings.overrides"):
        _apply_market_settings_override(
            "BTC",
            "bitget",
            {"exchange": "bitget", "c_mult": 1.0},
            {
                "global": {
                    "BTC": {"c_mult": 2.0},
                    "BTCUSDT": {"c_mult": 3.0},
                },
                "by_exchange": {},
            },
        )


def test_build_backtest_payload_marks_normal_forced_coin_active():
    start_ts = 1609459200000
    n_minutes = 60
    config = _base_config(candle_interval_minutes=1)
    config["backtest"]["coins"] = {"binance": ["BTC", "OM"]}
    set_side_universe_sources(config, 'approved_coins', {"long": ["BTC", "OM"], "short": []})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    config["bot"]["long"]["risk"]["total_wallet_exposure_limit_ratio"] = 1.0
    config["bot"]["long"]["risk"]["max_positions"] = 2
    config["coin_overrides"] = {"OM": {"live": {"modes": {"long": "normal"}}}}
    mss = {
        coin: {
            "qty_step": 0.001,
            "price_step": 0.1,
            "min_qty": 0.0,
            "min_cost": 0.0,
            "c_mult": 1.0,
            "maker": 0.0002,
            "taker": 0.0005,
            "exchange": "binance",
        }
        for coin in ["BTC", "OM"]
    }
    mss["__meta__"] = {
        "requested_start_ts": int(start_ts),
        "requested_start_date": "2021-01-01",
        "warmup_minutes_requested": 0,
    }
    timestamps = np.arange(
        start_ts, start_ts + n_minutes * 60_000, 60_000, dtype=np.int64
    )
    hlcvs = np.ones((n_minutes, 2, 4), dtype=np.float64)
    btc_usd_prices = np.full(n_minutes, 20_000.0, dtype=np.float64)

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc_usd_prices, timestamps)
    om_idx = payload.backtest_params["coins"].index("OM")

    assert payload.bot_params_list[om_idx]["long"]["is_forced_active"] is True
    assert payload.bot_params_list[om_idx]["short"]["is_forced_active"] is False


def test_build_backtest_payload_applies_market_settings_override():
    start_ts = 1609459200000
    n_minutes = 60
    config = _base_config(candle_interval_minutes=1)
    config["backtest"]["coins"] = {"binance": ["TON"]}
    set_side_universe_sources(config, 'approved_coins', {"long": ["TON"], "short": []})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    config["backtest"]["market_settings"] = {"overrides": {"TON": {"c_mult": 1.0}}}
    mss = {
        "TON": {
            "qty_step": 0.01,
            "price_step": 0.001,
            "min_qty": 0.01,
            "min_cost": 5.0,
            "c_mult": None,
            "maker": 0.0002,
            "taker": 0.0005,
            "exchange": "binance",
        },
        "__meta__": {
            "requested_start_ts": int(start_ts),
            "requested_start_date": "2021-01-01",
            "warmup_minutes_requested": 0,
        },
    }
    hlcvs, btc_usd_prices, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc_usd_prices, timestamps)

    assert payload.exchange_params[0]["c_mult"] == 1.0
    assert payload.bundle.meta["coins"][0]["c_mult"] == 1.0
    assert mss["TON"]["c_mult"] is None


def test_build_backtest_payload_prefers_exchange_market_settings_override():
    start_ts = 1609459200000
    n_minutes = 60
    config = _base_config(candle_interval_minutes=1)
    config["backtest"]["coins"] = {"combined": ["TON"]}
    set_side_universe_sources(config, 'approved_coins', {"long": ["TON"], "short": []})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    config["backtest"]["market_settings"] = {
        "overrides": {"TON": {"c_mult": 1.0}},
        "overrides_by_exchange": {"bybit": {"TON": {"c_mult": 0.1}}},
    }
    mss = {
        "TON": {
            "qty_step": 0.01,
            "price_step": 0.001,
            "min_qty": 0.01,
            "min_cost": 5.0,
            "c_mult": None,
            "maker": 0.0002,
            "taker": 0.0005,
            "exchange": "bybit",
        },
        "__meta__": {
            "requested_start_ts": int(start_ts),
            "requested_start_date": "2021-01-01",
            "warmup_minutes_requested": 0,
        },
    }
    hlcvs, btc_usd_prices, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)

    payload = build_backtest_payload(hlcvs, mss, config, "combined", btc_usd_prices, timestamps)

    assert payload.exchange_params[0]["c_mult"] == 0.1
    assert payload.bundle.meta["coins"][0]["c_mult"] == 0.1


def test_build_backtest_payload_defaults_missing_c_mult_with_warning(caplog):
    start_ts = 1609459200000
    n_minutes = 60
    config = _base_config(candle_interval_minutes=1)
    config["backtest"]["coins"] = {"binance": ["TON"]}
    set_side_universe_sources(config, 'approved_coins', {"long": ["TON"], "short": []})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    mss = {
        "TON": {
            "qty_step": 0.01,
            "price_step": 0.001,
            "min_qty": 0.01,
            "min_cost": 5.0,
            "c_mult": None,
            "maker": 0.0002,
            "taker": 0.0005,
            "exchange": "binance",
        },
        "__meta__": {
            "requested_start_ts": int(start_ts),
            "requested_start_date": "2021-01-01",
            "warmup_minutes_requested": 0,
        },
    }
    hlcvs, btc_usd_prices, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)

    caplog.set_level("WARNING")

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc_usd_prices, timestamps)

    assert payload.exchange_params[0]["c_mult"] == 1.0
    assert payload.bundle.meta["coins"][0]["c_mult"] == 1.0
    assert "market settings TON.c_mult missing" in caplog.text
    assert "defaulting to c_mult=1.0 for this backtest only" in caplog.text
    assert "forager volume selection" in caplog.text
    assert "backtest.market_settings.overrides_by_exchange.binance.TON.c_mult" in caplog.text

    caplog.clear()
    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc_usd_prices, timestamps)

    assert payload.exchange_params[0]["c_mult"] == 1.0
    assert "market settings TON.c_mult missing" in caplog.text
    assert "defaulting to c_mult=1.0 for this backtest only" in caplog.text


@pytest.mark.parametrize("bad_c_mult", ["bad", float("nan"), float("inf")])
def test_build_backtest_payload_rejects_invalid_explicit_c_mult(bad_c_mult):
    start_ts = 1609459200000
    n_minutes = 60
    config = _base_config(candle_interval_minutes=1)
    config["backtest"]["coins"] = {"binance": ["TON"]}
    set_side_universe_sources(config, 'approved_coins', {"long": ["TON"], "short": []})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    config["backtest"]["market_settings"] = {
        "overrides": {"TON": {"c_mult": bad_c_mult}}
    }
    mss = {
        "TON": {
            "qty_step": 0.01,
            "price_step": 0.001,
            "min_qty": 0.01,
            "min_cost": 5.0,
            "c_mult": None,
            "maker": 0.0002,
            "taker": 0.0005,
            "exchange": "binance",
        },
        "__meta__": {
            "requested_start_ts": int(start_ts),
            "requested_start_date": "2021-01-01",
            "warmup_minutes_requested": 0,
        },
    }
    hlcvs, btc_usd_prices, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)

    with pytest.raises((TypeError, ValueError), match=r"market settings TON\.c_mult"):
        build_backtest_payload(hlcvs, mss, config, "binance", btc_usd_prices, timestamps)


def test_build_backtest_payload_does_not_mutate_mss():
    """Pin the function as a pure consumer of `mss`. Covers the root cause
    of the re-entrance bug: callers that reuse `mss` across calls must see
    an unchanged dict after each call."""
    start_ts = 1609459200000  # 2021-01-01 00:00:00 UTC, aligned to 2m/5m/etc.
    n_minutes = 60
    config = _base_config(candle_interval_minutes=2)
    mss = _base_mss(start_ts)
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)

    snapshot = deepcopy(mss)
    build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)

    assert mss == snapshot, (
        "build_backtest_payload mutated its `mss` argument. "
        "Expected no side effects on the caller's dict."
    )


def test_build_backtest_payload_is_reentrant_on_same_mss():
    """Regression test for docs/plans/2026-04-11-build-backtest-payload-mss-mutation-design.md.

    Before the fix: second call reads `data_interval_minutes=2` from the
    mutated `mss`, skips the aggregation branch, and returns `n_minutes`
    bars instead of `n_minutes / 2`. After the fix: both calls aggregate
    identically and produce the same shape.
    """
    start_ts = 1609459200000
    n_minutes = 60
    config = _base_config(candle_interval_minutes=2)
    mss = _base_mss(start_ts)
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)

    payload1 = build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)
    payload2 = build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)

    # Both calls should aggregate 1-min → 2-min identically.
    assert payload1.bundle.hlcvs.shape[0] == n_minutes // 2
    assert payload2.bundle.hlcvs.shape[0] == n_minutes // 2
    # And the two bundles should be bar-identical.
    assert payload1.bundle.hlcvs.shape == payload2.bundle.hlcvs.shape
    np.testing.assert_array_equal(
        np.asarray(payload1.bundle.timestamps),
        np.asarray(payload2.bundle.timestamps),
    )


def test_build_backtest_payload_honors_explicit_warmup_provided_override():
    """Document the contract that a caller pre-setting `warmup_minutes_provided`
    in `mss["__meta__"]` is honored — not silently recomputed.

    Under the current (buggy) code, src/backtest.py:588-592 unconditionally
    overwrites any pre-set value with the locally-computed one. After the
    fix, the caller-supplied value survives into the bundle.
    """
    start_ts = 1609459200000
    n_minutes = 60
    config = _base_config(candle_interval_minutes=1)
    mss = _base_mss(start_ts)
    # Sentinel value. With requested_start_ts == timestamps[0], the
    # local recomputation at src/backtest.py:591 would yield 0, so the
    # 99 is only visible in the bundle if the override path is live.
    mss["__meta__"]["warmup_minutes_provided"] = 99
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)

    assert payload.bundle.meta["warmup_minutes_provided"] == 99


def test_build_backtest_payload_clamps_trade_start_to_requested_start():
    requested_start_ts = 1609459200000
    effective_start_ts = requested_start_ts - 100 * 60_000
    n_minutes = 180
    config = _base_config(candle_interval_minutes=1)
    mss = _base_mss(requested_start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = n_minutes - 1
    mss["BTC"]["warmup_minutes"] = 30
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, effective_start_ts)

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)

    assert payload.backtest_params["warmup_minutes"] == [30]
    assert payload.backtest_params["trade_start_indices"] == [100]


def test_build_backtest_payload_uses_global_warmup_floor(monkeypatch):
    start_ts = 1609459200000
    n_minutes = 180
    config = _base_config(candle_interval_minutes=1)
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = n_minutes - 1
    mss["BTC"]["warmup_minutes"] = 30
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)
    monkeypatch.setattr(
        "backtest.compute_per_coin_warmup_minutes",
        lambda _config, **_kwargs: {"__default__": 30, "BTC": 30},
    )
    monkeypatch.setattr("backtest.compute_backtest_warmup_minutes", lambda _config, **_kwargs: 100)

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)

    assert payload.backtest_params["warmup_minutes"] == [100]
    assert payload.backtest_params["trade_start_indices"] == [100]


def test_build_backtest_payload_propagates_metrics_only_flag():
    start_ts = 1609459200000
    n_minutes = 60
    config = _base_config(candle_interval_minutes=1)
    mss = _base_mss(start_ts)
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)

    payload = build_backtest_payload(
        hlcvs,
        mss,
        config,
        "binance",
        btc,
        timestamps,
        metrics_only=True,
    )

    assert payload.backtest_params["metrics_only"] is True


def test_build_backtest_payload_rejects_removed_denomination_hint():
    start_ts = 1609459200000
    config = _base_config(candle_interval_minutes=1)
    mss = _base_mss(start_ts)
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(60, start_ts)
    with pytest.raises(TypeError, match="skip_btc_analysis"):
        build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps,
                               metrics_only=True, skip_btc_analysis=True)


def test_hlcvs_valid_window_rejects_nonfinite_price_inside_valid_window():
    start_ts = 1609459200000
    n_minutes = 10
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = n_minutes - 1
    hlcvs, _btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)
    hlcvs[4, 0, 2] = np.nan

    with pytest.raises(
        ValueError,
        match=(
            r"non-finite HLCV value inside valid backtest window: "
            r"coin=BTC .* k=4 .* field=close"
        ),
    ):
        _validate_hlcvs_valid_windows(
            hlcvs,
            timestamps,
            ["BTC"],
            [mss["BTC"]["first_valid_index"]],
            [mss["BTC"]["last_valid_index"]],
        )


def test_hlcvs_valid_window_rejects_nonfinite_volume_inside_valid_window():
    start_ts = 1609459200000
    n_minutes = 10
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = n_minutes - 1
    hlcvs, _btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)
    hlcvs[4, 0, 3] = np.nan

    with pytest.raises(
        ValueError,
        match=(
            r"non-finite HLCV value inside valid backtest window: "
            r"coin=BTC .* k=4 .* field=volume"
        ),
    ):
        _validate_hlcvs_valid_windows(
            hlcvs,
            timestamps,
            ["BTC"],
            [mss["BTC"]["first_valid_index"]],
            [mss["BTC"]["last_valid_index"]],
        )


def test_gpu_hlcvs_validation_allows_internal_all_nan_hlc_gap_only_when_enabled():
    start_ts = 1609459200000
    n_minutes = 10
    config = _base_config(candle_interval_minutes=1)
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = n_minutes - 1
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)
    hlcvs[4, 0, :] = np.nan

    with pytest.raises(ValueError, match=r"coin=BTC .* k=4 .* field=high"):
        _validate_hlcvs_valid_windows(
            hlcvs,
            timestamps,
            ["BTC"],
            [mss["BTC"]["first_valid_index"]],
            [mss["BTC"]["last_valid_index"]],
        )
    _validate_hlcvs_valid_windows(
        hlcvs,
        timestamps,
        ["BTC"],
        [mss["BTC"]["first_valid_index"]],
        [mss["BTC"]["last_valid_index"]],
        allow_internal_nan_gaps=True,
    )

    payload = build_backtest_payload(
        hlcvs,
        mss,
        config,
        "binance",
        btc,
        timestamps,
    )

    assert np.isnan(payload.bundle.hlcvs[4, 0, :3]).all()


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_requires_explicit_gpu_nan_gap_context(
    monkeypatch, tmp_path
):
    start_ts = 1609459200000
    n_minutes = 10
    config = _base_config(candle_interval_minutes=1)
    config["backtest"]["base_dir"] = str(tmp_path)
    config["optimize"]["backend"] = "gpu"
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = n_minutes - 1
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)
    hlcvs[4, 0, :] = np.nan
    monkeypatch.setattr(
        backtest,
        "load_hlcvs_data_override",
        lambda _config, _exchange: (
            tmp_path,
            ["BTC"],
            hlcvs,
            mss,
            str(tmp_path),
            btc,
            timestamps,
        ),
    )

    with pytest.raises(ValueError, match=r"coin=BTC .* k=4 .* field=high"):
        await backtest.prepare_hlcvs_mss(config, "binance")

    result = await backtest.prepare_hlcvs_mss(
        config,
        "binance",
        allow_internal_nan_gaps=True,
    )
    assert np.isnan(result[1][4, 0, :3]).all()


def test_hlcvs_valid_window_rejects_internal_all_infinite_hlc_row():
    start_ts = 1609459200000
    n_minutes = 10
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = n_minutes - 1
    hlcvs, _btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)
    hlcvs[4, 0, :3] = np.inf

    with pytest.raises(
        ValueError,
        match=(
            r"non-finite HLCV value inside valid backtest window: "
            r"coin=BTC .* k=4 .* field=high"
        ),
    ):
        _validate_hlcvs_valid_windows(
            hlcvs,
            timestamps,
            ["BTC"],
            [mss["BTC"]["first_valid_index"]],
            [mss["BTC"]["last_valid_index"]],
            allow_internal_nan_gaps=True,
        )


def test_gpu_gap_aggregation_ignores_only_complete_nan_hlc_rows():
    hlcvs = np.array(
        [
            [[10.0, 8.0, 9.0, 2.0]],
            [[np.nan, np.nan, np.nan, np.nan]],
            [[12.0, 7.0, 11.0, 3.0]],
            [[np.nan, np.nan, np.nan, np.nan]],
            [[np.nan, np.nan, np.nan, np.nan]],
            [[np.nan, np.nan, np.nan, np.nan]],
        ],
        dtype=np.float64,
    )

    aggregated = aggregate_hlcvs(
        hlcvs,
        3,
        preserve_internal_nan_gaps=True,
    )

    np.testing.assert_allclose(aggregated[0, 0], [12.0, 7.0, 11.0, 5.0])
    assert np.isnan(aggregated[1, 0, :3]).all()
    assert aggregated[1, 0, 3] == 0.0

    partial = hlcvs[:3].copy()
    partial[1, 0] = [np.nan, 8.0, 9.0, 1.0]
    partial_aggregated = aggregate_hlcvs(
        partial,
        3,
        preserve_internal_nan_gaps=True,
    )
    assert np.isnan(partial_aggregated[0, 0, 0])
    assert np.isnan(partial_aggregated[0, 0, 2])
    assert np.isfinite(partial_aggregated[0, 0, [1, 3]]).all()


@pytest.mark.parametrize(
    "malformed_hlc",
    [
        [10.0, 8.0, 0.0],
        [10.0, 8.0, -1.0],
        [np.inf, 8.0, 9.0],
        [10.0, 8.0, float(np.finfo(np.float32).max) * 2.0],
        [10.0, 8.0, float(np.nextafter(0.0, 1.0))],
    ],
)
def test_gpu_gap_aggregation_preserves_malformed_non_gap_rows(malformed_hlc):
    hlcvs = np.array(
        [
            [[*malformed_hlc, 1.0]],
            [[12.0, 7.0, 11.0, 2.0]],
        ],
        dtype=np.float64,
    )

    aggregated = aggregate_hlcvs(
        hlcvs,
        2,
        preserve_internal_nan_gaps=True,
    )

    assert np.isnan(aggregated[0, 0, 2])


def test_gpu_hlcvs_validation_rejects_nan_first_valid_boundary():
    hlcvs = np.ones((4, 1, 4), dtype=np.float64)
    hlcvs[1, 0, :3] = np.nan

    with pytest.raises(ValueError, match="all-NaN H/L/C.*first-valid boundary"):
        _validate_hlcvs_valid_windows(
            hlcvs,
            None,
            ["BTC"],
            [1],
            [3],
            allow_internal_nan_gaps=True,
        )


def test_gpu_hlcvs_validation_rejects_nan_forced_delist_endpoint():
    # Exactly 24h (1440 elapsed minutes) is not a forced-delist tail.
    non_delist = np.ones((1442, 1, 4), dtype=np.float64)
    non_delist[1, 0] = np.nan
    _validate_hlcvs_valid_windows(non_delist, None, ["BTC"], [0], [1], allow_internal_nan_gaps=True)

    # One minute past 24h (1441 elapsed minutes) triggers forced-delist endpoint validation.
    delist = np.ones((1443, 1, 4), dtype=np.float64)
    delist[1, 0] = np.nan
    with pytest.raises(ValueError, match="all-NaN H/L/C.*forced-delist endpoint"):
        _validate_hlcvs_valid_windows(delist, None, ["BTC"], [0], [1], allow_internal_nan_gaps=True)


def test_gpu_hlcvs_raw_delist_gate_scales_with_candle_interval():
    # Raw 1m rows with candle_interval_minutes=5, end=9 (5m bar 1 = rows 5..9 all-NaN):
    # 1450 rows = 290 5m bars -> 288 trailing bars (exact 24h); 1455 rows -> 289 (>24h -> forced delist).
    exact_24h_1m = np.ones((1450, 1, 4), dtype=np.float64)
    exact_24h_1m[5:10, 0, :3] = np.nan
    _validate_hlcvs_valid_windows(
        exact_24h_1m, None, ["BTC"], [0], [9], allow_internal_nan_gaps=True, candle_interval_minutes=5
    )

    over_24h_1m = np.ones((1455, 1, 4), dtype=np.float64)
    over_24h_1m[5:10, 0, :3] = np.nan
    with pytest.raises(ValueError, match="all-NaN H/L/C.*forced-delist endpoint"):
        _validate_hlcvs_valid_windows(
            over_24h_1m, None, ["BTC"], [0], [9], allow_internal_nan_gaps=True, candle_interval_minutes=5
        )

    # Pre-aggregated 5m rows: 290 bars with end=1 -> 288 trailing (24h); 291 -> 289 (>24h).
    ts_5m = np.arange(291, dtype=np.int64) * 5 * 60_000
    exact_24h_5m = np.ones((290, 1, 4), dtype=np.float64)
    exact_24h_5m[1, 0, :3] = np.nan
    _validate_hlcvs_valid_windows(
        exact_24h_5m, ts_5m[:290], ["BTC"], [0], [1], allow_internal_nan_gaps=True, candle_interval_minutes=5
    )
    over_24h_5m = np.ones((291, 1, 4), dtype=np.float64)
    over_24h_5m[1, 0, :3] = np.nan
    with pytest.raises(ValueError, match="all-NaN H/L/C.*forced-delist endpoint"):
        _validate_hlcvs_valid_windows(
            over_24h_5m, ts_5m, ["BTC"], [0], [1], allow_internal_nan_gaps=True, candle_interval_minutes=5
        )


def test_build_backtest_payload_allows_sparse_nan_outside_valid_window():
    start_ts = 1609459200000
    n_minutes = 10
    config = _base_config(candle_interval_minutes=1)
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 2
    mss["BTC"]["last_valid_index"] = 7
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)
    hlcvs[0:2, 0, :] = np.nan
    hlcvs[8:, 0, :] = np.nan

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)

    assert payload.backtest_params["first_valid_indices"] == [2]
    assert payload.backtest_params["last_valid_indices"] == [7]


def test_hlcvs_valid_window_rejects_nonfinite_close_inside_valid_window():
    start_ts = 1609459200000
    n_minutes = 10
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = n_minutes - 1
    hlcvs, _btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)
    hlcvs[3, 0, 2] = np.nan

    with pytest.raises(
        ValueError,
        match=(
            r"non-finite HLCV value inside valid backtest window: "
            r"coin=BTC .* k=3 .* field=close"
        ),
    ):
        _validate_hlcvs_valid_windows(
            hlcvs,
            timestamps,
            ["BTC"],
            [mss["BTC"]["first_valid_index"]],
            [mss["BTC"]["last_valid_index"]],
        )


def test_build_backtest_payload_excludes_trailing_partial_aggregated_valid_window():
    start_ts = 1609459200000
    n_minutes = 10
    config = _base_config(candle_interval_minutes=2)
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = 8
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)
    hlcvs[9, 0, :] = np.nan

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)

    assert payload.backtest_params["first_valid_indices"] == [0]
    assert payload.backtest_params["last_valid_indices"] == [3]
    assert np.isnan(payload.bundle.hlcvs[4, 0, 0])


def test_build_backtest_payload_marks_no_complete_aggregated_group_inactive():
    start_ts = 1609459200000
    n_minutes = 2
    config = _base_config(candle_interval_minutes=2)
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = 0
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)
    hlcvs[1, 0, :] = np.nan

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)

    assert payload.backtest_params["first_valid_indices"] == [1]
    assert payload.backtest_params["last_valid_indices"] == [0]
    assert payload.backtest_params["trade_start_indices"] == [1]


def test_build_backtest_payload_allows_empty_multicoin_valid_window():
    start_ts = 1609459200000
    n_minutes = 10
    coins = ["BTC", "EMPTY"]
    config = _base_config(candle_interval_minutes=1)
    config["backtest"]["coins"] = {"binance": coins}
    set_side_universe_sources(config, 'approved_coins', {"long": coins, "short": []})
    set_side_universe_sources(config, 'ignored_coins', {"long": [], "short": []})
    config["bot"]["long"]["risk"]["total_wallet_exposure_limit_ratio"] = 1.0
    config["bot"]["long"]["risk"]["max_positions"] = 2
    mss = {
        coin: {
            "qty_step": 0.001,
            "price_step": 0.1,
            "min_qty": 0.0,
            "min_cost": 0.0,
            "c_mult": 1.0,
            "maker": 0.0002,
            "taker": 0.0005,
            "exchange": "binance",
        }
        for coin in coins
    }
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = n_minutes - 1
    mss["EMPTY"]["first_valid_index"] = n_minutes
    mss["EMPTY"]["last_valid_index"] = n_minutes
    mss["__meta__"] = {
        "requested_start_ts": int(start_ts),
        "requested_start_date": "2021-01-01",
        "warmup_minutes_requested": 0,
    }
    timestamps = np.arange(
        start_ts, start_ts + n_minutes * 60_000, 60_000, dtype=np.int64
    )
    hlcvs = np.ones((n_minutes, len(coins), 4), dtype=np.float64)
    hlcvs[:, 1, :] = np.nan
    btc = np.full(n_minutes, 20_000.0, dtype=np.float64)

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)

    assert payload.backtest_params["first_valid_indices"] == [0, n_minutes]
    assert payload.backtest_params["last_valid_indices"] == [n_minutes - 1, n_minutes - 1]
    assert payload.backtest_params["trade_start_indices"] == [0, n_minutes]


def test_build_backtest_payload_reports_active_source_column_for_nonfinite_price():
    start_ts = 1609459200000
    n_minutes = 10
    mss = _base_mss(start_ts)
    mss["BTC"]["first_valid_index"] = 0
    mss["BTC"]["last_valid_index"] = n_minutes - 1
    hlcvs = np.ones((n_minutes, 3, 4), dtype=np.float64)
    timestamps = np.arange(
        start_ts, start_ts + n_minutes * 60_000, 60_000, dtype=np.int64
    )
    hlcvs[:, :, 0] = 101.0
    hlcvs[:, :, 1] = 99.0
    hlcvs[:, :, 2] = 100.0
    hlcvs[:, :, 3] = 1.0
    hlcvs[5, 2, 0] = np.inf

    with pytest.raises(
        ValueError,
        match=(
            r"non-finite HLCV value inside valid backtest window: "
            r"coin=BTC payload_index=0 source_column=2 k=5 .* field=high"
        ),
    ):
        _validate_hlcvs_valid_windows(
            hlcvs,
            timestamps,
            ["BTC"],
            [mss["BTC"]["first_valid_index"]],
            [mss["BTC"]["last_valid_index"]],
            coin_indices=[2],
        )


def test_hlcvs_valid_window_chunking_preserves_coin_first_error_order():
    start_ts = 1609459200000
    n_minutes = 12
    coins = ["BTC", "ETH"]
    hlcvs = np.ones((n_minutes, len(coins), 4), dtype=np.float64)
    timestamps = np.arange(
        start_ts, start_ts + n_minutes * 60_000, 60_000, dtype=np.int64
    )
    # The legacy validator traverses coins first, so BTC's later bad row must
    # still win over ETH's earlier bad row after switching to time-major chunks.
    hlcvs[10, 0, 3] = np.nan
    hlcvs[1, 1, 0] = np.inf

    with pytest.raises(
        ValueError,
        match=(
            r"non-finite HLCV value inside valid backtest window: "
            r"coin=BTC payload_index=0 source_column=0 k=10 .* field=volume"
        ),
    ):
        _validate_hlcvs_valid_windows(
            hlcvs,
            timestamps,
            coins,
            [0, 0],
            [n_minutes - 1, n_minutes - 1],
            target_chunk_bytes=2 * len(coins) * 4 * np.dtype(np.float64).itemsize,
        )


def test_hlcvs_valid_window_chunking_ignores_nonfinite_outside_each_coin_window():
    n_minutes = 12
    hlcvs = np.ones((n_minutes, 2, 4), dtype=np.float64)
    hlcvs[:3, 0, :] = np.nan
    hlcvs[9:, 0, :] = np.nan
    hlcvs[:5, 1, :] = np.nan
    hlcvs[11:, 1, :] = np.nan

    _validate_hlcvs_valid_windows(
        hlcvs,
        None,
        ["BTC", "ETH"],
        [3, 5],
        [8, 10],
        target_chunk_bytes=2 * 2 * 4 * np.dtype(np.float64).itemsize,
    )


def test_hlcvs_valid_window_chunking_scans_only_active_rows_and_columns(monkeypatch):
    n_minutes = 10
    hlcvs = np.empty((n_minutes, 4, 4), dtype=np.float64)
    for col in range(4):
        hlcvs[:, col, :] = float(col)
    observed_chunks = []
    original_isfinite = np.isfinite

    def recording_isfinite(values):
        arr = np.asarray(values)
        observed_chunks.append((arr.shape, tuple(np.unique(arr[:, :, 0]))))
        return original_isfinite(values)

    monkeypatch.setattr(np, "isfinite", recording_isfinite)
    _validate_hlcvs_valid_windows(
        hlcvs,
        None,
        ["BTC", "EMPTY", "SOL"],
        [2, n_minutes, 4],
        [4, n_minutes - 1, 6],
        coin_indices=[0, 1, 3],
        target_chunk_bytes=1024,
    )

    # BTC covers rows 2..4 and SOL covers 4..6. The sweep therefore scans
    # BTC alone, both columns for their one-row overlap, and SOL alone. The
    # empty symbol, unused column 2, and rows outside the union are untouched.
    assert observed_chunks == [
        ((2, 1, 4), (0.0,)),
        ((1, 2, 4), (0.0, 3.0)),
        ((2, 1, 4), (3.0,)),
    ]


def test_hlcvs_valid_window_chunking_skips_scan_when_all_windows_are_empty(monkeypatch):
    n_minutes = 10
    hlcvs = np.full((n_minutes, 2, 4), np.nan, dtype=np.float64)

    def fail_if_scanned(_values):
        raise AssertionError("empty valid windows must not scan the HLCV payload")

    monkeypatch.setattr(np, "isfinite", fail_if_scanned)
    _validate_hlcvs_valid_windows(
        hlcvs,
        None,
        ["BTC", "ETH"],
        [n_minutes, n_minutes],
        [n_minutes - 1, n_minutes - 1],
    )


def test_build_backtest_payload_aggregation_recomputes_effective_start_ts_over_stale_mss():
    """Pin that `build_backtest_payload` recomputes `effective_start_timestamp_ms`
    from the post-aggregation timestamps even when the caller pre-set a stale
    1-minute value in `mss["__meta__"]["effective_start_ts"]`.

    Upstream callers in src/hlcv_preparation.py and src/downloader.py pre-set
    `effective_start_ts` from 1-minute timestamps. If the config uses
    `candle_interval_minutes > 1` and the data start is not aligned to the
    aggregation boundary, `align_and_aggregate_hlcvs` trims leading bars and
    the post-aggregation first timestamp differs from the caller's pre-set
    value. This test exercises that scenario by starting at 00:01:00 UTC
    (unaligned to a 2m boundary) so `offset_bars >= 1`.
    """
    # 2021-01-01 00:01:00 UTC, *not* aligned to a 2m boundary.
    start_ts = 1609459260000
    n_minutes = 60
    config = _base_config(candle_interval_minutes=2)
    mss = _base_mss(start_ts)
    # Caller pre-sets the stale, pre-aggregation 1m start. Upstream
    # hlcv_preparation.py / downloader.py do exactly this.
    mss["__meta__"]["effective_start_ts"] = start_ts
    hlcvs, btc, timestamps = _synthetic_1m_hlcvs(n_minutes, start_ts)

    payload = build_backtest_payload(hlcvs, mss, config, "binance", btc, timestamps)

    post_agg_first_ts = int(payload.bundle.timestamps[0])
    # Sanity: aggregation actually trimmed at least one bar — otherwise the
    # test isn't exercising the drift scenario.
    assert post_agg_first_ts > start_ts
    # The bundle must reflect the post-aggregation start, not the caller's
    # stale pre-set.
    assert payload.bundle.meta["effective_start_timestamp_ms"] == post_agg_first_ts
    assert payload.bundle.meta["effective_start_timestamp_ms"] != start_ts
