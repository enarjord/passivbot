"""Round-trip test for the persistent hlcvs cache: save_coins_hlcvs_to_cache
followed by load_coins_hlcvs_from_cache must return the identical arrays.

Guards the verified-arrays reuse in load_coins_hlcvs_from_cache (the loader
consumes the arrays decompressed by manifest verification instead of paying a
second decompression).
"""

import numpy as np
import pytest

import backtest as bt


def _config(base_dir: str, compress: bool) -> dict:
    return {
        "backtest": {
            "base_dir": base_dir,
            "compress_cache": compress,
            "end_date": "2025-01-02",
            "exchanges": ["binance"],
            "gap_tolerance_ohlcvs_minutes": 120,
            "ohlcv_source_dir": None,
            "start_date": "2025-01-01",
        },
        "bot": {
            "long": {
                "enabled": True,
                "n_positions": 1,
                "total_wallet_exposure_limit_ratio": 1.0,
                "universe": {"minimum_coin_age_days": 0, "approved_coins": ["BTC"]},
            },
            "short": {
                "enabled": True,
                "n_positions": 1,
                "total_wallet_exposure_limit_ratio": 1.0,
                "universe": {"minimum_coin_age_days": 0, "approved_coins": ["BTC"]},
            },
            "global": {"universe": {}},
        },
        "live": {},
    }


@pytest.mark.parametrize("compress", [True, False])
def test_cache_save_load_roundtrip(tmp_path, monkeypatch, compress):
    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "hlcvs_data")
    config = _config(str(tmp_path / "backtests"), compress)

    coins = ["BTC"]
    hlcvs = np.arange(12, dtype=np.float64).reshape(3, 1, 4)
    timestamps = np.array(
        [1735689600000, 1735689660000, 1735689720000], dtype=np.int64
    )
    btc_usd_prices = np.array([100.0, 101.0, 102.0], dtype=np.float64)
    mss = {
        "BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2},
        "__meta__": {"btc_source_exchange": "binanceusdm"},
    }

    saved_dir = bt.save_coins_hlcvs_to_cache(
        config,
        coins,
        hlcvs,
        "binance",
        mss,
        btc_usd_prices,
        timestamps=timestamps,
        warmup_minutes=7,
    )
    assert saved_dir is not None

    result = bt.load_coins_hlcvs_from_cache(config, "binance", warmup_minutes=7)
    assert result is not None
    cache_dir, loaded_coins, loaded_hlcvs, loaded_mss, _results_path, loaded_btc, loaded_ts = result

    assert cache_dir == saved_dir
    assert loaded_coins == coins
    assert loaded_mss["BTC"]["exchange"] == "binance"
    np.testing.assert_array_equal(loaded_hlcvs, hlcvs)
    np.testing.assert_array_equal(loaded_ts, timestamps)
    np.testing.assert_array_equal(loaded_btc, btc_usd_prices)

    # Insufficient cached warmup must still invalidate the cache.
    assert bt.load_coins_hlcvs_from_cache(config, "binance", warmup_minutes=8) is None


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("offline,collateral,reusable", [
    (True, 0.0, True), (True, -0.5, True),
    (True, 0.5, False), (False, 0.0, False),
])
def test_missing_btc_cache_policy(tmp_path, monkeypatch, compress, offline, collateral, reusable):
    """Missing benchmarks are reusable only for offline USD wallets."""
    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(bt, "is_offline", lambda: offline)
    config = _config(str(tmp_path / "results"), compress)
    config["backtest"]["btc_collateral_target_ratio"] = collateral
    candles = np.ones((3, 1, 4))
    timestamps = np.arange(3, dtype=np.int64) * 60000 + 1735689600000
    settings = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    bt.save_coins_hlcvs_to_cache(config, ["BTC"], candles, "binance", settings,
                                np.full(3, np.nan), timestamps=timestamps)
    released = []
    original_release = bt.release_materialized_payload
    def release(payload):
        released.append(payload)
        return original_release(payload)
    monkeypatch.setattr(bt, "release_materialized_payload", release)
    result = bt.load_coins_hlcvs_from_cache(config, "binance")
    assert (result is not None) == reusable
    assert len(released) == (0 if reusable else 1)
    if result is not None:
        np.testing.assert_array_equal(result[2], candles)
        assert np.isnan(result[5]).all()


@pytest.mark.parametrize("compress", [False, True])
def test_complete_btc_upgrades_missing_cache_without_downgrade(tmp_path, monkeypatch, compress):
    """A regenerated benchmark replaces absence and is not lost on a later USD save."""
    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    config = _config(str(tmp_path / "results"), compress)
    candles = np.ones((3, 1, 4))
    timestamps = np.arange(3, dtype=np.int64) * 60000 + 1735689600000
    settings = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    complete = np.array([100.0, 101.0, 102.0])
    for prices in (np.full(3, np.nan), complete, np.full(3, np.nan)):
        bt.save_coins_hlcvs_to_cache(config, ["BTC"], candles, "binance", settings,
                                    prices, timestamps=timestamps)
    result = bt.load_coins_hlcvs_from_cache(config, "binance")
    assert result is not None
    np.testing.assert_array_equal(result[5], complete)
