"""Round-trip test for the persistent hlcvs cache: save_coins_hlcvs_to_cache
followed by load_coins_hlcvs_from_cache must return the identical arrays.

Guards the verified-arrays reuse in load_coins_hlcvs_from_cache (the loader
consumes the arrays decompressed by manifest verification instead of paying a
second decompression).
"""

import numpy as np
import pytest
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from unittest.mock import AsyncMock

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
@pytest.mark.parametrize("force_overwrite", [False, True])
def test_complete_btc_upgrades_missing_cache_without_downgrade(tmp_path, monkeypatch, compress, force_overwrite):
    """A regenerated benchmark replaces absence and is not lost on a later USD save."""
    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    config = _config(str(tmp_path / "results"), compress)
    candles = np.ones((3, 1, 4))
    timestamps = np.arange(3, dtype=np.int64) * 60000 + 1735689600000
    settings = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    complete = np.array([100.0, 101.0, 102.0])
    for prices in (np.full(3, np.nan), complete, np.full(3, np.nan)):
        bt.save_coins_hlcvs_to_cache(config, ["BTC"], candles, "binance", settings,
                                    prices, timestamps=timestamps, force_overwrite=force_overwrite)
    monkeypatch.setattr(bt, "is_offline", lambda: True)
    config["backtest"]["btc_collateral_target_ratio"] = 0.5
    result = bt.load_coins_hlcvs_from_cache(config, "binance")
    assert result is not None
    np.testing.assert_array_equal(result[5], complete)


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("force_overwrite,warmup", [(True, 0), (True, 8), (False, 8)])
def test_missing_btc_refresh_keeps_benchmark_and_publishes_fresh_inputs(tmp_path, monkeypatch, compress, force_overwrite, warmup):
    """Refresh new candles and requested warmup without destroying a matching complete benchmark."""
    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(bt, "is_offline", lambda: True)
    config = _config(str(tmp_path / "results"), compress)
    candles = np.ones((3, 1, 4))
    timestamps = np.arange(3, dtype=np.int64) * 60000 + 1735689600000
    settings = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    complete = np.array([100.0, 101.0, 102.0])
    directory = bt.save_coins_hlcvs_to_cache(config, ["BTC"], candles, "binance", settings,
                                           complete, timestamps=timestamps, warmup_minutes=7)
    bt.save_coins_hlcvs_to_cache(config, ["BTC"], candles * 2, "binance", settings,
                                np.full(3, np.nan), timestamps=timestamps, warmup_minutes=warmup,
                                force_overwrite=force_overwrite)
    assert not list(directory.parent.glob(f".{directory.name}.tmp-*"))
    config["backtest"]["btc_collateral_target_ratio"] = 0.5
    result = bt.load_coins_hlcvs_from_cache(config, "binance", warmup_minutes=warmup)
    assert result is not None
    np.testing.assert_array_equal(result[2], candles * 2)
    np.testing.assert_array_equal(result[5], complete)
    assert bt.load_coins_hlcvs_from_cache(config, "binance", warmup_minutes=warmup + 1) is None


@pytest.mark.parametrize("compress", [False, True])
def test_forced_complete_btc_refresh_still_publishes_new_candles(tmp_path, monkeypatch, compress):
    """The no-downgrade exception does not disable ordinary forced data replacement."""
    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    config = _config(str(tmp_path / "results"), compress)
    timestamps = np.arange(3, dtype=np.int64) * 60000 + 1735689600000
    settings = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    for value in (1, 2):
        bt.save_coins_hlcvs_to_cache(config, ["BTC"], np.full((3, 1, 4), value), "binance", settings,
                                    np.full(3, value * 100.0), timestamps=timestamps, force_overwrite=True)
    result = bt.load_coins_hlcvs_from_cache(config, "binance")
    np.testing.assert_array_equal(result[2], np.full((3, 1, 4), 2))
    np.testing.assert_array_equal(result[5], np.full(3, 200.0))


@pytest.mark.parametrize("compress", [False, True])
def test_complete_benchmark_published_by_another_writer_is_retained(tmp_path, monkeypatch, compress):
    """The check uses the latest verified cache while holding the actual publication lock."""
    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    config = _config(str(tmp_path / "results"), compress)
    candles = np.ones((3, 1, 4))
    timestamps = np.arange(3, dtype=np.int64) * 60000 + 1735689600000
    settings = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    original = bt._hlcvs_cache_publish_lock
    inject = [True]

    @contextmanager
    def publish_lock(directory):
        """Let a complete writer finish after the outer writer stages its BTC-less replacement."""
        if inject[0]:
            inject[0] = False
            bt.save_coins_hlcvs_to_cache(config, ["BTC"], candles, "binance", settings,
                                        np.full(3, 100.0), timestamps=timestamps, force_overwrite=True)
        with original(directory):
            yield

    monkeypatch.setattr(bt, "_hlcvs_cache_publish_lock", publish_lock)
    bt.save_coins_hlcvs_to_cache(config, ["BTC"], candles * 2, "binance", settings,
                                np.full(3, np.nan), timestamps=timestamps, force_overwrite=True)
    monkeypatch.setattr(bt, "is_offline", lambda: True)
    config["backtest"]["btc_collateral_target_ratio"] = 0.5
    result = bt.load_coins_hlcvs_from_cache(config, "binance")
    assert result is not None
    np.testing.assert_array_equal(result[5], np.full(3, 100.0))


@pytest.mark.parametrize("damage", ["hash", "artifact", "clock"])
def test_unverified_complete_cache_does_not_block_refresh(tmp_path, monkeypatch, damage):
    """Corrupt optional caches are rebuilt rather than being treated as usable BTC evidence."""
    import json
    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(bt, "is_offline", lambda: True)
    config = _config(str(tmp_path / "results"), False)
    timestamps = np.arange(3, dtype=np.int64) * 60000 + 1735689600000
    settings = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    directory = bt.save_coins_hlcvs_to_cache(config, ["BTC"], np.ones((3, 1, 4)), "binance", settings,
                                           np.full(3, 100.0), timestamps=timestamps)
    if damage in {"artifact", "clock"}:
        filename = "btc_usd_prices.npy" if damage == "artifact" else "timestamps.npy"
        (directory / filename).write_bytes(b"corrupt fixture artifact")
    else:
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["config_hash"] = "wrong-cache-identity"
        path.write_text(json.dumps(manifest))
    bt.save_coins_hlcvs_to_cache(config, ["BTC"], np.full((3, 1, 4), 2), "binance", settings,
                                np.full(3, np.nan), timestamps=timestamps, force_overwrite=True)
    result = bt.load_coins_hlcvs_from_cache(config, "binance")
    assert result is not None
    assert np.isnan(result[5]).all()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["force", "warmup", "offline"])
async def test_current_usd_replay_uses_fresh_arrays_when_complete_cache_is_retained(tmp_path, monkeypatch, reason):
    """Keeping prior disk evidence never substitutes stale candles or a fabricated BTC series into this run."""
    from test_age_fact_recovery import BASE, DAY, _cache_config, _save_cache

    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(bt, "coin_to_symbol", lambda coin, *_a, **_kw: coin)
    config = _cache_config(tmp_path, (60.0, 0.0))
    directory, arrays, old = _save_cache(bt, config, BASE - 61 * DAY)
    fresh = deepcopy(old)
    candles = np.asarray(arrays[0]).copy() * 2
    missing = np.full_like(arrays[1], np.nan)
    materialize = AsyncMock(return_value=(fresh, arrays[2], candles, missing))
    monkeypatch.setattr(bt, "try_prepare_hlcvs_v2_local", materialize)
    monkeypatch.setattr(bt, "compute_per_coin_warmup_minutes", lambda _: {"__default__": 0})
    monkeypatch.setattr(bt, "compute_backtest_warmup_minutes", lambda _: 8 if reason == "warmup" else 0)
    monkeypatch.setattr(bt, "is_offline", lambda: reason == "offline")
    # Online automatic reuse is bypassed only by an explicit refresh or insufficient warmup;
    # the offline case uses the same warmup miss as the CLI preparation path.
    if reason == "offline":
        monkeypatch.setattr(bt, "compute_backtest_warmup_minutes", lambda _: 8)
        monkeypatch.setattr(bt, "data_manifest", lambda: {"fixture": True})
    result = await bt.prepare_hlcvs_mss(config, "binance", force_refetch_gaps=reason == "force")
    materialize.assert_awaited_once()
    np.testing.assert_array_equal(result[1], candles)
    assert np.isnan(result[5]).all()
    assert result[4] == directory
    monkeypatch.setattr(bt, "is_offline", lambda: True)
    config["backtest"]["btc_collateral_target_ratio"] = 0.5
    assert bt.load_coins_hlcvs_from_cache(config, "binance") is not None


@pytest.mark.parametrize("corrected_fact", [False, True])
def test_longer_clock_preserves_btc_without_losing_corrected_inception(tmp_path, monkeypatch, corrected_fact):
    """A missing BTC prefix cannot erase existing reference history or retain a superseded listing fact."""
    from test_age_fact_recovery import BASE, DAY, _cache_config, _save_cache

    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(bt, "coin_to_symbol", lambda coin, *_a, **_kw: coin)
    monkeypatch.setattr(bt, "is_offline", lambda: True)
    config = _cache_config(tmp_path, (60.0, 0.0))
    directory, arrays, old = _save_cache(bt, config, BASE - 61 * DAY)
    fresh = deepcopy(old)
    if corrected_fact:
        fresh["AAA"]["inception_timestamp_ms"] = BASE - 62 * DAY
    # Fresh metadata indexes belong to the wider window and must not replace old-clock indexes.
    fresh["AAA"]["last_valid_index"] = 3
    wider = np.concatenate([arrays[0][:1], arrays[0]])
    clock = np.r_[arrays[2][0] - 60000, arrays[2]]
    before = {p.name: sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
    bt.save_coins_hlcvs_to_cache(config, ["AAA"], wider, "binance", fresh,
                                np.full(4, np.nan), clock, warmup_minutes=8, force_overwrite=True)
    if not corrected_fact:
        assert {p.name: sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()} == before
    config["backtest"]["btc_collateral_target_ratio"] = 0.5
    result = bt.load_coins_hlcvs_from_cache(config, "binance", warmup_minutes=7)
    assert result is not None
    np.testing.assert_array_equal(result[5], arrays[1])
    np.testing.assert_array_equal(result[6], arrays[2])
    assert result[3]["AAA"]["inception_timestamp_ms"] == fresh["AAA"]["inception_timestamp_ms"]
    assert result[3]["AAA"]["last_valid_index"] == old["AAA"]["last_valid_index"]
    assert bt.load_coins_hlcvs_from_cache(config, "binance", warmup_minutes=8) is None


@pytest.mark.parametrize("failure", ["lock", "filesystem", "manifest", "cancel"])
def test_retained_fact_refresh_failure_preserves_cache_and_cancellation(tmp_path, monkeypatch, failure):
    """Optional fact publication may fail without losing a benchmark, but cancellation propagates."""
    import asyncio
    from test_age_fact_recovery import BASE, DAY, _cache_config, _save_cache

    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(bt, "is_offline", lambda: True)
    config = _cache_config(tmp_path, (60.0, 0.0))
    directory, arrays, old = _save_cache(bt, config, BASE - 61 * DAY)
    fresh = deepcopy(old)
    fresh["AAA"]["inception_timestamp_ms"] = BASE - 62 * DAY
    before = {p.name: sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
    error = {
        "lock": bt.portalocker.exceptions.LockException,
        "filesystem": OSError,
        "manifest": bt.HlcvsManifestError,
        "cancel": asyncio.CancelledError,
    }[failure]
    calls = []

    def fail_refresh(*args):
        """Simulate optional cache publication failure after the benchmark was retained."""
        calls.append(args)
        raise error("synthetic metadata publication failure")

    monkeypatch.setattr(bt, "_publish_refreshed_inception", fail_refresh)

    def save():
        """Force an uncached wider-clock USD preparation with a newer positive fact."""
        return bt.save_coins_hlcvs_to_cache(
            config, ["AAA"], np.concatenate([arrays[0][:1], arrays[0]]), "binance", fresh,
            np.full(4, np.nan), np.r_[arrays[2][0] - 60000, arrays[2]], force_overwrite=True,
        )

    if failure == "cancel":
        with pytest.raises(asyncio.CancelledError):
            save()
    else:
        assert save() == directory
    assert len(calls) == 1
    assert {p.name: sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()} == before
    assert not list(directory.parent.glob(f".{directory.name}.tmp-*"))
    assert not list(directory.parent.glob(f".{directory.name}.backup-*"))


def test_benchmark_reuse_does_not_read_the_previous_candle_payload(tmp_path, monkeypatch):
    """Only benchmark/clock verification runs inside the short publication lock, even after candle corruption."""
    import hlcvs_manifest
    from pathlib import Path

    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    config = _config(str(tmp_path / "results"), False)
    timestamps = np.arange(3, dtype=np.int64) * 60000 + 1735689600000
    settings = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    directory = bt.save_coins_hlcvs_to_cache(config, ["BTC"], np.ones((3, 1, 4)), "binance", settings,
                                           np.full(3, 100.0), timestamps=timestamps)
    (directory / "hlcvs.npy").write_bytes(b"corrupt prior candle data")
    loader = hlcvs_manifest.load_numpy_artifact
    reads = []

    def load(path):
        """Fail if preserving BTC materializes the unrelated old candle array."""
        reads.append(Path(path).name)
        assert Path(path).name != "hlcvs.npy"
        return loader(path)

    monkeypatch.setattr(hlcvs_manifest, "load_numpy_artifact", load)
    bt.save_coins_hlcvs_to_cache(config, ["BTC"], np.full((3, 1, 4), 2), "binance", settings,
                                np.full(3, np.nan), timestamps=timestamps, force_overwrite=True)
    assert set(reads) == {"timestamps.npy", "btc_usd_prices.npy"}
    monkeypatch.setattr(hlcvs_manifest, "load_numpy_artifact", loader)
    result = bt.load_coins_hlcvs_from_cache(config, "binance")
    np.testing.assert_array_equal(result[2], np.full((3, 1, 4), 2))
    np.testing.assert_array_equal(result[5], np.full(3, 100.0))


@pytest.mark.parametrize("compress", [False, True])
def test_cached_benchmark_is_sliced_only_at_exact_incoming_timestamps(tmp_path, monkeypatch, compress):
    """A narrower replay borrows corresponding historical prices, with no future filling."""
    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    config = _config(str(tmp_path / "results"), compress)
    timestamps = np.arange(3, dtype=np.int64) * 60000 + 1735689600000
    settings = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    complete = np.array([100.0, 101.0, 102.0])
    bt.save_coins_hlcvs_to_cache(config, ["BTC"], np.ones((3, 1, 4)), "binance", settings,
                                complete, timestamps=timestamps)
    settings["BTC"]["last_valid_index"] = 1
    bt.save_coins_hlcvs_to_cache(config, ["BTC"], np.full((2, 1, 4), 2), "binance", settings,
                                np.full(2, np.nan), timestamps=timestamps[1:], force_overwrite=True)
    result = bt.load_coins_hlcvs_from_cache(config, "binance")
    np.testing.assert_array_equal(result[6], timestamps[1:])
    np.testing.assert_array_equal(result[5], complete[1:])


@pytest.mark.parametrize("force_overwrite", [False, True])
def test_aligned_refresh_keeps_positive_inception_corrections(tmp_path, monkeypatch, force_overwrite):
    """The BTC guard cannot restore superseded listing facts when current candles can be published."""
    from test_age_fact_recovery import BASE, DAY, _cache_config, _save_cache

    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(bt, "coin_to_symbol", lambda coin, *_a, **_kw: coin)
    config = _cache_config(tmp_path, (60.0, 0.0))
    directory, arrays, old = _save_cache(bt, config, BASE - 61 * DAY)
    fresh = deepcopy(old)
    fresh["AAA"]["inception_timestamp_ms"] = BASE - 62 * DAY
    bt.save_coins_hlcvs_to_cache(config, ["AAA"], arrays[0] * 2, "binance", fresh,
                                np.full(3, np.nan), arrays[2], force_overwrite=force_overwrite)
    result = bt.load_coins_hlcvs_from_cache(config, "binance")
    assert result[0] == directory
    assert result[3]["AAA"]["inception_timestamp_ms"] == BASE - 62 * DAY
    np.testing.assert_array_equal(result[2], arrays[0] * 2)
    np.testing.assert_array_equal(result[5], arrays[1])
