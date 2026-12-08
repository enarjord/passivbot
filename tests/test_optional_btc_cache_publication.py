"""Cache preservation must not misrepresent replay inputs or their offline provenance."""

import json
import socket
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import backtest as bt
from backtest_dataset import dump_backtest_dataset_metadata
from config.universe import set_side_universe_sources
from hlcvs_manifest import load_hlcvs_manifest, load_numpy_artifact
from simulation_data import OfflineDataError, has_current_offline_proof
from test_hlcvs_cache_roundtrip import _config


@pytest.fixture(autouse=True)
def isolated_offline_run(tmp_path, monkeypatch):
    """Keep every artifact temporary and forbid exchange/network access."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bt, "HLCVS_CACHE_ROOT", tmp_path / "cache")

    def denied(*args, **kwargs):
        """Reject any unexpected connection or DNS lookup."""
        pytest.fail("synthetic cache regression attempted network access")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("damage", ["truncated", "deflate"])
@pytest.mark.parametrize("artifact", ["btc_usd_prices", "timestamps", "hlcvs"])
def test_corrupt_compressed_cache_does_not_abort_usd_refresh(tmp_path, monkeypatch, force, damage, artifact):
    """Broken compression cannot abort USD refresh or erase an independently valid BTC benchmark."""
    monkeypatch.setattr(bt, "is_offline", lambda: True)
    config = _config(str(tmp_path / "results"), True)
    ts = 1735689600000 + np.arange(3, dtype=np.int64) * 60000
    mss = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    candles = np.ones((3, 1, 4))
    directory = bt.save_coins_hlcvs_to_cache(
        config, ["BTC"], candles, "binance", mss, np.full(3, 100.0), ts,
    )
    path = directory / f"{artifact}.npy.gz"
    content = bytearray(path.read_bytes())
    if damage == "truncated":
        content = content[:len(content) // 2]
    else:
        # Keep the gzip header valid but select the reserved DEFLATE block type.
        offset = 10
        if content[3] & 8:
            offset = content.index(0, offset) + 1
        content[offset] = (content[offset] & ~6) | 6
    path.write_bytes(content)
    saved = bt.save_coins_hlcvs_to_cache(
        config, ["BTC"], candles * 2, "binance", mss, np.full(3, np.nan), ts,
        force_overwrite=force,
    )
    assert saved == (None if artifact == "hlcvs" else directory)
    result = bt.load_coins_hlcvs_from_cache(config, "binance")
    np.testing.assert_array_equal(result[2], candles * 2)
    if artifact == "hlcvs":
        np.testing.assert_array_equal(result[5], np.full(3, 100.0))
    else:
        assert np.isnan(result[5]).all()
    assert not list(directory.parent.glob(f".{directory.name}.tmp-*"))


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("window", ["exact", "wider", "ordinary"])
def test_preserved_cache_is_not_recorded_as_current_run_dataset(tmp_path, monkeypatch, compress, window):
    """dataset.json must never expose retained clocks or BTC prices absent from the replay."""
    monkeypatch.setattr(bt, "is_offline", lambda: True)
    config = _config(str(tmp_path / "results"), compress)
    ts = 1735689600000 + np.arange(3, dtype=np.int64) * 60000
    candles = np.ones((3, 1, 4))
    mss = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    directory = bt.save_coins_hlcvs_to_cache(
        config, ["BTC"], candles, "binance", mss, np.full(3, 100.0), ts,
    )
    clock = np.r_[ts[0] - 60000, ts] if window == "wider" else ts
    fresh = np.full((len(clock), 1, 4), 2.0)
    missing = np.full(len(clock), np.nan)
    settings = deepcopy(mss)
    settings["BTC"]["last_valid_index"] = len(clock) - 1
    saved = bt.save_coins_hlcvs_to_cache(
        config, ["BTC"], fresh, "binance", settings, missing, clock,
        force_overwrite=window != "ordinary",
    )
    assert saved is None
    config["backtest"]["cache_dir"] = {"binance": saved}
    config["backtest"]["coins"] = {"binance": ["BTC"]}
    results = tmp_path / "results"
    results.mkdir()
    path = dump_backtest_dataset_metadata(config, "binance", str(results))
    recorded = json.loads(Path(path).read_text())
    assert recorded["hlcv_cache_dir"] is None
    assert recorded["hlcvs_file"] is None
    assert recorded["timestamps_file"] is None
    assert recorded["btc_usd_prices_file"] is None
    assert recorded["content_hashes"] == {}
    assert np.isnan(missing).all()
    assert np.all(fresh == 2.0)
    assert np.isfinite(load_numpy_artifact(directory / (
        "btc_usd_prices.npy.gz" if compress else "btc_usd_prices.npy"
    ))).all()


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("changed", [None, "hlcvs"])
def test_ordinary_reuse_reports_cache_only_for_identical_replay_arrays(tmp_path, compress, changed):
    """A retained benchmark-free cache with different candles is not this run's dataset."""
    config = _config(str(tmp_path / "results"), compress)
    ts = 1735689600000 + np.arange(3, dtype=np.int64) * 60000
    candles = np.ones((3, 1, 4))
    missing = np.full(3, np.nan)
    mss = {"BTC": {"exchange": "binance", "first_valid_index": 0, "last_valid_index": 2}}
    directory = bt.save_coins_hlcvs_to_cache(config, ["BTC"], candles, "binance", mss, missing, ts)
    fresh = candles * 2 if changed == "hlcvs" else candles.copy()
    saved = bt.save_coins_hlcvs_to_cache(config, ["BTC"], fresh, "binance", deepcopy(mss), missing.copy(), ts)
    assert saved == (None if changed else directory)
    hlcvs_name = "hlcvs.npy.gz" if compress else "hlcvs.npy"
    np.testing.assert_array_equal(load_numpy_artifact(directory / hlcvs_name), candles)


@pytest.mark.asyncio
async def test_borrowed_online_btc_cannot_acquire_coin_only_offline_proof(tmp_path, monkeypatch):
    """Online BTC remains unattested after an offline ETH-only refresh, including explicit overrides."""
    from ohlcv_catalog import OhlcvCatalog
    from ohlcv_store import OhlcvStore
    from test_simulation_offline import metadata, minute_cache_config, START, SYMBOL
    from utils import ts_to_date

    cache = metadata(tmp_path)
    eth = "ETH/USDT:USDT"
    market_path = cache / "binance/markets.json"
    markets = json.loads(market_path.read_text())
    markets[eth] = {**markets[SYMBOL], "id": "ETHUSDT", "symbol": eth, "base": "ETH"}
    market_path.write_text(json.dumps(markets))
    for name in ("first_ohlcv_timestamps_unified.json",
                 "first_ohlcv_timestamps_unified_exchange_specific.json",
                 "first_ohlcv_timestamps_unified_exchange_specific_symbols.json"):
        path = cache / name
        values = json.loads(path.read_text())
        values["ETH"] = ({"binanceusdm": eth} if "symbols" in name else deepcopy(values["BTC"]))
        path.write_text(json.dumps(values))
    config = minute_cache_config()
    config["backtest"].update(
        offline=True, exchanges=["binance"], start_date=ts_to_date(START),
        end_date=ts_to_date(START + 9 * 60000), compress_cache=False,
        gap_tolerance_ohlcvs_minutes=0, base_dir=str(tmp_path / "results"),
    )
    set_side_universe_sources(config, "approved_coins", {"long": ["ETH"], "short": []})
    catalog = OhlcvCatalog(cache / "ohlcvs/catalog.sqlite")
    store = OhlcvStore(cache / "ohlcvs", catalog)
    ts = START + np.arange(-1, 10, dtype=np.int64) * 60000
    store.write_rows("binance", "1m", eth, ts,
                     np.tile(np.array([101, 99, 100, 10], dtype=np.float32), (len(ts), 1)))
    first = await bt.prepare_hlcvs_mss(config, "binance")
    online_mss = deepcopy(first[2])
    online_mss["__meta__"].pop("offline_snapshot")
    online_mss["__meta__"]["btc_source_exchange"] = "binanceusdm"
    directory = bt.save_coins_hlcvs_to_cache(
        config, first[0], first[1], "binance", online_mss, np.full(len(first[6]), 100.0),
        first[6], warmup_minutes=bt.compute_backtest_warmup_minutes(config), force_overwrite=True,
    )
    usd = await bt.prepare_hlcvs_mss(config, "binance")
    assert np.isnan(usd[5]).all()
    assert has_current_offline_proof(usd[2]["__meta__"]["offline_snapshot"])
    funded = deepcopy(config)
    funded["backtest"]["btc_collateral_target_ratio"] = 0.5
    with pytest.raises((OfflineDataError, ValueError), match="BTC benchmark"):
        await bt.prepare_hlcvs_mss(funded, "binance")
    persisted = json.loads((directory / "market_specific_settings.json").read_text())
    assert "offline_snapshot" not in persisted["__meta__"]
    assert "offline_snapshot" not in load_hlcvs_manifest(directory)["preparation"]
    funded["backtest"]["hlcvs_data_dir"] = str(directory)
    with pytest.raises(OfflineDataError, match="Offline dataset override lacks"):
        await bt.prepare_hlcvs_mss(funded, "binance")


@pytest.mark.asyncio
@pytest.mark.parametrize("combined", [False, True])
async def test_cli_records_null_for_unavailable_run_dataset(tmp_path, monkeypatch, combined):
    """Both CLI orchestration paths serialize a cache miss as null rather than the path 'None'."""
    from test_hsl_offline_runtime import offline_cli_config

    config = offline_cli_config(tmp_path, monkeypatch, "coin")
    if combined:
        import shutil
        from ohlcv_catalog import OhlcvCatalog
        from ohlcv_store import OhlcvStore
        from test_simulation_offline import START, SYMBOL

        shutil.copytree(tmp_path / "caches/binance", tmp_path / "caches/bybit")
        for name in ("first_ohlcv_timestamps_unified_exchange_specific.json",
                     "first_ohlcv_timestamps_unified_exchange_specific_symbols.json"):
            path = tmp_path / "caches" / name
            values = json.loads(path.read_text())
            values["BTC"]["bybit"] = values["BTC"]["binanceusdm"]
            path.write_text(json.dumps(values))
        config["backtest"]["exchanges"] = ["binance", "bybit"]
        catalog = OhlcvCatalog(tmp_path / "caches/ohlcvs/catalog.sqlite")
        store = OhlcvStore(tmp_path / "caches/ohlcvs", catalog)
        ts = START + np.arange(-1, 1441, dtype=np.int64) * 60000
        store.write_rows("bybit", "1m", SYMBOL, ts,
                         np.tile(np.array([101, 99, 100, 10], dtype=np.float32), (len(ts), 1)))
    original = bt.save_coins_hlcvs_to_cache

    def cache_miss(*args, **kwargs):
        """Exercise the CLI consumer of the writer's explicit unavailable-dataset result."""
        original(*args, **kwargs)
        return None

    monkeypatch.setattr(bt, "save_coins_hlcvs_to_cache", cache_miss)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", ["backtest", str(path), "--plots", "none"])
    await bt.main()
    (dataset_path,) = (tmp_path / "results").rglob("dataset.json")
    dataset = json.loads(dataset_path.read_text())
    assert dataset["hlcv_cache_dir"] is None
    assert dataset["hlcvs_file"] is None
    assert dataset["btc_usd_prices_file"] is None
    assert dataset["content_hashes"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("combined", [False, True])
async def test_master_datasets_preserve_missing_run_reference(tmp_path, monkeypatch, combined):
    """Suite datasets retain the cache miss instead of turning it into a filesystem reference."""
    from unittest.mock import AsyncMock
    from suite_runner import prepare_master_datasets
    from test_age_fact_recovery import BASE, _cache_config

    config = _cache_config(tmp_path, (0.0, 0.0))
    exchanges = ["binance", "bybit"] if combined else ["binance"]
    config["backtest"]["exchanges"] = exchanges
    ts = BASE + np.arange(3, dtype=np.int64) * 60000
    prepare = AsyncMock(return_value=(
        ["AAA"], np.ones((3, 1, 4)), {"AAA": {"exchange": "binance"}},
        "", None, np.full(3, np.nan), ts,
    ))
    monkeypatch.setattr(bt, "prepare_hlcvs_mss", prepare)
    datasets = await prepare_master_datasets(config, exchanges)
    dataset = datasets["combined" if combined else "binance"]
    assert dataset.cache_dir is None
    assert np.isnan(dataset.btc_usd_prices).all()
