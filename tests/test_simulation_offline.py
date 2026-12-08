"""Offline simulation must succeed with sockets denied and fail before any download."""
from config.universe import set_side_universe_sources
import asyncio
import json
import os
import socket
from types import SimpleNamespace

import numpy as np
import pytest

import hlcv_preparation as hp
import procedures
import utils
from config.schema import get_template_config, get_expanded_config_prototype
from ohlcv_catalog import OhlcvCatalog
from ohlcv_store import OhlcvStore
from simulation_data import (
    OfflineDataError, data_manifest, is_offline, simulation_data_policy, simulation_data_scope,
)

OFFLINE = {"backtest": {"offline": True}}
START = 1704067200000
SYMBOL = "BTC/USDT:USDT"


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("offline preparation attempted network access")
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)


def metadata(root):
    cache = root / "caches"
    market = {
        "id": "BTCUSDT", "symbol": SYMBOL, "base": "BTC", "quote": "USDT",
        "settle": "USDT", "swap": True, "linear": True, "active": True,
        "type": "swap", "spot": False, "future": False, "contract": True,
        "maker": 0.0002, "taker": 0.0005, "contractSize": 1.0,
        "precision": {"amount": 0.001, "price": 0.1},
        "limits": {"amount": {"min": 0.001}, "cost": {"min": 5.0}},
    }
    (cache / "binance").mkdir(parents=True)
    files = {
        "binance/markets.json": {SYMBOL: market},
        "binance/first_timestamps.json": {"BTC": START - 86400000},
        "first_ohlcv_timestamps_unified.json": {"BTC": START - 86400000},
        "first_ohlcv_timestamps_unified_exchange_specific.json": {"BTC": {"binanceusdm": START - 86400000}},
        "first_ohlcv_timestamps_unified_exchange_specific_symbols.json": {"BTC": {"binanceusdm": SYMBOL}},
    }
    for name, value in files.items():
        path = cache / name
        path.write_text(json.dumps(value))
        os.utime(path, (1, 1))
    (cache / "first_ohlcv_timestamps_unified.version").write_text(str(procedures.FIRST_OHLCV_TIMESTAMPS_CACHE_VERSION))
    return cache


@pytest.mark.asyncio
async def test_old_metadata_is_used_and_fingerprinted(tmp_path, monkeypatch):
    metadata(tmp_path)
    monkeypatch.chdir(tmp_path)
    with simulation_data_policy(OFFLINE):
        assert SYMBOL in await utils.load_markets("binanceusdm", max_age_ms=0)
        assert await procedures.get_first_timestamps_unified(["BTC"], exchange="binance") == {"BTC": START - 86400000}
        assert "caches/binance/markets.json" in data_manifest()["metadata"]
        assert len(data_manifest()["metadata"]["caches/binance/markets.json"]["sha256"]) == 64
    assert not is_offline()


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [None, "bad json", "{}", '{"x": null}'])
async def test_bad_markets_fail_without_remote_fallback(tmp_path, monkeypatch, content):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "caches/binance/markets.json"
    path.parent.mkdir(parents=True)
    if content is not None:
        path.write_text(content)
    with simulation_data_policy(OFFLINE), pytest.raises(OfflineDataError, match="markets.json"):
        await utils.load_markets("binance")


@pytest.mark.asyncio
async def test_missing_or_obsolete_listing_cache_fails(tmp_path, monkeypatch):
    metadata(tmp_path)
    monkeypatch.chdir(tmp_path)
    with simulation_data_policy(OFFLINE):
        await utils.load_markets("binance")
        path = tmp_path / "caches/first_ohlcv_timestamps_unified_exchange_specific.json"
        original = path.read_text()
        path.write_text("{}")
        with pytest.raises(OfflineDataError, match="listing timestamps"):
            await procedures.get_first_timestamps_unified(["BTC"], exchange="binance")
        path.write_text(original)
        (tmp_path / "caches/first_ohlcv_timestamps_unified.version").unlink()
        with pytest.raises(OfflineDataError, match="resolver version"):
            await procedures.get_first_timestamps_unified(["BTC"], exchange="binance")


@pytest.mark.asyncio
async def test_policy_is_task_local_and_resets_on_failure():
    entered = asyncio.Event()
    release = asyncio.Event()
    @simulation_data_scope
    async def offline_job(config):
        assert is_offline()
        entered.set()
        await release.wait()
        raise RuntimeError("test")
    task = asyncio.create_task(offline_job(OFFLINE))
    await entered.wait()
    assert not is_offline()
    release.set()
    with pytest.raises(RuntimeError):
        await task
    assert not is_offline()


@pytest.mark.asyncio
async def test_live_coin_resolution_ignores_backtest_offline(monkeypatch):
    seen = []
    async def format_impl(*args, **kwargs):
        seen.append(is_offline())
    monkeypatch.setattr(utils, "_format_approved_ignored_coins", format_impl)
    await utils.format_approved_ignored_coins(OFFLINE, ["binance"])
    await utils.format_approved_ignored_coins(OFFLINE, ["binance"], prefer_backtest_coin_source_keys=True)
    assert seen == [False, True]


def raw_store(tmp_path, mask):
    catalog = OhlcvCatalog(tmp_path / "caches/ohlcvs/catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches/ohlcvs", catalog)
    ts = START + np.arange(10, dtype=np.int64) * 60000
    values = np.tile(np.array([101, 99, 100, 10], dtype=np.float32), (10, 1))
    store.write_rows("binance", "1m", SYMBOL, ts[mask], values[mask])
    return catalog, store, ts


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [None, 0, 9, 4])
async def test_raw_coverage_and_missing_warmup_tail_internal(tmp_path, monkeypatch, missing):
    monkeypatch.chdir(tmp_path)
    mask = np.ones(10, dtype=bool)
    if missing is not None:
        mask[missing] = False
    catalog, store, ts = raw_store(tmp_path, mask)
    om = SimpleNamespace(cm=None, gap_tolerance_ohlcvs_minutes=0, force_refetch_gaps=False)
    kwargs = dict(om=om, catalog=catalog, store=store, exchange="binance",
                  coin="BTC", symbol=SYMBOL, start_ts=int(ts[0]), end_ts=int(ts[-1]),
                  allow_remote_fetch=True, local_hit_log_label="test", remote_fetch_log_label="test")
    with simulation_data_policy(OFFLINE):
        if missing is None:
            rng = await hp._resolve_v2_store_range(**kwargs)
            assert rng.valid.all()
            assert data_manifest()["ranges"][0]["valid_rows"] == 10
        else:
            with pytest.raises(OfflineDataError, match="BTC.*including warmup"):
                await hp._resolve_v2_store_range(**kwargs)


@pytest.mark.asyncio
async def test_confirmed_listing_boundary_remains_usable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mask = np.arange(10) >= 2
    catalog, store, ts = raw_store(tmp_path, mask)
    catalog.mark_gap(exchange="binance", timeframe="1m", symbol=SYMBOL,
                     start_ts=int(ts[0]), end_ts=int(ts[1]), reason="pre_inception",
                     persistent=True, retry_count=0, note="corroborated_source_history_boundary_v2")
    with simulation_data_policy(OFFLINE):
        rng = await hp._resolve_v2_store_range(
            om=SimpleNamespace(cm=None, gap_tolerance_ohlcvs_minutes=0), catalog=catalog,
            store=store, exchange="binance", coin="BTC", symbol=SYMBOL,
            start_ts=int(ts[0]), end_ts=int(ts[-1]), allow_remote_fetch=True,
            local_hit_log_label="test", remote_fetch_log_label="test")
        assert rng.timestamps[0] == ts[2]


@pytest.mark.asyncio
async def test_remote_choke_points_are_guarded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    om = hp.HLCVManager("binance", "2024-01-01", "2024-01-02")
    with simulation_data_policy(OFFLINE):
        with pytest.raises(OfflineDataError):
            om.get_binance_archive_client()
        with pytest.raises(OfflineDataError):
            await om.get_first_timestamp("BTC")
        with pytest.raises(OfflineDataError):
            await om.fetch_ohlcvs_for_v2_store("BTC", start_ts=START, end_ts=START+60000)


def test_schema_defaults_to_online():
    assert get_template_config()["backtest"]["offline"] is False


def minute_cache_config():
    config = get_expanded_config_prototype()
    config["bot"]["long"]["enabled"] = True
    config["bot"]["portfolio"]["warmup"]["max_minutes"] = 1
    # These caches contain minute-scale history and exercise data preparation.
    config["optimize"]["bounds"] = {}
    for side in ("long", "short"):
        bot = config["bot"][side]
        bot["universe"]["minimum_coin_age_days"] = 0
        bot["entry_cooldown"]["weights_minutes"] = {
            "adverse_directionality": 0.0, "exposure_ratio": 0.0,
        }
        bot["forager"]["score_weights"] = {
            "ema_readiness": 1.0, "log_range": 0.0,
            "volume": 0.0, "rms_directionality": 0.0,
        }
    return config


@pytest.mark.asyncio
@pytest.mark.parametrize("exchange", ["binance", "combined"])
async def test_prepare_dataset_and_reuse_verified_cache(tmp_path, monkeypatch, exchange):
    from backtest import prepare_hlcvs_mss
    from utils import ts_to_date
    metadata(tmp_path)
    monkeypatch.chdir(tmp_path)
    config = minute_cache_config()
    config["backtest"].update(offline=True, exchanges=["binance"],
                              start_date=ts_to_date(START), end_date=ts_to_date(START + 9*60000),
                              compress_cache=False, gap_tolerance_ohlcvs_minutes=0)
    set_side_universe_sources(config, 'approved_coins', {'long': ['BTC'], 'short': []})
    set_side_universe_sources(config, 'ignored_coins', {'long': [], 'short': []})
    catalog = OhlcvCatalog(tmp_path / "caches/ohlcvs/catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches/ohlcvs", catalog)
    ts = START + np.arange(-1, 10, dtype=np.int64)*60000
    store.write_rows("binance", "1m", SYMBOL, ts,
                     np.tile(np.array([101, 99, 100, 10], dtype=np.float32), (len(ts), 1)))
    if exchange == "combined":
        import shutil
        shutil.copytree(tmp_path / "caches/binance", tmp_path / "caches/bybit")
        config["backtest"]["exchanges"] = ["binance", "bybit"]
        for name in ("first_ohlcv_timestamps_unified_exchange_specific.json",
                     "first_ohlcv_timestamps_unified_exchange_specific_symbols.json"):
            path = tmp_path / "caches" / name
            obj = json.loads(path.read_text())
            obj["BTC"]["bybit"] = obj["BTC"]["binanceusdm"]
            path.write_text(json.dumps(obj))
        store.write_rows("bybit", "1m", SYMBOL, ts,
                         np.tile(np.array([101, 99, 100, 10], dtype=np.float32), (len(ts), 1)))
    result = await prepare_hlcvs_mss(config, exchange)
    assert result[0] == ["BTC"]
    assert result[2]["__meta__"]["offline_snapshot"]["ranges"]
    async def no_rebuild(*args, **kwargs):
        pytest.fail("verified cache should be reused")
    monkeypatch.setattr("backtest.try_prepare_hlcvs_v2_local", no_rebuild)
    monkeypatch.setattr("backtest.prepare_hlcvs_combined", no_rebuild)
    again = await prepare_hlcvs_mss(config, exchange)
    np.testing.assert_equal(result[1], again[1])
    # Offline materialization is reusable by the original online preparation
    # route without rebuilding raw sources or changing the verified arrays.
    config["backtest"]["offline"] = False
    online = await prepare_hlcvs_mss(config, exchange)
    assert online[4] == result[4]
    assert online[2] == result[2]
    np.testing.assert_equal(result[1], online[1])
    np.testing.assert_equal(result[5], online[5])
    np.testing.assert_equal(result[6], online[6])
    config["backtest"]["offline"] = True
    config["backtest"]["hlcvs_data_dir"] = str(result[4])
    override = await prepare_hlcvs_mss(config, exchange)
    assert override[2]["__meta__"]["offline_snapshot"] == result[2]["__meta__"]["offline_snapshot"]
    np.testing.assert_equal(result[1], override[1])
    # Even an integrity-valid explicit dataset must carry the current boundary
    # proof, not an older presence-only offline attestation.
    from copy import deepcopy
    import backtest
    old_mss = deepcopy(override[2])
    old_mss["__meta__"]["offline_snapshot"]["version"] = 1
    stale_override = (override[4], override[0], override[1], old_mss,
                      override[3], override[5], override[6])
    monkeypatch.setattr(backtest, "load_hlcvs_data_override", lambda *args: stale_override)
    with pytest.raises(OfflineDataError, match="boundary proof version 3 required"):
        await prepare_hlcvs_mss(config, exchange)


@pytest.mark.parametrize("command", ["backtest", "optimize"])
@pytest.mark.parametrize("flag", ["--offline", "--backtest.offline", "--backtest_offline"])
def test_cli_offline_roundtrip(command, flag):
    import argparse
    from config_utils import add_config_arguments, project_template_config_for_cli, update_config_with_args
    config = get_template_config()
    parser = argparse.ArgumentParser()
    keys = add_config_arguments(parser, project_template_config_for_cli(config, command), command=command)
    update_config_with_args(config, parser.parse_args([flag, "y"]), allowed_keys=keys)
    assert config["backtest"]["offline"] is True
    update_config_with_args(config, parser.parse_args([flag, "n"]), allowed_keys=keys)
    assert config["backtest"]["offline"] is False


def test_offline_not_exposed_on_live_cli():
    import argparse
    from config_utils import add_config_arguments, project_template_config_for_cli
    parser = argparse.ArgumentParser()
    keys = add_config_arguments(parser, project_template_config_for_cli(get_template_config(), "live"), command="live")
    with pytest.raises(SystemExit):
        parser.parse_args(["--offline", "y"])


@pytest.mark.asyncio
async def test_online_market_expiry_still_refreshes(tmp_path, monkeypatch):
    metadata(tmp_path)
    monkeypatch.chdir(tmp_path)
    called = []
    async def remote_markets(reload):
        called.append(reload)
        return {SYMBOL: {"symbol": SYMBOL}}
    monkeypatch.setattr(utils, "create_coin_symbol_map_cache", lambda *a, **k: None)
    await utils.load_markets("binance", max_age_ms=0, cc=SimpleNamespace(load_markets=remote_markets))
    assert called == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("module,function,extra", [
    ("suite_runner", "run_backtest_suite_async", {"disable_plotting": True}),
    ("optimize_suite", "prepare_suite_contexts", {"shared_array_manager": None}),
])
async def test_suite_policy_precedes_metadata_preload(tmp_path, monkeypatch, module, function, extra):
    import importlib
    from config import prepare_config

    monkeypatch.chdir(tmp_path)
    config = get_template_config()
    config["bot"]["long"]["enabled"] = True
    config["backtest"].update(offline=True, exchanges=["binance"])
    set_side_universe_sources(config, 'approved_coins', {"long": ["BTC"], "short": []})
    config = prepare_config(config, verbose=False)
    with pytest.raises(OfflineDataError, match="markets.json"):
        await getattr(importlib.import_module(module), function)(
            config, {"scenarios": [{"label": "one"}]}, **extra)
    assert not is_offline()


@pytest.mark.asyncio
async def test_combined_listing_does_not_require_timestamp_on_unlisted_venue(tmp_path, monkeypatch):
    metadata(tmp_path)
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "caches/bybit"
    other.mkdir()
    market = json.loads((tmp_path / "caches/binance/markets.json").read_text())[SYMBOL]
    market.update(id="ETHUSDT", symbol="ETH/USDT:USDT", base="ETH")
    (other / "markets.json").write_text(json.dumps({"ETH/USDT:USDT": market}))
    with simulation_data_policy(OFFLINE):
        result = await procedures.get_first_timestamps_unified(["BTC"], exchanges=["binance", "bybit"])
        assert result == {"BTC": START - 86400000}


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [False, True])
async def test_combined_offline_never_swallows_missing_coin(monkeypatch, empty):
    async def unavailable(**kwargs):
        if empty:
            return []
        raise OfflineDataError("missing BTC candles")
    monkeypatch.setattr(hp, "_load_combined_coin_candidates", unavailable)
    with simulation_data_policy(OFFLINE), pytest.raises(OfflineDataError, match="BTC"):
        await hp._resolve_combined_coin(
            coin="BTC", sem=asyncio.Semaphore(1), base_start_ts=START,
            end_ts=START + 600000,
            tradfi_for_stock_perps=False,
            forced_sources={}, market_settings_sources={}, exchanges_to_consider=["binance"],
            normalization_candidate_exchanges=[], om_dict={"binance": object()},
            per_coin_warmups={}, default_warm=0, force_refetch_gaps=False,
            catalog=None, store=None)


@pytest.mark.asyncio
async def test_known_tail_does_not_authorize_unknown_leading_gap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mask = np.ones(10, dtype=bool)
    mask[[0, 9]] = False
    catalog, store, ts = raw_store(tmp_path, mask)
    catalog.mark_gap(exchange="binance", timeframe="1m", symbol=SYMBOL,
                     start_ts=int(ts[-1]), end_ts=int(ts[-1]), reason="trailing_unavailable",
                     persistent=True, retry_count=0, note="confirmed_by_v2_fetch")
    with simulation_data_policy(OFFLINE), pytest.raises(OfflineDataError, match="Unverified offline candle boundary"):
        await hp._resolve_v2_store_range(
            om=SimpleNamespace(cm=None, gap_tolerance_ohlcvs_minutes=0), catalog=catalog,
            store=store, exchange="binance", coin="BTC", symbol=SYMBOL,
            start_ts=int(ts[0]), end_ts=int(ts[-1]), allow_remote_fetch=True,
            local_hit_log_label="test", remote_fetch_log_label="test")


@pytest.mark.asyncio
@pytest.mark.parametrize("use_v2", [False, True])
@pytest.mark.parametrize("all_missing", [False, True])
async def test_btc_candidates_try_all_local_sources(monkeypatch, use_v2, all_missing):
    import pandas as pd
    attempts = []
    ts = START + np.arange(2, dtype=np.int64) * 60000
    class Manager:
        cc = None
        def __init__(self, exchange, *args, **kwargs):
            self.exchange = exchange
        def update_timestamp_range(self, *args):
            pass
        async def load_markets(self):
            pass
        def has_coin(self, coin):
            return True
        def get_symbol(self, coin):
            return SYMBOL
        async def get_ohlcvs(self, *args, **kwargs):
            attempts.append(self.exchange)
            if self.exchange == "bybit" or all_missing:
                raise OfflineDataError("missing BTC fixture")
            return pd.DataFrame({"timestamp": ts, "close": [100., 101.]})
        async def aclose(self):
            pass
    async def resolve(**kwargs):
        frame = await kwargs["om"].get_ohlcvs("BTC")
        return SimpleNamespace(timestamps=ts, values=np.column_stack([frame.close]*4),
                               valid=np.ones(len(ts), dtype=bool))
    monkeypatch.setattr(hp, "HLCVManager", Manager)
    monkeypatch.setattr(hp, "_resolve_v2_store_range", resolve)
    with simulation_data_policy(OFFLINE):
        call = hp._load_combined_btc_prices(
            exchanges_to_consider=["bybit"], timestamps=ts,
            effective_start_date="2024-01-01", end_date="2024-01-02",
            gap_tolerance_ohlcvs_minutes=0, force_refetch_gaps=False,
            catalog=None, store=None, use_v2_local=use_v2)
        if all_missing:
            with pytest.raises(OfflineDataError, match="BTC benchmark"):
                await call
        else:
            frame, source = await call
            assert source == "binanceusdm"
            assert len(frame) == 2
    assert attempts == ["bybit", "binanceusdm"]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_v2", [False, True])
@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("venues,missing,expected_source,expected_attempts", [
    (["hyperliquid", "bybit"], set(), "hyperliquid", ["hyperliquid"]),
    (["bybit", "hyperliquid"], {"bybit"}, "hyperliquid", ["bybit", "hyperliquid"]),
    (["bybit", "hyperliquid"], {"bybit", "hyperliquid"}, "binanceusdm",
     ["bybit", "hyperliquid", "binanceusdm"]),
    (["bybit", "binanceusdm"], set(), "binanceusdm", ["binanceusdm"]),
    (["bybit", "bybit", "hyperliquid"], {"bybit"}, "hyperliquid", ["bybit", "hyperliquid"]),
])
async def test_multi_venue_btc_prefers_configured_local_sources(
    monkeypatch, use_v2, offline, venues, missing, expected_source, expected_attempts
):
    """Source priority is identical online/offline; all I/O is mocked."""
    import pandas as pd

    attempts = []
    ts = START + np.arange(2, dtype=np.int64) * 60000

    class Manager:
        cc = None

        def __init__(self, exchange, *args, **kwargs):
            self.exchange = exchange
            self.start_date = "2024-01-01"
            self.end_date = "2024-01-02"

        def update_timestamp_range(self, *args):
            pass

        async def load_markets(self):
            pass

        def has_coin(self, coin):
            return coin == "BTC"

        def get_symbol(self, coin):
            return SYMBOL

        async def get_ohlcvs(self, *args, **kwargs):
            attempts.append(self.exchange)
            if self.exchange in missing:
                if offline:
                    raise OfflineDataError("missing local BTC fixture")
                return pd.DataFrame()
            return pd.DataFrame({"timestamp": ts, "close": [100.0, 101.0]})

        async def aclose(self):
            pass

    async def resolve(**kwargs):
        assert kwargs["allow_remote_fetch"] is (not offline)
        frame = await kwargs["om"].get_ohlcvs("BTC")
        if frame.empty:
            return None
        return SimpleNamespace(timestamps=ts, values=np.column_stack([frame.close] * 4),
                               valid=np.ones(len(ts), dtype=bool))

    monkeypatch.setattr(hp, "HLCVManager", Manager)
    monkeypatch.setattr(hp, "_resolve_v2_store_range", resolve)
    with simulation_data_policy({"backtest": {"offline": offline}}):
        frame, source_exchange = await hp._load_combined_btc_prices(
            exchanges_to_consider=venues, timestamps=ts,
            effective_start_date="2024-01-01", end_date="2024-01-02",
            gap_tolerance_ohlcvs_minutes=0, force_refetch_gaps=False,
            catalog=None, store=None, use_v2_local=use_v2,
        )
    assert source_exchange == expected_source
    assert len(frame) == 2
    assert attempts == expected_attempts


@pytest.mark.asyncio
async def test_single_venue_uses_cached_binance_btc_fallback(tmp_path, monkeypatch):
    from backtest import prepare_hlcvs_mss
    from utils import ts_to_date
    cache = metadata(tmp_path)
    monkeypatch.chdir(tmp_path)
    bybit = cache / "bybit"
    bybit.mkdir()
    markets = json.loads((cache / "binance/markets.json").read_text())
    eth = dict(markets[SYMBOL], id="ETHUSDT", base="ETH", symbol="ETH/USDT:USDT")
    markets[eth["symbol"]] = eth
    (bybit / "markets.json").write_text(json.dumps(markets))
    for name, value in (
        ("first_ohlcv_timestamps_unified.json", START-86400000),
        ("first_ohlcv_timestamps_unified_exchange_specific.json", {"bybit": START-86400000}),
        ("first_ohlcv_timestamps_unified_exchange_specific_symbols.json", {"bybit": eth["symbol"]}),
    ):
        path = cache / name
        data = json.loads(path.read_text())
        data["ETH"] = value
        path.write_text(json.dumps(data))
    config = minute_cache_config()
    config["backtest"].update(offline=True, exchanges=["bybit"], start_date=ts_to_date(START),
                              end_date=ts_to_date(START+9*60000), compress_cache=False)
    set_side_universe_sources(config, 'approved_coins', {'long': ['ETH', 'UNLISTED'], 'short': []})
    catalog = OhlcvCatalog(cache / "ohlcvs/catalog.sqlite")
    store = OhlcvStore(cache / "ohlcvs", catalog)
    ts = START + np.arange(-1, 10, dtype=np.int64)*60000
    values = np.tile(np.array([101, 99, 100, 10], dtype=np.float32), (len(ts), 1))
    store.write_rows("bybit", "1m", eth["symbol"], ts, values)
    store.write_rows("binance", "1m", SYMBOL, ts, values)
    result = await prepare_hlcvs_mss(config, "bybit")
    assert result[2]["__meta__"]["btc_source_exchange"] == "binance"


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [False, True])
async def test_external_source_window_does_not_require_listing_provenance(tmp_path, monkeypatch, confirmed):
    from utils import ts_to_date
    cache = metadata(tmp_path)
    monkeypatch.chdir(tmp_path)
    if confirmed:
        market_path = cache / "binance/markets.json"
        markets = json.loads(market_path.read_text())
        markets[SYMBOL]["info"] = {"symbol": "BTCUSDT", "onboardDate": START+120000}
        market_path.write_text(json.dumps(markets))
        for name, value in (
            ("first_ohlcv_timestamps_unified.json", START+120000),
            ("first_ohlcv_timestamps_unified_exchange_specific.json", {"binanceusdm": START+120000}),
        ):
            (cache / name).write_text(json.dumps({"BTC": value}))
    source = tmp_path / "legacy"
    day = source / "binance/1m/BTC/2024-01-01.npz"
    day.parent.mkdir(parents=True)
    rows = np.zeros(8, dtype=[("ts", "i8"), ("o", "f8"), ("h", "f8"),
                             ("l", "f8"), ("c", "f8"), ("bv", "f8")])
    rows["ts"] = START + np.arange(2, 10)*60000
    for field in ("o", "h", "l", "c"):
        rows[field] = 100.
    rows["bv"] = 1.
    np.savez(day, candles=rows)
    om = hp.HLCVManager("binance", ts_to_date(START), ts_to_date(START+9*60000),
                        ohlcv_source_dir=str(source))
    om.update_timestamp_range(START, START+9*60000)
    try:
        with simulation_data_policy(OFFLINE):
            frame = await om.get_ohlcvs("BTC", source_dir_only=True)
            assert frame.timestamp.iloc[0] == START+120000
            assert frame.valid.all()
    finally:
        await om.aclose()
        if om.cc:
            await om.cc.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cli_override", [False, True])
async def test_iterative_preload_uses_stale_markets_offline(tmp_path, monkeypatch, cli_override):
    from tools.iterative_backtester import IterativeBacktestSession
    metadata(tmp_path)
    monkeypatch.chdir(tmp_path)
    config = get_template_config()
    config["backtest"].update(exchanges=["binance"], offline=not cli_override)
    set_side_universe_sources(config, 'approved_coins', {"long": ["BTC"], "short": []})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    session = IterativeBacktestSession(
        path, log_level="warning", auto_run=False,
        cli_overrides=["backtest.offline=true"] if cli_override else [])
    loaded = await session._load_config()
    assert loaded["backtest"]["offline"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [{"exchange": "binance"}, {"exchanges": ["binance"]}])
async def test_unlisted_coins_need_no_inception_metadata(tmp_path, monkeypatch, scope):
    metadata(tmp_path)
    monkeypatch.chdir(tmp_path)
    with simulation_data_policy(OFFLINE):
        result = await procedures.get_first_timestamps_unified(["BTC", "UNLISTED"], **scope)
        assert result == {"BTC": START-86400000}
        assert await procedures.get_first_timestamps_unified(["UNLISTED"], **scope) == {}


@pytest.mark.asyncio
async def test_offline_listing_filter_does_not_hide_ambiguous_identity(tmp_path, monkeypatch):
    metadata(tmp_path)
    monkeypatch.chdir(tmp_path)
    def ambiguous(*args, **kwargs):
        raise utils.AmbiguousMarketIdentifier("ambiguous fixture")
    monkeypatch.setattr(procedures, "coin_to_symbol", ambiguous)
    with simulation_data_policy(OFFLINE), pytest.raises(utils.AmbiguousMarketIdentifier):
        await procedures.get_first_timestamps_unified(["BTC"], exchange="binance")


@pytest.mark.asyncio
async def test_combined_btc_policy_rebuilds_old_prepared_cache(tmp_path, monkeypatch):
    from copy import deepcopy
    from unittest.mock import AsyncMock
    import backtest
    from utils import ts_to_date

    monkeypatch.chdir(tmp_path)
    config = minute_cache_config()
    config["backtest"].update(
        exchanges=["bybit", "hyperliquid"], start_date=ts_to_date(START),
        end_date=ts_to_date(START + 9 * 60000), compress_cache=False,
    )
    set_side_universe_sources(config, 'approved_coins', {'long': ['BTC'], 'short': []})
    set_side_universe_sources(config, 'ignored_coins', {'long': [], 'short': []})
    monkeypatch.setattr(backtest, "coin_to_symbol", lambda *args, **kwargs: SYMBOL)
    ts = START + np.arange(10, dtype=np.int64) * 60000
    hlcvs = np.tile([101.0, 99.0, 100.0, 10.0], (10, 1, 1))
    mss = {
        "BTC": {"first_valid_index": 0, "last_valid_index": 9, "warmup_minutes": 1},
        "__meta__": {"btc_source_exchange": "binanceusdm"},
    }
    # Version 7 predates configured BTC source priority. Its valid payload must
    # not bypass the new selection policy just because its arrays verify.
    with monkeypatch.context() as old_policy:
        old_policy.setattr(backtest, "HLCV_PREPARATION_ALGORITHM_VERSION", 7)
        old_dir = backtest.save_coins_hlcvs_to_cache(
            config, ["BTC"], hlcvs, "combined", mss, np.full(10, 50000.0),
            ts, warmup_minutes=1,
        )
        assert backtest.load_coins_hlcvs_from_cache(config, "combined", 1) is not None

    current_mss = deepcopy(mss)
    current_mss["__meta__"]["btc_source_exchange"] = "bybit"
    prepare = AsyncMock(return_value=(current_mss, ts, hlcvs, np.full(10, 40000.0)))
    monkeypatch.setattr(backtest, "_load_and_reconcile_combined_sources", AsyncMock(return_value=({}, {})))
    monkeypatch.setattr(backtest, "prepare_hlcvs_combined", prepare)
    result = await backtest.prepare_hlcvs_mss(config, "combined")
    prepare.assert_awaited_once()
    assert result[2]["__meta__"]["btc_source_exchange"] == "bybit"
    np.testing.assert_array_equal(result[5], np.full(10, 40000.0))
    assert result[4] != old_dir


@pytest.mark.asyncio
@pytest.mark.parametrize("use_v2", [False, True])
@pytest.mark.parametrize("missing_boundary", ["prefix", "tail"])
@pytest.mark.parametrize("fallback_available", [False, True])
async def test_combined_btc_rejects_partial_history(
    tmp_path, monkeypatch, caplog, use_v2, missing_boundary, fallback_available,
):
    import pandas as pd

    ts = START + np.arange(10, dtype=np.int64) * 60000
    partial_ts = ts[5:] if missing_boundary == "prefix" else ts[:5]
    attempts, closed = [], []

    class Manager:
        cc = None
        start_date = "2024-01-01"
        end_date = "2024-01-02"

        def __init__(self, exchange, *args, **kwargs):
            self.exchange = exchange
            attempts.append(exchange)

        def update_timestamp_range(self, *args):
            pass

        async def load_markets(self):
            pass

        def has_coin(self, coin):
            return True

        def get_symbol(self, coin):
            return SYMBOL

        async def get_ohlcvs(self, coin, **kwargs):
            full = self.exchange == "bybit" and fallback_available
            return pd.DataFrame({"timestamp": ts if full else partial_ts,
                                 "close": 40000.0 if full else 50000.0})

        async def aclose(self):
            closed.append(self.exchange)

    async def resolve(**kwargs):
        frame = await kwargs["om"].get_ohlcvs("BTC")
        return SimpleNamespace(timestamps=frame.timestamp.to_numpy(),
                               values=np.column_stack([frame.close] * 4),
                               valid=np.ones(len(frame), dtype=bool))

    monkeypatch.setattr(hp, "HLCVManager", Manager)
    monkeypatch.setattr(hp, "_resolve_v2_store_range", resolve)
    kwargs = dict(
        exchanges_to_consider=["hyperliquid", "bybit"], timestamps=ts,
        effective_start_date="2024-01-01", end_date="2024-01-02",
        gap_tolerance_ohlcvs_minutes=0, force_refetch_gaps=False,
        catalog=None, store=None, use_v2_local=use_v2,
    )
    with simulation_data_policy(OFFLINE):
        if fallback_available:
            frame, source = await hp._load_combined_btc_prices(**kwargs)
            assert source == "bybit"
            np.testing.assert_array_equal(frame.timestamp, ts)
            np.testing.assert_array_equal(frame.close, np.full(10, 40000.0))
        else:
            with pytest.raises(OfflineDataError, match="BTC benchmark"):
                await hp._load_combined_btc_prices(**kwargs)
    assert attempts == (["hyperliquid", "bybit"] if fallback_available
                        else ["hyperliquid", "bybit", "binanceusdm"])
    assert closed == attempts
    assert "does not cover requested range" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_available", [False, True])
@pytest.mark.parametrize("collateral", [0.0, 0.5])
@pytest.mark.parametrize("combined", [False, True])
async def test_external_btc_requirement_follows_collateral(tmp_path, monkeypatch, caplog, fallback_available, collateral, combined):
    """A missing benchmark never crops USD replay; BTC-funded replay stays strict."""
    from utils import ts_to_date

    monkeypatch.chdir(tmp_path)
    cache = metadata(tmp_path)
    markets = json.loads((cache / "binance/markets.json").read_text())
    eth_symbol = "ETH/USDT:USDT"
    markets[eth_symbol] = dict(markets[SYMBOL], id="ETHUSDT", base="ETH", symbol=eth_symbol)
    (cache / "bybit").mkdir()
    (cache / "bybit/markets.json").write_text(json.dumps(markets))

    end = START + 86_400_000
    source = tmp_path / "source"

    def write_days(exchange, coin, first, close):
        folder = source / exchange / "1m" / coin
        folder.mkdir(parents=True)
        for timestamps in (np.arange(first, end, 60_000), np.array([end])):
            day = ts_to_date(int(timestamps[0]))[:10]
            n = len(timestamps)
            np.save(folder / f"{day}.npy", np.column_stack((
                timestamps, np.full(n, close), np.full(n, close + 1),
                np.full(n, close - 1), np.full(n, close), np.ones(n),
            )))

    write_days("bybit", "ETH", START, 100.0)
    write_days("bybit", "BTC", START + 3 * 60_000, 50_000.0)
    if fallback_available:
        write_days("binance", "BTC", START, 40_000.0)

    config = minute_cache_config()
    config["backtest"].update(
        offline=True, exchanges=["bybit"], start_date=ts_to_date(START),
        end_date=ts_to_date(end), ohlcv_source_dir=str(source), gap_tolerance_ohlcvs_minutes=0,
    )
    set_side_universe_sources(config, "approved_coins", {"long": ["ETH"], "short": []})
    config["backtest"]["btc_collateral_target_ratio"] = collateral
    async def prepare():
        return await hp.prepare_hlcvs_combined(config) if combined else await hp.prepare_hlcvs(config, "bybit")

    if not fallback_available and collateral:
        with pytest.raises(OfflineDataError, match="BTC benchmark"):
            await prepare()
        return
    settings, timestamps, _, btc_prices = await prepare()
    assert settings["__meta__"]["btc_source_exchange"] == ("binanceusdm" if fallback_available else None)
    assert settings["ETH"]["external_source_window"]["actual_start_ms"] == START
    assert int(timestamps[0]) == START
    if fallback_available:
        np.testing.assert_array_equal(btc_prices, np.full(len(timestamps), 40_000.0))
    else:
        assert np.isnan(btc_prices).all()
    assert "BTC/USD candidate bybit does not cover requested range" in caplog.text
