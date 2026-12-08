"""Every preparation consumer preserves an unavailable dataset reference as null."""

import json
import socket
from copy import deepcopy

import numpy as np
import pytest

import backtest
import ohlcv_download
import optimize
import repro_harness
from tools import iterative_backtester as iterative
from optimization.evaluation_payload import build_evaluation_payload


@pytest.mark.asyncio
@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("consumer", ["download", "iterative", "repro_backtest", "repro_optimizer"])
async def test_preparation_consumers_keep_missing_cache_reference(tmp_path, monkeypatch, combined, consumer):
    """Single and combined paths cannot invent a 'None' directory or alter prepared inputs."""
    monkeypatch.chdir(tmp_path)

    def denied(*_args, **_kwargs):
        """Fail immediately on any attempted exchange or DNS access."""
        pytest.fail("cache-contract regression attempted network access")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)
    exchanges = ["binance", "bybit"] if combined else ["binance"]
    expected = "combined" if combined else "binance"
    candles = np.ones((3, 1, 4))
    missing = np.full(3, np.nan)
    timestamps = np.arange(3, dtype=np.int64) * 60000
    config = {"backtest": {"exchanges": exchanges, "coins": {}, "cache_dir": {}},
              "optimize": {}, "live": {}}
    calls = []

    async def noop(*_args, **_kwargs):
        """Skip unrelated market-list expansion for these isolated array consumers."""

    async def prepared(_config, exchange, **_kwargs):
        """Return valid fresh USD data without a matching persisted dataset."""
        calls.append(exchange)
        return ["BTC"], candles, {"BTC": {"exchange": "binance"}}, "", None, missing, timestamps

    def replay(hlcvs, mss, cfg, exchange, btc, ts, **_kwargs):
        """Assert the persisted null and the arrays at the actual backtest boundary."""
        assert cfg["backtest"]["cache_dir"][exchange] is None
        assert hlcvs is candles and btc is missing and ts is timestamps
        return [], np.ones((3, 3)), {}, {}

    monkeypatch.setattr(ohlcv_download, "format_approved_ignored_coins", noop)
    monkeypatch.setattr(repro_harness, "format_approved_ignored_coins", noop)
    monkeypatch.setattr(repro_harness, "extract_suite_config", lambda *_: {"enabled": False})
    monkeypatch.setattr(backtest, "prepare_hlcvs_mss", prepared)
    monkeypatch.setattr(backtest, "run_backtest", replay)
    monkeypatch.setattr(ohlcv_download, "prepare_hlcvs_mss", prepared)
    monkeypatch.setattr(iterative, "prepare_hlcvs_mss", prepared)

    if consumer == "download":
        report = await ohlcv_download.warm_ohlcv_caches(config)
        assert report["cache_dirs"] == {expected: None}
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps(report))
        assert json.loads(manifest.read_text())["cache_dirs"][expected] is None
        assert config["backtest"]["cache_dir"][expected] is None
    elif consumer == "iterative":
        session = object.__new__(iterative.IterativeBacktestSession)
        session.combine_ohlcvs = combined
        session.backtest_exchanges = exchanges
        datasets = await session._prepare_datasets(config)
        assert config["backtest"]["cache_dir"][expected] is None
        assert datasets[expected].cache_dir is None
        assert datasets[expected].hlcvs is candles
        assert datasets[expected].btc_usd_prices is missing
    elif consumer == "repro_backtest":
        result = await repro_harness.run_backtest_replay(config)
        assert result["selected_coins"] == {expected: ["BTC"]}
    else:
        class Evaluator:
            """Inspect registration without launching optimization or shared-memory workers."""

            def __init__(self, **kwargs):
                """Allow either an empty cache mapping or actual null values, never a fabricated path."""
                assert all(value is None for value in kwargs["config"]["backtest"]["cache_dir"].values())
                self.bounds, self.sig_digits = [], []
                self.shared_hlcvs_np, self.shared_btc_np = {}, {}

            def evaluate(self, individual, overrides):
                """Require original arrays and return the current evaluator protocol."""
                assert self.shared_hlcvs_np[expected] is candles
                assert self.shared_btc_np[expected] is missing
                return build_evaluation_payload([0.0], 0.0, {"definition_version": 2, "stats": {}}, individual)

        monkeypatch.setattr(optimize, "Evaluator", Evaluator)
        monkeypatch.setattr(optimize, "config_to_individual", lambda *_: [])
        monkeypatch.setattr(optimize, "_maybe_aggregate_backtest_data", lambda a, t, b, *_: (a, t, b))
        result = await repro_harness.run_optimizer_replay(deepcopy(config))
        assert result["selected_coins"] == {expected: ["BTC"]}
    assert calls == [expected]
