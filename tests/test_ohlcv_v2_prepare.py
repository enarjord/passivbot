import importlib
import asyncio
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from candlestick_manager import CANDLE_DTYPE, OhlcvFetchError, OhlcvTerminalEmptyPage
from hlcv_preparation import (
    HLCVManager,
    SourceHistoryUnavailable,
    V2FetchResult,
    _dense_hlcv_frame_from_sparse_v2_range,
    _fetch_coin_range_into_v2_store,
    _resolve_v2_store_range,
    prepare_hlcvs,
    prepare_hlcvs_internal,
    try_prepare_hlcvs_v2_local,
)
from ohlcv_catalog import OhlcvCatalog
from ohlcv_legacy_import import import_legacy_range_into_store, resolve_legacy_symbol_dir
from ohlcv_store import OhlcvStore, month_end_ts, month_start_ts


LEGACY_DTYPE = np.dtype(
    [
        ("ts", "int64"),
        ("o", "float32"),
        ("h", "float32"),
        ("l", "float32"),
        ("c", "float32"),
        ("bv", "float32"),
    ]
)


def _write_day(root, exchange, symbol, day, rows):
    symbol_dir = resolve_legacy_symbol_dir(root, exchange, "1m", symbol)
    symbol_dir.mkdir(parents=True, exist_ok=True)
    np.save(symbol_dir / f"{day}.npy", np.array(rows, dtype=LEGACY_DTYPE))


def _minimal_bot_config(approved_coins):
    return {
        "portfolio": {"strategy_kind": "trailing_martingale", "warmup": {"activation_span_fraction": 0.0, "max_minutes": None}}, "global": {"universe": {}},
        "long": {
            "enabled": True,
            "risk": {"max_positions": 1, "total_wallet_exposure_limit_ratio": 1.0},
            "universe": {"minimum_coin_age_days": 0.0, "approved_coins": approved_coins["long"], "ignored_coins": []},
        },
        "short": {
            "enabled": False,
            "risk": {"max_positions": 0, "total_wallet_exposure_limit_ratio": 0.0},
            "universe": {"minimum_coin_age_days": 0.0, "approved_coins": approved_coins["short"], "ignored_coins": []},
        },
    }



def _bind_listing_metadata(manager_type, exchange, symbol, boundary):
    """Synthetic independently published launch metadata, separate from candles."""
    native_id = symbol.split("/")[0] + "USDT"
    field = "onboardDate" if exchange == "binance" else "launchTime"
    manager_type.exchange = exchange
    manager_type.markets = {symbol: {"id": native_id, "symbol": symbol,
        "info": {"symbol": native_id, field: str(boundary)}}}
    manager_type.get_symbol = lambda self, coin: symbol

@pytest.mark.asyncio
async def test_fetch_coin_range_into_v2_store_preserves_intraday_end(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4) + 24 * 24 * 60 * 60_000 + 60_000
    end_ts = start_ts + 2 * 60_000
    seen_ranges = []

    class FakeOhlcvManager:
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)
            seen_ranges.append((self.start_ts, self.end_ts))

        async def get_ohlcvs(self, coin):
            timestamps = np.array(
                [self.start_ts + i * 60_000 for i in range(3)],
                dtype=np.int64,
            )
            return pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "high": np.array([101.0, 102.0, 103.0], dtype=np.float32),
                    "low": np.array([99.0, 100.0, 101.0], dtype=np.float32),
                    "close": np.array([100.0, 101.0, 102.0], dtype=np.float32),
                    "volume": np.array([10.0, 11.0, 12.0], dtype=np.float32),
                }
            )

    ok = await _fetch_coin_range_into_v2_store(
        om=FakeOhlcvManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert ok
    assert seen_ranges == [(start_ts, end_ts)]
    rng = store.read_range("binance", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert rng.valid.all()
    np.testing.assert_array_equal(rng.timestamps, np.array([start_ts, start_ts + 60_000, end_ts]))


@pytest.mark.asyncio
async def test_fetch_coin_range_into_v2_store_prefers_v2_fetcher(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 60_000
    calls = []

    class FakeOhlcvManager:
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            calls.append((coin, int(start_ts), int(end_ts)))
            return pd.DataFrame(
                {
                    "timestamp": np.array([start_ts, end_ts], dtype=np.int64),
                    "high": np.array([101.0, 102.0], dtype=np.float32),
                    "low": np.array([99.0, 100.0], dtype=np.float32),
                    "close": np.array([100.0, 101.0], dtype=np.float32),
                    "volume": np.array([10.0, 11.0], dtype=np.float32),
                }
            )

        async def get_ohlcvs(self, coin):
            raise AssertionError("v2 fetch must not use legacy-persisting get_ohlcvs")

    ok = await _fetch_coin_range_into_v2_store(
        om=FakeOhlcvManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert ok
    assert calls == [("ETH", start_ts, end_ts)]
    rng = store.read_range("binance", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert rng.valid.all()


@pytest.mark.asyncio
async def test_fetch_coin_range_into_v2_store_accepts_sparse_within_tolerance(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 2 * 60_000

    class FakeOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 1.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            return pd.DataFrame(
                {
                    "timestamp": np.array([start_ts, end_ts], dtype=np.int64),
                    "high": np.array([101.0, 103.0], dtype=np.float32),
                    "low": np.array([99.0, 101.0], dtype=np.float32),
                    "close": np.array([100.0, 102.0], dtype=np.float32),
                    "volume": np.array([10.0, 12.0], dtype=np.float32),
                }
            )

    manager = FakeOhlcvManager()
    ok = await _fetch_coin_range_into_v2_store(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert ok
    attempts = catalog.list_fetch_attempts("binance", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert attempts[0].outcome == "sparse_ok"
    rng = store.read_range("binance", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    np.testing.assert_array_equal(rng.valid, np.array([True, False, True]))

    resolved = await _resolve_v2_store_range(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
        allow_remote_fetch=False,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )
    assert resolved is not None
    np.testing.assert_array_equal(resolved.valid, np.array([True, False, True]))


@pytest.mark.asyncio
async def test_fetch_preserves_sparse_edge_but_tolerance_does_not_prove_listing(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 2 * 60_000

    class FakeOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 2.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            return pd.DataFrame(
                {
                    "timestamp": np.array([start_ts + 60_000, end_ts], dtype=np.int64),
                    "high": np.array([102.0, 103.0], dtype=np.float32),
                    "low": np.array([100.0, 101.0], dtype=np.float32),
                    "close": np.array([101.0, 102.0], dtype=np.float32),
                    "volume": np.array([11.0, 12.0], dtype=np.float32),
                }
            )

    manager = FakeOhlcvManager()
    ok = await _fetch_coin_range_into_v2_store(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert ok
    attempts = catalog.list_fetch_attempts("binance", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert attempts[0].outcome == "sparse_ok"
    assert "missing_bars=1" in attempts[0].note
    rng = store.read_range("binance", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    np.testing.assert_array_equal(rng.valid, np.array([False, True, True]))

    resolved = await _resolve_v2_store_range(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
        allow_remote_fetch=False,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )
    assert resolved is None  # internal-gap tolerance cannot verify a leading boundary


@pytest.mark.asyncio
async def test_fetch_coin_range_short_tail_requires_corroboration(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 5 * 60_000

    class FakeOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            return pd.DataFrame(
                {
                    "timestamp": np.array([start_ts, start_ts + 60_000], dtype=np.int64),
                    "high": np.array([101.0, 102.0], dtype=np.float32),
                    "low": np.array([99.0, 100.0], dtype=np.float32),
                    "close": np.array([100.0, 101.0], dtype=np.float32),
                    "volume": np.array([10.0, 11.0], dtype=np.float32),
                }
            )

    manager = FakeOhlcvManager()
    first = await _fetch_coin_range_into_v2_store(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert not first.ok
    assert first.reason == "trailing_unavailable_unconfirmed"
    attempts = catalog.list_fetch_attempts("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert attempts[-1].outcome == "trailing_unavailable_unconfirmed"
    assert "short_tail_return" in (attempts[-1].note or "")
    assert catalog.get_gaps("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts) == []

    second = await _fetch_coin_range_into_v2_store(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert second.ok
    assert second.reason == "trailing_unavailable"
    attempts = catalog.list_fetch_attempts("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert attempts[-1].outcome == "trailing_unavailable"
    assert "confirmed_short_tail_return" in (attempts[-1].note or "")
    gaps = catalog.get_gaps("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert [(gap.start_ts, gap.end_ts, gap.reason) for gap in gaps] == [
        (start_ts + 2 * 60_000, end_ts, "trailing_unavailable")
    ]
    assert "short_tail_return" in (gaps[-1].note or "")

    resolved = await _resolve_v2_store_range(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
        allow_remote_fetch=False,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )
    assert resolved is not None
    np.testing.assert_array_equal(
        resolved.valid,
        np.array([True, True, False, False, False, False]),
    )


@pytest.mark.asyncio
async def test_fetch_coin_range_mixed_sparse_tail_requires_trailing_corroboration(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 8 * 60_000

    class FakeOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            ts = np.array(
                [start_ts + 60_000, start_ts + 3 * 60_000, start_ts + 4 * 60_000],
                dtype=np.int64,
            )
            return pd.DataFrame(
                {
                    "timestamp": ts,
                    "high": np.array([101.0, 103.0, 104.0], dtype=np.float32),
                    "low": np.array([99.0, 101.0, 102.0], dtype=np.float32),
                    "close": np.array([100.0, 102.0, 103.0], dtype=np.float32),
                    "volume": np.array([10.0, 12.0, 13.0], dtype=np.float32),
                }
            )

    manager = FakeOhlcvManager()
    first = await _fetch_coin_range_into_v2_store(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert first.ok
    assert first.reason == "leading_unavailable"
    attempts = catalog.list_fetch_attempts("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert attempts[-1].outcome == "leading_unavailable"
    assert "unconfirmed_short_tail_return" in (attempts[-1].note or "")
    gaps = catalog.get_gaps("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert [gap.reason for gap in gaps] == ["leading_unavailable", "internal_gap"]

    second = await _fetch_coin_range_into_v2_store(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert second.ok
    attempts = catalog.list_fetch_attempts("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert "confirmed_short_tail_return" in (attempts[-1].note or "")
    gaps = catalog.get_gaps("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert [(gap.start_ts, gap.end_ts, gap.reason) for gap in gaps] == [
        (start_ts, start_ts, "leading_unavailable"),
        (start_ts + 2 * 60_000, start_ts + 2 * 60_000, "internal_gap"),
        (start_ts + 5 * 60_000, end_ts, "trailing_unavailable"),
    ]
    assert "short_tail_return" in (gaps[-1].note or "")


@pytest.mark.asyncio
async def test_resolve_v2_store_range_retries_mixed_sparse_tail_before_partial(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 8 * 60_000

    class FakeOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None
        fetch_calls = 0

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            self.fetch_calls += 1
            ts = np.array(
                [start_ts + 60_000, start_ts + 3 * 60_000, start_ts + 4 * 60_000],
                dtype=np.int64,
            )
            return pd.DataFrame(
                {
                    "timestamp": ts,
                    "high": np.array([101.0, 103.0, 104.0], dtype=np.float32),
                    "low": np.array([99.0, 101.0, 102.0], dtype=np.float32),
                    "close": np.array([100.0, 102.0, 103.0], dtype=np.float32),
                    "volume": np.array([10.0, 12.0, 13.0], dtype=np.float32),
                }
            )

    manager = FakeOhlcvManager()
    rng = await _resolve_v2_store_range(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
        allow_remote_fetch=True,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )

    assert manager.fetch_calls == 2
    assert rng is None  # the missing prefix remains unverified after tail retry
    attempts = catalog.list_fetch_attempts("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert "unconfirmed_short_tail_return" in (attempts[-2].note or "")
    assert "confirmed_short_tail_return" in (attempts[-1].note or "")
    gaps = catalog.get_gaps("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert [(gap.start_ts, gap.end_ts, gap.reason) for gap in gaps] == [
        (start_ts, start_ts, "leading_unavailable"),
        (start_ts + 2 * 60_000, start_ts + 2 * 60_000, "internal_gap"),
        (start_ts + 5 * 60_000, end_ts, "trailing_unavailable"),
    ]


@pytest.mark.asyncio
async def test_resolve_v2_store_range_retries_pure_tail_before_partial(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 8 * 60_000
    symbol = "ETH/USDT:USDT"
    store.write_rows(
        "bybit",
        "1m",
        symbol,
        np.array([start_ts, start_ts + 60_000], dtype=np.int64),
        np.array(
            [
                [101.0, 99.0, 100.0, 10.0],
                [102.0, 100.0, 101.0, 11.0],
            ],
            dtype=np.float32,
        ),
    )

    class FakeOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None
        fetch_calls = 0

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            self.fetch_calls += 1
            ts = np.array([start_ts, start_ts + 60_000], dtype=np.int64)
            return pd.DataFrame(
                {
                    "timestamp": ts,
                    "high": np.array([103.0, 104.0], dtype=np.float32),
                    "low": np.array([101.0, 102.0], dtype=np.float32),
                    "close": np.array([102.0, 103.0], dtype=np.float32),
                    "volume": np.array([12.0, 13.0], dtype=np.float32),
                }
            )

    manager = FakeOhlcvManager()
    rng = await _resolve_v2_store_range(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="ETH",
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
        allow_remote_fetch=True,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )

    assert manager.fetch_calls == 2
    assert rng is not None
    np.testing.assert_array_equal(
        rng.timestamps,
        np.array(
            [start_ts + i * 60_000 for i in range(9)],
            dtype=np.int64,
        ),
    )
    np.testing.assert_array_equal(
        rng.valid,
        np.array([True, True, True, False, False, False, False, False, False]),
    )
    attempts = catalog.list_fetch_attempts("bybit", "1m", symbol, start_ts, end_ts)
    assert attempts[-2].outcome == "trailing_unavailable_unconfirmed"
    assert "short_tail_return" in (attempts[-2].note or "")
    assert attempts[-1].outcome == "trailing_unavailable"
    assert "confirmed_short_tail_return" in (attempts[-1].note or "")
    gaps = catalog.get_gaps("bybit", "1m", symbol, start_ts, end_ts)
    assert [(gap.start_ts, gap.end_ts, gap.reason) for gap in gaps] == [
        (start_ts + 3 * 60_000, end_ts, "trailing_unavailable"),
    ]


@pytest.mark.asyncio
async def test_fetch_coin_range_terminal_empty_tail_requires_corroboration(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 5 * 60_000
    terminal_start_ts = start_ts + 2 * 60_000
    partial_rows = np.array(
        [
            (start_ts, 100.0, 101.0, 99.0, 100.0, 10.0),
            (start_ts + 60_000, 101.0, 102.0, 100.0, 101.0, 11.0),
        ],
        dtype=CANDLE_DTYPE,
    )

    class TerminalEmptyOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            raise OhlcvTerminalEmptyPage(
                "ccxt OHLCV pagination returned an empty page before reaching the requested end",
                partial_rows=partial_rows,
                terminal_start_ts=terminal_start_ts,
                requested_end_ts=end_ts + 60_000,
                pages=1,
            )

    manager = TerminalEmptyOhlcvManager()

    first = await _fetch_coin_range_into_v2_store(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert not first.ok
    assert first.reason == "terminal_empty_unconfirmed"
    attempts = catalog.list_fetch_attempts("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert attempts[-1].outcome == "terminal_empty_page"
    assert "boundary=" in (attempts[-1].note or "")
    assert catalog.get_gaps("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts) == []

    second = await _fetch_coin_range_into_v2_store(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert second.ok
    assert second.reason == "trailing_unavailable"
    attempts = catalog.list_fetch_attempts("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert attempts[-1].outcome == "trailing_unavailable"
    assert "confirmed_terminal_empty_page" in (attempts[-1].note or "")
    gaps = catalog.get_gaps("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert [(gap.start_ts, gap.end_ts, gap.reason) for gap in gaps] == [
        (terminal_start_ts, end_ts, "trailing_unavailable")
    ]
    assert "terminal_empty_page" in (gaps[-1].note or "")

    resolved = await _resolve_v2_store_range(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
        allow_remote_fetch=False,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )
    assert resolved is not None
    np.testing.assert_array_equal(
        resolved.valid,
        np.array([True, True, False, False, False, False]),
    )


@pytest.mark.asyncio
async def test_fetch_coin_range_into_v2_store_does_not_persist_gaps_on_fetch_failure(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 5 * 60_000

    class FailingOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            raise OhlcvFetchError("ccxt OHLCV fetch exhausted retries")

    with pytest.raises(OhlcvFetchError):
        await _fetch_coin_range_into_v2_store(
            om=FailingOhlcvManager(),
            catalog=catalog,
            store=store,
            exchange="bybit",
            coin="ETH",
            symbol="ETH/USDT:USDT",
            start_ts=start_ts,
            end_ts=end_ts,
        )

    attempts = catalog.list_fetch_attempts("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert attempts[-1].outcome == "exception"
    assert "OhlcvFetchError" in attempts[-1].note
    assert catalog.get_gaps("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts) == []


@pytest.mark.asyncio
async def test_fetch_retains_leading_unavailable_rows_without_qualifying_the_prefix(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 5 * 60_000

    class FakeOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            return pd.DataFrame(
                {
                    "timestamp": np.array([start_ts + 3 * 60_000, end_ts], dtype=np.int64),
                    "high": np.array([104.0, 106.0], dtype=np.float32),
                    "low": np.array([102.0, 104.0], dtype=np.float32),
                    "close": np.array([103.0, 105.0], dtype=np.float32),
                    "volume": np.array([13.0, 15.0], dtype=np.float32),
                }
            )

    manager = FakeOhlcvManager()
    result = await _fetch_coin_range_into_v2_store(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bitget",
        coin="BTC",
        symbol="BTC/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert result.ok
    assert result.reason == "leading_unavailable"
    attempts = catalog.list_fetch_attempts("bitget", "1m", "BTC/USDT:USDT", start_ts, end_ts)
    assert attempts[-1].outcome == "leading_unavailable"
    gaps = catalog.get_gaps("bitget", "1m", "BTC/USDT:USDT", start_ts, end_ts)
    assert [(gap.start_ts, gap.end_ts, gap.reason) for gap in gaps] == [
        (start_ts, start_ts + 2 * 60_000, "leading_unavailable"),
        (start_ts + 4 * 60_000, start_ts + 4 * 60_000, "internal_gap"),
    ]

    resolved = await _resolve_v2_store_range(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bitget",
        coin="BTC",
        symbol="BTC/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
        allow_remote_fetch=True,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )
    assert resolved is None


def test_dense_hlcv_frame_from_sparse_v2_range_preserves_invalid_rows():
    start_ts = month_start_ts(2026, 4)
    rng = SimpleNamespace(
        timestamps=np.array([start_ts, start_ts + 60_000], dtype=np.int64),
        values=np.array(
            [[np.nan, np.nan, np.nan, np.nan], [102.0, 100.0, 101.0, 11.0]],
            dtype=np.float32,
        ),
        valid=np.array([False, True]),
    )

    df, gap_count = _dense_hlcv_frame_from_sparse_v2_range(rng)

    assert gap_count == 1
    assert df["valid"].tolist() == [False, True]
    assert np.isnan(df.loc[0, "high"])
    assert np.isnan(df.loc[0, "volume"])
    assert float(df.loc[1, "close"]) == 101.0


@pytest.mark.asyncio
async def test_fetch_coin_range_into_v2_store_normalizes_real_pagination_overlap(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 3 * 60_000

    class FakeOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 1.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            return pd.DataFrame(
                {
                    "timestamp": np.array(
                        [
                            start_ts - 60_000,
                            start_ts + 60_000,
                            start_ts,
                            start_ts + 60_000,
                            end_ts,
                            end_ts + 60_000,
                        ],
                        dtype=np.int64,
                    ),
                    "high": np.array([90.0, 102.0, 101.0, 102.0, 104.0, 999.0]),
                    "low": np.array([89.0, 100.0, 99.0, 100.0, 102.0, 998.0]),
                    "close": np.array([89.5, 101.0, 100.0, 101.0, 103.0, 998.5]),
                    "volume": np.array([9.0, 11.0, 10.0, 11.0, 13.0, 99.0]),
                }
            )

    ok = await _fetch_coin_range_into_v2_store(
        om=FakeOhlcvManager(),
        catalog=catalog,
        store=store,
        exchange="bitget",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert ok
    attempts = catalog.list_fetch_attempts("bitget", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert attempts[0].outcome == "sparse_ok"
    assert "normalized_duplicates=1" in attempts[0].note
    assert "clipped_rows=2" in attempts[0].note

    rng = store.read_range("bitget", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    np.testing.assert_array_equal(rng.valid, np.array([True, True, False, True]))
    assert float(rng.values[1, 0]) == 102.0


@pytest.mark.asyncio
async def test_fetch_coin_range_into_v2_store_rejects_conflicting_pagination_duplicates(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 2 * 60_000

    class FakeOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 1.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            return pd.DataFrame(
                {
                    "timestamp": np.array(
                        [start_ts, start_ts + 60_000, start_ts + 60_000, end_ts],
                        dtype=np.int64,
                    ),
                    "high": np.array([101.0, 102.0, 202.0, 103.0]),
                    "low": np.array([99.0, 100.0, 200.0, 101.0]),
                    "close": np.array([100.0, 101.0, 201.0, 102.0]),
                    "volume": np.array([10.0, 11.0, 21.0, 12.0]),
                }
            )

    result = await _fetch_coin_range_into_v2_store(
        om=FakeOhlcvManager(),
        catalog=catalog,
        store=store,
        exchange="bitget",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    assert not result
    assert result.reason == "conflicting_duplicate_timestamps"
    attempts = catalog.list_fetch_attempts("bitget", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert attempts[0].outcome == "gaps"
    assert "conflicting_duplicate_timestamps" in attempts[0].note
    rng = store.read_range("bitget", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert not rng.valid.any()


@pytest.mark.asyncio
async def test_resolve_v2_store_range_uses_explicitly_imported_partial_legacy(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    legacy_root = tmp_path / "caches" / "ohlcv"
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "ETH/USDT:USDT"
    start = month_start_ts(2026, 4) + 1438 * 60_000
    timestamps = np.array([start + i * 60_000 for i in range(3)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 104.0, dtype=np.float32),
            np.arange(99.0, 102.0, dtype=np.float32),
            np.arange(100.0, 103.0, dtype=np.float32),
            np.arange(10.0, 13.0, dtype=np.float32),
        ]
    )

    # Import the historical middle minute explicitly before ordinary preparation.
    # The second UTC day is absent from the source; current valid rows survive.
    store.write_rows("binance", "1m", symbol, timestamps[[0, 2]], values[[0, 2]])
    _write_day(
        legacy_root,
        "binance",
        symbol,
        "2026-04-01",
        [(int(timestamps[1]), 0.0, 203.0, 201.0, 202.0, 22.0)],
    )

    assert import_legacy_range_into_store(
        store=store, legacy_root=legacy_root, exchange="binance", timeframe="1m",
        symbol=symbol, start_ts=int(timestamps[0]), end_ts=int(timestamps[-1]),
    ) == 1

    async def fail_remote_fetch(*args, **kwargs):
        raise AssertionError("explicitly imported local data must prevent remote fetch")

    monkeypatch.setattr("hlcv_preparation._fetch_coin_range_into_v2_store", fail_remote_fetch)

    rng = await _resolve_v2_store_range(
        om=object(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol=symbol,
        start_ts=int(timestamps[0]),
        end_ts=int(timestamps[-1]),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert rng is not None
    assert rng.valid.all()
    np.testing.assert_array_equal(rng.timestamps, timestamps)
    assert float(rng.values[1, 2]) == 202.0
    attempts = catalog.list_fetch_attempts("binance", "1m", symbol, int(timestamps[0]), int(timestamps[-1]))
    assert attempts == []


@pytest.mark.asyncio
async def test_resolve_v2_store_range_fetches_invalid_windows_with_context(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "ETH/USDT:USDT"
    start = month_start_ts(2026, 4)
    timestamps = np.array([start + i * 60_000 for i in range(3)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 104.0, dtype=np.float32),
            np.arange(99.0, 102.0, dtype=np.float32),
            np.arange(100.0, 103.0, dtype=np.float32),
            np.arange(10.0, 13.0, dtype=np.float32),
        ]
    )
    store.write_rows("binance", "1m", symbol, timestamps[[0, 2]], values[[0, 2]])
    calls = []

    async def fake_remote_fetch(**kwargs):
        calls.append((kwargs["start_ts"], kwargs["end_ts"]))
        assert kwargs["start_ts"] == int(timestamps[0])
        assert kwargs["end_ts"] == int(timestamps[-1])
        kwargs["store"].write_rows(
            kwargs["exchange"],
            "1m",
            kwargs["symbol"],
            timestamps[[1]],
            values[[1]],
        )
        return True

    monkeypatch.setattr("hlcv_preparation._fetch_coin_range_into_v2_store", fake_remote_fetch)

    class StrictGapManager:
        gap_tolerance_ohlcvs_minutes = 0.0

    rng = await _resolve_v2_store_range(
        om=StrictGapManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol=symbol,
        start_ts=int(timestamps[0]),
        end_ts=int(timestamps[-1]),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert calls == [(int(timestamps[0]), int(timestamps[-1]))]
    assert rng is not None
    assert rng.valid.all()
    np.testing.assert_array_equal(rng.timestamps, timestamps)


@pytest.mark.asyncio
async def test_resolve_v2_store_range_ignores_persistent_gap_after_local_repair(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "ETH/USDT:USDT"
    start = month_start_ts(2026, 4)
    timestamps = np.array([start + i * 60_000 for i in range(4)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 105.0, dtype=np.float32),
            np.arange(99.0, 103.0, dtype=np.float32),
            np.arange(100.0, 104.0, dtype=np.float32),
            np.arange(10.0, 14.0, dtype=np.float32),
        ]
    )
    store.write_rows("binance", "1m", symbol, timestamps[[0, 1, 3]], values[[0, 1, 3]])
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(timestamps[0]),
        end_ts=int(timestamps[0]),
        reason="stale_repaired_gap",
        persistent=True,
    )
    calls = []

    async def fake_remote_fetch(**kwargs):
        calls.append((kwargs["start_ts"], kwargs["end_ts"]))
        assert kwargs["end_ts"] == int(timestamps[-1])
        kwargs["store"].write_rows(
            kwargs["exchange"],
            "1m",
            kwargs["symbol"],
            timestamps[[2]],
            values[[2]],
        )
        return True

    monkeypatch.setattr("hlcv_preparation._fetch_coin_range_into_v2_store", fake_remote_fetch)

    class StrictGapManager:
        gap_tolerance_ohlcvs_minutes = 0.0

    rng = await _resolve_v2_store_range(
        om=StrictGapManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol=symbol,
        start_ts=int(timestamps[0]),
        end_ts=int(timestamps[-1]),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert calls == [(int(timestamps[1]), int(timestamps[-1]))]
    assert rng is not None
    assert rng.valid.all()


@pytest.mark.asyncio
async def test_resolve_v2_store_range_keeps_verified_internal_gap_after_retry(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "ETH/USDT:USDT"
    start = month_start_ts(2026, 4)
    timestamps = np.array([start + i * 60_000 for i in range(3)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 104.0, dtype=np.float32),
            np.arange(99.0, 102.0, dtype=np.float32),
            np.arange(100.0, 103.0, dtype=np.float32),
            np.arange(10.0, 13.0, dtype=np.float32),
        ]
    )
    store.write_rows("binance", "1m", symbol, timestamps[[0, 2]], values[[0, 2]])
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(timestamps[1]),
        end_ts=int(timestamps[1]),
        reason="no_archive",
        persistent=True,
    )

    calls = []

    async def remote_fetch_miss(*args, **kwargs):
        calls.append((kwargs["start_ts"], kwargs["end_ts"]))
        return False

    monkeypatch.setattr("hlcv_preparation._fetch_coin_range_into_v2_store", remote_fetch_miss)

    rng = await _resolve_v2_store_range(
        om=object(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol=symbol,
        start_ts=int(timestamps[0]),
        end_ts=int(timestamps[-1]),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert rng is not None
    np.testing.assert_array_equal(rng.valid, np.array([True, False, True]))
    assert calls == []


@pytest.mark.asyncio
async def test_resolve_v2_store_range_retries_persistent_gap_when_due(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "ETH/USDT:USDT"
    start = month_start_ts(2026, 4)
    timestamps = np.array([start + i * 60_000 for i in range(3)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 104.0, dtype=np.float32),
            np.arange(99.0, 102.0, dtype=np.float32),
            np.arange(100.0, 103.0, dtype=np.float32),
            np.arange(10.0, 13.0, dtype=np.float32),
        ]
    )
    store.write_rows("binance", "1m", symbol, timestamps[[0, 2]], values[[0, 2]])
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(timestamps[1]),
        end_ts=int(timestamps[1]),
        reason="no_archive",
        persistent=True,
        last_attempt_at=0,
        next_retry_at=0,
    )

    calls = []

    async def remote_fetch_fill(*args, **kwargs):
        calls.append((kwargs["start_ts"], kwargs["end_ts"]))
        kwargs["store"].write_rows(
            kwargs["exchange"],
            "1m",
            kwargs["symbol"],
            timestamps[[1]],
            values[[1]],
        )
        return True

    monkeypatch.setattr("hlcv_preparation._fetch_coin_range_into_v2_store", remote_fetch_fill)

    rng = await _resolve_v2_store_range(
        om=object(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol=symbol,
        start_ts=int(timestamps[0]),
        end_ts=int(timestamps[-1]),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert calls == [(int(timestamps[0]), int(timestamps[-1]))]
    assert rng is not None
    assert rng.valid.all()


@pytest.mark.asyncio
async def test_resolve_v2_store_range_excludes_large_internal_gap_from_partial_window(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "ETH/USDT:USDT"
    start = month_start_ts(2026, 4)
    timestamps = np.array([start + i * 60_000 for i in range(11)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 112.0, dtype=np.float32),
            np.arange(99.0, 110.0, dtype=np.float32),
            np.arange(100.0, 111.0, dtype=np.float32),
            np.arange(10.0, 21.0, dtype=np.float32),
        ]
    )
    store.write_rows("binance", "1m", symbol, timestamps[[0, 10]], values[[0, 10]])
    calls = []

    async def remote_fetch_miss(*args, **kwargs):
        calls.append((kwargs["start_ts"], kwargs["end_ts"]))
        return False

    monkeypatch.setattr("hlcv_preparation._fetch_coin_range_into_v2_store", remote_fetch_miss)

    class StrictGapManager:
        gap_tolerance_ohlcvs_minutes = 0.0

    rng = await _resolve_v2_store_range(
        om=StrictGapManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol=symbol,
        start_ts=int(timestamps[0]),
        end_ts=int(timestamps[-1]),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert calls == [(int(timestamps[0]), int(timestamps[-1]))]
    assert rng is not None
    np.testing.assert_array_equal(rng.timestamps, np.array([timestamps[0]]))
    np.testing.assert_array_equal(rng.valid, np.array([True]))


@pytest.mark.asyncio
async def test_resolve_v2_store_range_repairs_stale_pre_inception_gap(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "CC/USDT:USDT"
    start = month_start_ts(2026, 4)
    timestamps = np.array([start + i * 60_000 for i in range(5)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 106.0, dtype=np.float32),
            np.arange(99.0, 104.0, dtype=np.float32),
            np.arange(100.0, 105.0, dtype=np.float32),
            np.arange(10.0, 15.0, dtype=np.float32),
        ]
    )
    store.write_rows("binance", "1m", symbol, timestamps[[3, 4]], values[[3, 4]])
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(timestamps[0]),
        end_ts=int(timestamps[2]),
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=0,
        note="untrusted_pre_inception_fixture",
    )

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(timestamps[0] - 30 * 24 * 60 * 60_000) for coin in coins}

    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)

    calls = []

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None

        def load_first_timestamp(self, coin):
            return int(timestamps[0] - 30 * 24 * 60 * 60_000)

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            calls.append((int(start_ts), int(end_ts)))
            idx = (timestamps >= int(start_ts)) & (timestamps <= int(end_ts))
            return pd.DataFrame(
                {
                    "timestamp": timestamps[idx],
                    "high": values[idx, 0],
                    "low": values[idx, 1],
                    "close": values[idx, 2],
                    "volume": values[idx, 3],
                }
            )

    rng = await _resolve_v2_store_range(
        om=FakeManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="CC",
        symbol=symbol,
        start_ts=int(timestamps[0]),
        end_ts=int(timestamps[-1]),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert calls == [(int(timestamps[0]), int(timestamps[3]))]
    assert rng is not None
    assert rng.valid.all()
    np.testing.assert_array_equal(rng.timestamps, timestamps)
    repaired_gaps = catalog.get_persistent_gaps(
        "binance", "1m", symbol, int(timestamps[0]), int(timestamps[2])
    )
    assert repaired_gaps == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_reason", ["empty", "invalid_timestamp_values", "conflicting_duplicate_timestamps"])
async def test_resolve_v2_store_range_fails_loudly_on_unrepaired_stale_pre_inception_gap(
    monkeypatch, tmp_path, failure_reason
):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "CC/USDT:USDT"
    start = month_start_ts(2026, 4)
    timestamps = np.array([start + i * 60_000 for i in range(5)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 106.0, dtype=np.float32),
            np.arange(99.0, 104.0, dtype=np.float32),
            np.arange(100.0, 105.0, dtype=np.float32),
            np.arange(10.0, 15.0, dtype=np.float32),
        ]
    )
    store.write_rows("binance", "1m", symbol, timestamps[[3, 4]], values[[3, 4]])
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(timestamps[0]),
        end_ts=int(timestamps[2]),
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=0,
        note="untrusted_pre_inception_fixture",
    )

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(timestamps[0] - 30 * 24 * 60 * 60_000) for coin in coins}

    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None

        def load_first_timestamp(self, coin):
            return int(timestamps[0] - 30 * 24 * 60 * 60_000)

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            return pd.DataFrame(
                {
                    "timestamp": np.array([], dtype=np.int64),
                    "high": np.array([], dtype=np.float32),
                    "low": np.array([], dtype=np.float32),
                    "close": np.array([], dtype=np.float32),
                    "volume": np.array([], dtype=np.float32),
                }
            )

    if failure_reason != "empty":
        async def malformed_repair(**kwargs):
            return [V2FetchResult(False, failure_reason)]
        monkeypatch.setattr("hlcv_preparation._fetch_invalid_windows_into_v2_store_results", malformed_repair)

    with pytest.raises(ValueError) as exc_info:
        await _resolve_v2_store_range(
            om=FakeManager(),
            catalog=catalog,
            store=store,
            exchange="binance",
            coin="CC",
            symbol=symbol,
            start_ts=int(timestamps[0]),
            end_ts=int(timestamps[-1]),
            allow_remote_fetch=True,
            local_hit_log_label="v2 local hit",
            remote_fetch_log_label="v2 fetching missing range",
        )

    assert isinstance(exc_info.value, SourceHistoryUnavailable) is (failure_reason == "empty")
    message = str(exc_info.value)
    assert "strict v2 HLCV repair failed for stale pre-inception gap" in message
    assert "coin=CC" in message
    assert "requested=" in message
    assert "persistent_gaps=" in message
    assert "local_first_timestamp=" in message
    assert "recent_fetch_attempts=" in message
    remaining_gaps = catalog.get_persistent_gaps(
        "binance", "1m", symbol, int(timestamps[0]), int(timestamps[2])
    )
    assert len(remaining_gaps) == 1
    assert remaining_gaps[0].reason == "pre_inception"


@pytest.mark.asyncio
async def test_resolve_v2_store_range_keeps_unrepaired_stale_pre_inception_gap(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "CC/USDT:USDT"
    start = month_start_ts(2026, 4)
    timestamps = np.array([start + i * 60_000 for i in range(7)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 108.0, dtype=np.float32),
            np.arange(99.0, 106.0, dtype=np.float32),
            np.arange(100.0, 107.0, dtype=np.float32),
            np.arange(10.0, 17.0, dtype=np.float32),
        ]
    )
    store.write_rows("binance", "1m", symbol, timestamps[[0, 2, 4, 5, 6]], values[[0, 2, 4, 5, 6]])
    first_gap_start = int(timestamps[1])
    first_gap_end = int(timestamps[1])
    second_gap_start = int(timestamps[3])
    second_gap_end = int(timestamps[3])
    for gap_start, gap_end in (
        (first_gap_start, first_gap_end),
        (second_gap_start, second_gap_end),
    ):
        catalog.mark_gap(
            exchange="binance",
            timeframe="1m",
            symbol=symbol,
            start_ts=gap_start,
            end_ts=gap_end,
            reason="pre_inception",
            persistent=True,
            retry_count=3,
            last_attempt_at=0,
            next_retry_at=0,
            note="mirrored_from_candlestick_manager",
        )

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(timestamps[0] - 30 * 24 * 60 * 60_000) for coin in coins}

    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 1.0
        cm = None

        def load_first_timestamp(self, coin):
            return int(timestamps[0] - 30 * 24 * 60 * 60_000)

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            if int(start_ts) <= first_gap_start <= int(end_ts) and not (
                int(start_ts) <= second_gap_start <= int(end_ts)
            ):
                idx = np.array([1], dtype=np.int64)
                return pd.DataFrame(
                    {
                        "timestamp": timestamps[idx],
                        "high": values[idx, 0],
                        "low": values[idx, 1],
                        "close": values[idx, 2],
                        "volume": values[idx, 3],
                    }
                )
            return pd.DataFrame(
                {
                    "timestamp": np.array([], dtype=np.int64),
                    "high": np.array([], dtype=np.float32),
                    "low": np.array([], dtype=np.float32),
                    "close": np.array([], dtype=np.float32),
                    "volume": np.array([], dtype=np.float32),
                }
            )

    with pytest.raises(ValueError) as exc_info:
        await _resolve_v2_store_range(
            om=FakeManager(),
            catalog=catalog,
            store=store,
            exchange="binance",
            coin="CC",
            symbol=symbol,
            start_ts=int(timestamps[0]),
            end_ts=int(timestamps[-1]),
            allow_remote_fetch=True,
            local_hit_log_label="v2 local hit",
            remote_fetch_log_label="v2 fetching missing range",
        )

    assert isinstance(exc_info.value, SourceHistoryUnavailable)
    assert "strict v2 HLCV repair failed for stale pre-inception gap" in str(exc_info.value)
    first_remaining = catalog.get_persistent_gaps(
        "binance", "1m", symbol, first_gap_start, first_gap_end
    )
    second_remaining = catalog.get_persistent_gaps(
        "binance", "1m", symbol, second_gap_start, second_gap_end
    )
    assert first_remaining == []
    assert len(second_remaining) == 1
    assert second_remaining[0].reason == "pre_inception"
    rng = store.read_range("binance", "1m", symbol, int(timestamps[0]), int(timestamps[-1]))
    np.testing.assert_array_equal(
        rng.valid,
        np.array([True, True, True, False, True, True, True]),
    )


@pytest.mark.asyncio
async def test_resolve_v2_store_range_accepts_discovered_pre_inception_boundary(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "HYPE/USDT:USDT"
    start = month_start_ts(2026, 4)
    first = start + 630 * 60_000
    end = first + 9 * 60_000
    timestamps = np.array([first + i * 60_000 for i in range(10)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 111.0, dtype=np.float32),
            np.arange(99.0, 109.0, dtype=np.float32),
            np.arange(100.0, 110.0, dtype=np.float32),
            np.arange(10.0, 20.0, dtype=np.float32),
        ]
    )
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(start),
        end_ts=int(end),
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=0,
        note="mirrored_from_candlestick_manager",
    )

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(first) for coin in coins}

    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None

        def load_first_timestamp(self, coin):
            return int(start)

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            idx = (timestamps >= int(start_ts)) & (timestamps <= int(end_ts))
            return pd.DataFrame(
                {
                    "timestamp": timestamps[idx],
                    "high": values[idx, 0],
                    "low": values[idx, 1],
                    "close": values[idx, 2],
                    "volume": values[idx, 3],
                }
            )

    _bind_listing_metadata(FakeManager, "binance", symbol, first)

    rng = await _resolve_v2_store_range(
        om=FakeManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="HYPE",
        symbol=symbol,
        start_ts=int(start),
        end_ts=int(end),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert rng is not None
    np.testing.assert_array_equal(rng.timestamps, timestamps)
    assert rng.valid.all()
    attempts = catalog.list_fetch_attempts("binance", "1m", symbol, int(start), int(end))
    assert attempts[-1].outcome == "pre_inception_boundary"
    assert "edge_missing_bars=630,0" in attempts[-1].note
    prefix_gaps = catalog.get_persistent_gaps("binance", "1m", symbol, int(start), int(first - 60_000))
    assert len(prefix_gaps) == 1
    assert prefix_gaps[0].reason == "pre_inception"
    assert prefix_gaps[0].note == "corroborated_source_history_boundary_v2"
    repaired_gaps = catalog.get_persistent_gaps("binance", "1m", symbol, int(first), int(end))
    assert repaired_gaps == []


@pytest.mark.asyncio
async def test_discovered_pre_inception_boundary_replaces_overlapping_stale_gap(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "HYPE/USDT:USDT"
    requested_start = month_start_ts(2026, 4)
    stale_gap_start = requested_start - 30 * 24 * 60 * 60_000
    first = requested_start + 630 * 60_000
    end = first + 9 * 60_000
    timestamps = np.array([first + i * 60_000 for i in range(10)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 111.0, dtype=np.float32),
            np.arange(99.0, 109.0, dtype=np.float32),
            np.arange(100.0, 110.0, dtype=np.float32),
            np.arange(10.0, 20.0, dtype=np.float32),
        ]
    )
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(stale_gap_start),
        end_ts=int(first - 60_000),
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=0,
        note="mirrored_from_candlestick_manager",
    )

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(first) for coin in coins}

    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)

    calls = []

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None

        def load_first_timestamp(self, coin):
            return int(requested_start)

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            calls.append((int(start_ts), int(end_ts)))
            idx = (timestamps >= int(start_ts)) & (timestamps <= int(end_ts))
            return pd.DataFrame(
                {
                    "timestamp": timestamps[idx],
                    "high": values[idx, 0],
                    "low": values[idx, 1],
                    "close": values[idx, 2],
                    "volume": values[idx, 3],
                }
            )

    _bind_listing_metadata(FakeManager, "binance", symbol, first)

    first_rng = await _resolve_v2_store_range(
        om=FakeManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="HYPE",
        symbol=symbol,
        start_ts=int(requested_start),
        end_ts=int(end),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert first_rng is not None
    np.testing.assert_array_equal(first_rng.timestamps, timestamps)
    assert len(calls) == 1
    prefix_gaps = catalog.get_persistent_gaps(
        "binance", "1m", symbol, int(requested_start), int(first - 60_000)
    )
    assert len(prefix_gaps) == 1
    assert prefix_gaps[0].start_ts == int(requested_start)
    assert prefix_gaps[0].end_ts == int(first - 60_000)
    assert prefix_gaps[0].note == "corroborated_source_history_boundary_v2"
    prior_gaps = catalog.get_persistent_gaps(
        "binance", "1m", symbol, int(stale_gap_start), int(requested_start - 60_000)
    )
    assert len(prior_gaps) == 1
    assert prior_gaps[0].note == "mirrored_from_candlestick_manager"

    second_rng = await _resolve_v2_store_range(
        om=FakeManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="HYPE",
        symbol=symbol,
        start_ts=int(requested_start),
        end_ts=int(end),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert second_rng is not None
    np.testing.assert_array_equal(second_rng.timestamps, timestamps)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_resolve_v2_store_range_accepts_authoritative_leading_boundary_with_partial_gap(
    monkeypatch, tmp_path, caplog
):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "OKB/USDT:USDT"
    start = month_start_ts(2026, 4)
    first = start + 5 * 60_000
    end = start + 9 * 60_000
    timestamps = np.array([first + i * 60_000 for i in range(5)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 106.0, dtype=np.float32),
            np.arange(99.0, 104.0, dtype=np.float32),
            np.arange(100.0, 105.0, dtype=np.float32),
            np.arange(10.0, 15.0, dtype=np.float32),
        ]
    )
    store.write_rows("bybit", "1m", symbol, timestamps, values)
    catalog.mark_gap(
        exchange="bybit",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(start + 2 * 60_000),
        end_ts=int(first - 60_000),
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=0,
        note="mirrored_from_candlestick_manager",
    )
    catalog.mark_gap(
        exchange="bybit",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(first),
        end_ts=int(end),
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=0,
        note="stale_suffix_gap",
    )

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(first) for coin in coins}

    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)

    class FakeCandlestickManager:
        def _get_authoritative_start_ts(self, symbol_arg):
            assert symbol_arg == symbol
            return int(first)

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = FakeCandlestickManager()

        def load_first_timestamp(self, coin):
            return int(start)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            raise AssertionError("authoritative local boundary should not fetch remote data")

    caplog.set_level("INFO")
    _bind_listing_metadata(FakeManager, "bybit", symbol, first)

    rng = await _resolve_v2_store_range(
        om=FakeManager(),
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="OKB",
        symbol=symbol,
        start_ts=int(start),
        end_ts=int(end),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert rng is not None
    np.testing.assert_array_equal(rng.timestamps, timestamps)
    assert rng.valid.all()
    prefix_gaps = catalog.get_persistent_gaps("bybit", "1m", symbol, int(start), int(first - 60_000))
    assert len(prefix_gaps) == 1
    assert prefix_gaps[0].start_ts == int(start)
    assert prefix_gaps[0].end_ts == int(first - 60_000)
    assert prefix_gaps[0].reason == "pre_inception"
    assert prefix_gaps[0].note == "verified_source_history_boundary_v2"
    suffix_gaps = catalog.get_persistent_gaps("bybit", "1m", symbol, int(first), int(end))
    assert suffix_gaps == []
    assert any(
        "[bybit] using authoritative pre-inception boundary for OKB" in rec.message
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_resolve_v2_store_range_accepts_confirmed_boundary_with_trailing_unavailable(
    tmp_path, caplog
):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "OKB/USDT:USDT"
    start = month_start_ts(2026, 4)
    first = start + 200 * 60_000
    last = first + 4 * 60_000
    end = last + 180 * 60_000
    timestamps = np.array([first + i * 60_000 for i in range(5)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 106.0, dtype=np.float32),
            np.arange(99.0, 104.0, dtype=np.float32),
            np.arange(100.0, 105.0, dtype=np.float32),
            np.arange(10.0, 15.0, dtype=np.float32),
        ]
    )
    store.write_rows("bybit", "1m", symbol, timestamps, values)
    catalog.mark_gap(
        exchange="bybit",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(start),
        end_ts=int(start + 99 * 60_000),
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=4102444800000,
        note="verified_source_history_boundary_v2",
    )
    catalog.mark_gap(
        exchange="bybit",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(start + 100 * 60_000),
        end_ts=int(first - 60_000),
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=4102444800000,
        note="verified_source_history_boundary_v2",
    )
    catalog.mark_gap(
        exchange="bybit",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(last + 60_000),
        end_ts=int(end),
        reason="trailing_unavailable",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=4102444800000,
        note="confirmed_trailing_unavailable_fixture",
    )

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None
        fetch_calls = 0

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            self.fetch_calls += 1
            raise AssertionError("confirmed boundary should not fetch remote data")

    manager = FakeManager()
    caplog.set_level("INFO")
    rng = await _resolve_v2_store_range(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="OKB",
        symbol=symbol,
        start_ts=int(start),
        end_ts=int(end),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert rng is not None
    np.testing.assert_array_equal(rng.timestamps[rng.valid], timestamps)
    assert manager.fetch_calls == 0
    assert any(
        "[bybit] using verified partial v2 coverage for OKB despite known gap(s)" in rec.message
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_resolve_v2_store_range_rejects_legacy_mirrored_leading_boundary(
    monkeypatch, tmp_path, caplog
):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "SOL/USDT:USDT"
    start = month_start_ts(2026, 4)
    first = start + 240 * 60_000
    end = first + 9 * 60_000
    timestamps = np.array([first + i * 60_000 for i in range(10)], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 111.0, dtype=np.float32),
            np.arange(99.0, 109.0, dtype=np.float32),
            np.arange(100.0, 110.0, dtype=np.float32),
            np.arange(10.0, 20.0, dtype=np.float32),
        ]
    )
    store.write_rows("bybit", "1m", symbol, timestamps, values)
    catalog.mark_gap(
        exchange="bybit",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(start),
        end_ts=int(first - 60_000),
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=4102444800000,
        note="mirrored_from_candlestick_manager",
    )

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(first - 30 * 24 * 60 * 60_000) for coin in coins}

    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None
        fetch_calls = 0

        def load_first_timestamp(self, coin):
            return int(first - 30 * 24 * 60 * 60_000)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            self.fetch_calls += 1
            return pd.DataFrame()

    manager = FakeManager()
    caplog.set_level("INFO")
    rng = await _resolve_v2_store_range(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="bybit",
        coin="SOL",
        symbol=symbol,
        start_ts=int(start),
        end_ts=int(end),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )
    assert rng is None
    assert manager.fetch_calls == 0
    gaps = catalog.get_persistent_gaps("bybit", "1m", symbol, int(start), int(first - 60_000))
    assert any(gap.note == "mirrored_from_candlestick_manager" for gap in gaps)

@pytest.mark.asyncio
async def test_resolve_v2_store_range_keeps_internal_gap_metadata_during_boundary_repair(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "HYPE/USDT:USDT"
    start = month_start_ts(2026, 4)
    first = start + 630 * 60_000
    end = first + 4 * 60_000
    returned_ts = np.array([first, first + 2 * 60_000, first + 3 * 60_000, end], dtype=np.int64)
    values = np.column_stack(
        [
            np.arange(101.0, 105.0, dtype=np.float32),
            np.arange(99.0, 103.0, dtype=np.float32),
            np.arange(100.0, 104.0, dtype=np.float32),
            np.arange(10.0, 14.0, dtype=np.float32),
        ]
    )
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=int(start),
        end_ts=int(end),
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=0,
        note="mirrored_from_candlestick_manager",
    )

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(first) for coin in coins}

    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None

        def load_first_timestamp(self, coin):
            return int(start)

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            return pd.DataFrame(
                {
                    "timestamp": returned_ts,
                    "high": values[:, 0],
                    "low": values[:, 1],
                    "close": values[:, 2],
                    "volume": values[:, 3],
                }
            )

    _bind_listing_metadata(FakeManager, "binance", symbol, first)

    rng = await _resolve_v2_store_range(
        om=FakeManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="HYPE",
        symbol=symbol,
        start_ts=int(start),
        end_ts=int(end),
        allow_remote_fetch=True,
        local_hit_log_label="v2 local hit",
        remote_fetch_log_label="v2 fetching missing range",
    )

    assert rng is not None
    np.testing.assert_array_equal(rng.timestamps, np.arange(first, end + 1, 60_000, dtype=np.int64))
    np.testing.assert_array_equal(rng.valid, np.array([True, False, True, True, True]))
    attempts = catalog.list_fetch_attempts("binance", "1m", symbol, int(start), int(end))
    assert attempts
    assert any("missing_bars=" in attempt.note for attempt in attempts)
    gaps = catalog.get_gaps("binance", "1m", symbol, int(start), int(end))
    reasons = {gap.reason for gap in gaps}
    assert {"pre_inception", "internal_gap"}.issubset(reasons)


@pytest.mark.asyncio
async def test_try_prepare_hlcvs_v2_local_uses_explicitly_imported_cache(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    legacy_root = tmp_path / "caches" / "ohlcv"
    (tmp_path / "caches" / "binance").mkdir(parents=True, exist_ok=True)

    start = month_start_ts(2026, 4)
    ts = np.array([start, start + 60_000, start + 2 * 60_000], dtype=np.int64)
    _write_day(
        legacy_root,
        "binance",
        "ETH/USDT:USDT",
        "2026-04-01",
        [
            (int(ts[0]), 0.0, 101.0, 99.0, 100.0, 10.0),
            (int(ts[1]), 0.0, 102.0, 100.0, 101.0, 11.0),
            (int(ts[2]), 0.0, 103.0, 101.0, 102.0, 12.0),
        ],
    )
    _write_day(
        legacy_root,
        "binance",
        "BTC/USDT:USDT",
        "2026-04-01",
        [
            (int(ts[0]), 0.0, 50001.0, 49999.0, 50000.0, 100.0),
            (int(ts[1]), 0.0, 50011.0, 50009.0, 50010.0, 101.0),
            (int(ts[2]), 0.0, 50021.0, 50019.0, 50020.0, 102.0),
        ],
    )

    current_root = tmp_path / "caches" / "ohlcvs"
    catalog = OhlcvCatalog(current_root / "catalog.sqlite")
    store = OhlcvStore(current_root, catalog)
    for symbol in ("ETH/USDT:USDT", "BTC/USDT:USDT"):
        assert import_legacy_range_into_store(
            store=store, legacy_root=legacy_root, exchange="binance", timeframe="1m",
            symbol=symbol, start_ts=int(ts[0]), end_ts=int(ts[-1]),
        ) == 3

    with open(tmp_path / "caches" / "binance" / "first_timestamps.json", "w", encoding="utf-8") as f:
        json.dump({"ETH": int(ts[0]), "BTC": int(ts[0])}, f)

    async def fake_load_markets(exchange, verbose=False, **kwargs):
        return {
            "ETH/USDT:USDT": {
                "base": "ETH",
                "maker": 0.0002,
                "taker": 0.00055,
                "contractSize": 1.0,
                "limits": {"cost": {"min": 0.01}, "amount": {"min": 0.001}},
                "precision": {"price": 0.1, "amount": 0.001},
            },
            "BTC/USDT:USDT": {
                "base": "BTC",
                "maker": 0.0002,
                "taker": 0.00055,
                "contractSize": 1.0,
                "limits": {"cost": {"min": 0.01}, "amount": {"min": 0.001}},
                "precision": {"price": 0.1, "amount": 0.001},
            },
        }

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(ts[0]) for coin in coins}

    monkeypatch.setattr("hlcv_preparation.load_markets", fake_load_markets)
    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)

    config = {
        "backtest": {
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
            "cm_debug_level": 0,
            "cm_progress_log_interval_seconds": 0.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    prepared = await try_prepare_hlcvs_v2_local(config, "binance")
    assert prepared is not None
    mss, timestamps, hlcvs, btc_prices = prepared
    np.testing.assert_array_equal(timestamps, np.array([ts[0]], dtype=np.int64))
    assert hlcvs.shape == (1, 1, 4)
    np.testing.assert_allclose(hlcvs[:, 0, 2], np.array([100.0]))
    np.testing.assert_allclose(btc_prices, np.array([50000.0]))
    assert mss["ETH"]["first_valid_index"] == 0
    assert mss["ETH"]["last_valid_index"] == 0
    assert mss["__meta__"]["btc_source_exchange"] == "binance"


def _fresh_backtest(monkeypatch):
    import rust_utils

    monkeypatch.setattr(rust_utils, "check_and_maybe_compile", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        rust_utils,
        "verify_loaded_runtime_extension",
        lambda *args, **kwargs: {"skipped": "test"},
    )
    # Record the old entry even when backtest has never been imported.
    monkeypatch.setitem(sys.modules, "backtest", None)
    del sys.modules["backtest"]
    monkeypatch.setattr(sys, "argv", sys.argv.copy())
    return importlib.import_module("backtest")


def test_fresh_backtest_import_restores_existing_module(monkeypatch):
    original = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "backtest", original)
    argv = sys.argv
    with monkeypatch.context() as scoped:
        fresh = _fresh_backtest(scoped)
        assert sys.modules["backtest"] is fresh
        assert fresh is not original
    assert sys.modules["backtest"] is original
    assert sys.argv is argv


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_prefers_local_v2_before_full_prepare(monkeypatch, tmp_path):
    prepared = (
        {
            "ETH": {"first_valid_index": 0, "last_valid_index": 0},
            "__meta__": {"btc_source_exchange": "binance"},
        },
        np.array([month_start_ts(2026, 4)], dtype=np.int64),
        np.array([[[101.0, 99.0, 100.0, 10.0]]], dtype=np.float64),
        np.array([50_000.0], dtype=np.float64),
    )

    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "exchanges": ["binance"],
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    backtest = _fresh_backtest(monkeypatch)

    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)

    async def fake_try_prepare(*args, **kwargs):
        return prepared

    async def fail_prepare(*args, **kwargs):
        raise AssertionError("full prepare_hlcvs should not be called when local v2 succeeds")

    monkeypatch.setattr(backtest, "try_prepare_hlcvs_v2_local", fake_try_prepare)
    monkeypatch.setattr(backtest, "prepare_hlcvs", fail_prepare)
    monkeypatch.setattr(backtest, "save_coins_hlcvs_to_cache", lambda *args, **kwargs: None)

    coins, hlcvs, mss, results_path, cache_dir, btc_usd_prices, timestamps = (
        await backtest.prepare_hlcvs_mss(config, "binance")
    )

    assert coins == ["ETH"]
    assert cache_dir is None
    assert results_path.endswith("/binance/")
    np.testing.assert_allclose(hlcvs, prepared[2])
    np.testing.assert_allclose(btc_usd_prices, prepared[3])
    np.testing.assert_array_equal(timestamps, prepared[1])
    assert mss["ETH"]["first_valid_index"] == 0
    assert mss["ETH"]["last_valid_index"] == 0


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_releases_payload_when_cache_save_interrupted(
    monkeypatch, tmp_path
):
    hlcvs = np.array([[[101.0, 99.0, 100.0, 10.0]]], dtype=np.float64)
    prepared = (
        {
            "ETH": {"first_valid_index": 0, "last_valid_index": 0},
            "__meta__": {"btc_source_exchange": "binance"},
        },
        np.array([month_start_ts(2026, 4)], dtype=np.int64),
        hlcvs,
        np.array([50_000.0], dtype=np.float64),
    )
    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "exchanges": ["binance"],
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    backtest = _fresh_backtest(monkeypatch)
    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)

    async def fake_try_prepare(*args, **kwargs):
        return prepared

    def interrupting_save(*args, **kwargs):
        raise asyncio.CancelledError("test interrupt")

    released = []
    monkeypatch.setattr(backtest, "try_prepare_hlcvs_v2_local", fake_try_prepare)
    monkeypatch.setattr(backtest, "save_coins_hlcvs_to_cache", interrupting_save)
    monkeypatch.setattr(backtest, "release_materialized_payload", released.append)

    with pytest.raises(asyncio.CancelledError):
        await backtest.prepare_hlcvs_mss(config, "binance")

    assert released == [hlcvs]


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_rejects_outer_v2_miss_without_legacy_fallback(
    monkeypatch, tmp_path
):
    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    backtest = _fresh_backtest(monkeypatch)

    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)
    calls = {"outer_v2": 0}

    async def fake_try_prepare(*args, **kwargs):
        calls["outer_v2"] += 1
        return None

    async def fail_prepare_hlcvs(*args, **kwargs):
        raise AssertionError("prepare_hlcvs_mss must not call legacy prepare_hlcvs")

    monkeypatch.setattr(backtest, "try_prepare_hlcvs_v2_local", fake_try_prepare)
    monkeypatch.setattr(backtest, "prepare_hlcvs", fail_prepare_hlcvs)
    monkeypatch.setattr(backtest, "save_coins_hlcvs_to_cache", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="could not build usable coverage"):
        await backtest.prepare_hlcvs_mss(config, "binance")

    assert calls == {"outer_v2": 1}


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_strict_reraises_outer_v2_exception(monkeypatch, tmp_path):
    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    backtest = _fresh_backtest(monkeypatch)

    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)

    async def fail_try_prepare(*args, **kwargs):
        raise RuntimeError("v2 failed with useful details")

    async def fail_prepare_hlcvs(*args, **kwargs):
        raise AssertionError("strict mode must not call legacy prepare_hlcvs")

    monkeypatch.setattr(backtest, "try_prepare_hlcvs_v2_local", fail_try_prepare)
    monkeypatch.setattr(backtest, "prepare_hlcvs", fail_prepare_hlcvs)

    with pytest.raises(ValueError) as exc_info:
        await backtest.prepare_hlcvs_mss(config, "binance")

    message = str(exc_info.value)
    assert "deterministic HLCV materialization failed" in message
    assert "v2 failed with useful details" in message


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_does_not_fallback_after_outer_v2_exception(
    monkeypatch, tmp_path
):
    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    backtest = _fresh_backtest(monkeypatch)

    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)

    async def fail_try_prepare(*args, **kwargs):
        raise RuntimeError("v2 failed")

    async def fail_prepare_hlcvs(*args, **kwargs):
        raise AssertionError("prepare_hlcvs_mss must not call legacy prepare_hlcvs")

    monkeypatch.setattr(backtest, "try_prepare_hlcvs_v2_local", fail_try_prepare)
    monkeypatch.setattr(backtest, "prepare_hlcvs", fail_prepare_hlcvs)
    monkeypatch.setattr(backtest, "save_coins_hlcvs_to_cache", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="deterministic HLCV materialization failed"):
        await backtest.prepare_hlcvs_mss(config, "binance")


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_strict_rejects_outer_v2_none(monkeypatch, tmp_path):
    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    backtest = _fresh_backtest(monkeypatch)

    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)

    async def miss_try_prepare(*args, **kwargs):
        return None

    async def fail_prepare_hlcvs(*args, **kwargs):
        raise AssertionError("strict mode must not call legacy prepare_hlcvs")

    monkeypatch.setattr(backtest, "try_prepare_hlcvs_v2_local", miss_try_prepare)
    monkeypatch.setattr(backtest, "prepare_hlcvs", fail_prepare_hlcvs)

    with pytest.raises(ValueError) as exc_info:
        await backtest.prepare_hlcvs_mss(config, "binance")

    assert "deterministic HLCV materialization could not build usable coverage" in str(exc_info.value)


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_stock_perp_source_dir_uses_direct_prepare(
    monkeypatch, tmp_path
):
    source_dir = tmp_path / "ohlcv_source"
    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "exchanges": ["hyperliquid"],
            "ohlcv_source_dir": str(source_dir),
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["xyz:AAPL"], "short": []}),
    }
    prepared = (
        {
            "xyz:AAPL": {"first_valid_index": 0, "last_valid_index": 0},
            "__meta__": {"btc_source_exchange": "hyperliquid"},
        },
        np.array([month_start_ts(2026, 4)], dtype=np.int64),
        np.array([[[101.0, 99.0, 100.0, 10.0]]], dtype=np.float64),
        np.array([50_000.0], dtype=np.float64),
    )

    backtest = _fresh_backtest(monkeypatch)

    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)
    direct_prepare_calls = []

    async def fail_try_prepare(*args, **kwargs):
        raise AssertionError("explicit stock-perp source-dir path must skip strict v2")

    async def direct_prepare(*args, **kwargs):
        direct_prepare_calls.append((args, kwargs))
        return prepared

    monkeypatch.setattr(backtest, "try_prepare_hlcvs_v2_local", fail_try_prepare)
    monkeypatch.setattr(backtest, "prepare_hlcvs", direct_prepare)
    monkeypatch.setattr(
        backtest,
        "save_coins_hlcvs_to_cache",
        lambda *args, **kwargs: tmp_path / "cache",
    )

    coins, _hlcvs, mss, _results_path, cache_dir, _btc_prices, _timestamps = (
        await backtest.prepare_hlcvs_mss(config, "hyperliquid")
    )

    assert coins == ["xyz:AAPL"]
    assert mss["xyz:AAPL"]["first_valid_index"] == 0
    assert cache_dir == tmp_path / "cache"
    assert direct_prepare_calls
    assert direct_prepare_calls[0][1]["skip_v2_local"] is True


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_crypto_source_dir_uses_direct_prepare(
    monkeypatch, tmp_path
):
    source_dir = tmp_path / "ohlcv_source"
    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "exchanges": ["binance"],
            "ohlcv_source_dir": str(source_dir),
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }
    prepared = (
        {
            "ETH": {"first_valid_index": 0, "last_valid_index": 0},
            "__meta__": {"btc_source_exchange": "binance"},
        },
        np.array([month_start_ts(2026, 4)], dtype=np.int64),
        np.array([[[101.0, 99.0, 100.0, 10.0]]], dtype=np.float64),
        np.array([50_000.0], dtype=np.float64),
    )

    backtest = _fresh_backtest(monkeypatch)

    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)
    direct_prepare_calls = []

    async def fail_try_prepare(*args, **kwargs):
        raise AssertionError("explicit source-dir path must skip strict v2")

    async def direct_prepare(*args, **kwargs):
        direct_prepare_calls.append((args, kwargs))
        return prepared

    monkeypatch.setattr(backtest, "try_prepare_hlcvs_v2_local", fail_try_prepare)
    monkeypatch.setattr(backtest, "prepare_hlcvs", direct_prepare)
    monkeypatch.setattr(
        backtest,
        "save_coins_hlcvs_to_cache",
        lambda *args, **kwargs: tmp_path / "cache",
    )

    coins, _hlcvs, mss, _results_path, cache_dir, _btc_prices, _timestamps = (
        await backtest.prepare_hlcvs_mss(config, "binance")
    )

    assert coins == ["ETH"]
    assert mss["ETH"]["first_valid_index"] == 0
    assert cache_dir == tmp_path / "cache"
    assert direct_prepare_calls
    assert direct_prepare_calls[0][1]["skip_v2_local"] is True


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_stock_perp_without_source_dir_keeps_strict_boundary(
    monkeypatch, tmp_path
):
    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["xyz:AAPL"], "short": []}),
    }

    backtest = _fresh_backtest(monkeypatch)

    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)
    strict_calls = []

    async def miss_try_prepare(*args, **kwargs):
        strict_calls.append((args, kwargs))
        return None

    async def fail_prepare_hlcvs(*args, **kwargs):
        raise AssertionError("stock-perp without source dir must not use direct prepare_hlcvs")

    monkeypatch.setattr(backtest, "try_prepare_hlcvs_v2_local", miss_try_prepare)
    monkeypatch.setattr(backtest, "prepare_hlcvs", fail_prepare_hlcvs)

    with pytest.raises(ValueError) as exc_info:
        await backtest.prepare_hlcvs_mss(config, "hyperliquid")

    assert strict_calls
    assert "deterministic HLCV materialization could not build usable coverage" in str(exc_info.value)


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_mixed_stock_without_source_dir_does_not_downgrade_crypto(
    monkeypatch, tmp_path
):
    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH", "xyz:AAPL"], "short": []}),
    }

    backtest = _fresh_backtest(monkeypatch)

    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)
    strict_calls = []

    async def miss_try_prepare(*args, **kwargs):
        strict_calls.append((args, kwargs))
        return None

    async def fail_prepare_hlcvs(*args, **kwargs):
        raise AssertionError("mixed no-source-dir universe must not use direct prepare_hlcvs")

    monkeypatch.setattr(backtest, "try_prepare_hlcvs_v2_local", miss_try_prepare)
    monkeypatch.setattr(backtest, "prepare_hlcvs", fail_prepare_hlcvs)

    with pytest.raises(ValueError) as exc_info:
        await backtest.prepare_hlcvs_mss(config, "hyperliquid")

    assert strict_calls
    assert "deterministic HLCV materialization could not build usable coverage" in str(exc_info.value)


@pytest.mark.asyncio
async def test_prepare_hlcvs_mss_stock_perp_source_dir_loads_real_values(
    monkeypatch, tmp_path
):
    import hlcv_preparation as hp
    from ohlcv_utils import dump_ohlcv_data
    source_dir = tmp_path / "ohlcv_source"
    start_ts = month_start_ts(2026, 4)
    stock_dir = source_dir / "hyperliquid" / "1m" / "xyz:AAPL"
    stock_dir.mkdir(parents=True, exist_ok=True)
    dump_ohlcv_data(
        np.array([[start_ts, 101.0, 103.0, 99.0, 102.0, 7.0]], dtype=np.float64),
        str(stock_dir / "2026-04-01.npy"),
    )
    btc_dir = source_dir / "hyperliquid" / "1m" / "BTC"
    btc_dir.mkdir(parents=True, exist_ok=True)
    dump_ohlcv_data(
        np.array(
            [[start_ts, 50_000.0, 50_100.0, 49_900.0, 50_050.0, 11.0]],
            dtype=np.float64,
        ),
        str(btc_dir / "2026-04-01.npy"),
    )

    config = {
        "backtest": {
            "base_dir": str(tmp_path / "results"),
            "exchanges": ["hyperliquid"],
            "ohlcv_source_dir": str(source_dir),
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["xyz:AAPL"], "short": []}),
    }

    class FakeCm:
        def standardize_gaps(self, src, **kwargs):
            return src

        async def aclose(self):
            return None

        def close(self):
            return None

    class FakeExchange:
        async def close(self):
            return None

    async def fake_load_markets(self):
        self.markets = {
            "XYZ-AAPL/USDC:USDC": {
                "symbol": "XYZ-AAPL/USDC:USDC",
                "base": "XYZ-AAPL",
                "quote": "USDC",
                "maker": 0.0002,
                "taker": 0.0004,
                "contractSize": 1.0,
                "limits": {"cost": {"min": 10.0}, "amount": {"min": 0.001}},
                "precision": {"price": 0.01, "amount": 0.001},
            },
            "BTC/USDC:USDC": {
                "symbol": "BTC/USDC:USDC",
                "base": "BTC",
                "quote": "USDC",
                "maker": 0.0002,
                "taker": 0.0004,
                "contractSize": 1.0,
                "limits": {"cost": {"min": 5.0}, "amount": {"min": 0.001}},
                "precision": {"price": 0.01, "amount": 0.001},
            },
        }

    def fake_load_cc(self):
        self.cc = FakeExchange()
        self.cm = FakeCm()

    monkeypatch.setattr(hp, "_has_tradfi_provider_config", lambda: True)

    async def fake_first_timestamps(_coins, exchange=None):
        assert exchange == "hyperliquid"
        return {}

    monkeypatch.setattr(hp, "get_first_timestamps_unified", fake_first_timestamps)
    monkeypatch.setattr(hp.HLCVManager, "load_markets", fake_load_markets)
    monkeypatch.setattr(hp.HLCVManager, "load_cc", fake_load_cc)
    backtest = _fresh_backtest(monkeypatch)

    monkeypatch.setattr(backtest, "load_coins_hlcvs_from_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        backtest,
        "save_coins_hlcvs_to_cache",
        lambda *args, **kwargs: tmp_path / "cache",
    )

    coins, hlcvs, mss, _results_path, cache_dir, btc_prices, timestamps = (
        await backtest.prepare_hlcvs_mss(config, "hyperliquid")
    )

    assert coins == ["xyz:AAPL"]
    assert cache_dir == tmp_path / "cache"
    np.testing.assert_array_equal(timestamps, np.array([start_ts], dtype=np.int64))
    np.testing.assert_allclose(hlcvs[0, 0], np.array([103.0, 99.0, 102.0, 7.0]))
    np.testing.assert_allclose(btc_prices, np.array([50_050.0]))
    assert mss["xyz:AAPL"]["min_cost"] == 10.0


@pytest.mark.asyncio
async def test_hlcv_manager_source_dir_marks_open_tail_fill_invalid(monkeypatch, tmp_path):
    import hlcv_preparation as hp
    from ohlcv_utils import dump_ohlcv_data
    from utils import ts_to_date

    source_dir = tmp_path / "ohlcv_source"
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 2 * 60_000
    eth_dir = source_dir / "binance" / "1m" / "ETH"
    eth_dir.mkdir(parents=True, exist_ok=True)
    dump_ohlcv_data(
        np.array([[start_ts, 101.0, 103.0, 99.0, 102.0, 7.0]], dtype=np.float64),
        str(eth_dir / "2026-04-01.npy"),
    )

    async def fake_load_markets(self):
        self.markets = {
            "ETH/USDT:USDT": {
                "symbol": "ETH/USDT:USDT",
                "base": "ETH",
                "quote": "USDT",
            }
        }

    class FakeExchange:
        async def close(self):
            return None

    def fake_load_cc(self):
        self.cc = FakeExchange()
        self.cm = hp.CandlestickManager(
            exchange=None,
            exchange_name="binance",
            cache_dir=str(tmp_path / "cm_cache"),
        )

    monkeypatch.setattr(hp.HLCVManager, "load_markets", fake_load_markets)
    monkeypatch.setattr(hp.HLCVManager, "load_cc", fake_load_cc)

    om = HLCVManager(
        "binance",
        ts_to_date(start_ts),
        ts_to_date(end_ts),
        gap_tolerance_ohlcvs_minutes=120.0,
        ohlcv_source_dir=str(source_dir),
    )
    try:
        om.update_timestamp_range(start_ts, end_ts)
        df = await om.get_ohlcvs("ETH")
    finally:
        await om.aclose()

    assert df["timestamp"].tolist() == [start_ts, start_ts + 60_000, end_ts]
    assert df["valid"].tolist() == [True, False, False]
    assert df["volume"].tolist() == [7.0, 0.0, 0.0]


@pytest.mark.asyncio
async def test_prepare_hlcvs_internal_masks_invalid_direct_fetch_rows(monkeypatch):
    import hlcv_preparation as hp

    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 2 * 60_000

    async def fake_first_timestamps(coins, exchange=None):
        assert exchange == "binance"
        return {"ETH": start_ts}

    monkeypatch.setattr(hp, "get_first_timestamps_unified", fake_first_timestamps)

    class FakeOm:
        async def load_markets(self):
            return None

        def has_coin(self, coin):
            return coin == "ETH"

        def update_date_range(self, new_start_date=None, new_end_date=None):
            self.start_ts = int(new_start_date)
            self.end_ts = int(new_end_date) if new_end_date is not None else end_ts

        async def get_ohlcvs(self, coin):
            return pd.DataFrame(
                {
                    "timestamp": np.array([start_ts, start_ts + 60_000, end_ts], dtype=np.int64),
                    "high": np.array([103.0, 102.0, 102.0]),
                    "low": np.array([99.0, 102.0, 102.0]),
                    "close": np.array([102.0, 102.0, 102.0]),
                    "volume": np.array([7.0, 0.0, 0.0]),
                    "valid": np.array([True, False, False]),
                }
            )

        def get_market_specific_settings(self, coin):
            return {}

    config = {
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    mss, timestamps, aligned = await prepare_hlcvs_internal(
        config,
        ["ETH"],
        "binance",
        start_ts,
        start_ts,
        end_ts,
        FakeOm(),
    )

    np.testing.assert_array_equal(timestamps, np.array([start_ts, start_ts + 60_000, end_ts]))
    np.testing.assert_allclose(aligned["ETH"][0], np.array([103.0, 99.0, 102.0, 7.0]))
    assert np.isnan(aligned["ETH"][1:]).all()
    assert mss["ETH"]["first_valid_index"] == 0
    assert mss["ETH"]["last_valid_index"] == 0


@pytest.mark.asyncio
async def test_prepare_hlcvs_prefers_local_v2_before_legacy_prepare(monkeypatch):
    prepared = (
        {
            "ETH": {"first_valid_index": 0, "last_valid_index": 0},
            "__meta__": {"btc_source_exchange": "binance"},
        },
        np.array([month_start_ts(2026, 4)], dtype=np.int64),
        np.array([[[101.0, 99.0, 100.0, 10.0]]], dtype=np.float64),
        np.array([50_000.0], dtype=np.float64),
    )

    config = {
        "backtest": {
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    async def fake_try_prepare(*args, **kwargs):
        return prepared

    async def fail_prepare_internal(*args, **kwargs):
        raise AssertionError("legacy prepare_hlcvs_internal should not run when local v2 succeeds")

    monkeypatch.setattr("hlcv_preparation.try_prepare_hlcvs_v2_local", fake_try_prepare)
    monkeypatch.setattr("hlcv_preparation.prepare_hlcvs_internal", fail_prepare_internal)

    mss, timestamps, hlcvs, btc_usd_prices = await prepare_hlcvs(config, "binance")

    np.testing.assert_allclose(hlcvs, prepared[2])
    np.testing.assert_allclose(btc_usd_prices, prepared[3])
    np.testing.assert_array_equal(timestamps, prepared[1])
    assert mss["ETH"]["first_valid_index"] == 0
    assert mss["ETH"]["last_valid_index"] == 0


@pytest.mark.asyncio
async def test_try_prepare_hlcvs_v2_local_fetches_missing_remote_range_into_store(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    start = month_start_ts(2026, 4)
    ts = np.array([start], dtype=np.int64)

    async def fake_load_markets(exchange, verbose=False, **kwargs):
        return {
            "ETH/USDT:USDT": {
                "base": "ETH",
                "maker": 0.0002,
                "taker": 0.00055,
                "contractSize": 1.0,
                "limits": {"cost": {"min": 0.01}, "amount": {"min": 0.001}},
                "precision": {"price": 0.1, "amount": 0.001},
            },
            "BTC/USDT:USDT": {
                "base": "BTC",
                "maker": 0.0002,
                "taker": 0.00055,
                "contractSize": 1.0,
                "limits": {"cost": {"min": 0.01}, "amount": {"min": 0.001}},
                "precision": {"price": 0.1, "amount": 0.001},
            },
        }

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(ts[0]) for coin in coins}

    async def fake_fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
        if coin == "ETH":
            closes = np.array([100.0], dtype=np.float64)
        elif coin == "BTC":
            closes = np.array([50_000.0], dtype=np.float64)
        else:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
        return pd.DataFrame(
            {
                "timestamp": ts,
                "open": closes,
                "high": closes + 1.0,
                "low": closes - 1.0,
                "close": closes,
                "volume": np.array([10.0], dtype=np.float64),
            }
        )

    monkeypatch.setattr("hlcv_preparation.load_markets", fake_load_markets)
    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)
    monkeypatch.setattr(
        "hlcv_preparation.HLCVManager.fetch_ohlcvs_for_v2_store",
        fake_fetch_ohlcvs_for_v2_store,
    )

    config = {
        "backtest": {
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
            "cm_debug_level": 0,
            "cm_progress_log_interval_seconds": 0.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    prepared = await try_prepare_hlcvs_v2_local(config, "binance")
    assert prepared is not None
    mss, timestamps, hlcvs, btc_prices = prepared

    np.testing.assert_array_equal(timestamps, ts)
    assert hlcvs.shape == (1, 1, 4)
    np.testing.assert_allclose(hlcvs[:, 0, 2], np.array([100.0]))
    np.testing.assert_allclose(btc_prices, np.array([50_000.0]))
    assert mss["ETH"]["first_valid_index"] == 0
    assert mss["ETH"]["last_valid_index"] == 0

    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    attempts = catalog.list_fetch_attempts(
        "binance", "1m", "ETH/USDT:USDT", int(ts[0]), int(ts[0])
    )
    assert len(attempts) == 1
    assert attempts[0].outcome == "ok"


@pytest.mark.asyncio
async def test_try_prepare_hlcvs_v2_local_persists_persistent_cm_gap_after_empty_fetch(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    start = month_start_ts(2026, 4)
    ts = np.array([start], dtype=np.int64)

    async def fake_load_markets(exchange, verbose=False, **kwargs):
        return {
            "ETH/USDT:USDT": {
                "base": "ETH",
                "maker": 0.0002,
                "taker": 0.00055,
                "contractSize": 1.0,
                "limits": {"cost": {"min": 0.01}, "amount": {"min": 0.001}},
                "precision": {"price": 0.1, "amount": 0.001},
            },
            "BTC/USDT:USDT": {
                "base": "BTC",
                "maker": 0.0002,
                "taker": 0.00055,
                "contractSize": 1.0,
                "limits": {"cost": {"min": 0.01}, "amount": {"min": 0.001}},
                "precision": {"price": 0.1, "amount": 0.001},
            }
        }

    async def fake_first_timestamps_unified(coins, exchange=None):
        return {coin: int(ts[0]) for coin in coins}

    class FakeCM:
        def get_gap_summary(self, symbol):
            return {
                "gaps": [
                    {
                        "start_ts": int(ts[0]),
                        "end_ts": int(ts[0]),
                        "retry_count": 3,
                        "reason": "no_archive",
                        "persistent": True,
                    }
                ]
            }

    async def fake_fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
        self.cm = FakeCM()
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    monkeypatch.setattr("hlcv_preparation.load_markets", fake_load_markets)
    monkeypatch.setattr("hlcv_preparation.get_first_timestamps_unified", fake_first_timestamps_unified)
    monkeypatch.setattr(
        "hlcv_preparation.HLCVManager.fetch_ohlcvs_for_v2_store",
        fake_fetch_ohlcvs_for_v2_store,
    )

    config = {
        "backtest": {
            "start_date": "2026-04-01",
            "end_date": "2026-04-01",
            "gap_tolerance_ohlcvs_minutes": 120.0,
            "cm_debug_level": 0,
            "cm_progress_log_interval_seconds": 0.0,
        },
        "bot": _minimal_bot_config({"long": ["ETH"], "short": []}),
    }

    prepared = await try_prepare_hlcvs_v2_local(config, "binance")
    assert prepared is None

    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    gaps = catalog.get_persistent_gaps("binance", "1m", "ETH/USDT:USDT", int(ts[0]), int(ts[0]))
    assert len(gaps) == 1
    assert gaps[0].reason == "no_archive"
    attempts = catalog.list_fetch_attempts(
        "binance", "1m", "ETH/USDT:USDT", int(ts[0]), int(ts[0])
    )
    assert len(attempts) == 1
    assert attempts[0].outcome == "empty"

    async def repaired_fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
        close = 50_000.0 if coin == "BTC" else 100.0
        return pd.DataFrame(
            {
                "timestamp": ts,
                "open": np.array([close]),
                "high": np.array([close + 1.0]),
                "low": np.array([close - 1.0]),
                "close": np.array([close]),
                "volume": np.array([10.0]),
            }
        )

    monkeypatch.setattr(
        "hlcv_preparation.HLCVManager.fetch_ohlcvs_for_v2_store",
        repaired_fetch_ohlcvs_for_v2_store,
    )
    second = await try_prepare_hlcvs_v2_local(config, "binance", force_refetch_gaps=True)
    assert second is not None


@pytest.mark.asyncio
async def test_resolve_v2_store_range_refetches_corrupt_chunk(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start = month_start_ts(2026, 4)
    month_end = month_end_ts(2026, 4, "1m")
    ts = np.array([start, start + 60_000], dtype=np.int64)
    initial = np.array([[101.0, 99.0, 100.0, 10.0], [102.0, 100.0, 101.0, 11.0]], dtype=np.float32)
    repair_ts = ts.copy()
    repair_close = 200.0 + np.arange(repair_ts.size, dtype=np.float32)
    repaired = np.column_stack(
        [repair_close + 1.0, repair_close - 1.0, repair_close, repair_close * 0.1]
    ).astype(np.float32)
    store.write_rows("binance", "1m", "ETH/USDT:USDT", ts, initial)
    chunk = catalog.list_chunks("binance", "1m", "ETH/USDT:USDT", int(ts[0]), int(ts[-1]))[0]
    body = np.load(chunk.body_path, mmap_mode="r+")
    body[0, 0] = 999.0
    body.flush()
    del body

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None

        def update_timestamp_range(self, start_ts, end_ts):
            self.start_ts = int(start_ts)
            self.end_ts = int(end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            assert int(start_ts) == int(start)
            assert int(end_ts) == int(month_end)
            return pd.DataFrame(
                {
                    "timestamp": repair_ts,
                    "open": repaired[:, 2],
                    "high": repaired[:, 0],
                    "low": repaired[:, 1],
                    "close": repaired[:, 2],
                    "volume": repaired[:, 3],
                }
            )

    rng = await _resolve_v2_store_range(
        om=FakeManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=int(ts[0]),
        end_ts=int(ts[-1]),
        allow_remote_fetch=True,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )

    assert rng is not None
    np.testing.assert_allclose(rng.values, repaired)
    gaps = catalog.get_gaps("binance", "1m", "ETH/USDT:USDT", int(start), int(month_end))
    assert any(gap.reason == "local_corrupt_chunk" for gap in gaps)


@pytest.mark.asyncio
async def test_resolve_v2_store_range_repairs_missing_checksum_chunk(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start = month_start_ts(2026, 4)
    month_end = month_end_ts(2026, 4, "1m")
    ts = np.array([start, start + 60_000], dtype=np.int64)
    initial = np.array([[101.0, 99.0, 100.0, 10.0], [102.0, 100.0, 101.0, 11.0]], dtype=np.float32)
    store.write_rows("binance", "1m", "ETH/USDT:USDT", ts, initial)
    with catalog._connect() as conn:
        conn.execute("UPDATE chunks SET checksum = NULL")

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None
        calls = []

        def update_timestamp_range(self, start_ts, end_ts):
            self.start_ts = int(start_ts)
            self.end_ts = int(end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            self.calls.append((int(start_ts), int(end_ts)))
            return pd.DataFrame(
                {
                    "timestamp": ts,
                    "high": initial[:, 0],
                    "low": initial[:, 1],
                    "close": initial[:, 2],
                    "volume": initial[:, 3],
                }
            )

    manager = FakeManager()
    rng = await _resolve_v2_store_range(
        om=manager,
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=int(ts[0]),
        end_ts=int(ts[-1]),
        allow_remote_fetch=True,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )

    assert rng is not None
    np.testing.assert_allclose(rng.values, initial)
    assert manager.calls == [(int(start), int(month_end))]
    chunk = catalog.list_chunks("binance", "1m", "ETH/USDT:USDT", int(ts[0]), int(ts[-1]))[0]
    assert chunk.checksum
    gaps = catalog.get_gaps("binance", "1m", "ETH/USDT:USDT", int(start), int(month_end))
    assert any(gap.reason == "local_corrupt_chunk" for gap in gaps)


@pytest.mark.asyncio
async def test_corrupt_chunk_repair_rebuilds_full_chunk_not_only_requested_slice(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start = month_start_ts(2026, 4)
    month_end = month_end_ts(2026, 4, "1m")
    requested_ts = np.array([start], dtype=np.int64)
    preserved_ts = np.array([start + 60_000], dtype=np.int64)
    seed_ts = np.array([requested_ts[0], preserved_ts[0]], dtype=np.int64)
    initial = np.array([[101.0, 99.0, 100.0, 10.0], [102.0, 100.0, 101.0, 11.0]], dtype=np.float32)
    repair = np.array([[3.0, 3.0, 3.0, 3.0], [4.0, 4.0, 4.0, 4.0]], dtype=np.float32)
    store.write_rows("binance", "1m", "ETH/USDT:USDT", seed_ts, initial)
    chunk = catalog.list_chunks("binance", "1m", "ETH/USDT:USDT", int(start), int(start))[0]
    body = np.load(chunk.body_path, mmap_mode="r+")
    body[0, 0] = 999.0
    body.flush()
    del body
    repair_calls = []

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None

        def update_timestamp_range(self, start_ts, end_ts):
            self.start_ts = int(start_ts)
            self.end_ts = int(end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            repair_calls.append((int(start_ts), int(end_ts)))
            return pd.DataFrame(
                {
                    "timestamp": seed_ts,
                    "open": repair[:, 2],
                    "high": repair[:, 0],
                    "low": repair[:, 1],
                    "close": repair[:, 2],
                    "volume": repair[:, 3],
                }
            )

    rng = await _resolve_v2_store_range(
        om=FakeManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=int(requested_ts[0]),
        end_ts=int(requested_ts[0]),
        allow_remote_fetch=True,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )

    assert repair_calls == [(int(start), int(month_end))]
    assert rng is not None
    np.testing.assert_array_equal(rng.valid, np.array([True]))
    np.testing.assert_allclose(rng.values, repair[:1])
    preserved = store.read_range(
        "binance", "1m", "ETH/USDT:USDT", int(preserved_ts[0]), int(preserved_ts[0])
    )
    np.testing.assert_array_equal(preserved.valid, np.array([True]))
    np.testing.assert_allclose(preserved.values, repair[1:])


@pytest.mark.asyncio
async def test_corrupt_chunk_repair_clears_unreturned_rows_in_refetch_window(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start = month_start_ts(2026, 4)
    month_end = month_end_ts(2026, 4, "1m")
    requested_ts = np.array([start], dtype=np.int64)
    stale_ts = np.array([start + 60_000], dtype=np.int64)
    seed_ts = np.array([requested_ts[0], stale_ts[0]], dtype=np.int64)
    initial = np.array([[101.0, 99.0, 100.0, 10.0], [102.0, 100.0, 101.0, 11.0]], dtype=np.float32)
    repair = np.array([[3.0, 3.0, 3.0, 3.0]], dtype=np.float32)
    store.write_rows("binance", "1m", "ETH/USDT:USDT", seed_ts, initial)
    chunk = catalog.list_chunks("binance", "1m", "ETH/USDT:USDT", int(start), int(start))[0]
    body = np.load(chunk.body_path, mmap_mode="r+")
    body[0, 0] = 999.0
    body.flush()
    del body

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None

        def update_timestamp_range(self, start_ts, end_ts):
            self.start_ts = int(start_ts)
            self.end_ts = int(end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            assert int(start_ts) == int(start)
            assert int(end_ts) == int(month_end)
            return pd.DataFrame(
                {
                    "timestamp": requested_ts,
                    "open": repair[:, 2],
                    "high": repair[:, 0],
                    "low": repair[:, 1],
                    "close": repair[:, 2],
                    "volume": repair[:, 3],
                }
            )

    rng = await _resolve_v2_store_range(
        om=FakeManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=int(requested_ts[0]),
        end_ts=int(requested_ts[0]),
        allow_remote_fetch=True,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )

    assert rng is not None
    np.testing.assert_array_equal(rng.valid, np.array([True]))
    np.testing.assert_allclose(rng.values, repair)
    stale = store.read_range(
        "binance", "1m", "ETH/USDT:USDT", int(stale_ts[0]), int(stale_ts[0])
    )
    np.testing.assert_array_equal(stale.valid, np.array([False]))


@pytest.mark.asyncio
async def test_corrupt_chunk_failed_repair_preserves_existing_rows(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start = month_start_ts(2026, 4)
    month_end = month_end_ts(2026, 4, "1m")
    ts = np.array([start, start + 60_000], dtype=np.int64)
    initial = np.array([[101.0, 99.0, 100.0, 10.0], [102.0, 100.0, 101.0, 11.0]], dtype=np.float32)
    corrupt = initial.copy()
    corrupt[0, 0] = 999.0
    store.write_rows("binance", "1m", "ETH/USDT:USDT", ts, initial)
    chunk = catalog.list_chunks("binance", "1m", "ETH/USDT:USDT", int(start), int(start))[0]
    body = np.load(chunk.body_path, mmap_mode="r+")
    body[0, 0] = corrupt[0, 0]
    body.flush()
    del body

    empty_fetch = pd.DataFrame(
        {
            "timestamp": np.array([], dtype=np.int64),
            "high": np.array([], dtype=np.float32),
            "low": np.array([], dtype=np.float32),
            "close": np.array([], dtype=np.float32),
            "volume": np.array([], dtype=np.float32),
        }
    )
    repair_calls = []

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None

        def update_timestamp_range(self, start_ts, end_ts):
            self.start_ts = int(start_ts)
            self.end_ts = int(end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            repair_calls.append((int(start_ts), int(end_ts)))
            return empty_fetch

    rng = await _resolve_v2_store_range(
        om=FakeManager(),
        catalog=catalog,
        store=store,
        exchange="binance",
        coin="ETH",
        symbol="ETH/USDT:USDT",
        start_ts=int(ts[0]),
        end_ts=int(ts[-1]),
        allow_remote_fetch=True,
        local_hit_log_label="test local hit",
        remote_fetch_log_label="test remote fetch",
    )

    assert rng is None
    assert repair_calls == [(int(start), int(month_end))]
    body = np.load(chunk.body_path, mmap_mode="r")
    valid = np.load(chunk.valid_path, mmap_mode="r")
    try:
        np.testing.assert_allclose(body[:2], corrupt)
        np.testing.assert_array_equal(valid[:2], np.array([True, True]))
    finally:
        del body
        del valid


def test_mark_sparse_fetch_gaps_graduated_retry_windows(tmp_path):
    """A gap's first observation gets a short re-verification window; only a
    re-observation separated in time earns the full KNOWN_GAP_RETRY_MS window.
    Guards against a transient outage or publishing delay masking data for
    the full retry period on a single sighting."""
    from hlcv_preparation import (
        GAP_CORROBORATION_MIN_SEPARATION_MS,
        GAP_FIRST_OBSERVATION_RETRY_MS,
        KNOWN_GAP_RETRY_MS,
        _mark_sparse_fetch_gaps,
    )
    from utils import utc_ms

    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    start_ts = month_start_ts(2026, 4)
    request_end_ts = start_ts + 9 * 60_000
    # Rows with an internal hole (minute 2 missing) and a missing tail.
    ts = np.array(
        [start_ts, start_ts + 60_000, start_ts + 3 * 60_000, start_ts + 4 * 60_000],
        dtype=np.int64,
    )

    def mark():
        _mark_sparse_fetch_gaps(
            catalog=catalog,
            exchange="kucoin",
            timeframe="1m",
            symbol="ETH/USDT:USDT",
            request_start_ts=start_ts,
            request_end_ts=request_end_ts,
            ts=ts,
            attempt=1,
            leading_reason="leading_unavailable",
            trailing_note="short_tail_return test",
        )

    mark()
    now_ms = int(utc_ms())
    gaps = catalog.get_gaps("kucoin", "1m", "ETH/USDT:USDT", start_ts, request_end_ts)
    assert {gap.reason for gap in gaps} == {"internal_gap", "trailing_unavailable"}
    for gap in gaps:
        assert gap.persistent
        # First observation: short window, far below the corroborated one.
        assert gap.next_retry_at <= now_ms + GAP_FIRST_OBSERVATION_RETRY_MS + 5_000
        assert gap.next_retry_at < now_ms + KNOWN_GAP_RETRY_MS // 2

    # Re-marking immediately (same run / seconds apart) must NOT extend the window.
    mark()
    gaps = catalog.get_gaps("kucoin", "1m", "ETH/USDT:USDT", start_ts, request_end_ts)
    for gap in gaps:
        assert gap.next_retry_at < now_ms + KNOWN_GAP_RETRY_MS // 2

    # Backdate the recorded observations beyond the corroboration separation,
    # then re-mark: the identical gaps are now corroborated -> full window.
    import sqlite3

    with sqlite3.connect(catalog.db_path) as conn:
        conn.execute(
            "UPDATE gaps SET last_attempt_at = last_attempt_at - ?",
            (GAP_CORROBORATION_MIN_SEPARATION_MS + 60_000,),
        )
    mark()
    now_ms = int(utc_ms())
    gaps = catalog.get_gaps("kucoin", "1m", "ETH/USDT:USDT", start_ts, request_end_ts)
    for gap in gaps:
        assert gap.next_retry_at > now_ms + KNOWN_GAP_RETRY_MS - 60_000


@pytest.mark.asyncio
async def test_confirmed_short_tail_gap_gets_short_first_retry_window(tmp_path):
    """The in-run short-tail confirmation writes a truncated dataset; its
    trailing gap must carry the short first-observation retry window so a
    false confirm (exchange publishing delay) self-heals quickly instead of
    clipping recent-end backtests for the full KNOWN_GAP_RETRY_MS."""
    from hlcv_preparation import GAP_FIRST_OBSERVATION_RETRY_MS, KNOWN_GAP_RETRY_MS
    from utils import utc_ms

    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    start_ts = month_start_ts(2026, 4)
    end_ts = start_ts + 5 * 60_000

    class FakeOhlcvManager:
        gap_tolerance_ohlcvs_minutes = 0.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts = int(new_start_ts)
            self.end_ts = int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            return pd.DataFrame(
                {
                    "timestamp": np.array([start_ts, start_ts + 60_000], dtype=np.int64),
                    "high": np.array([101.0, 102.0], dtype=np.float32),
                    "low": np.array([99.0, 100.0], dtype=np.float32),
                    "close": np.array([100.0, 101.0], dtype=np.float32),
                    "volume": np.array([10.0, 11.0], dtype=np.float32),
                }
            )

    manager = FakeOhlcvManager()
    for _ in range(2):
        result = await _fetch_coin_range_into_v2_store(
            om=manager,
            catalog=catalog,
            store=store,
            exchange="bybit",
            coin="ETH",
            symbol="ETH/USDT:USDT",
            start_ts=start_ts,
            end_ts=end_ts,
        )

    assert result.ok
    now_ms = int(utc_ms())
    gaps = catalog.get_gaps("bybit", "1m", "ETH/USDT:USDT", start_ts, end_ts)
    assert [gap.reason for gap in gaps] == ["trailing_unavailable"]
    assert gaps[0].next_retry_at <= now_ms + GAP_FIRST_OBSERVATION_RETRY_MS + 5_000
    assert gaps[0].next_retry_at < now_ms + KNOWN_GAP_RETRY_MS // 2


@pytest.mark.asyncio
async def test_stalled_corrected_pages_preserve_usable_v2_partial_progress(tmp_path):
    from candlestick_manager import CandlestickManager

    minute = 60_000
    start = month_start_ts(2026, 4)
    end = start + 5 * minute
    symbol = "SPARSE/USDT:USDT"
    catalog = OhlcvCatalog(tmp_path / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "ohlcvs", catalog)
    cm = CandlestickManager(
        exchange=SimpleNamespace(id="kucoinfutures"), exchange_name="kucoin",
        cache_dir=str(tmp_path / "cm"), archive_enabled=False,
    )

    class Manager:
        gap_tolerance_ohlcvs_minutes = 0.0

        def update_timestamp_range(self, *_args):
            pass

        async def fetch_ohlcvs_for_v2_store(self, _coin, *, start_ts, end_ts):
            pages = 0

            async def fetch_once(*_args, **_kwargs):
                nonlocal pages
                pages += 1
                assert pages <= 2
                close = 100 if pages == 1 else 98
                return [[start + i * minute, 100, 101, 97, close, 1] for i in range(3)]

            cm._ccxt_fetch_ohlcv_once = fetch_once
            return await cm._fetch_ohlcv_paginated(
                symbol, start_ts, end_ts + minute, raise_on_partial_empty_page=True
            )

    manager = Manager()
    results = []
    for _ in range(2):
        results.append(await _fetch_coin_range_into_v2_store(
            om=manager, catalog=catalog, store=store, exchange="kucoin",
            coin="SPARSE", symbol=symbol, start_ts=start, end_ts=end,
        ))
    assert results[0].reason == "terminal_empty_unconfirmed"
    assert results[1].reason == "trailing_unavailable"
    saved = store.read_range("kucoin", "1m", symbol, start, end)
    assert list(saved.valid) == [True, True, True, False, False, False]
    assert np.all(saved.values[:3, 2] == 98)


def test_uncovered_invalid_windows_subtracts_persistent_gaps_only():
    from hlcv_preparation import _uncovered_invalid_windows

    start, m = month_start_ts(2026, 4), 60_000
    gaps = [
        SimpleNamespace(start_ts=start, end_ts=start + 4 * m, persistent=True),
        SimpleNamespace(start_ts=start + 8 * m, end_ts=start + 9 * m, persistent=False),
        SimpleNamespace(start_ts=start + 12 * m, end_ts=start + 14 * m, persistent=True),
    ]
    windows = [(start, start + 6 * m), (start + 8 * m, start + 16 * m), (start + 20 * m, start + 25 * m)]
    assert _uncovered_invalid_windows(gaps, windows) == [
        (start + 5 * m, start + 6 * m),
        (start + 8 * m, start + 11 * m),
        (start + 15 * m, start + 16 * m),
        (start + 20 * m, start + 25 * m),
    ]


@pytest.mark.asyncio
async def test_resolve_v2_store_range_fetches_uncovered_trailing_window_without_refetching_prefix(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "ONDO/USDT:USDT"
    start = month_start_ts(2026, 4)
    first, end = start + 200 * 60_000, start + 214 * 60_000
    full_ts = np.arange(first, end + 1, 60_000, dtype=np.int64)
    full_vals = np.column_stack([np.full(len(full_ts), v, dtype=np.float32) for v in (101.0, 99.0, 100.0, 10.0)])
    store.write_rows("binance", "1m", symbol, full_ts[:5], full_vals[:5])
    catalog.mark_gap(
        exchange="binance", timeframe="1m", symbol=symbol,
        start_ts=int(start), end_ts=int(first - 60_000), reason="pre_inception",
        persistent=True, retry_count=0, last_attempt_at=0, next_retry_at=4102444800000,
        note="corroborated_source_history_boundary_v2",
    )

    calls = []

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts, self.end_ts = int(new_start_ts), int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            calls.append((int(start_ts), int(end_ts)))
            mask = (full_ts >= int(start_ts)) & (full_ts <= int(end_ts))
            return pd.DataFrame({
                "timestamp": full_ts[mask], "high": full_vals[mask, 0],
                "low": full_vals[mask, 1], "close": full_vals[mask, 2], "volume": full_vals[mask, 3],
            })

    rng = await _resolve_v2_store_range(
        om=FakeManager(), catalog=catalog, store=store, exchange="binance", coin="ONDO", symbol=symbol,
        start_ts=int(start), end_ts=int(end), allow_remote_fetch=True, allow_partial_window=True,
        local_hit_log_label="v2 local hit", remote_fetch_log_label="v2 fetching missing range",
    )
    assert rng is not None and rng.valid.all()
    np.testing.assert_array_equal(rng.timestamps, full_ts)
    assert len(calls) == 1 and calls[0][0] >= int(first) and calls[0][1] == int(end)


@pytest.mark.asyncio
async def test_resolve_v2_store_range_offline_rejects_uncovered_trailing_window_with_confirmed_prefix(tmp_path):
    from simulation_data import OfflineDataError, simulation_data_policy

    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "ONDO/USDT:USDT"
    start = month_start_ts(2026, 4)
    first = start + 200 * 60_000
    end = first + 184 * 60_000
    ts = np.array([first + i * 60_000 for i in range(5)], dtype=np.int64)
    vals = np.column_stack([np.full(5, v, dtype=np.float32) for v in (101.0, 99.0, 100.0, 10.0)])
    store.write_rows("binance", "1m", symbol, ts, vals)
    catalog.mark_gap(
        exchange="binance", timeframe="1m", symbol=symbol,
        start_ts=int(start), end_ts=int(first - 60_000), reason="pre_inception",
        persistent=True, retry_count=0, last_attempt_at=0, next_retry_at=4102444800000,
        note="corroborated_source_history_boundary_v2",
    )
    om = SimpleNamespace(gap_tolerance_ohlcvs_minutes=120.0, cm=None)
    assert await _resolve_v2_store_range(
        om=om, catalog=catalog, store=store, exchange="binance", coin="ONDO", symbol=symbol,
        start_ts=int(start), end_ts=int(end), allow_remote_fetch=False, allow_partial_window=True,
        local_hit_log_label="v2 local hit", remote_fetch_log_label="v2 fetching missing range",
    ) is None
    with simulation_data_policy({"backtest": {"offline": True}}):
        with pytest.raises(OfflineDataError):
            await _resolve_v2_store_range(
                om=om, catalog=catalog, store=store, exchange="binance", coin="ONDO", symbol=symbol,
                start_ts=int(start), end_ts=int(end), allow_remote_fetch=False, allow_partial_window=True,
                local_hit_log_label="v2 local hit", remote_fetch_log_label="v2 fetching missing range",
            )


@pytest.mark.asyncio
async def test_resolve_v2_store_range_persists_confirmed_short_gaps_and_continues_after_empty_window(tmp_path):
    from simulation_data import simulation_data_policy

    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "BTC/USDT:USDT"
    start = month_start_ts(2026, 4)
    full_ts = np.arange(start, start + 100 * 60_000, 60_000, dtype=np.int64)
    end = int(full_ts[-1])
    full_vals = np.column_stack([np.full(100, v, dtype=np.float32) for v in (101.0, 99.0, 100.0, 10.0)])

    # Local cache has bars 0..9 and 20..90; bars 10..19 are a due internal gap that stays empty,
    # bars 91..97 are repairable, and bars 98..99 stay empty (short trailing gap <= tolerance).
    store.write_rows("okx", "1m", symbol, np.concatenate([full_ts[:10], full_ts[20:91]]),
                     np.vstack([full_vals[:10], full_vals[20:91]]))
    catalog.mark_gap(
        exchange="okx", timeframe="1m", symbol=symbol,
        start_ts=int(full_ts[10]), end_ts=int(full_ts[19]), reason="internal_gap",
        persistent=True, retry_count=1, last_attempt_at=0, next_retry_at=1,
        note="earlier_internal_gap",
    )

    calls = []

    class FakeManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts, self.end_ts = int(new_start_ts), int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            calls.append((int(start_ts), int(end_ts)))
            if int(end_ts) <= int(full_ts[90]):
                return pd.DataFrame(columns=["timestamp", "high", "low", "close", "volume"])
            mask = (full_ts >= int(start_ts)) & (full_ts <= int(full_ts[97]))
            return pd.DataFrame({
                "timestamp": full_ts[mask], "high": full_vals[mask, 0],
                "low": full_vals[mask, 1], "close": full_vals[mask, 2], "volume": full_vals[mask, 3],
            })

    online_rng = await _resolve_v2_store_range(
        om=FakeManager(), catalog=catalog, store=store, exchange="okx", coin="BTC", symbol=symbol,
        start_ts=int(start), end_ts=int(end), allow_remote_fetch=True, allow_partial_window=True,
        local_hit_log_label="v2 local hit", remote_fetch_log_label="v2 fetching missing range",
    )
    assert online_rng is not None
    assert len(calls) == 2  # continued past empty first window to repair trailing window
    assert int(online_rng.timestamps[int(np.flatnonzero(online_rng.valid)[-1])]) == int(full_ts[97])

    # Short leftover tail (98..99) was persisted so offline mode reproduces the cache.
    tail_gaps = [g for g in catalog.get_persistent_gaps("okx", "1m", symbol, int(full_ts[98]), int(end))
                 if str(g.reason) == "trailing_unavailable"]
    assert tail_gaps and int(tail_gaps[0].start_ts) == int(full_ts[98]) and int(tail_gaps[0].end_ts) == int(end)
    with simulation_data_policy({"backtest": {"offline": True}}):
        offline_rng = await _resolve_v2_store_range(
            om=FakeManager(), catalog=catalog, store=store, exchange="okx", coin="BTC", symbol=symbol,
            start_ts=int(start), end_ts=int(end), allow_remote_fetch=False, allow_partial_window=True,
            local_hit_log_label="v2 local hit", remote_fetch_log_label="v2 fetching missing range",
        )
    assert offline_rng is not None
    assert int(offline_rng.timestamps[int(np.flatnonzero(offline_rng.valid)[-1])]) == int(full_ts[97])


@pytest.mark.asyncio
async def test_resolve_v2_store_range_fails_loudly_on_malformed_targeted_fetch(monkeypatch, tmp_path):
    from hlcv_preparation import V2FetchResult

    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "ONDO/USDT:USDT"
    start = month_start_ts(2026, 4)
    first, end = start + 200 * 60_000, start + 214 * 60_000
    ts = np.arange(first, first + 5 * 60_000, 60_000, dtype=np.int64)
    vals = np.column_stack([np.full(5, v, dtype=np.float32) for v in (101.0, 99.0, 100.0, 10.0)])
    store.write_rows("binance", "1m", symbol, ts, vals)
    catalog.mark_gap(
        exchange="binance", timeframe="1m", symbol=symbol,
        start_ts=int(start), end_ts=int(first - 60_000), reason="pre_inception",
        persistent=True, retry_count=0, last_attempt_at=0, next_retry_at=4102444800000,
        note="corroborated_source_history_boundary_v2",
    )

    async def malformed_repair(**kwargs):
        return [V2FetchResult(False, "malformed_payload")]

    monkeypatch.setattr("hlcv_preparation._fetch_invalid_windows_into_v2_store_results", malformed_repair)
    with pytest.raises(ValueError, match="malformed response.*malformed_payload"):
        await _resolve_v2_store_range(
            om=SimpleNamespace(gap_tolerance_ohlcvs_minutes=120.0, cm=None),
            catalog=catalog, store=store, exchange="binance", coin="ONDO", symbol=symbol,
            start_ts=int(start), end_ts=int(end), allow_remote_fetch=True, allow_partial_window=True,
            local_hit_log_label="v2 local hit", remote_fetch_log_label="v2 fetching missing range",
        )


@pytest.mark.asyncio
async def test_resolve_v2_store_range_empty_tail_fetch_does_not_certify_offline_boundary(tmp_path):
    from simulation_data import OfflineDataError, simulation_data_policy

    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)
    symbol = "ONDO/USDT:USDT"
    start = month_start_ts(2026, 4)
    first, end = start + 200 * 60_000, start + 214 * 60_000
    ts = np.arange(first, first + 5 * 60_000, 60_000, dtype=np.int64)
    vals = np.column_stack([np.full(5, v, dtype=np.float32) for v in (101.0, 99.0, 100.0, 10.0)])
    store.write_rows("okx", "1m", symbol, ts, vals)
    catalog.mark_gap(
        exchange="okx", timeframe="1m", symbol=symbol,
        start_ts=int(start), end_ts=int(first - 60_000), reason="pre_inception",
        persistent=True, retry_count=0, last_attempt_at=0, next_retry_at=4102444800000,
        note="corroborated_source_history_boundary_v2",
    )

    class EmptyFetchManager:
        gap_tolerance_ohlcvs_minutes = 120.0
        cm = None

        def update_timestamp_range(self, new_start_ts, new_end_ts):
            self.start_ts, self.end_ts = int(new_start_ts), int(new_end_ts)

        async def fetch_ohlcvs_for_v2_store(self, coin, *, start_ts, end_ts):
            return pd.DataFrame(columns=["timestamp", "high", "low", "close", "volume"])

    om = EmptyFetchManager()
    await _resolve_v2_store_range(
        om=om, catalog=catalog, store=store, exchange="okx", coin="ONDO", symbol=symbol,
        start_ts=int(start), end_ts=int(end), allow_remote_fetch=True, allow_partial_window=True,
        local_hit_log_label="v2 local hit", remote_fetch_log_label="v2 fetching missing range",
    )
    tail_gaps = [
        g for g in catalog.get_persistent_gaps("okx", "1m", symbol, int(first + 5 * 60_000), int(end))
        if str(g.reason) == "trailing_unavailable"
    ]
    assert not tail_gaps
    with simulation_data_policy({"backtest": {"offline": True}}):
        with pytest.raises(OfflineDataError):
            await _resolve_v2_store_range(
                om=om, catalog=catalog, store=store, exchange="okx", coin="ONDO", symbol=symbol,
                start_ts=int(start), end_ts=int(end), allow_remote_fetch=False, allow_partial_window=True,
                local_hit_log_label="v2 local hit", remote_fetch_log_label="v2 fetching missing range",
            )
