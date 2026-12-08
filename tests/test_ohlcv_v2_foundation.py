import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from backtest_dataset_materializer import (
    BacktestDatasetMaterializer,
    _write_time_major_frame_chunks,
    materialize_frames,
)
from ohlcv_catalog import OhlcvCatalog
from ohlcv_planner import plan_local_symbol_range
from ohlcv_store import OhlcvStore, month_offset, month_start_ts, rows_in_month


def test_month_offset_and_rows_for_april_2026():
    start_ts = month_start_ts(2026, 4)
    assert rows_in_month(2026, 4, "1m") == 30 * 24 * 60
    assert month_offset(start_ts, 2026, 4, "1m") == 0
    assert month_offset(start_ts + 60_000, 2026, 4, "1m") == 1
    assert rows_in_month(2026, 4, "1h") == 30 * 24


def test_store_writes_and_reads_partial_month_range(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    base = month_start_ts(2026, 4) + 12 * 24 * 60 * 60_000
    ts = np.array([base, base + 60_000, base + 2 * 60_000], dtype=np.int64)
    vals = np.array(
        [
            [101.0, 99.0, 100.0, 10.0],
            [102.0, 100.0, 101.0, 11.0],
            [103.0, 101.0, 102.0, 12.0],
        ],
        dtype=np.float32,
    )
    store.write_rows("binance", "1m", "BTC/USDT", ts, vals)

    out = store.read_range("binance", "1m", "BTC/USDT", ts[0], ts[-1])
    np.testing.assert_array_equal(out.timestamps, ts)
    np.testing.assert_array_equal(out.valid, np.array([True, True, True]))
    np.testing.assert_allclose(out.values, vals)


def test_store_rejects_unaligned_vectorized_timestamps(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    base = month_start_ts(2026, 4)
    ts = np.array([base, base + 30_000], dtype=np.int64)
    vals = np.array(
        [
            [101.0, 99.0, 100.0, 10.0],
            [102.0, 100.0, 101.0, 11.0],
        ],
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="align"):
        store.write_rows("binance", "1m", "BTC/USDT", ts, vals)


def test_due_persistent_gap_remains_visible_to_planner(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    start = month_start_ts(2026, 4)
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol="ETH/USDT:USDT",
        start_ts=int(start),
        end_ts=int(start + 60_000),
        reason="internal_gap",
        persistent=True,
        retry_count=3,
        last_attempt_at=0,
        next_retry_at=1,
        note="test_expired_retry",
    )

    all_gaps = catalog.get_gaps("binance", "1m", "ETH/USDT:USDT", int(start), int(start + 60_000))
    active_gaps = catalog.get_persistent_gaps(
        "binance", "1m", "ETH/USDT:USDT", int(start), int(start + 60_000)
    )
    plan = plan_local_symbol_range(
        catalog=catalog,
        exchange="binance",
        timeframe="1m",
        symbol="ETH/USDT:USDT",
        start_ts=int(start),
        end_ts=int(start + 60_000),
    )

    assert len(all_gaps) == 1
    assert len(active_gaps) == 1
    assert plan.blocked_by_persistent_gap


def test_store_detects_chunk_checksum_mismatch(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4)
    ts = np.array([start, start + 60_000], dtype=np.int64)
    vals = np.array([[101.0, 99.0, 100.0, 10.0], [102.0, 100.0, 101.0, 11.0]], dtype=np.float32)
    store.write_rows("binance", "1m", "BTC/USDT", ts, vals)
    chunk = catalog.list_chunks("binance", "1m", "BTC/USDT", int(ts[0]), int(ts[-1]))[0]
    assert chunk.checksum

    body = np.load(chunk.body_path, mmap_mode="r+")
    body[0, 0] = 999.0
    body.flush()
    del body

    with pytest.raises(ValueError, match="checksum mismatch"):
        store.read_range("binance", "1m", "BTC/USDT", int(ts[0]), int(ts[-1]))


def test_store_detects_same_process_mutation_after_verified_read(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4)
    ts = np.array([start, start + 60_000], dtype=np.int64)
    vals = np.array([[101.0, 99.0, 100.0, 10.0], [102.0, 100.0, 101.0, 11.0]], dtype=np.float32)
    store.write_rows("binance", "1m", "BTC/USDT", ts, vals)
    first = store.read_range("binance", "1m", "BTC/USDT", int(ts[0]), int(ts[-1]))
    assert first.valid.all()

    chunk = catalog.list_chunks("binance", "1m", "BTC/USDT", int(ts[0]), int(ts[-1]))[0]
    body = np.load(chunk.body_path, mmap_mode="r+")
    body[0, 0] = 999.0
    body.flush()
    del body

    with pytest.raises(ValueError, match="checksum mismatch"):
        store.read_range("binance", "1m", "BTC/USDT", int(ts[0]), int(ts[-1]))


def test_store_rejects_missing_chunk_checksum_on_read(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4)
    ts = np.array([start, start + 60_000], dtype=np.int64)
    vals = np.array([[101.0, 99.0, 100.0, 10.0], [102.0, 100.0, 101.0, 11.0]], dtype=np.float32)
    store.write_rows("binance", "1m", "BTC/USDT", ts, vals)
    with catalog._connect() as conn:
        conn.execute("UPDATE chunks SET checksum = NULL")

    chunk_before = catalog.list_chunks("binance", "1m", "BTC/USDT", int(ts[0]), int(ts[-1]))[0]
    assert chunk_before.checksum is None

    with pytest.raises(ValueError, match="checksum missing"):
        store.read_range("binance", "1m", "BTC/USDT", int(ts[0]), int(ts[-1]))
    chunk_after = catalog.list_chunks("binance", "1m", "BTC/USDT", int(ts[0]), int(ts[-1]))[0]
    assert chunk_after.checksum is None


@pytest.mark.parametrize("partial_clear", [False, True])
def test_partial_write_rejects_corruption_before_modifying_month(tmp_path, partial_clear):
    catalog = OhlcvCatalog(tmp_path / "catalog.sqlite")
    store = OhlcvStore(tmp_path, catalog)
    key = ("binance", "1h", "BTC/USDT")
    start = month_start_ts(2026, 4)
    next_hour = start + 3_600_000
    values = np.array([[101, 99, 100, 10]], dtype=np.float32)
    store.write_rows(*key, np.array([start]), values)
    (chunk,) = catalog.list_chunks(*key, start, next_hour)
    assert chunk.checksum
    store.verify_chunk_checksum(chunk)

    # A prior verified read can have the same size and mtime as the damaged file.
    path = Path(chunk.body_path)
    stat = path.stat()
    body = np.load(path, mmap_mode="r+")
    body[0, 0] = 999
    body.flush()
    del body
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    damaged_body = path.read_bytes()
    original_valid = Path(chunk.valid_path).read_bytes()

    # Even a month-sized batch retains row zero when its timestamps repeat.
    ts = np.full(rows_in_month(2026, 4, "1h"), next_hour) if partial_clear else np.array([next_hour])
    with pytest.raises(ValueError, match="checksum mismatch"):
        store.write_rows(
            *key, ts, np.repeat(values, len(ts), axis=0), preserve_existing=False,
            clear_valid_range_ms=(next_hour, next_hour) if partial_clear else None,
        )
    assert path.read_bytes() == damaged_body
    assert Path(chunk.valid_path).read_bytes() == original_valid
    assert catalog.list_chunks(*key, start, next_hour) == [chunk]


@pytest.mark.parametrize("clear_month", [False, True])
def test_fresh_write_and_full_replacement_of_corrupt_month(tmp_path, clear_month):
    catalog = OhlcvCatalog(tmp_path / "catalog.sqlite")
    store = OhlcvStore(tmp_path, catalog)
    key = ("binance", "1h", "BTC/USDT")
    start = month_start_ts(2026, 4)
    ts = start + np.arange(rows_in_month(2026, 4, "1h")) * 3_600_000
    values = np.tile(np.array([[102, 98, 101, 5]], dtype=np.float32), (len(ts), 1))
    if clear_month:
        store.ensure_month(*key, 2026, 4)
    assert store.write_rows(*key, ts[:1], values[:1]) == 1
    initial = store.read_range(*key, start, start)
    assert initial.valid.all()
    np.testing.assert_array_equal(initial.values, values[:1])

    (chunk,) = catalog.list_chunks(*key, start, start)
    body = np.load(chunk.body_path, mmap_mode="r+")
    body[0, 0] = 999
    body.flush()
    del body
    if clear_month:
        written = store.write_rows(*key, ts[-1:], values[-1:], clear_valid_range_ms=(start, ts[-1]))
        assert written == 1
    else:
        assert store.write_rows(*key, ts, values) == len(ts)
    repaired = store.read_range(*key, start, ts[-1])
    if clear_month:
        assert not repaired.valid[:-1].any()
        assert np.isnan(repaired.values[:-1]).all()
    else:
        assert repaired.valid.all()
    assert repaired.valid[-1]
    np.testing.assert_array_equal(repaired.values[repaired.valid], values[repaired.valid])


@pytest.mark.parametrize("orphan_kind", ["both", "body_only"])
def test_partial_write_reinitializes_uncatalogued_orphan_month_files(tmp_path, orphan_kind):
    catalog = OhlcvCatalog(tmp_path / "catalog.sqlite")
    store = OhlcvStore(tmp_path, catalog)
    key = ("binance", "1h", "BTC/USDT")
    start = month_start_ts(2026, 4)
    next_hour = start + 3_600_000
    n_rows = rows_in_month(2026, 4, "1h")
    paths = store.month_paths(*key, 2026, 4)

    # Simulate orphan uncatalogued files left behind with junk/unverified data at row 0.
    body = np.lib.format.open_memmap(paths.body_path, mode="w+", dtype=np.float32, shape=(n_rows, 4))
    body[:] = np.nan
    body[0] = np.array([999.0, 998.0, 997.0, 99.0], dtype=np.float32)
    body.flush()
    del body
    if orphan_kind == "both":
        valid = np.lib.format.open_memmap(paths.valid_path, mode="w+", dtype=np.bool_, shape=(n_rows,))
        valid[:] = False
        valid[0] = True
        valid.flush()
        del valid

    # Explicit preserve_existing import still rejects uncatalogued orphan files.
    values = np.array([[102.0, 98.0, 101.0, 5.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="uncatalogued current OHLCV chunk"):
        store.write_rows(*key, np.array([next_hour]), values, preserve_existing=True)

    # Normal partial write discards orphan bytes, writes authoritative rows, and registers checksum.
    assert store.write_rows(*key, np.array([next_hour]), values, preserve_existing=False) == 1
    out = store.read_range(*key, start, next_hour)
    assert list(out.valid) == [False, True]
    assert np.isnan(out.values[0]).all()
    np.testing.assert_array_equal(out.values[1], values[0])
    (chunk,) = catalog.list_chunks(*key, start, next_hour)
    assert chunk.checksum
    store.verify_chunk_checksum(chunk)


def test_open_month_patch_extends_existing_chunk_and_symbol_bounds(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4) + 13 * 24 * 60 * 60_000
    first_ts = np.array([start], dtype=np.int64)
    second_ts = np.array([start + 24 * 60 * 60_000], dtype=np.int64)
    first_vals = np.array([[10.0, 9.0, 9.5, 1.0]], dtype=np.float32)
    second_vals = np.array([[11.0, 10.0, 10.5, 2.0]], dtype=np.float32)

    store.write_rows("hyperliquid", "1m", "ETH/USDC:USDC", first_ts, first_vals)
    store.write_rows("hyperliquid", "1m", "ETH/USDC:USDC", second_ts, second_vals)

    bounds = catalog.get_symbol_bounds("hyperliquid", "1m", "ETH/USDC:USDC")
    assert bounds == (int(first_ts[0]), int(second_ts[0]))

    chunks = catalog.list_chunks(
        "hyperliquid", "1m", "ETH/USDC:USDC", int(first_ts[0]), int(second_ts[0])
    )
    assert len(chunks) == 1
    assert chunks[0].status == "open"

    out = store.read_range(
        "hyperliquid", "1m", "ETH/USDC:USDC", int(first_ts[0]), int(second_ts[0])
    )
    assert out.valid.sum() == 2
    np.testing.assert_allclose(out.values[0], first_vals[0])
    np.testing.assert_allclose(out.values[-1], second_vals[0])


def test_catalog_gap_persistence(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol="BTC/USDT",
        start_ts=1_000,
        end_ts=2_000,
        reason="exchange_outage",
        persistent=True,
        retry_count=3,
        note="verified on source",
    )
    gaps = catalog.get_gaps("binance", "1m", "BTC/USDT", 0, 5_000)
    assert len(gaps) == 1
    assert gaps[0].persistent is True
    assert gaps[0].reason == "exchange_outage"
    assert gaps[0].retry_count == 3


def test_catalog_preserves_persistent_gap_on_nonpersistent_conflict(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    start = month_start_ts(2026, 4)
    end = start + 60_000
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol="BTC/USDT",
        start_ts=int(start),
        end_ts=int(end),
        reason="pre_inception",
        persistent=True,
        retry_count=7,
        last_attempt_at=123,
        next_retry_at=456,
        note="confirmed_gap",
    )

    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol="BTC/USDT",
        start_ts=int(start),
        end_ts=int(end),
        reason="local_corrupt_chunk",
        persistent=False,
        retry_count=0,
        note="transient_repair_marker",
    )

    gap = catalog.get_gaps("binance", "1m", "BTC/USDT", int(start), int(end))[0]
    assert gap.persistent is True
    assert gap.reason == "pre_inception"
    assert gap.retry_count == 7
    assert gap.last_attempt_at == 123
    assert gap.next_retry_at == 456
    assert gap.note == "confirmed_gap"


def test_catalog_clear_gap_range_handles_duplicate_remainders(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    base = month_start_ts(2026, 4)
    symbol = "HYPE/USDT:USDT"
    broad_start = int(base)
    broad_end = int(base + 9 * 60_000)
    clear_end = int(base + 4 * 60_000)
    remainder_start = int(base + 5 * 60_000)

    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=broad_start,
        end_ts=broad_end,
        reason="pre_inception",
        persistent=True,
        retry_count=3,
        note="broad_gap",
    )
    catalog.mark_gap(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=remainder_start,
        end_ts=broad_end,
        reason="pre_inception",
        persistent=True,
        retry_count=1,
        note="existing_remainder",
    )

    changed = catalog.clear_gap_range(
        exchange="binance",
        timeframe="1m",
        symbol=symbol,
        start_ts=broad_start,
        end_ts=clear_end,
        reason="pre_inception",
    )

    assert changed == 1
    gaps = catalog.get_persistent_gaps("binance", "1m", symbol, broad_start, broad_end)
    assert len(gaps) == 1
    assert gaps[0].start_ts == remainder_start
    assert gaps[0].end_ts == broad_end
    assert gaps[0].reason == "pre_inception"
    assert gaps[0].retry_count == 3
    assert gaps[0].note == "existing_remainder"


def test_materializer_creates_shared_memmap_payload(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4) + 10 * 60_000
    end = start + 4 * 60_000
    ts_full = np.arange(start, end + 60_000, 60_000, dtype=np.int64)

    btc_vals = np.array(
        [
            [101.0, 99.0, 100.0, 10.0],
            [102.0, 100.0, 101.0, 11.0],
            [103.0, 101.0, 102.0, 12.0],
            [104.0, 102.0, 103.0, 13.0],
            [105.0, 103.0, 104.0, 14.0],
        ],
        dtype=np.float32,
    )
    eth_ts = ts_full[:3]
    eth_vals = np.array(
        [
            [201.0, 199.0, 200.0, 20.0],
            [202.0, 200.0, 201.0, 21.0],
            [203.0, 201.0, 202.0, 22.0],
        ],
        dtype=np.float32,
    )
    store.write_rows("binance", "1m", "BTC/USDT", ts_full, btc_vals)
    store.write_rows("binance", "1m", "ETH/USDT", eth_ts, eth_vals)

    materializer = BacktestDatasetMaterializer(store, tmp_path / "caches" / "ohlcvs" / "materialized")
    handle = materializer.materialize(
        exchange="binance",
        coins=["BTC/USDT", "ETH/USDT"],
        start_ts=int(start),
        end_ts=int(end),
        btc_usd_prices=np.array([30_000.0, 30_100.0, 30_200.0, 30_300.0, 30_400.0]),
        mss={"BTC/USDT": {}, "ETH/USDT": {}},
        run_id="test_run",
    )

    hlcvs = handle.open_hlcvs()
    timestamps = handle.open_timestamps()
    btc = handle.open_btc_usd_prices()

    assert hlcvs.shape == (5, 2, 4)
    np.testing.assert_array_equal(timestamps, ts_full)
    np.testing.assert_allclose(btc, np.array([30_000.0, 30_100.0, 30_200.0, 30_300.0, 30_400.0]))
    np.testing.assert_allclose(hlcvs[:, 0, :], btc_vals.astype(np.float64))
    np.testing.assert_allclose(hlcvs[:3, 1, :], eth_vals.astype(np.float64))
    assert np.isnan(hlcvs[3:, 1, :]).all()

    assert handle.mss["BTC/USDT"]["first_valid_index"] == 0
    assert handle.mss["BTC/USDT"]["last_valid_index"] == 4
    assert handle.mss["ETH/USDT"]["first_valid_index"] == 0
    assert handle.mss["ETH/USDT"]["last_valid_index"] == 2


def test_materializer_supports_distinct_coin_keys_and_store_symbols(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4)
    end = start + 60_000
    ts = np.array([start, end], dtype=np.int64)
    vals = np.array(
        [
            [101.0, 99.0, 100.0, 10.0],
            [102.0, 100.0, 101.0, 11.0],
        ],
        dtype=np.float32,
    )
    store.write_rows("binance", "1m", "ETH/USDT:USDT", ts, vals)

    handle = BacktestDatasetMaterializer(store, tmp_path / "caches" / "ohlcvs" / "materialized").materialize(
        exchange="binance",
        coins=["ETH"],
        symbols_by_coin={"ETH": "ETH/USDT:USDT"},
        start_ts=int(start),
        end_ts=int(end),
        btc_usd_prices=np.array([30_000.0, 30_100.0]),
        mss={"ETH": {}},
        run_id="coin_symbol_mapping",
    )

    hlcvs = handle.open_hlcvs()
    np.testing.assert_allclose(hlcvs[:, 0, :], vals.astype(np.float64))
    assert handle.mss["ETH"]["first_valid_index"] == 0
    assert handle.mss["ETH"]["last_valid_index"] == 1


def test_materializer_respects_per_coin_source_window_before_checksum_verification(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    global_start = month_start_ts(2026, 2)
    source_start = month_start_ts(2026, 3)
    end = source_start + 2 * 60_000
    n_steps = int((end - global_start) // 60_000) + 1

    stale_ts = np.array([global_start], dtype=np.int64)
    stale_vals = np.array([[91.0, 89.0, 90.0, 9.0]], dtype=np.float32)
    store.write_rows("bybit", "1m", "ONDO/USDT:USDT", stale_ts, stale_vals)
    with sqlite3.connect(catalog.db_path) as conn:
        conn.execute(
            "UPDATE chunks SET checksum = NULL WHERE exchange = ? AND symbol = ? AND year = ? AND month = ?",
            ("bybit", "ONDO/USDT:USDT", 2026, 2),
        )

    source_ts = np.array(
        [source_start, source_start + 60_000, source_start + 2 * 60_000],
        dtype=np.int64,
    )
    source_vals = np.array(
        [
            [101.0, 99.0, 100.0, 10.0],
            [102.0, 100.0, 101.0, 11.0],
            [103.0, 101.0, 102.0, 12.0],
        ],
        dtype=np.float32,
    )
    store.write_rows("bybit", "1m", "ONDO/USDT:USDT", source_ts, source_vals)

    handle = BacktestDatasetMaterializer(
        store, tmp_path / "caches" / "ohlcvs" / "materialized"
    ).materialize(
        exchange="bybit",
        coins=["ONDO"],
        symbols_by_coin={"ONDO": "ONDO/USDT:USDT"},
        source_windows_by_coin={"ONDO": (int(source_start), int(end))},
        start_ts=int(global_start),
        end_ts=int(end),
        btc_usd_prices=np.full(n_steps, 30_000.0, dtype=np.float64),
        mss={"ONDO": {}},
        run_id="bounded_source_window",
        fill_edge_gaps=True,
    )

    first_valid_index = int((source_start - global_start) // 60_000)
    hlcvs = handle.open_hlcvs()
    np.testing.assert_allclose(hlcvs[0, 0, :], np.array([100.0, 100.0, 100.0, 0.0]))
    np.testing.assert_allclose(
        hlcvs[first_valid_index - 1, 0, :],
        np.array([100.0, 100.0, 100.0, 0.0]),
    )
    np.testing.assert_allclose(
        hlcvs[first_valid_index : first_valid_index + 3, 0, :],
        source_vals.astype(np.float64),
    )
    assert handle.mss["ONDO"]["first_valid_index"] == first_valid_index
    assert handle.mss["ONDO"]["last_valid_index"] == first_valid_index + 2
    assert handle.mss["ONDO"]["coverage_leading_missing_minutes"] == first_valid_index
    assert handle.mss["ONDO"]["synthetic_gap_fill_count"] == first_valid_index
    assert handle.mss["ONDO"]["source_window_start_ts"] == int(source_start)
    assert handle.mss["ONDO"]["source_window_end_ts"] == int(end)


def test_materializer_fills_internal_sparse_gaps_without_extending_edges(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4)
    end = start + 2 * 60_000
    ts = np.array([start, end], dtype=np.int64)
    vals = np.array(
        [
            [101.0, 99.0, 100.0, 10.0],
            [103.0, 101.0, 102.0, 12.0],
        ],
        dtype=np.float32,
    )
    store.write_rows("binance", "1m", "ETH/USDT", ts, vals)

    handle = BacktestDatasetMaterializer(store, tmp_path / "caches" / "ohlcvs" / "materialized").materialize(
        exchange="binance",
        coins=["ETH/USDT"],
        start_ts=int(start),
        end_ts=int(end),
        btc_usd_prices=np.array([30_000.0, 30_100.0, 30_200.0]),
        mss={"ETH/USDT": {}},
        run_id="sparse_fill",
    )

    hlcvs = handle.open_hlcvs()
    np.testing.assert_allclose(hlcvs[0, 0, :], vals[0].astype(np.float64))
    np.testing.assert_allclose(hlcvs[1, 0, :], np.array([100.0, 100.0, 100.0, 0.0]))
    np.testing.assert_allclose(hlcvs[2, 0, :], vals[1].astype(np.float64))
    assert handle.mss["ETH/USDT"]["first_valid_index"] == 0
    assert handle.mss["ETH/USDT"]["last_valid_index"] == 0
    assert handle.mss["ETH/USDT"]["source_first_valid_index"] == 0
    assert handle.mss["ETH/USDT"]["source_last_valid_index"] == 2
    assert handle.mss["ETH/USDT"]["coverage_internal_gap_count"] == 1
    assert handle.mss["ETH/USDT"]["coverage_internal_gap_minutes"] == 1
    assert handle.mss["ETH/USDT"]["synthetic_gap_fill_count"] == 1
    assert handle.mss["ETH/USDT"]["synthetic_gap_fill_source"] == "previous_or_edge_close"


def test_materialize_frames_does_not_make_internal_synthetic_gap_tradable(tmp_path):
    start = month_start_ts(2026, 4)
    timestamps = np.array([start + idx * 60_000 for idx in range(11)], dtype=np.int64)
    aligned = np.full((11, 4), np.nan, dtype=np.float64)
    aligned[0] = np.array([101.0, 99.0, 100.0, 10.0])
    aligned[10] = np.array([111.0, 109.0, 110.0, 20.0])

    handle = materialize_frames(
        output_root=tmp_path / "materialized",
        exchange="binance",
        coins=["ETH"],
        timestamps=timestamps,
        aligned_values_by_coin={"ETH": aligned},
        btc_usd_prices=np.linspace(30_000.0, 30_100.0, len(timestamps)),
        mss={"ETH": {}},
        run_id="frame_internal_gap",
    )

    hlcvs = handle.open_hlcvs()
    np.testing.assert_allclose(hlcvs[1:10, 0, :3], np.full((9, 3), 100.0))
    np.testing.assert_allclose(hlcvs[1:10, 0, 3], np.zeros(9))
    assert handle.mss["ETH"]["first_valid_index"] == 0
    assert handle.mss["ETH"]["last_valid_index"] == 0
    assert handle.mss["ETH"]["source_first_valid_index"] == 0
    assert handle.mss["ETH"]["source_last_valid_index"] == 10
    assert handle.mss["ETH"]["coverage_internal_gap_count"] == 1
    assert handle.mss["ETH"]["synthetic_gap_fill_count"] == 9


def test_materialize_frames_limits_synthetic_gap_tradeability_to_stock_perps(tmp_path):
    start = month_start_ts(2026, 4)
    timestamps = np.array([start + idx * 60_000 for idx in range(11)], dtype=np.int64)
    aligned = np.full((11, 4), np.nan, dtype=np.float64)
    aligned[0] = np.array([101.0, 99.0, 100.0, 10.0])
    aligned[10] = np.array([111.0, 109.0, 110.0, 20.0])

    handle = materialize_frames(
        output_root=tmp_path / "materialized",
        exchange="hyperliquid",
        coins=["xyz:AAPL", "BTC"],
        timestamps=timestamps,
        aligned_values_by_coin={"xyz:AAPL": aligned, "BTC": aligned},
        btc_usd_prices=np.linspace(30_000.0, 30_100.0, len(timestamps)),
        mss={"xyz:AAPL": {}, "BTC": {}},
        run_id="frame_stock_internal_gap",
        synthetic_gap_tradable_coins={"xyz:AAPL"},
    )

    hlcvs = handle.open_hlcvs()
    np.testing.assert_allclose(hlcvs[1:10, 0, :3], np.full((9, 3), 100.0))
    np.testing.assert_allclose(hlcvs[1:10, 0, 3], np.zeros(9))
    assert handle.mss["xyz:AAPL"]["first_valid_index"] == 0
    assert handle.mss["xyz:AAPL"]["last_valid_index"] == 10
    assert handle.mss["xyz:AAPL"]["source_first_valid_index"] == 0
    assert handle.mss["xyz:AAPL"]["source_last_valid_index"] == 10
    assert handle.mss["xyz:AAPL"]["synthetic_gap_fill_count"] == 9
    assert handle.mss["xyz:AAPL"]["synthetic_gap_fill_tradable"] is True
    assert handle.mss["BTC"]["coverage_internal_gap_count"] == 1
    assert handle.mss["BTC"]["last_valid_index"] == 0
    assert "synthetic_gap_fill_tradable" not in handle.mss["BTC"]


def test_materializer_can_fill_accepted_edge_sparse_gaps(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4)
    end = start + 2 * 60_000
    ts = np.array([start + 60_000, end], dtype=np.int64)
    vals = np.array(
        [
            [102.0, 100.0, 101.0, 11.0],
            [103.0, 101.0, 102.0, 12.0],
        ],
        dtype=np.float32,
    )
    store.write_rows("binance", "1m", "ETH/USDT", ts, vals)

    handle = BacktestDatasetMaterializer(store, tmp_path / "caches" / "ohlcvs" / "materialized").materialize(
        exchange="binance",
        coins=["ETH/USDT"],
        start_ts=int(start),
        end_ts=int(end),
        btc_usd_prices=np.array([30_000.0, 30_100.0, 30_200.0]),
        mss={"ETH/USDT": {}},
        run_id="edge_sparse_fill",
        fill_edge_gaps=True,
    )

    hlcvs = handle.open_hlcvs()
    np.testing.assert_allclose(hlcvs[0, 0, :], np.array([101.0, 101.0, 101.0, 0.0]))
    np.testing.assert_allclose(hlcvs[1:, 0, :], vals.astype(np.float64))
    assert handle.mss["ETH/USDT"]["first_valid_index"] == 1
    assert handle.mss["ETH/USDT"]["last_valid_index"] == 2
    assert handle.mss["ETH/USDT"]["coverage_leading_missing_minutes"] == 1
    assert handle.mss["ETH/USDT"]["synthetic_gap_fill_count"] == 1
    assert handle.mss["ETH/USDT"]["synthetic_gap_fill_source"] == "previous_or_edge_close"


def test_materializer_limits_synthetic_edge_tradeability_to_stock_perps(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4)
    end = start + 2 * 60_000
    ts = np.array([start + 60_000], dtype=np.int64)
    vals = np.array([[101.0, 99.0, 100.0, 10.0]], dtype=np.float32)
    for coin in ("xyz:AAPL", "BTC"):
        store.write_rows("hyperliquid", "1m", coin, ts, vals)

    handle = BacktestDatasetMaterializer(
        store, tmp_path / "caches" / "ohlcvs" / "materialized"
    ).materialize(
        exchange="hyperliquid",
        coins=["xyz:AAPL", "BTC"],
        start_ts=int(start),
        end_ts=int(end),
        btc_usd_prices=np.array([30_000.0, 30_100.0, 30_200.0]),
        mss={"xyz:AAPL": {}, "BTC": {}},
        run_id="stock_edge_sparse_fill",
        fill_edge_gaps=True,
        synthetic_gap_tradable_coins={"xyz:AAPL"},
    )

    hlcvs = handle.open_hlcvs()
    np.testing.assert_allclose(hlcvs[0, 0, :3], np.array([100.0, 100.0, 100.0]))
    np.testing.assert_allclose(hlcvs[1, 0, :3], vals[0, :3].astype(np.float64))
    np.testing.assert_allclose(hlcvs[2, 0, :3], np.array([100.0, 100.0, 100.0]))
    np.testing.assert_allclose(hlcvs[:, 0, 3], np.array([0.0, 10.0, 0.0]))
    assert handle.mss["xyz:AAPL"]["first_valid_index"] == 0
    assert handle.mss["xyz:AAPL"]["last_valid_index"] == 2
    assert handle.mss["xyz:AAPL"]["source_first_valid_index"] == 1
    assert handle.mss["xyz:AAPL"]["source_last_valid_index"] == 1
    assert handle.mss["xyz:AAPL"]["synthetic_gap_fill_count"] == 2
    assert handle.mss["xyz:AAPL"]["synthetic_gap_fill_tradable"] is True
    assert handle.mss["BTC"]["first_valid_index"] == 1
    assert handle.mss["BTC"]["last_valid_index"] == 1
    assert "synthetic_gap_fill_tradable" not in handle.mss["BTC"]


def test_materializer_records_trailing_unavailable_coverage(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4)
    end = start + 3 * 60_000
    ts = np.array([start, start + 60_000], dtype=np.int64)
    vals = np.array(
        [
            [101.0, 99.0, 100.0, 10.0],
            [102.0, 100.0, 101.0, 11.0],
        ],
        dtype=np.float32,
    )
    store.write_rows("binance", "1m", "ETH/USDT", ts, vals)

    handle = BacktestDatasetMaterializer(
        store, tmp_path / "caches" / "ohlcvs" / "materialized"
    ).materialize(
        exchange="binance",
        coins=["ETH/USDT"],
        start_ts=int(start),
        end_ts=int(end),
        btc_usd_prices=np.array([30_000.0, 30_100.0, 30_200.0, 30_300.0]),
        mss={"ETH/USDT": {}},
        run_id="trailing_unavailable",
        fill_edge_gaps=False,
    )

    assert handle.mss["ETH/USDT"]["first_valid_index"] == 0
    assert handle.mss["ETH/USDT"]["last_valid_index"] == 1
    assert handle.mss["ETH/USDT"]["coverage_trailing_missing_minutes"] == 2
    assert handle.mss["ETH/USDT"]["coverage_invalid_rows"] == 2
    assert "synthetic_gap_fill_count" not in handle.mss["ETH/USDT"]


def test_materializer_fills_large_leading_edge_gap_linearly(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 1)
    leading_gap_rows = 120_000
    valid_ts = start + leading_gap_rows * 60_000
    vals = np.array([[102.0, 100.0, 101.0, 11.0]], dtype=np.float32)
    store.write_rows("binance", "1m", "ETH/USDT", np.array([valid_ts], dtype=np.int64), vals)

    handle = BacktestDatasetMaterializer(store, tmp_path / "caches" / "ohlcvs" / "materialized").materialize(
        exchange="binance",
        coins=["ETH/USDT"],
        start_ts=int(start),
        end_ts=int(valid_ts),
        btc_usd_prices=np.full(leading_gap_rows + 1, 30_000.0, dtype=np.float64),
        mss={"ETH/USDT": {}},
        run_id="large_edge_sparse_fill",
        fill_edge_gaps=True,
    )

    hlcvs = handle.open_hlcvs()
    np.testing.assert_allclose(hlcvs[0, 0, :], np.array([101.0, 101.0, 101.0, 0.0]))
    np.testing.assert_allclose(
        hlcvs[leading_gap_rows - 1, 0, :],
        np.array([101.0, 101.0, 101.0, 0.0]),
    )
    np.testing.assert_allclose(hlcvs[leading_gap_rows, 0, :], vals[0].astype(np.float64))
    assert handle.mss["ETH/USDT"]["first_valid_index"] == leading_gap_rows
    assert handle.mss["ETH/USDT"]["last_valid_index"] == leading_gap_rows
    assert handle.mss["ETH/USDT"]["coverage_leading_missing_minutes"] == leading_gap_rows
    assert handle.mss["ETH/USDT"]["synthetic_gap_fill_count"] == leading_gap_rows
    assert handle.mss["ETH/USDT"]["synthetic_gap_fill_source"] == "previous_or_edge_close"


def test_ensure_month_preserves_existing_chunk_checksum(tmp_path):
    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4)
    store.write_rows(
        "binance",
        "1m",
        "BTC/USDT",
        np.array([start], dtype=np.int64),
        np.array([[101.0, 99.0, 100.0, 10.0]], dtype=np.float32),
    )
    before = catalog.list_chunks("binance", "1m", "BTC/USDT", int(start), int(start))[0]
    assert before.checksum

    store.ensure_month("binance", "1m", "BTC/USDT", 2026, 4)

    after = catalog.list_chunks("binance", "1m", "BTC/USDT", int(start), int(start))[0]
    assert after.checksum == before.checksum


def test_materialize_frames_creates_shared_memmap_payload(tmp_path):
    start = month_start_ts(2026, 4)
    timestamps = np.array([start, start + 60_000, start + 120_000], dtype=np.int64)
    aligned_values_by_coin = {
        "BTC": np.array(
            [
                [101.0, 99.0, 100.0, 10.0],
                [102.0, 100.0, 101.0, 11.0],
                [103.0, 101.0, 102.0, 12.0],
            ],
            dtype=np.float64,
        ),
        "ETH": np.array(
            [
                [201.0, 199.0, 200.0, 20.0],
                [202.0, 200.0, 201.0, 21.0],
                [np.nan, np.nan, np.nan, np.nan],
            ],
            dtype=np.float64,
        ),
    }
    handle = materialize_frames(
        output_root=tmp_path / "caches" / "ohlcvs" / "materialized",
        exchange="combined",
        coins=["BTC", "ETH"],
        timestamps=timestamps,
        aligned_values_by_coin=aligned_values_by_coin,
        btc_usd_prices=np.array([30_000.0, 30_100.0, 30_200.0]),
        mss={"BTC": {}, "ETH": {}},
        run_id="combined_frames",
    )

    hlcvs = handle.open_hlcvs()
    np.testing.assert_array_equal(handle.open_timestamps(), timestamps)
    np.testing.assert_allclose(hlcvs[:, 0, :], aligned_values_by_coin["BTC"])
    np.testing.assert_allclose(hlcvs[:2, 1, :], aligned_values_by_coin["ETH"][:2])
    assert np.isnan(hlcvs[2, 1, :]).all()
    assert handle.mss["BTC"]["first_valid_index"] == 0
    assert handle.mss["BTC"]["last_valid_index"] == 2
    assert handle.mss["ETH"]["first_valid_index"] == 0
    assert handle.mss["ETH"]["last_valid_index"] == 1


def test_materialize_frames_fills_internal_sparse_gaps(tmp_path):
    start = month_start_ts(2026, 4)
    timestamps = np.array([start, start + 60_000, start + 120_000], dtype=np.int64)
    aligned_values_by_coin = {
        "ETH": np.array(
            [
                [201.0, 199.0, 200.0, 20.0],
                [np.nan, np.nan, np.nan, np.nan],
                [203.0, 201.0, 202.0, 22.0],
            ],
            dtype=np.float64,
        ),
    }
    original_aligned = aligned_values_by_coin["ETH"].copy()

    handle = materialize_frames(
        output_root=tmp_path / "caches" / "ohlcvs" / "materialized",
        exchange="combined",
        coins=["ETH"],
        timestamps=timestamps,
        aligned_values_by_coin=aligned_values_by_coin,
        btc_usd_prices=np.array([30_000.0, 30_100.0, 30_200.0]),
        mss={"ETH": {}},
        run_id="combined_sparse_fill",
    )

    hlcvs = handle.open_hlcvs()
    np.testing.assert_allclose(hlcvs[1, 0, :], np.array([200.0, 200.0, 200.0, 0.0]))
    assert handle.mss["ETH"]["first_valid_index"] == 0
    assert handle.mss["ETH"]["last_valid_index"] == 0
    assert handle.mss["ETH"]["source_first_valid_index"] == 0
    assert handle.mss["ETH"]["source_last_valid_index"] == 2
    assert handle.mss["ETH"]["synthetic_gap_fill_count"] == 1
    np.testing.assert_array_equal(
        aligned_values_by_coin["ETH"],
        original_aligned,
    )


def test_write_time_major_frame_chunks_matches_direct_stack():
    frames = [
        np.arange(28, dtype=np.float64).reshape(7, 4) + coin_idx * 100.0
        for coin_idx in range(3)
    ]
    destination = np.full((7, 3, 4), np.nan, dtype=np.float64)

    chunk_count = _write_time_major_frame_chunks(
        destination,
        frames,
        target_chunk_bytes=2 * 3 * 4 * np.dtype(np.float64).itemsize,
    )

    assert chunk_count == 4
    np.testing.assert_array_equal(destination, np.stack(frames, axis=1))


def test_chunk_checksum_matches_tobytes_reference(tmp_path):
    """Checksum format is a compatibility contract with checksums already
    registered in existing catalogs: it must equal the original
    tobytes(order="C")-based formula exactly."""
    import hashlib

    catalog = OhlcvCatalog(tmp_path / "caches" / "ohlcvs" / "catalog.sqlite")
    store = OhlcvStore(tmp_path / "caches" / "ohlcvs", catalog)

    start = month_start_ts(2026, 4)
    ts = np.array([start, start + 60_000, start + 120_000], dtype=np.int64)
    vals = np.array(
        [
            [101.0, 99.0, 100.0, 10.0],
            [102.0, 100.0, 101.0, 11.0],
            [103.0, 101.0, 102.0, 12.0],
        ],
        dtype=np.float32,
    )
    store.write_rows("binance", "1m", "BTC/USDT", ts, vals)
    chunk = catalog.list_chunks("binance", "1m", "BTC/USDT", int(ts[0]), int(ts[-1]))[0]

    hasher = hashlib.sha256()
    body = np.ascontiguousarray(np.load(chunk.body_path))
    valid = np.ascontiguousarray(np.load(chunk.valid_path))
    hasher.update(str(body.dtype).encode("utf-8"))
    hasher.update(str(body.shape).encode("utf-8"))
    hasher.update(body.tobytes(order="C"))
    hasher.update(str(valid.dtype).encode("utf-8"))
    hasher.update(str(valid.shape).encode("utf-8"))
    hasher.update(valid.tobytes(order="C"))

    assert chunk.checksum == hasher.hexdigest()
