from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import List

import numpy as np
import pytest

from candlestick_manager import CANDLE_DTYPE, CandlestickManager, OhlcvFetchError


@pytest.mark.asyncio
async def test_empty_rest_refresh_persists_checkpoint_without_candles(tmp_path, monkeypatch):
    import candlestick_manager as candle

    manager = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
        default_window_candles=5,
    )
    symbol = "BTC/USDT:USDT"
    now = 100 * candle.ONE_MIN_MS + 123
    manager._now_ms_callback = lambda: now
    monkeypatch.setattr(candle, "_utc_now_ms", lambda: now)
    requested = []

    async def fetch(symbol, since, end_exclusive, **kwargs):
        requested.append((symbol, since, end_exclusive))
        return np.empty(0, dtype=CANDLE_DTYPE)

    monkeypatch.setattr(manager, "_fetch_ohlcv_paginated", fetch)
    await manager.refresh(symbol, force_overlap=True)

    assert requested == [(symbol, 95 * candle.ONE_MIN_MS, 100 * candle.ONE_MIN_MS)]
    restarted = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
    )
    assert restarted.get_last_refresh_ms(symbol) == now
    restarted._load_from_disk(symbol, 95 * candle.ONE_MIN_MS, 100 * candle.ONE_MIN_MS)
    assert restarted._ensure_symbol_cache(symbol).size == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interruption",
    [None, "competing_writer", "local_mutation", "contended_lock", "cancellation"],
)
async def test_empty_refresh_index_staging_keeps_publication_in_owner(
    tmp_path, monkeypatch, interruption,
):
    import candlestick_manager as candle
    import portalocker

    owner = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)
    successor = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)
    symbol = "BTC/USDT:USDT"
    path = Path(owner._index_path(symbol))
    owner._set_last_refresh_meta(symbol, 1000)
    staging_started = asyncio.Event()
    unblock_fsync = threading.Event()
    loop = asyncio.get_running_loop()
    original_fsync = candle.os.fsync
    event_loop_thread = threading.get_ident()

    def delayed_fsync(fd):
        if threading.get_ident() != event_loop_thread:
            loop.call_soon_threadsafe(staging_started.set)
            assert unblock_fsync.wait(timeout=10)
        original_fsync(fd)

    monkeypatch.setattr(candle.os, "fsync", delayed_fsync)
    lock_holder = (
        portalocker.Lock(str(path) + ".lock", timeout=0, fail_when_locked=True)
        if interruption == "contended_lock"
        else None
    )
    owner_task = asyncio.create_task(owner._save_empty_refresh_checkpoint(symbol, 2000))
    try:
        await asyncio.wait_for(staging_started.wait(), timeout=2)
        assert not owner_task.done()
        assert owner.get_last_refresh_ms(symbol) == 1000
        if interruption == "competing_writer":
            successor._set_last_refresh_meta(symbol, 3000)
        if interruption == "local_mutation":
            owner._ensure_symbol_index(symbol)["meta"]["last_refresh_ms"] = 4000
        if lock_holder is not None:
            lock_holder.acquire()
        if interruption == "cancellation":
            owner_task.cancel()
            await asyncio.sleep(0)
            owner_task.cancel()
    finally:
        unblock_fsync.set()

    try:
        if interruption == "cancellation":
            with pytest.raises(asyncio.CancelledError):
                await owner_task
        elif interruption in {"competing_writer", "local_mutation", "contended_lock"}:
            assert await owner_task is False
        else:
            assert await owner_task is True
    finally:
        if lock_holder is not None:
            lock_holder.release()

    expected = {
        None: 2000,
        "competing_writer": 3000,
        "local_mutation": 1000,
        "contended_lock": 1000,
        "cancellation": 1000,
    }[interruption]
    restarted = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)
    assert restarted.get_last_refresh_ms(symbol) == expected
    assert owner.get_last_refresh_ms(symbol) == (4000 if interruption == "local_mutation" else expected)
    assert list(path.parent.glob(".index-*.tmp")) == []


@pytest.mark.asyncio
async def test_empty_refresh_checkpoint_retries_brief_lock_contention_without_blocking(
    tmp_path, monkeypatch,
):
    import portalocker

    owner = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)
    symbol = "BTC/USDT:USDT"
    path = Path(owner._index_path(symbol))
    owner._set_last_refresh_meta(symbol, 1000)

    attempts = 0
    original_lock = owner._index_write_lock

    class TransientContendedLock:
        def __enter__(self):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise portalocker.exceptions.AlreadyLocked("held briefly by peer bot")
            self._inner = original_lock(str(path))
            return self._inner.__enter__()

        def __exit__(self, exc_type, exc, tb):
            return self._inner.__exit__(exc_type, exc, tb)

    monkeypatch.setattr(owner, "_index_write_lock", lambda _path: TransientContendedLock())
    assert await owner._save_empty_refresh_checkpoint(symbol, 2500) is True
    assert attempts == 2
    restarted = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)
    assert restarted.get_last_refresh_ms(symbol) == 2500
    assert list(path.parent.glob(".index-*.tmp")) == []


@pytest.mark.asyncio
async def test_fetch_lock_file_survives_handoff_to_another_process(tmp_path):
    manager = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
    )
    symbol, timeframe = "BTC/USDT:USDT", "1m"
    path = Path(manager._fetch_lock_path(symbol, timeframe))
    child_script = (
        "import sys; import portalocker\n"
        "try:\n"
        "    with portalocker.Lock(sys.argv[1], timeout=0, fail_when_locked=True):\n"
        "        pass\n"
        "except portalocker.exceptions.LockException:\n"
        "    sys.exit(23)\n"
    )

    def child_attempt():
        return subprocess.run(
            [sys.executable, "-c", child_script, str(path)],
            check=False, capture_output=True, timeout=10,
        ).returncode

    async with manager._acquire_fetch_lock(symbol, timeframe):
        original_inode = path.stat().st_ino
        assert child_attempt() == 23
    assert path.stat().st_ino == original_inode
    assert child_attempt() == 0

    restarted = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
    )
    async with restarted._acquire_fetch_lock(symbol, timeframe):
        assert path.stat().st_ino == original_inode
        assert child_attempt() == 23


class FakeExchange:
    id = "fake"

    def __init__(self):
        self._sleep = 0.02

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: int | None = None,
        limit: int | None = None,
        params=None,
    ) -> List[List[float]]:
        await asyncio.sleep(self._sleep)
        step = 60_000 if timeframe == "1m" else 60_000
        start = since or int(time.time() * 1000) - step * 5
        lim = limit or 5
        out = []
        for i in range(lim):
            ts = start + i * step
            out.append([ts, 1.0, 1.0, 1.0, 1.0, 1.0])
        return out


def _fake_paginated(
    self, symbol, since_ms, end_exclusive_ms, *, timeframe=None, tf=None, on_batch=None
):
    step = 60_000
    start = since_ms
    end = end_exclusive_ms
    rows = []
    ts = start
    while ts < end:
        rows.append((ts, 1.0, 1.0, 1.0, 1.0, 1.0))
        ts += step
    arr = np.array(rows, dtype=CANDLE_DTYPE)
    if on_batch:
        on_batch(arr)
    return arr


@pytest.mark.asyncio
async def test_concurrent_refresh_no_deadlock(tmp_path):
    cache_dir = tmp_path / "caches"
    symbols = ["BTC/USDC:USDC", "ETH/USDC:USDC", "SOL/USDC:USDC", "DOGE/USDC:USDC"]

    cm1 = CandlestickManager(
        exchange=FakeExchange(),
        exchange_name="hyperliquid",
        cache_dir=str(cache_dir),
        default_window_candles=5,
    )
    cm2 = CandlestickManager(
        exchange=FakeExchange(),
        exchange_name="hyperliquid",
        cache_dir=str(cache_dir),
        default_window_candles=5,
    )

    # Monkeypatch fetch to avoid network requests and keep deterministic timing
    async def fake_fetch(
        self, symbol, since_ms, end_exclusive_ms, *, timeframe=None, tf=None, on_batch=None
    ):
        await asyncio.sleep(0.01)
        return _fake_paginated(
            self, symbol, since_ms, end_exclusive_ms, timeframe=timeframe, tf=tf, on_batch=on_batch
        )

    cm1._fetch_ohlcv_paginated = fake_fetch.__get__(cm1, CandlestickManager)
    cm2._fetch_ohlcv_paginated = fake_fetch.__get__(cm2, CandlestickManager)

    async def run_manager(cm: CandlestickManager):
        for sym in symbols:
            await cm.refresh(sym)

    await asyncio.wait_for(asyncio.gather(run_manager(cm1), run_manager(cm2)), timeout=5.0)

    for sym in symbols:
        assert sym in cm1._cache
        assert sym in cm2._cache

    assert cm1._held_fetch_locks == {}
    assert cm2._held_fetch_locks == {}


@pytest.mark.asyncio
async def test_fetch_lock_watchdog_logs_stale_local_holder_without_release(tmp_path, caplog):
    cache_dir = tmp_path / "caches"
    cm = CandlestickManager(
        exchange=FakeExchange(),
        exchange_name="hyperliquid",
        cache_dir=str(cache_dir),
        default_window_candles=5,
    )
    cm._lock_hold_timeout_seconds = 0.01
    cm.debug_level = 1
    key = ("BTC/USDC:USDC", "1m")
    lock_path = cm._fetch_lock_path(*key)

    with caplog.at_level(logging.WARNING, logger="passivbot.candlestick_manager"):
        async with cm._acquire_fetch_lock(*key):
            with open(lock_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            assert payload["pid"]
            assert payload["symbol"] == key[0]
            assert payload["timeframe"] == key[1]

            await asyncio.sleep(0.03)
            assert key in cm._held_fetch_locks

    assert key not in cm._held_fetch_locks
    warning = next(
        record for record in caplog.records if "fetch_lock_hold_timeout" in record.message
    )
    assert "called_by=" in warning.message
    assert "exchange=fake" in warning.message
    assert "symbol=BTC" in warning.message
    assert "timeframe=1m" in warning.message
    assert "owner=pid=" in warning.message
    assert "task=" in warning.message
    assert "attempt=1" in warning.message
    assert "held_s=" in warning.message
    assert "lock_path=" not in warning.message
    assert warning.message.count("exchange=fake") == 1
    assert warning.message.count("symbol=BTC") == 1
    assert warning.message.count("timeframe=1m") == 1
    assert "held_seconds=" not in warning.message
    assert "action=holder_still_active" not in warning.message
    rendered = f"2026-07-15 12:34:56,789 WARNING passivbot.candlestick_manager {warning.message}"
    assert len(rendered) <= 240


@pytest.mark.asyncio
async def test_reentrant_fetch_lock_does_not_suppress_body_exception_when_record_missing(
    tmp_path,
):
    cm = CandlestickManager(
        exchange=FakeExchange(),
        exchange_name="hyperliquid",
        cache_dir=str(tmp_path / "caches"),
        default_window_candles=5,
    )
    key = ("BTC/USDC:USDC", "1m")

    async with cm._acquire_fetch_lock(*key):
        outer_record = cm._held_fetch_locks[key]
        try:
            with pytest.raises(RuntimeError, match="body failure"):
                async with cm._acquire_fetch_lock(*key):
                    cm._held_fetch_locks.pop(key)
                    raise RuntimeError("body failure")
        finally:
            cm._held_fetch_locks[key] = outer_record

    assert cm._held_fetch_locks == {}


@pytest.mark.asyncio
async def test_fetch_lock_is_reentrant_only_for_owning_task(tmp_path):
    cm = CandlestickManager(
        exchange=FakeExchange(),
        exchange_name="hyperliquid",
        cache_dir=str(tmp_path / "caches"),
        default_window_candles=5,
    )
    key = ("BTC/USDC:USDC", "1m")
    contender_entered = asyncio.Event()

    async def contend_for_lock():
        async with cm._acquire_fetch_lock(*key):
            contender_entered.set()

    async with cm._acquire_fetch_lock(*key):
        owner_record = cm._held_fetch_locks[key]
        assert owner_record.owner_task is asyncio.current_task()

        # Nested acquisition by the owning task remains reentrant.
        async with cm._acquire_fetch_lock(*key):
            assert cm._held_fetch_locks[key].count == 2
        assert cm._held_fetch_locks[key].count == 1

        # A separate task using the same manager must wait.
        contender = asyncio.create_task(contend_for_lock())
        await asyncio.sleep(cm._lock_backoff_initial * 1.5)
        assert not contender_entered.is_set()

    await asyncio.wait_for(contender, timeout=1.0)
    assert contender_entered.is_set()
    assert cm._held_fetch_locks == {}


def test_read_lockfile_owner_defaults_to_full_context_for_stale_waiting(tmp_path):
    cm = CandlestickManager(
        exchange=FakeExchange(),
        exchange_name="hyperliquid",
        cache_dir=str(tmp_path / "caches"),
        default_window_candles=5,
    )
    path = tmp_path / "fetch.lock"
    path.write_text(
        json.dumps(
            {
                "pid": 1234,
                "exchange": "hyperliquid",
                "symbol": "BTC/USDC:USDC",
                "timeframe": "1m",
                "task": "candle-refresh",
                "attempt": 2,
                "acquired_at": time.time() - 1.0,
            }
        ),
        encoding="utf-8",
    )

    owner = cm._read_lockfile_owner(str(path))
    compact_owner = cm._read_lockfile_owner(str(path), compact=True)

    assert "pid=1234" in owner
    assert "exchange=hyperliquid" in owner
    assert "symbol=BTC/USDC:USDC" in owner
    assert "timeframe=1m" in owner
    assert "task=candle-refresh" in owner
    assert "attempt=2" in owner
    assert "held_s=" in owner
    assert "exchange=" not in compact_owner
    assert "symbol=" not in compact_owner
    assert "timeframe=" not in compact_owner


@pytest.mark.asyncio
async def test_fetch_lock_wait_aborts_when_shutdown_requested(tmp_path):
    cache_dir = tmp_path / "caches"
    key = ("BTC/USDC:USDC", "1m")
    holder = CandlestickManager(
        exchange=FakeExchange(),
        exchange_name="hyperliquid",
        cache_dir=str(cache_dir),
        default_window_candles=5,
    )
    checks = 0

    def stop_requested():
        nonlocal checks
        checks += 1
        return checks >= 2

    waiter = CandlestickManager(
        exchange=FakeExchange(),
        exchange_name="hyperliquid",
        cache_dir=str(cache_dir),
        default_window_candles=5,
        stop_requested_callback=stop_requested,
    )

    async with holder._acquire_fetch_lock(*key):
        with pytest.raises(asyncio.CancelledError):
            async with waiter._acquire_fetch_lock(*key):
                pass

    assert checks >= 2
    assert waiter._held_fetch_locks == {}


@pytest.mark.asyncio
async def test_stalled_refresh_preserves_pages_releases_lock_and_ws_can_extend(tmp_path):
    cm = CandlestickManager(
        exchange=FakeExchange(), exchange_name="kucoin", cache_dir=str(tmp_path),
        default_window_candles=5, archive_enabled=False,
    )
    minute = 60_000
    cm._now_ms_callback = lambda: 1000 * minute + 1_000
    cm._ccxt_page_overlap_candles = 1
    calls = []

    async def repeated_tail(_symbol, since, _limit, **_kwargs):
        calls.append(since)
        assert len(calls) <= 2
        return [[i * minute, 100, 103, 99, 100 if len(calls) == 1 else 102, 1] for i in (995, 996, 997)]

    cm._ccxt_fetch_ohlcv_once = repeated_tail
    symbol = "SPARSE/USDT:USDT"
    await cm.refresh(symbol)
    assert len(calls) == 2
    assert cm._held_fetch_locks == {}
    assert cm.get_last_final_ts(symbol) == 997 * minute
    assert 998 * minute not in set(cm._cache[symbol]["ts"])
    assert cm._cache[symbol][-1]["c"] == 102

    # A successor-proven WS row can extend the preserved REST basis after
    # pagination yields; the missing open tail was never fabricated.
    assert await cm.ingest_live_ws_ohlcv(
        symbol, [[998 * minute, 100, 102, 99, 101, 1]], now_ms=999 * minute - 1_000,
    ) == 0
    assert await cm.ingest_live_ws_ohlcv(
        symbol, [[999 * minute, 101, 101, 101, 101, 0]], now_ms=999 * minute + 1_000,
    ) == 1
    assert cm.get_last_final_ts(symbol) == 998 * minute
    assert cm._held_fetch_locks == {}


@pytest.mark.asyncio
async def test_live_fetch_budget_cancels_fetch_releases_lock_and_allows_retry(tmp_path):
    exchange = FakeExchange()
    exchange._sleep = 10.0
    cm = CandlestickManager(
        exchange=exchange, exchange_name="fake", cache_dir=str(tmp_path),
        default_window_candles=5, archive_enabled=False,
    )
    with cm.remote_fetch_budget(0.02):
        with pytest.raises(TimeoutError, match="budget expired"):
            await cm.refresh("BTC/USDT:USDT")
    assert cm._held_fetch_locks == {}

    # The deadline is caller-owned; a subsequent pass can acquire and fetch.
    exchange._sleep = 0.0
    await asyncio.wait_for(cm.refresh("BTC/USDT:USDT"), timeout=1.0)
    assert cm._held_fetch_locks == {}
    assert cm.get_last_final_ts("BTC/USDT:USDT") is not None


@pytest.mark.asyncio
async def test_live_fetch_budget_bounds_contended_lock_wait(tmp_path):
    holder = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
    )
    waiter = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
    )
    key = ("BTC/USDT:USDT", "1m")
    async with holder._acquire_fetch_lock(*key):
        started = time.monotonic()
        with waiter.remote_fetch_budget(0.02):
            with pytest.raises(TimeoutError):
                async with waiter._acquire_fetch_lock(*key):
                    pytest.fail("contender acquired the holder's lock")
        assert time.monotonic() - started < 0.25
        assert key in holder._held_fetch_locks
    assert waiter._held_fetch_locks == {}


@pytest.mark.asyncio
async def test_fetch_lock_preserves_index_write_contention_and_releases(tmp_path):
    import portalocker

    owner = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
    )
    successor = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
    )
    symbol = "BTC/USDT:USDT"
    key = (symbol, "1m")
    owner._ensure_symbol_index(symbol)
    owner._save_index(symbol)

    index_lock_path = owner._index_path(symbol) + ".lock"
    with portalocker.Lock(index_lock_path, timeout=0, fail_when_locked=True):
        write_error = None
        with pytest.raises(portalocker.exceptions.LockException) as failure:
            async with owner._acquire_fetch_lock(*key):
                try:
                    with owner._index_write_lock(owner._index_path(symbol)):
                        pass
                except portalocker.exceptions.LockException as exc:
                    write_error = exc
                    raise
        assert failure.value is write_error
        assert owner._held_fetch_locks == {}

        with successor.remote_fetch_budget(0.1):
            async with successor._acquire_fetch_lock(*key):
                assert key in successor._held_fetch_locks
    assert successor._held_fetch_locks == {}


@pytest.mark.asyncio
async def test_live_budget_shared_by_children_preserves_cache_reads_after_expiry(tmp_path):
    cm = CandlestickManager(
        exchange=FakeExchange(), exchange_name="fake", cache_dir=str(tmp_path),
        default_window_candles=5, archive_enabled=False,
    )
    minute = 60_000
    cm._now_ms_callback = lambda: 1000 * minute + 1000
    symbol = "CACHED/USDT:USDT"
    rows = np.array([(i * minute, 1, 1, 1, 1, 1) for i in range(995, 1000)], dtype=CANDLE_DTYPE)
    cm._cache[symbol] = rows.copy()

    async def after_expiry():
        await asyncio.sleep(0.03)
        with pytest.raises(TimeoutError):
            await cm._ccxt_fetch_ohlcv_once("MISSING/USDT:USDT", 995 * minute, 5)
        # A later/narrower scope must not renew the inherited exhausted budget.
        with cm.remote_fetch_budget(10.0):
            with pytest.raises(TimeoutError):
                cm._remote_fetch_time_remaining()
        return await cm.get_candles(
            symbol, start_ts=995 * minute, end_ts=999 * minute,
            allow_remote_fetch=False, standardize=False,
        )

    with cm.remote_fetch_budget(0.01):
        task = asyncio.create_task(after_expiry())
        result = await task
    np.testing.assert_array_equal(result, rows)
    assert cm._remote_fetch_time_remaining() is None


@pytest.mark.asyncio
async def test_cancel_at_lock_acquisition_releases_for_next_owner(tmp_path, monkeypatch):
    import portalocker

    cm = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
    )
    successor = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
    )
    original_acquire = portalocker.Lock.acquire
    loop = asyncio.get_running_loop()
    owner = None
    cancel_once = True

    def acquire_then_cancel(lock, *args, **kwargs):
        nonlocal cancel_once
        result = original_acquire(lock, *args, **kwargs)
        if cancel_once:
            cancel_once = False
            loop.call_soon_threadsafe(owner.cancel)
        return result

    monkeypatch.setattr(portalocker.Lock, "acquire", acquire_then_cancel)
    key = ("BTC/USDT:USDT", "1m")

    async def hold():
        async with cm._acquire_fetch_lock(*key):
            await asyncio.sleep(10)

    owner = asyncio.create_task(hold())
    with pytest.raises(asyncio.CancelledError):
        await owner
    assert cm._held_fetch_locks == {}
    with successor.remote_fetch_budget(0.1):
        async with successor._acquire_fetch_lock(*key):
            assert key in successor._held_fetch_locks
    assert successor._held_fetch_locks == {}


@pytest.mark.asyncio
async def test_live_timeout_preserves_successful_pages_for_restart(tmp_path):
    minute = 60_000

    class SlowSecondPage(FakeExchange):
        def __init__(self):
            self.calls = 0

        async def fetch_ohlcv(self, symbol, **kwargs):
            self.calls += 1
            if self.calls > 1:
                await asyncio.sleep(10)
            return [[i * minute, 1, 1, 1, 1, 1] for i in range(995, 998)]

    cm = CandlestickManager(
        exchange=SlowSecondPage(), exchange_name="fake", cache_dir=str(tmp_path),
        default_window_candles=5, archive_enabled=False,
    )
    cm._now_ms_callback = lambda: 1000 * minute + 1000
    symbol = "PARTIAL/USDT:USDT"
    with cm.remote_fetch_budget(0.02):
        with pytest.raises(TimeoutError):
            await cm.refresh(symbol)
    assert cm._held_fetch_locks == {}
    assert cm.get_last_final_ts(symbol) == 997 * minute

    restarted = CandlestickManager(
        exchange=None, exchange_name="fake", cache_dir=str(tmp_path),
        default_window_candles=5, archive_enabled=False,
    )
    restarted._now_ms_callback = cm._now_ms_callback
    rows = await restarted.get_candles(
        symbol, start_ts=995 * minute, end_ts=999 * minute,
        allow_remote_fetch=False, standardize=False,
    )
    assert rows["ts"].tolist() == [i * minute for i in range(995, 998)]


@pytest.mark.asyncio
async def test_live_warmup_spaces_transport_starts_after_a_busy_slot(tmp_path, monkeypatch):
    import passivbot as pb
    from config.schema import get_expanded_config_prototype

    symbols = ["A/USDT:USDT", "B/USDT:USDT", "C/USDT:USDT"]
    monkeypatch.setattr(
        pb, "compute_live_warmup_windows",
        lambda *args, **kwargs: (dict.fromkeys(symbols, 12), {}, {}),
    )
    starts = []
    events = []

    class Exchange:
        id = "bybit"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            starts.append(time.monotonic())
            if len(starts) == 1:
                # The two queued requests could both spend their spacing delay here.
                await asyncio.sleep(0.15)
            return [[since + i * 60_000, 1, 2, 1, 1, 1] for i in range(100)]

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.exchange = "bybit"
    bot.config = get_expanded_config_prototype()
    bot.approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
    bot.get_current_n_positions = bot.get_max_n_positions = lambda pside: 0
    bot.stop_signal_received = False
    with CandlestickManager(
        exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False,
        max_concurrent_requests=1, remote_fetch_min_interval_ms=40,
        remote_fetch_callback=events.append,
    ) as cm:
        bot.cm = cm
        await bot.warmup_candles_staggered(
            symbols_override=symbols, skip_jitter=True, context="trading-ready warmup"
        )

    assert len(starts) == 3
    assert starts[2] - starts[1] >= 0.039
    assert [e["stage"] for e in events if e["kind"] == "ccxt_fetch_ohlcv"] == [
        "start", "ok", "start", "ok", "start", "ok",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [None, 2])
async def test_queued_requests_observe_new_and_extended_backoff(tmp_path, monkeypatch, cap):
    from types import SimpleNamespace
    from ccxt.base.errors import RateLimitExceeded

    clock = [10.0]
    monkeypatch.setattr(
        "candlestick_manager.time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time)
    )
    starts = []
    spacing = asyncio.Event()

    class Exchange:
        id = "bybit"

        async def fetch_ohlcv(self, symbol, **kwargs):
            starts.append((symbol, clock[0], cm.is_rate_limited()))
            if symbol == "A":
                await spacing.wait()
                raise RateLimitExceeded("429")
            return []

    cm = CandlestickManager(
        exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False,
        max_concurrent_requests=cap, remote_fetch_min_interval_ms=40,
    )

    async def sleep(seconds, *, stage):
        if stage == "remote_fetch_spacing":
            # A receives a 429 while B waits for its turn.
            spacing.set()
            await asyncio.sleep(0)
        elif stage == "rate_limit_backoff" and cm._rate_limit_count == 1:
            await cm._set_global_rate_limit(7.0)
        clock[0] += seconds

    monkeypatch.setattr(cm, "_sleep_interruptible", sleep)
    async with asyncio.timeout(2):
        results = await asyncio.gather(
            *(cm._ccxt_fetch_ohlcv_once(s, 60_000, 1, retry=False) for s in "ABC"),
            return_exceptions=True,
        )
    assert isinstance(results[0], OhlcvFetchError)
    assert results[1:] == [[], []]
    assert len(starts) == 3
    assert not any(limited for _, _, limited in starts)
    assert cm._rate_limit_count == 2
    assert starts[1][1] >= 17.0
    assert starts[2][1] - starts[1][1] == pytest.approx(0.04)


@pytest.mark.asyncio
async def test_queued_budget_and_cancellation_do_not_claim_a_start(tmp_path):
    events = []
    entered, release = asyncio.Event(), asyncio.Event()

    class Exchange:
        id = "fixture"

        async def fetch_ohlcv(self, symbol, **kwargs):
            entered.set()
            await release.wait()
            return []

    cm = CandlestickManager(
        exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False,
        max_concurrent_requests=1, remote_fetch_callback=events.append,
    )
    holder = asyncio.create_task(cm._ccxt_fetch_ohlcv_once("A", 60_000, 1))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        with cm.remote_fetch_budget(0.02), pytest.raises(TimeoutError):
            await cm._ccxt_fetch_ohlcv_once("B", 60_000, 1)
        waiter = asyncio.create_task(cm._ccxt_fetch_ohlcv_once("C", 60_000, 1))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert not holder.done()
    finally:
        release.set()
        await holder
    await asyncio.wait_for(cm._ccxt_fetch_ohlcv_once("D", 60_000, 1), timeout=1)
    assert [(e["symbol"], e["stage"]) for e in events] == [
        ("A", "start"), ("A", "ok"), ("D", "start"), ("D", "ok"),
    ]
    assert not cm._rest_failure_deadlines


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [None, 2])
async def test_zero_spacing_allows_overlapping_requests(tmp_path, cap):
    started = set()
    both = asyncio.Event()

    class Exchange:
        id = "fixture"

        async def fetch_ohlcv(self, symbol, **kwargs):
            started.add(symbol)
            if len(started) == 2:
                both.set()
            await both.wait()
            return []

    cm = CandlestickManager(
        exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False,
        max_concurrent_requests=cap, remote_fetch_min_interval_ms=0,
    )
    async with asyncio.timeout(1):
        await asyncio.gather(*(cm._ccxt_fetch_ohlcv_once(s, 60_000, 1) for s in "AB"))
    assert started == {"A", "B"}


@pytest.mark.asyncio
async def test_spacing_starts_after_synchronous_start_observer(tmp_path, monkeypatch):
    clock = [10.0]
    starts = []
    monkeypatch.setattr("candlestick_manager.time.monotonic", lambda: clock[0])

    class Exchange:
        id = "fixture"

        async def fetch_ohlcv(self, symbol, **kwargs):
            starts.append(clock[0])
            return []

    def observe(event):
        if event["stage"] == "start" and event["symbol"] == "A":
            clock[0] += 1.0

    async def sleep(seconds, *, stage):
        clock[0] += seconds

    cm = CandlestickManager(
        exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False,
        remote_fetch_min_interval_ms=40, remote_fetch_callback=observe,
    )
    monkeypatch.setattr(cm, "_sleep_interruptible", sleep)
    for symbol in "AB":
        await cm._ccxt_fetch_ohlcv_once(symbol, 60_000, 1)
    assert starts == pytest.approx([11.0, 11.04])


@pytest.mark.asyncio
async def test_budget_timeout_emits_terminal_remote_fetch_diagnostic_without_retry(tmp_path):
    exchange = FakeExchange()
    exchange._sleep = 10.0
    events = []
    cm = CandlestickManager(
        exchange=exchange, exchange_name="fake", cache_dir=str(tmp_path),
        archive_enabled=False, remote_fetch_callback=events.append,
    )
    with cm.remote_fetch_budget(0.02):
        with pytest.raises(TimeoutError, match="budget expired"):
            await cm._ccxt_fetch_ohlcv_once("BTC/USDT:USDT", 995 * 60_000, 5)
    requests = [event for event in events if event.get("kind") == "ccxt_fetch_ohlcv"]
    assert [event["stage"] for event in requests] == ["start", "budget_expired"]
    assert requests[1]["budget_expired"] is True
    assert requests[1]["attempt"] == 1
    assert requests[1]["error_type"] == "TimeoutError"
    assert requests[1]["elapsed_ms"] >= 0
    assert requests[0]["symbol"] == requests[1]["symbol"] == "BTC/USDT:USDT"
    assert requests[0]["tf"] == requests[1]["tf"] == "1m"
    assert requests[0]["since_ts"] == requests[1]["since_ts"]
    assert cm._rest_failure_deadlines == {}


@pytest.mark.asyncio
async def test_genuine_transport_timeout_within_budget_still_emits_error_stage(tmp_path):
    class TransportTimeoutExchange(FakeExchange):
        async def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=None, params=None):
            raise TimeoutError("exchange socket timed out")

    events = []
    cm = CandlestickManager(
        exchange=TransportTimeoutExchange(),
        exchange_name="fake",
        cache_dir=str(tmp_path),
        archive_enabled=False,
        remote_fetch_callback=events.append,
    )
    with cm.remote_fetch_budget(5.0):
        with pytest.raises(OhlcvFetchError):
            await cm._ccxt_fetch_ohlcv_once(
                "BTC/USDT:USDT", 995 * 60_000, 5, retry=False
            )
    requests = [event for event in events if event.get("kind") == "ccxt_fetch_ohlcv"]
    assert [event["stage"] for event in requests] == ["start", "error"]
    assert "budget_expired" not in requests[1]
    assert requests[1]["attempt"] == 1
    assert requests[1]["error_type"] == "TimeoutError"
    assert requests[1]["elapsed_ms"] >= 0
    assert cm._rest_failure_deadlines != {}


@pytest.mark.asyncio
async def test_budget_expiry_during_spacing_wait_does_not_emit_orphan_error(tmp_path):
    events = []
    cm = CandlestickManager(
        exchange=FakeExchange(),
        cache_dir=str(tmp_path),
        archive_enabled=False,
        remote_fetch_min_interval_ms=1.0,
        remote_fetch_callback=events.append,
    )
    acquired, release = asyncio.Event(), asyncio.Event()

    async def hold_spacing_lock():
        async with cm._remote_fetch_spacing_lock:
            acquired.set()
            await release.wait()

    holder = asyncio.create_task(hold_spacing_lock())
    await acquired.wait()
    try:
        with cm.remote_fetch_budget(0.02):
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(
                    cm._ccxt_fetch_ohlcv_once("BTC/USDT:USDT", 60_000, 2), timeout=0.3
                )
    finally:
        release.set()
        await holder
    assert [event for event in events if event.get("kind") == "ccxt_fetch_ohlcv"] == []


@pytest.mark.asyncio
async def test_budget_expiry_during_start_callback_skips_exchange_and_emits_paired_terminal(
    tmp_path,
):
    fetch_calls = []

    class CountingExchange(FakeExchange):
        async def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=None, params=None):
            fetch_calls.append((symbol, timeframe, since, limit))
            return [[int(since or 0), 1.0, 1.0, 1.0, 1.0, 1.0]]

    events = []

    def slow_start_callback(event):
        events.append(event)
        if event.get("kind") == "ccxt_fetch_ohlcv" and event.get("stage") == "start":
            time.sleep(0.08)

    cm = CandlestickManager(
        exchange=CountingExchange(),
        exchange_name="fake",
        cache_dir=str(tmp_path),
        archive_enabled=False,
        remote_fetch_callback=slow_start_callback,
    )
    with cm.remote_fetch_budget(0.03):
        with pytest.raises(TimeoutError, match="budget expired"):
            await cm._ccxt_fetch_ohlcv_once("BTC/USDT:USDT", 995 * 60_000, 5)
    assert fetch_calls == []
    requests = [event for event in events if event.get("kind") == "ccxt_fetch_ohlcv"]
    assert [event["stage"] for event in requests] == ["start", "budget_expired"]
    assert requests[1]["budget_expired"] is True
    assert requests[1]["error_type"] == "TimeoutError"
    assert cm._rest_failure_deadlines == {}


@pytest.mark.asyncio
async def test_live_budget_bounds_spacing_lock_wait_without_cancelling_holder(tmp_path):
    cm = CandlestickManager(
        exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False,
        remote_fetch_min_interval_ms=1.0,
    )
    acquired, release = asyncio.Event(), asyncio.Event()

    async def hold_spacing_lock():
        async with cm._remote_fetch_spacing_lock:
            acquired.set()
            await release.wait()

    holder = asyncio.create_task(hold_spacing_lock())
    await acquired.wait()
    started = time.monotonic()
    try:
        with cm.remote_fetch_budget(0.02):
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(
                    cm._ccxt_fetch_ohlcv_once("BTC/USDT:USDT", 60_000, 2), timeout=0.3
                )
        assert time.monotonic() - started < 0.12
        assert cm._remote_fetch_spacing_lock.locked()
        assert not holder.done()
    finally:
        release.set()
        await holder
    assert not cm._remote_fetch_spacing_lock.locked()


@pytest.mark.asyncio
async def test_archive_http_body_obeys_budget_and_emits_terminal_event(tmp_path):
    closed = []
    events = []

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            closed.append(True)

        def raise_for_status(self):
            pass

        async def read(self):
            await asyncio.sleep(0.15)
            return b"late"

    class Session:
        def get(self, _url):
            return Response()

    cm = CandlestickManager(
        exchange=None, cache_dir=str(tmp_path), remote_fetch_callback=events.append,
    )

    async def get_session():
        return Session()

    cm._get_http_session = get_session
    started = time.monotonic()
    with cm.remote_fetch_budget(0.02):
        with pytest.raises(TimeoutError):
            await cm._archive_fetch_bytes("https://archive.invalid/day.zip")
    assert time.monotonic() - started < 0.12
    assert closed == [True]
    assert [event["stage"] for event in events] == ["start", "error"]
    assert events[-1]["error_type"] == "TimeoutError"
    assert events[-1]["elapsed_ms"] >= 0


@pytest.mark.asyncio
async def test_archive_prefetch_budget_keeps_completed_days_and_stops_new_batches(tmp_path, monkeypatch):
    clock = [100.0]

    class DeadlineClock:
        def monotonic(self):
            return clock[0]

        def __getattr__(self, name):
            return getattr(time, name)

    # Isolate the manager's deadline clock from filesystem/index setup time.
    # asyncio still uses its real clock to time out and cancel the blocked day.
    monkeypatch.setattr("candlestick_manager.time", DeadlineClock())
    cm = CandlestickManager(exchange=None, exchange_name="test", cache_dir=str(tmp_path))
    cm._archive_supported = lambda: True
    day_ms, minute = 86_400_000, 60_000
    first = 1_577_836_800_000  # 2020-01-01 UTC
    rows = np.array([
        (first + i * minute, 1, 1, 1, 1, 1) for i in range(1440)
    ], dtype=CANDLE_DTYPE)
    started_days, cancelled_days, events = [], [], []
    cm._remote_fetch_callback = events.append

    async def fetch_day(_symbol, day):
        started_days.append(day)
        if day == "2020-01-01":
            return rows
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled_days.append(day)
            clock[0] += 0.031
            raise

    cm._archive_fetch_day = fetch_day
    symbol = "BTC/USDT:USDT"
    with cm.remote_fetch_budget(0.03):
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                cm._prefetch_archives_for_range(
                    symbol, first, first + 3 * day_ms - minute, parallel_days=2,
                ),
                timeout=5.0,
            )
        # The expired remote budget does not prevent a factual local read.
        cached = await cm.get_candles(
            symbol, start_ts=first, end_ts=first + day_ms - minute,
            allow_remote_fetch=False, standardize=False,
        )
    assert clock[0] == 100.031
    assert started_days == ["2020-01-01", "2020-01-02"]
    assert cancelled_days == ["2020-01-02"]
    np.testing.assert_array_equal(cached, rows)
    persisted_index = json.loads(open(cm._index_path(symbol)).read())
    assert "2020-01-01" in persisted_index["shards"]
    assert "2020-01-03" not in persisted_index["shards"]
    assert events[-1]["stage"] == "error"
    assert events[-1]["kind"] == "archive_prefetch"
    restarted = CandlestickManager(exchange=None, exchange_name="test", cache_dir=str(tmp_path))
    from_disk = await restarted.get_candles(
        symbol, start_ts=first, end_ts=first + day_ms - minute,
        allow_remote_fetch=False, standardize=False,
    )
    np.testing.assert_array_equal(from_disk, rows)


@pytest.mark.asyncio
async def test_cancelled_archive_prefetch_drains_all_current_children(tmp_path):
    cm = CandlestickManager(exchange=None, cache_dir=str(tmp_path))
    cm._archive_supported = lambda: True
    day_ms, minute = 86_400_000, 60_000
    first = 1_577_836_800_000
    entered, finished = [], []
    both_started = asyncio.Event()

    async def fetch_day(_symbol, day):
        entered.append(day)
        if len(entered) == 2:
            both_started.set()
        try:
            await asyncio.sleep(10)
        finally:
            finished.append(day)

    cm._archive_fetch_day = fetch_day
    task = asyncio.create_task(cm._prefetch_archives_for_range(
        "BTC/USDT:USDT", first, first + 3 * day_ms - minute, parallel_days=2,
    ))
    await asyncio.wait_for(both_started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sorted(finished) == sorted(entered) == ["2020-01-01", "2020-01-02"]


@pytest.mark.asyncio
async def test_second_manager_merges_canonical_shard_when_first_skipped_index_publication(
    tmp_path,
):
    import portalocker

    symbol = "BTC/USDT:USDT"
    day_ts = 1_704_067_200_000  # 2024-01-01T00:00:00Z
    row_a = np.array([(day_ts, 100.0, 101.0, 99.0, 100.5, 10.0)], dtype=CANDLE_DTYPE)
    row_b = np.array([(day_ts + 60_000, 100.5, 102.0, 100.0, 101.5, 12.0)], dtype=CANDLE_DTYPE)

    mgr_a = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)
    mgr_b = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)

    # Manager B primes its shard listing cache while the day shard is still absent.
    assert mgr_b._iter_shard_paths(symbol, tf="1m") == {}

    # Hold the index lock so Manager A persists row_a's .npy shard but skips index publication.
    idx_path = mgr_a._index_path(symbol, tf="1m")
    os.makedirs(os.path.dirname(idx_path), exist_ok=True)
    holder = portalocker.Lock(idx_path + ".lock", timeout=0, fail_when_locked=True)
    holder.acquire()
    try:
        async with mgr_a._acquire_fetch_lock(symbol, "1m"):
            mgr_a._persist_rest_minute_batch(
                symbol, row_a, row_a, last_refresh_ms=day_ts, defer_index=False
            )
    finally:
        holder.release()

    # Manager B writes disjoint row_b for the same day under the serialized fetch lock;
    # it MUST merge against A's canonical .npy shard rather than overwriting it.
    async with mgr_b._acquire_fetch_lock(symbol, "1m"):
        mgr_b._persist_rest_minute_batch(
            symbol, row_b, row_b, last_refresh_ms=day_ts + 60_000, defer_index=False
        )

    shard_path = mgr_b._shard_path(symbol, "2024-01-01", tf="1m")
    loaded = mgr_b._load_shard(shard_path, strict=True)
    assert loaded["ts"].tolist() == [day_ts, day_ts + 60_000]


def test_save_index_propagates_wrapped_eio_and_write_blocking_io_and_cleans_tmp(
    tmp_path, monkeypatch
):
    import errno
    import portalocker

    symbol = "BTC/USDT:USDT"
    cm = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)
    cm._ensure_symbol_index(symbol)
    idx_path = cm._index_path(symbol, tf="1m")

    # 1. Wrapped OSError(EIO) inside AlreadyLocked must propagate, NOT be masked as contention.
    class _EioLock:
        def __enter__(self):
            raise portalocker.exceptions.AlreadyLocked(OSError(errno.EIO, "disk I/O error"))

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(cm, "_index_write_lock", lambda _p: _EioLock())
    with pytest.raises(portalocker.exceptions.AlreadyLocked):
        cm._save_index(symbol, tf="1m")

    # 2. BlockingIOError during _atomic_write_bytes (fsync) must propagate and unlink .tmp.
    monkeypatch.undo()
    monkeypatch.setattr(
        os,
        "fsync",
        lambda _fd: (_ for _ in ()).throw(BlockingIOError(errno.EAGAIN, "write stalled")),
    )
    with pytest.raises(BlockingIOError):
        cm._save_index(symbol, tf="1m")
    assert not os.path.exists(f"{idx_path}.tmp")


def test_index_write_contention_emits_structured_live_event_independently_of_caplog(tmp_path):
    import portalocker
    from types import SimpleNamespace
    from live.event_bus import EventTypes, LiveEvent, LiveEventPipeline, ReasonCodes
    from live import event_emitters

    class _ListSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    structured = _ListSink()
    pipeline = LiveEventPipeline(structured_sinks=[structured])
    bot = SimpleNamespace(
        _live_event_pipeline=pipeline,
        _emit_live_event=lambda kind, **kwargs: pipeline.emit(LiveEvent(kind, **kwargs)),
    )
    symbol = "BTC/USDT:USDT"
    cm = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)
    cm.set_index_contention_observer(
        lambda payload: event_emitters.emit_candle_index_write_contended_event(bot, payload)
    )
    cm._ensure_symbol_index(symbol)
    idx_path = cm._index_path(symbol, tf="1m")
    os.makedirs(os.path.dirname(idx_path), exist_ok=True)
    holder = portalocker.Lock(idx_path + ".lock", timeout=0, fail_when_locked=True)
    holder.acquire()
    try:
        assert cm._save_index(symbol, tf="1m") is False
        assert pipeline.flush(timeout=2.0)
    finally:
        holder.release()
        assert pipeline.close(timeout=2.0)

    contended = [
        e
        for e in structured.events
        if e.event_type == EventTypes.CACHE_FLUSH_COMPLETED
        and e.reason_code == ReasonCodes.CANDLE_INDEX_WRITE_CONTENDED
    ]
    assert len(contended) == 1
    assert contended[0].level == "warning"
    assert contended[0].status == "deferred"
    assert contended[0].symbol == symbol
    assert contended[0].data["operation"] == "save_index"
    assert contended[0].data["index_skipped"] is True


def test_cache_warmup_accumulator_excludes_contended_index_skips_from_completed_flushes():
    from live.performance_report import _CacheWarmupAccumulator

    acc = _CacheWarmupAccumulator()
    flush_event = {
        "event_type": "cache.flush.completed",
        "status": "succeeded",
        "ts_ms": 1_700_000_000_000,
        "symbol": "BTC/USDT:USDT",
        "exchange": "fake",
        "user": "u1",
        "data": {"persisted_rows": 10, "elapsed_ms": 12.5, "shards_written": 1},
    }
    skip_event = {
        "event_type": "cache.flush.completed",
        "status": "deferred",
        "reason_code": "candle_index_write_contended",
        "ts_ms": 1_700_000_005_000,
        "symbol": "BTC/USDT:USDT",
        "exchange": "fake",
        "user": "u1",
        "data": {"operation": "save_index", "timeframe": "1m", "index_skipped": True},
    }
    acc.add(row={"ts": 1_700_000_000_000, "kind": "cache.flush.completed"}, live_event=flush_event)
    acc.add(row={"ts": 1_700_000_005_000, "kind": "cache.flush.completed"}, live_event=skip_event)
    report = acc.to_dict()
    assert report["total_events"] == 1
    assert report["event_types"] == {"cache.flush.completed": 1}
    group = report["groups"][0]
    assert group["event_types"] == {"cache.flush.completed": 1}
    assert group["flush"]["persisted_rows"] == 10
    assert group["flush"]["contended_index_skips"] == 1
    assert group["flush"]["latest"]["data"]["persisted_rows"] == 10
    assert group["flush"]["latest"]["ts"] == 1_700_000_000_000


@pytest.mark.asyncio
async def test_rms_memo_revalidates_canonical_shard_rewritten_under_index_contention(tmp_path):
    import portalocker

    symbol = "BTC/USDT:USDT"
    minute = 60_000
    base_ts = 1_704_067_200_000  # 2024-01-01T00:00:00Z
    span = 5.0
    n_rows = 40
    end_ts = base_ts + (n_rows - 1) * minute

    orig_rows = np.array(
        [(base_ts + i * minute, 100.0, 101.0, 99.0, 100.0 + (i % 2) * 0.5, 10.0) for i in range(n_rows)],
        dtype=CANDLE_DTYPE,
    )
    corrected_rows = orig_rows.copy()
    corrected_rows[-1]["c"] = 180.0
    corrected_rows[-1]["h"] = 181.0

    mgr_a = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)
    mgr_b = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path), archive_enabled=False)
    mgr_a._now_ms_callback = lambda: end_ts + minute + 1_000
    mgr_b._now_ms_callback = lambda: end_ts + minute + 1_000

    # 1. Manager A persists initial canonical shard and publishes index.
    async with mgr_a._acquire_fetch_lock(symbol, "1m"):
        mgr_a._persist_rest_minute_batch(
            symbol, orig_rows, orig_rows, last_refresh_ms=end_ts, defer_index=False
        )

    # 2. Manager B computes and caches a complete exact RMS memo at end_ts.
    first = await mgr_b.get_rms_emas(
        symbol,
        {"current": {span}},
        end_ts=end_ts,
        forager_max_age_ms=0,
        allow_remote_fetch=False,
    )
    score_before = first["current"][span][0]

    # 3. Hold the index lock so Manager A corrects the canonical .npy shard without updating index.json.
    idx_path = mgr_a._index_path(symbol, tf="1m")
    holder = portalocker.Lock(idx_path + ".lock", timeout=0, fail_when_locked=True)
    holder.acquire()
    try:
        async with mgr_a._acquire_fetch_lock(symbol, "1m"):
            mgr_a._persist_rest_minute_batch(
                symbol, corrected_rows, corrected_rows, last_refresh_ms=end_ts, defer_index=False
            )
    finally:
        holder.release()

    # 4. Manager B queries the exact same cutoff end_ts; it MUST detect the rewritten shard
    #    and recompute the updated RMS score rather than returning its stale memo.
    second = await mgr_b.get_rms_emas(
        symbol,
        {"current": {span}},
        end_ts=end_ts,
        forager_max_age_ms=0,
        allow_remote_fetch=False,
    )
    score_after = second["current"][span][0]
    assert score_after != pytest.approx(score_before)
    assert score_after > score_before


@pytest.mark.asyncio
async def test_rms_concurrent_shard_rewrite_during_coarse_await_and_ordinary_ema_continuation(
    tmp_path, monkeypatch
):
    import portalocker

    symbol = "BTC/USDT:USDT"
    minute = 60_000
    base_ts = 1_704_067_200_000  # 2024-01-01T00:00:00Z

    # 1. Concurrent 1m canonical shard rewrite landing during awaited coarse supplementation
    #    (with unchanged index.json) MUST force reload rather than caching stale score under new fp.
    short_rows = np.array(
        [(base_ts + i * minute, 100.0, 101.0, 99.0, 100.0 + (i % 2) * 0.5, 10.0) for i in range(10)],
        dtype=CANDLE_DTYPE,
    )
    end_ts_short = base_ts + 9 * minute
    rewritten_short = short_rows.copy()
    rewritten_short[-1]["c"] = 190.0
    rewritten_short[-1]["h"] = 191.0

    mgr_writer = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c1"), archive_enabled=False)
    mgr_reader = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c1"), archive_enabled=False)
    mgr_fresh = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c1"), archive_enabled=False)
    for m in (mgr_writer, mgr_reader, mgr_fresh):
        m._now_ms_callback = lambda: end_ts_short + minute + 1_000

    async with mgr_writer._acquire_fetch_lock(symbol, "1m"):
        mgr_writer._persist_rest_minute_batch(
            symbol, short_rows, short_rows, last_refresh_ms=end_ts_short, defer_index=False
        )

    orig_supplement = mgr_reader._rms_supplemented_series
    rewrote_once = False

    async def rewrite_during_coarse_await(*args, **kwargs):
        nonlocal rewrote_once
        result = await orig_supplement(*args, **kwargs)
        if not rewrote_once:
            rewrote_once = True
            idx_path = mgr_writer._index_path(symbol, tf="1m")
            holder = portalocker.Lock(idx_path + ".lock", timeout=0, fail_when_locked=True)
            holder.acquire()
            try:
                async with mgr_writer._acquire_fetch_lock(symbol, "1m"):
                    mgr_writer._persist_rest_minute_batch(
                        symbol,
                        rewritten_short,
                        rewritten_short,
                        last_refresh_ms=end_ts_short,
                        defer_index=False,
                    )
            finally:
                holder.release()
        return result

    monkeypatch.setattr(mgr_reader, "_rms_supplemented_series", rewrite_during_coarse_await)
    span_long = 5.0  # requires > 10 candles, triggering coarse supplementation
    res_reader = await mgr_reader.get_rms_emas(
        symbol,
        {"current": {span_long}},
        end_ts=end_ts_short,
        forager_max_age_ms=0,
        allow_remote_fetch=False,
    )
    res_followup = await mgr_reader.get_rms_emas(
        symbol,
        {"current": {span_long}},
        end_ts=end_ts_short,
        forager_max_age_ms=0,
        allow_remote_fetch=False,
    )
    res_fresh = await mgr_fresh.get_rms_emas(
        symbol,
        {"current": {span_long}},
        end_ts=end_ts_short,
        forager_max_age_ms=0,
        allow_remote_fetch=False,
    )
    assert rewrote_once is True
    assert res_reader["current"][span_long][0] == pytest.approx(res_fresh["current"][span_long][0])
    assert res_followup["current"][span_long][0] == pytest.approx(res_fresh["current"][span_long][0])

    # 2. Normal local candle append + intervening RMS read MUST preserve ordinary scalar EMA continuation.
    mgr_local = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c2"), archive_enabled=False)
    mgr_ref = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c3"), archive_enabled=False)
    base_rows = np.array(
        [(base_ts + i * minute, 100.0, 101.0, 99.0, 100.0 + i * 0.5, 10.0) for i in range(40)],
        dtype=CANDLE_DTYPE,
    )
    next_row = np.array(
        [(base_ts + 40 * minute, 100.0, 101.0, 99.0, 100.0, 10.0)],
        dtype=CANDLE_DTYPE,
    )
    t_first = base_ts + 39 * minute
    t_next = base_ts + 40 * minute
    for m in (mgr_local, mgr_ref):
        m._now_ms_callback = lambda: t_first + minute + 1_000
        async with m._acquire_fetch_lock(symbol, "1m"):
            m._persist_rest_minute_batch(
                symbol, base_rows, base_rows, last_refresh_ms=t_first, defer_index=False
            )
    # Prime ordinary span-3 close EMA on both managers at t_first, plus RMS memo on mgr_local.
    ema_local_1 = await mgr_local.get_latest_ema_close(symbol, 3.0, allow_remote_fetch=False)
    ema_ref_1 = await mgr_ref.get_latest_ema_close(symbol, 3.0, allow_remote_fetch=False)
    assert ema_local_1 == pytest.approx(ema_ref_1)
    await mgr_local.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=t_first, forager_max_age_ms=0, allow_remote_fetch=False
    )

    # Local append on both managers at t_next, then an intervening RMS read on mgr_local.
    for m in (mgr_local, mgr_ref):
        m._now_ms_callback = lambda: t_next + minute + 1_000
        async with m._acquire_fetch_lock(symbol, "1m"):
            m._persist_rest_minute_batch(
                symbol, next_row, next_row, last_refresh_ms=t_next, defer_index=False
            )
    await mgr_local.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=t_next, forager_max_age_ms=0, allow_remote_fetch=False
    )
    ema_local_2 = await mgr_local.get_latest_ema_close(symbol, 3.0, allow_remote_fetch=False)
    ema_ref_2 = await mgr_ref.get_latest_ema_close(symbol, 3.0, allow_remote_fetch=False)
    assert ema_local_2 == pytest.approx(ema_ref_2)

    # 3. Same-day peer correction under index contention followed by a local same-day append
    #    MUST NOT mask the peer correction at the original cutoff (nor on an unchanged tail refresh).
    mgr_peer = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c4"), archive_enabled=False)
    mgr_orig = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c4"), archive_enabled=False)
    mgr_check = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c4"), archive_enabled=False)
    for m in (mgr_peer, mgr_orig, mgr_check):
        m._now_ms_callback = lambda: t_next + minute + 1_000
    async with mgr_peer._acquire_fetch_lock(symbol, "1m"):
        mgr_peer._persist_rest_minute_batch(
            symbol, base_rows, base_rows, last_refresh_ms=t_first, defer_index=False
        )
    score_orig_before = (
        await mgr_orig.get_rms_emas(
            symbol, {"current": {5.0}}, end_ts=t_first, forager_max_age_ms=0, allow_remote_fetch=False
        )
    )["current"][5.0][0]

    corrected_base = base_rows.copy()
    corrected_base[-1]["c"] = 195.0
    corrected_base[-1]["h"] = 196.0
    idx_path_4 = mgr_peer._index_path(symbol, tf="1m")
    holder_4 = portalocker.Lock(idx_path_4 + ".lock", timeout=0, fail_when_locked=True)
    holder_4.acquire()
    try:
        async with mgr_peer._acquire_fetch_lock(symbol, "1m"):
            mgr_peer._persist_rest_minute_batch(
                symbol, corrected_base, corrected_base, last_refresh_ms=t_first, defer_index=False
            )
    finally:
        holder_4.release()

    # Local same-day append on mgr_orig (appending t_next) must NOT bless the peer-corrected shard.
    async with mgr_orig._acquire_fetch_lock(symbol, "1m"):
        mgr_orig._persist_rest_minute_batch(
            symbol, next_row, next_row, last_refresh_ms=t_next, defer_index=False
        )
    score_orig_after = (
        await mgr_orig.get_rms_emas(
            symbol, {"current": {5.0}}, end_ts=t_first, forager_max_age_ms=0, allow_remote_fetch=False
        )
    )["current"][5.0][0]
    score_fresh = (
        await mgr_check.get_rms_emas(
            symbol, {"current": {5.0}}, end_ts=t_first, forager_max_age_ms=0, allow_remote_fetch=False
        )
    )["current"][5.0][0]
    assert score_orig_after != pytest.approx(score_orig_before)
    assert score_orig_after == pytest.approx(score_fresh)

    # 4. Remote-enabled RMS read (allow_remote_fetch=True) MUST also detect a peer 1m rewrite
    #    landing during get_candles and retry cache-only to match a fresh reader.
    mgr_rw_peer = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c5"), archive_enabled=False)
    mgr_rw_reader = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c5"), archive_enabled=False)
    mgr_rw_fresh = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "c5"), archive_enabled=False)
    for m in (mgr_rw_peer, mgr_rw_reader, mgr_rw_fresh):
        m._now_ms_callback = lambda: t_first + minute + 1_000
    async with mgr_rw_peer._acquire_fetch_lock(symbol, "1m"):
        mgr_rw_peer._persist_rest_minute_batch(
            symbol, base_rows, base_rows, last_refresh_ms=t_first, defer_index=False
        )
    orig_get_candles = mgr_rw_reader.get_candles
    rewrote_remote = False

    async def get_candles_then_peer_rewrite(*args, **kwargs):
        nonlocal rewrote_remote
        out = await orig_get_candles(*args, **kwargs)
        if not rewrote_remote:
            rewrote_remote = True
            idx_path_5 = mgr_rw_peer._index_path(symbol, tf="1m")
            holder_5 = portalocker.Lock(idx_path_5 + ".lock", timeout=0, fail_when_locked=True)
            holder_5.acquire()
            try:
                async with mgr_rw_peer._acquire_fetch_lock(symbol, "1m"):
                    mgr_rw_peer._persist_rest_minute_batch(
                        symbol,
                        corrected_base,
                        corrected_base,
                        last_refresh_ms=t_first,
                        defer_index=False,
                    )
            finally:
                holder_5.release()
        return out

    monkeypatch.setattr(mgr_rw_reader, "get_candles", get_candles_then_peer_rewrite)
    res_remote_1 = await mgr_rw_reader.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=t_first, forager_max_age_ms=0, allow_remote_fetch=True
    )
    res_remote_2 = await mgr_rw_reader.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=t_first, forager_max_age_ms=0, allow_remote_fetch=True
    )
    res_rw_fresh = await mgr_rw_fresh.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=t_first, forager_max_age_ms=0, allow_remote_fetch=False
    )
    assert rewrote_remote is True
    assert res_remote_1["current"][5.0][0] == pytest.approx(res_rw_fresh["current"][5.0][0])
    assert res_remote_2["current"][5.0][0] == pytest.approx(res_rw_fresh["current"][5.0][0])


@pytest.mark.asyncio
async def test_rms_remote_1m_tail_fetch_still_acquires_coarse_15m_history(tmp_path):
    symbol = "BTC/USDT:USDT"
    minute = 60_000
    fifteen_min = 15 * minute
    base_ts = 1_704_067_200_000  # 2024-01-01T00:00:00Z (aligned to 15m)
    # 1,001 minutes of history: seed 59 recent 1m bars on disk, serve the 60th newest 1m bar
    # remotely (so 1m shard writes & triggers certification reread), and serve older 15m bars
    # remotely so coarse supplementation completes the full 1,001-minute window.
    total_minutes = 1001
    end_ts = base_ts + (total_minutes - 1) * minute
    cached_1m_start = end_ts - 59 * minute
    cached_1m_rows = np.array(
        [
            (cached_1m_start + i * minute, 100.0, 102.0, 99.0, 100.0 + (i % 3) * 0.8, 10.0)
            for i in range(59)
        ],
        dtype=CANDLE_DTYPE,
    )
    newest_1m_bar = [end_ts, 100.0, 103.0, 99.0, 102.5, 15.0]
    coarse_15m_bars = [
        [
            base_ts + i * fifteen_min,
            100.0,
            101.0,
            99.0,
            100.0 + (i % 2) * 0.2,
            100.0,
        ]
        for i in range((total_minutes // 15) + 2)
        if base_ts + i * fifteen_min <= end_ts
    ]

    fetch_log = []

    class _TailAndCoarseExchange(FakeExchange):
        timeframes = {"1m": "1m", "15m": "15m", "1h": "1h"}

        async def fetch_ohlcv(self, sym, timeframe="1m", since=None, limit=None, params=None):
            fetch_log.append((timeframe, since, limit))
            if timeframe == "1m":
                return [newest_1m_bar]
            if timeframe == "15m":
                since_ms = int(since or 0)
                return [bar for bar in coarse_15m_bars if bar[0] >= since_ms][: int(limit or 1000)]
            return []

    cm = CandlestickManager(
        exchange=_TailAndCoarseExchange(),
        exchange_name="fake",
        cache_dir=str(tmp_path / "tail_coarse"),
        archive_enabled=False,
    )
    cm._now_ms_callback = lambda: end_ts + minute + 1_000
    async with cm._acquire_fetch_lock(symbol, "1m"):
        cm._persist_rest_minute_batch(
            symbol,
            cached_1m_rows,
            cached_1m_rows,
            last_refresh_ms=end_ts - minute,
            defer_index=False,
        )

    span = 200.0  # requires 1,001 minutes (> 60 cached+fetched 1m bars)
    first = await cm.get_rms_emas(
        symbol,
        {"current": {span}},
        end_ts=end_ts,
        forager_max_age_ms=0,
        allow_remote_fetch=True,
    )
    fetches_after_first = list(fetch_log)
    second = await cm.get_rms_emas(
        symbol,
        {"current": {span}},
        end_ts=end_ts,
        forager_max_age_ms=0,
        allow_remote_fetch=True,
    )

    tfs_fetched = [tf for tf, _, _ in fetches_after_first]
    assert "1m" in tfs_fetched
    assert "15m" in tfs_fetched
    # Second remote-enabled read at the exact same cutoff reuses the certified memo.
    assert fetch_log == fetches_after_first
    score_1, ts_1 = first["current"][span]
    score_2, ts_2 = second["current"][span]
    assert ts_1 == end_ts
    assert ts_2 == end_ts
    assert score_2 == pytest.approx(score_1)
    memo = cm._ema_cache[symbol][cm._rms_ema_key("current", span)]
    assert memo.window_closes == total_minutes
    assert memo.synthetic_15m_minutes > 0
    assert memo.remote_attempted is True


@pytest.mark.asyncio
async def test_rms_out_of_window_rewrite_ignored_and_coarse_failure_preserved_on_retry(
    tmp_path, monkeypatch
):
    import portalocker

    symbol = "BTC/USDT:USDT"
    minute = 60_000
    hour = 60 * minute
    day = 1440 * minute
    base_ts = 1_704_931_200_000  # 2024-01-11T00:00:00Z
    old_day_ts = base_ts - 7 * day  # 2024-01-04T00:00:00Z (7 days outside window)

    # 1. Peer rewriting a shard 7 days outside [start_ts, end_ts] after every 1m read
    #    MUST NOT prevent memo publication or force retries.
    win_rows = np.array(
        [(base_ts + i * minute, 100.0, 101.0, 99.0, 100.0 + (i % 2) * 0.5, 10.0) for i in range(110)],
        dtype=CANDLE_DTYPE,
    )
    old_rows = np.array([(old_day_ts, 50.0, 51.0, 49.0, 50.0, 5.0)], dtype=CANDLE_DTYPE)
    end_ts_1 = base_ts + 109 * minute

    mgr_w = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "oow"), archive_enabled=False)
    mgr_r = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "oow"), archive_enabled=False)
    for m in (mgr_w, mgr_r):
        m._now_ms_callback = lambda: end_ts_1 + minute + 1_000
    async with mgr_w._acquire_fetch_lock(symbol, "1m"):
        mgr_w._persist_rest_minute_batch(symbol, old_rows, old_rows, last_refresh_ms=old_day_ts, defer_index=False)
        mgr_w._persist_rest_minute_batch(symbol, win_rows, win_rows, last_refresh_ms=end_ts_1, defer_index=False)

    orig_get = mgr_r.get_candles
    read_calls = 0

    async def rewrite_old_day_after_read(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        out = await orig_get(*args, **kwargs)
        mutated = old_rows.copy()
        mutated[0]["c"] = 50.0 + read_calls
        idx_path = mgr_w._index_path(symbol, tf="1m")
        holder = portalocker.Lock(idx_path + ".lock", timeout=0, fail_when_locked=True)
        holder.acquire()
        try:
            async with mgr_w._acquire_fetch_lock(symbol, "1m"):
                mgr_w._persist_rest_minute_batch(symbol, mutated, mutated, last_refresh_ms=old_day_ts, defer_index=False)
        finally:
            holder.release()
        return out

    monkeypatch.setattr(mgr_r, "get_candles", rewrite_old_day_after_read)
    res_1 = await mgr_r.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=end_ts_1, forager_max_age_ms=0, allow_remote_fetch=False
    )
    assert read_calls == 1
    memo_1 = mgr_r._ema_cache.get(symbol, {}).get(mgr_r._rms_ema_key("current", 5.0))
    assert memo_1 is not None
    assert memo_1.value == pytest.approx(res_1["current"][5.0][0])

    # 2. When 15m acquisition fails with OhlcvFetchError and 1h writes a shard (triggering
    #    cache-only certification retry), the 15m error MUST survive in supplement failures.
    total_minutes = 1001
    end_ts_2 = base_ts + (total_minutes - 1) * minute
    cached_1m_start = end_ts_2 - 59 * minute
    cached_1m = np.array(
        [(cached_1m_start + i * minute, 100.0, 102.0, 99.0, 100.0 + (i % 3) * 0.5, 10.0) for i in range(60)],
        dtype=CANDLE_DTYPE,
    )
    bars_1h = [
        [base_ts + i * hour, 100.0, 101.0, 99.0, 100.0 + (i % 2) * 0.3, 500.0]
        for i in range((total_minutes // 60) + 2)
        if base_ts + i * hour <= end_ts_2
    ]

    class _Fail15mServe1h(FakeExchange):
        timeframes = {"1m": "1m", "15m": "15m", "1h": "1h"}

        async def fetch_ohlcv(self, sym, timeframe="1m", since=None, limit=None, params=None):
            if timeframe == "15m":
                raise OhlcvFetchError("15m endpoint failed")
            if timeframe == "1h":
                since_ms = int(since or 0)
                return [b for b in bars_1h if b[0] >= since_ms][: int(limit or 1000)]
            return []

    cm_fail = CandlestickManager(
        exchange=_Fail15mServe1h(),
        exchange_name="fake",
        cache_dir=str(tmp_path / "fail15m"),
        archive_enabled=False,
    )
    cm_fail._now_ms_callback = lambda: end_ts_2 + minute + 1_000
    async with cm_fail._acquire_fetch_lock(symbol, "1m"):
        cm_fail._persist_rest_minute_batch(
            symbol, cached_1m, cached_1m, last_refresh_ms=end_ts_2, defer_index=False
        )
    res_fail = await cm_fail.get_rms_emas(
        symbol, {"current": {200.0}}, end_ts=end_ts_2, forager_max_age_ms=0, allow_remote_fetch=True
    )
    assert 200.0 in res_fail["current"]
    assert cm_fail.rms_supplement_failures(symbol) == {"15m": "OhlcvFetchError"}


@pytest.mark.asyncio
async def test_r8_midnight_new_shard_coalesced_seed_partial_15m_failure_and_scalar_ema(tmp_path):
    import portalocker
    from types import SimpleNamespace
    from ccxt.base.errors import ExchangeError
    from live import hsl_live

    symbol = "BTC/USDT:USDT"
    minute = 60_000
    fifteen_min = 15 * minute
    hour = 60 * minute
    midnight_ts = 1_704_931_200_000  # 2024-01-11T00:00:00Z

    # 1. Warm reader crossing UTC midnight MUST discover new 00:00 1m shard written under contention.
    prev_day_rows = np.array(
        [
            (midnight_ts - (110 - i) * minute, 100.0, 101.0, 99.0, 100.0 + i * 0.2, 10.0)
            for i in range(110)
        ],
        dtype=CANDLE_DTYPE,
    )
    row_0000 = np.array([(midnight_ts, 120.0, 122.0, 70.0, 72.0, 50.0)], dtype=CANDLE_DTYPE)
    end_2359 = midnight_ts - minute

    mw = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "mid"), archive_enabled=False)
    mr = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "mid"), archive_enabled=False)
    mf = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "mid"), archive_enabled=False)
    for m in (mw, mr, mf):
        m._now_ms_callback = lambda: midnight_ts + 2 * minute
    async with mw._acquire_fetch_lock(symbol, "1m"):
        mw._persist_rest_minute_batch(symbol, prev_day_rows, prev_day_rows, last_refresh_ms=end_2359, defer_index=False)
    # Warm mr through 23:59 so its _shard_paths_cache only knows 2024-01-10.
    warm_res = await mr.get_rms_emas(
        symbol, {"forager": {5.0}}, end_ts=end_2359, forager_max_age_ms=10 * minute, allow_remote_fetch=False
    )
    assert warm_res["forager"][5.0][1] == end_2359
    # Peer writes 00:00 (new day 2024-01-11) while index.json.lock is held.
    idx_mid = mw._index_path(symbol, tf="1m")
    h_mid = portalocker.Lock(idx_mid + ".lock", timeout=0, fail_when_locked=True)
    h_mid.acquire()
    try:
        async with mw._acquire_fetch_lock(symbol, "1m"):
            mw._persist_rest_minute_batch(symbol, row_0000, row_0000, last_refresh_ms=midnight_ts, defer_index=False)
    finally:
        h_mid.release()
    res_warm_0000 = await mr.get_rms_emas(
        symbol, {"forager": {5.0}}, end_ts=midnight_ts, forager_max_age_ms=10 * minute, allow_remote_fetch=False
    )
    res_fresh_0000 = await mf.get_rms_emas(
        symbol, {"forager": {5.0}}, end_ts=midnight_ts, forager_max_age_ms=10 * minute, allow_remote_fetch=False
    )
    assert res_warm_0000["forager"][5.0][1] == midnight_ts
    assert res_warm_0000["forager"][5.0][0] == pytest.approx(res_fresh_0000["forager"][5.0][0])

    # 2. Split adjacent no-trade proofs across UTC midnight MUST certify the preceding seed day.
    ms_w = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "seed"), archive_enabled=False)
    ms_r = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "seed"), archive_enabled=False)
    ms_f = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "seed"), archive_enabled=False)
    end_seed = midnight_ts + 120 * minute
    for m in (ms_w, ms_r, ms_f):
        m._now_ms_callback = lambda: end_seed + 2 * minute
    seed_ts = midnight_ts - 10 * minute  # 2024-01-10T23:50:00Z
    seed_orig = np.array([(seed_ts, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    seed_corr = np.array([(seed_ts, 100.0, 101.0, 99.0, 250.0, 10.0)], dtype=CANDLE_DTYPE)
    post_rows = np.array(
        [(midnight_ts + 60 * minute + i * minute, 150.0, 151.0, 149.0, 150.0, 10.0) for i in range(61)],
        dtype=CANDLE_DTYPE,
    )
    async with ms_w._acquire_fetch_lock(symbol, "1m"):
        ms_w._persist_rest_minute_batch(symbol, seed_orig, seed_orig, last_refresh_ms=seed_ts, defer_index=False)
        ms_w._persist_rest_minute_batch(symbol, post_rows, post_rows, last_refresh_ms=end_seed, defer_index=False)
    # Split no-trade proof from 23:51..00:59 into two adjacent records with distinct retry metadata.
    ms_w._add_known_gap(symbol, seed_ts + minute, midnight_ts + 15 * minute, reason="no_trades", retry_count=1)
    ms_w._add_known_gap(symbol, midnight_ts + 16 * minute, midnight_ts + 59 * minute, reason="no_trades", retry_count=2)
    ms_w._save_index(symbol, tf="1m")
    # Span 5.0 (101 candles -> start_ts = 00:20, inside the 2nd proof record!) needs seed at 23:50 on 2024-01-10!
    r_seed_1 = await ms_r.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=end_seed, forager_max_age_ms=0, allow_remote_fetch=False
    )
    # Peer corrects seed_ts on 2024-01-10 while holding index.json.lock.
    idx_seed = ms_w._index_path(symbol, tf="1m")
    h_seed = portalocker.Lock(idx_seed + ".lock", timeout=0, fail_when_locked=True)
    h_seed.acquire()
    try:
        async with ms_w._acquire_fetch_lock(symbol, "1m"):
            ms_w._persist_rest_minute_batch(symbol, seed_corr, seed_corr, last_refresh_ms=seed_ts, defer_index=False)
    finally:
        h_seed.release()
    r_seed_2 = await ms_r.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=end_seed, forager_max_age_ms=0, allow_remote_fetch=False
    )
    r_seed_fresh = await ms_f.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=end_seed, forager_max_age_ms=0, allow_remote_fetch=False
    )
    assert r_seed_2["current"][5.0][0] != pytest.approx(r_seed_1["current"][5.0][0])
    assert r_seed_2["current"][5.0][0] == pytest.approx(r_seed_fresh["current"][5.0][0])

    # 3. Partial cached 15m bucket MUST still preserve OhlcvFetchError across 1h certification retry.
    total_minutes = 1001
    end_ts_p15 = midnight_ts + (total_minutes - 1) * minute
    c1m = np.array(
        [(end_ts_p15 - (59 - i) * minute, 100.0, 101.0, 99.0, 100.0 + (i % 2) * 0.5, 10.0) for i in range(60)],
        dtype=CANDLE_DTYPE,
    )
    one_15m = np.array([(midnight_ts + 45 * fifteen_min, 100.0, 101.0, 99.0, 100.5, 100.0)], dtype=CANDLE_DTYPE)
    bars_1h_p = [
        [midnight_ts + i * hour, 100.0, 101.0, 99.0, 100.0 + (i % 2) * 0.3, 500.0]
        for i in range((total_minutes // 60) + 2)
        if midnight_ts + i * hour <= end_ts_p15
    ]

    class _Fail15mWithPartialCache(FakeExchange):
        timeframes = {"1m": "1m", "15m": "15m", "1h": "1h"}

        async def fetch_ohlcv(self, sym, timeframe="1m", since=None, limit=None, params=None):
            if timeframe == "15m":
                raise OhlcvFetchError("15m still failing")
            if timeframe == "1h":
                since_ms = int(since or 0)
                return [b for b in bars_1h_p if b[0] >= since_ms][: int(limit or 1000)]
            return []

    cm_p15 = CandlestickManager(
        exchange=_Fail15mWithPartialCache(),
        exchange_name="fake",
        cache_dir=str(tmp_path / "p15"),
        archive_enabled=False,
    )
    cm_p15._now_ms_callback = lambda: end_ts_p15 + 2 * minute
    async with cm_p15._acquire_fetch_lock(symbol, "1m"):
        cm_p15._persist_rest_minute_batch(symbol, c1m, c1m, last_refresh_ms=end_ts_p15, defer_index=False)
    cm_p15._save_shard(symbol, "2024-01-11", one_15m, tf="15m")
    cm_p15._save_index(symbol, tf="15m")
    await cm_p15.get_rms_emas(
        symbol, {"current": {200.0}}, end_ts=end_ts_p15, forager_max_age_ms=0, allow_remote_fetch=True
    )
    assert cm_p15.rms_supplement_failures(symbol) == {"15m": "OhlcvFetchError"}

    # 4. Ordinary scalar EMA MUST invalidate when peer corrects an older candle under index contention.
    me_w = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "sema"), archive_enabled=False)
    me_r = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "sema"), archive_enabled=False)
    end_ema = midnight_ts + 24 * minute
    for m in (me_w, me_r):
        m._now_ms_callback = lambda: end_ema + minute + 1_000
    rows_ema = np.array(
        [(midnight_ts + i * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(25)],
        dtype=CANDLE_DTYPE,
    )
    rows_ema[10]["c"] = 50_000.0
    async with me_w._acquire_fetch_lock(symbol, "1m"):
        me_w._persist_rest_minute_batch(symbol, rows_ema, rows_ema, last_refresh_ms=end_ema, defer_index=False)
    ema_before = await me_r.get_latest_ema_close(symbol, 10.0, allow_remote_fetch=False)
    assert ema_before > 500.0
    # Peer corrects old candle back to 100.0 while holding index.json.lock.
    rows_ema_fixed = rows_ema.copy()
    rows_ema_fixed[10]["c"] = 100.0
    idx_ema = me_w._index_path(symbol, tf="1m")
    h_ema = portalocker.Lock(idx_ema + ".lock", timeout=0, fail_when_locked=True)
    h_ema.acquire()
    try:
        async with me_w._acquire_fetch_lock(symbol, "1m"):
            me_w._persist_rest_minute_batch(
                symbol, rows_ema_fixed, rows_ema_fixed, last_refresh_ms=end_ema, defer_index=False
            )
    finally:
        h_ema.release()
    ema_after = await me_r.get_latest_ema_close(symbol, 10.0, allow_remote_fetch=False)
    assert ema_after == pytest.approx(100.0)

    # 5. Exchange business error code 50010 MUST NOT match transient HTTP 500/502/503/504 regex.
    dummy_bot = SimpleNamespace()
    assert hsl_live._is_transient_exchange_read_error(
        dummy_bot, ExchangeError('bitget {"code":"50010","msg":"account abnormally frozen"}')
    ) is False
    assert hsl_live._is_transient_exchange_read_error(
        dummy_bot, ExchangeError('bitget {"code":"503","msg":"edge unavailable"}')
    ) is True


@pytest.mark.asyncio
async def test_r9_scalar_ema_continuity_and_stable_unindexed_rms_zero_globs(tmp_path, monkeypatch):
    import glob as _glob
    import portalocker

    symbol = "BTC/USDT:USDT"
    minute = 60_000
    midnight_ts = 1_704_931_200_000  # 2024-01-11T00:00:00Z
    span = 10.0
    alpha = 2.0 / (span + 1.0)

    # 1. Warm scalar EMA continuation MUST hold across contended metadata-only save,
    #    contended identical refresh, and contended pure append, while still invalidating
    #    on a contended historical correction beyond the 2-span bootstrap window (even if
    #    followed by another contended pure append).
    mw = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "cont"), archive_enabled=False)
    mr = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "cont"), archive_enabled=False)
    rows_init = np.array(
        [(midnight_ts + i * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(40)],
        dtype=CANDLE_DTYPE,
    )
    rows_init[0]["c"] = 50_000.0
    async with mw._acquire_fetch_lock(symbol, "1m"):
        mw._persist_rest_minute_batch(
            symbol, rows_init[:39], rows_init[:39], last_refresh_ms=midnight_ts + 38 * minute, defer_index=False
        )
    # Warm mr at bar 19 (bar 0 is inside initial 20-bar bootstrap -> EMA >> 100.0), then advance
    # to bar 29 and bar 38 so bar 0 is strictly beyond the 2-span (20-bar) bootstrap window
    # while still influencing the cached scalar continuation.
    mr._now_ms_callback = lambda: midnight_ts + 20 * minute + 1_000
    ema_19 = await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
    assert ema_19 > 200.0
    mr._now_ms_callback = lambda: midnight_ts + 30 * minute + 1_000
    await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
    mr._now_ms_callback = lambda: midnight_ts + 39 * minute + 1_000
    ema_38 = await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
    assert ema_38 > 103.0

    idx_path = mw._index_path(symbol, tf="1m")
    h_lock = portalocker.Lock(idx_path + ".lock", timeout=0, fail_when_locked=True)
    h_lock.acquire()
    try:
        # 1a. Peer contended metadata-only _save_index MUST preserve exact EMA at bar 38.
        mw._ensure_symbol_index(symbol, tf="1m")["meta"]["last_refresh_ms"] = midnight_ts + 38 * minute + 500
        assert mw._save_index(symbol, tf="1m") is False
        ema_after_meta = await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_after_meta == pytest.approx(ema_38)

        # 1b. Peer contended identical tail refresh MUST preserve exact EMA at bar 38.
        async with mw._acquire_fetch_lock(symbol, "1m"):
            mw._persist_rest_minute_batch(
                symbol, rows_init[38:39], rows_init[38:39], last_refresh_ms=midnight_ts + 38 * minute, defer_index=False
            )
        ema_after_ident = await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_after_ident == pytest.approx(ema_38)

        # 1c. Peer contended pure tail append (bar 39) MUST advance EMA by exact recurrence.
        bar_39 = np.array([(midnight_ts + 39 * minute, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        async with mw._acquire_fetch_lock(symbol, "1m"):
            mw._persist_rest_minute_batch(
                symbol, bar_39, bar_39, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False
            )
        mr._now_ms_callback = lambda: midnight_ts + 40 * minute + 1_000
        ema_39 = await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        expected_39 = (1.0 - alpha) * ema_38 + alpha * 100.0
        assert ema_39 == pytest.approx(expected_39)

        # 1d. Peer contended correction of bar 0 (beyond 2-span window!), followed by another
        #     contended pure append (bar 40), MUST invalidate scalar EMA back to 100.0.
        fixed_bar_0 = np.array([(midnight_ts, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        bar_40 = np.array([(midnight_ts + 40 * minute, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        async with mw._acquire_fetch_lock(symbol, "1m"):
            mw._persist_rest_minute_batch(
                symbol, fixed_bar_0, fixed_bar_0, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False
            )
            mw._persist_rest_minute_batch(
                symbol, bar_40, bar_40, last_refresh_ms=midnight_ts + 40 * minute, defer_index=False
            )
        mr._now_ms_callback = lambda: midnight_ts + 41 * minute + 1_000
        ema_40 = await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_40 == pytest.approx(100.0)

        # 1e. After peer consumes a contended correction, subsequent metadata-only save, identical
        #     refresh, and pure append on the same writer MUST NOT re-publish the old correction.
        spike_bar = np.array([(midnight_ts + 41 * minute, 100.0, 2000.0, 99.0, 2000.0, 10.0)], dtype=CANDLE_DTYPE)
        async with mw._acquire_fetch_lock(symbol, "1m"):
            mw._persist_rest_minute_batch(
                symbol, spike_bar, spike_bar, last_refresh_ms=midnight_ts + 41 * minute, defer_index=False
            )
        mr._now_ms_callback = lambda: midnight_ts + 42 * minute + 1_000
        ema_41 = await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_41 > 400.0
        # Advance 21 flat bars so spike_bar (bar 41) falls strictly beyond the 2-span window.
        flat_bars = np.array(
            [(midnight_ts + (42 + i) * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(21)],
            dtype=CANDLE_DTYPE,
        )
        async with mw._acquire_fetch_lock(symbol, "1m"):
            mw._persist_rest_minute_batch(
                symbol, flat_bars, flat_bars, last_refresh_ms=midnight_ts + 62 * minute, defer_index=False
            )
        for step in (52, 62):
            mr._now_ms_callback = lambda _s=step: midnight_ts + (_s + 1) * minute + 1_000
            ema_step = await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_step > 105.0
        # Metadata-only save, identical refresh, and pure append MUST preserve continuation.
        mw._ensure_symbol_index(symbol, tf="1m")["meta"]["last_refresh_ms"] = midnight_ts + 62 * minute + 500
        assert mw._save_index(symbol, tf="1m") is False
        assert await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(ema_step)
        bar_63 = np.array([(midnight_ts + 63 * minute, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        async with mw._acquire_fetch_lock(symbol, "1m"):
            mw._persist_rest_minute_batch(
                symbol, flat_bars[-1:], flat_bars[-1:], last_refresh_ms=midnight_ts + 62 * minute, defer_index=False
            )
            mw._persist_rest_minute_batch(
                symbol, bar_63, bar_63, last_refresh_ms=midnight_ts + 63 * minute, defer_index=False
            )
        mr._now_ms_callback = lambda: midnight_ts + 64 * minute + 1_000
        expected_63 = (1.0 - alpha) * ema_step + alpha * 100.0
        assert await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(expected_63)

        # 1f. Filling the previous UTC day's missing 23:59 candle when a newer day already exists
        #     MUST be classified as a rewrite so peers rebuild instead of keeping stale EMA.
        prev_2358 = np.array([(midnight_ts - 2 * minute, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        prev_2359 = np.array([(midnight_ts - minute, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        async with mw._acquire_fetch_lock(symbol, "1m"):
            mw._persist_rest_minute_batch(
                symbol, prev_2358, prev_2358, last_refresh_ms=midnight_ts + 63 * minute, defer_index=False
            )
        # Re-warm continuation after prev_2358 backfill, then fill prev_2359 (day-tail of older day!).
        async with mw._acquire_fetch_lock(symbol, "1m"):
            mw._persist_rest_minute_batch(
                symbol, spike_bar, spike_bar, last_refresh_ms=midnight_ts + 63 * minute, defer_index=False
            )
        mr._now_ms_callback = lambda: midnight_ts + 42 * minute + 1_000
        await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        for step in (52, 63):
            mr._now_ms_callback = lambda _s=step: midnight_ts + (_s + 1) * minute + 1_000
            ema_before_gapfill = await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_before_gapfill > 104.0
        async with mw._acquire_fetch_lock(symbol, "1m"):
            mw._persist_rest_minute_batch(
                symbol, prev_2359, prev_2359, last_refresh_ms=midnight_ts + 63 * minute, defer_index=False
            )
        ema_after_gapfill = await mr.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_after_gapfill == pytest.approx(100.0)
    finally:
        h_lock.release()

    # 1g. After releasing the index lock, a metadata-only save catching up to the already-consumed
    #     correction MUST preserve peer EMA continuation, while a subsequent non-contended rewrite
    #     MUST still invalidate it.
    mc_w = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "catchup"), archive_enabled=False)
    mc_r = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "catchup"), archive_enabled=False)
    c_rows = np.array(
        [(midnight_ts + i * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(42)],
        dtype=CANDLE_DTYPE,
    )
    c_rows[0]["c"] = 50_000.0
    async with mc_w._acquire_fetch_lock(symbol, "1m"):
        mc_w._persist_rest_minute_batch(
            symbol, c_rows[:20], c_rows[:20], last_refresh_ms=midnight_ts + 19 * minute, defer_index=False
        )
    idx_c = mc_w._index_path(symbol, tf="1m")
    h_c = portalocker.Lock(idx_c + ".lock", timeout=0, fail_when_locked=True)
    h_c.acquire()
    try:
        # Contended correction of bar 0 + append spike at bar 20 + 21 flat bars so bar 20 is beyond 2*span.
        c_fix0 = np.array([(midnight_ts, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        c_spike20 = np.array([(midnight_ts + 20 * minute, 100.0, 5000.0, 99.0, 5000.0, 10.0)], dtype=CANDLE_DTYPE)
        c_flats = np.array(
            [(midnight_ts + (21 + i) * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(21)],
            dtype=CANDLE_DTYPE,
        )
        async with mc_w._acquire_fetch_lock(symbol, "1m"):
            mc_w._persist_rest_minute_batch(symbol, c_fix0, c_fix0, last_refresh_ms=midnight_ts + 19 * minute, defer_index=False)
            mc_w._persist_rest_minute_batch(symbol, c_spike20, c_spike20, last_refresh_ms=midnight_ts + 20 * minute, defer_index=False)
            mc_w._persist_rest_minute_batch(symbol, c_flats, c_flats, last_refresh_ms=midnight_ts + 41 * minute, defer_index=False)
        for step in (20, 31, 41):
            mc_r._now_ms_callback = lambda _s=step: midnight_ts + (_s + 1) * minute + 1_000
            ema_pre_release = await mc_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_pre_release > 110.0
    finally:
        h_c.release()
    # Lock cleared: metadata-only save publishes the already-consumed shard CRC to index.json.
    mc_w._ensure_symbol_index(symbol, tf="1m")["meta"]["last_refresh_ms"] = midnight_ts + 41 * minute + 500
    assert mc_w._save_index(symbol, tf="1m") is True
    ema_post_catchup = await mc_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
    assert ema_post_catchup == pytest.approx(ema_pre_release)
    # Subsequent non-contended rewrite of bar 20 MUST still invalidate mc_r back to 100.0.
    c_unspike20 = np.array([(midnight_ts + 20 * minute, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    async with mc_w._acquire_fetch_lock(symbol, "1m"):
        mc_w._persist_rest_minute_batch(symbol, c_unspike20, c_unspike20, last_refresh_ms=midnight_ts + 41 * minute, defer_index=False)
    assert await mc_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(100.0)

    # 1h. Three-manager stale-listing fixture: manager A writes new UTC day under contention while
    #     manager B (holding pre-midnight shard listing) repairs previous day's 23:59 -> MUST
    #     refresh shard discovery before classifying and publish a rewrite so reader C rebuilds.
    m3_a = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "three"), archive_enabled=False)
    m3_b = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "three"), archive_enabled=False)
    m3_c = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "three"), archive_enabled=False)
    prev_bars = np.array(
        [(midnight_ts - (22 - i) * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(21)],
        dtype=CANDLE_DTYPE,
    )  # 23:38..23:58 (23:59 missing!)
    prev_bars[0]["c"] = 50_000.0
    async with m3_a._acquire_fetch_lock(symbol, "1m"):
        m3_a._persist_rest_minute_batch(symbol, prev_bars, prev_bars, last_refresh_ms=midnight_ts - 2 * minute, defer_index=False)
    # Prime m3_b's shard listing cache BEFORE midnight shard exists.
    assert "2024-01-10" in m3_b._iter_shard_paths(symbol, tf="1m")
    assert "2024-01-11" not in m3_b._iter_shard_paths(symbol, tf="1m")
    idx_3 = m3_a._index_path(symbol, tf="1m")
    h_3 = portalocker.Lock(idx_3 + ".lock", timeout=0, fail_when_locked=True)
    h_3.acquire()
    try:
        new_day_bars = np.array(
            [(midnight_ts + i * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(25)],
            dtype=CANDLE_DTYPE,
        )
        new_day_bars[0]["c"] = 50_000.0
        async with m3_a._acquire_fetch_lock(symbol, "1m"):
            m3_a._persist_rest_minute_batch(symbol, new_day_bars, new_day_bars, last_refresh_ms=midnight_ts + 24 * minute, defer_index=False)
        for step in (0, 12, 24):
            m3_c._now_ms_callback = lambda _s=step: midnight_ts + (_s + 1) * minute + 1_000
            ema_c_before = await m3_c.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_c_before > 110.0
        # Manager B (with pre-midnight cached shard listing!) repairs 23:59 under contention.
        bar_2359 = np.array([(midnight_ts - minute, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        async with m3_b._acquire_fetch_lock(symbol, "1m"):
            m3_b._persist_rest_minute_batch(symbol, bar_2359, bar_2359, last_refresh_ms=midnight_ts - minute, defer_index=False)
        ema_c_after = await m3_c.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_c_after == pytest.approx(100.0)
    finally:
        h_3.release()

    # 1i. Disk retention removing an older day shard MUST invalidate peer scalar EMA even after
    #     an earlier consumed contended correction.
    mret_w = CandlestickManager(
        exchange=FakeExchange(),
        cache_dir=str(tmp_path / "ret"),
        archive_enabled=False,
        max_disk_candles_per_symbol_per_tf=30,
    )
    mret_r = CandlestickManager(
        exchange=FakeExchange(),
        cache_dir=str(tmp_path / "ret"),
        archive_enabled=False,
        max_disk_candles_per_symbol_per_tf=30,
    )
    day1_rows = np.array(
        [(midnight_ts - (20 - i) * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(20)],
        dtype=CANDLE_DTYPE,
    )
    day1_rows[0]["c"] = 50_000.0
    day2_rows = np.array(
        [(midnight_ts + i * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(25)],
        dtype=CANDLE_DTYPE,
    )
    # Persist day1 with high limit first so retention doesn't prune yet.
    mret_w.max_disk_candles_per_symbol_per_tf = 1000
    async with mret_w._acquire_fetch_lock(symbol, "1m"):
        mret_w._persist_rest_minute_batch(symbol, day1_rows, day1_rows, last_refresh_ms=midnight_ts - minute, defer_index=False)
        mret_w._persist_rest_minute_batch(symbol, day2_rows, day2_rows, last_refresh_ms=midnight_ts + 24 * minute, defer_index=False)
    # Seed a consumed contended rewrite so dirty_rewrite_ns > 0 is active on mret_r.
    idx_ret = mret_w._index_path(symbol, tf="1m")
    h_ret = portalocker.Lock(idx_ret + ".lock", timeout=0, fail_when_locked=True)
    h_ret.acquire()
    try:
        tweak = np.array([(midnight_ts - 20 * minute, 100.0, 101.0, 99.0, 49_000.0, 10.0)], dtype=CANDLE_DTYPE)
        async with mret_w._acquire_fetch_lock(symbol, "1m"):
            mret_w._persist_rest_minute_batch(symbol, tweak, tweak, last_refresh_ms=midnight_ts + 24 * minute, defer_index=False)
    finally:
        h_ret.release()
    for step in (-1, 10, 24):
        mret_r._now_ms_callback = lambda _s=step: midnight_ts + (_s + 1) * minute + 1_000
        ema_ret_before = await mret_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
    assert ema_ret_before > 101.0
    # Now enforce retention to prune day1 -> peer MUST rebuild without removed day1 candles.
    mret_w.max_disk_candles_per_symbol_per_tf = 25
    mret_w._enforce_disk_retention(symbol, tf="1m")
    ema_ret_after = await mret_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
    assert ema_ret_after == pytest.approx(100.0)

    # 1j. Failed _atomic_write_bytes during _save_index MUST preserve _pending_dirty_kind so a
    #     contended retry still publishes the dirty marker and invalidates peers.
    mfail_w = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "failwrite"), archive_enabled=False)
    mfail_r = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "failwrite"), archive_enabled=False)
    fw_rows = np.array(
        [(midnight_ts + i * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(40)],
        dtype=CANDLE_DTYPE,
    )
    fw_rows[0]["c"] = 50_000.0
    async with mfail_w._acquire_fetch_lock(symbol, "1m"):
        mfail_w._persist_rest_minute_batch(symbol, fw_rows, fw_rows, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False)
    for step in (19, 29, 39):
        mfail_r._now_ms_callback = lambda _s=step: midnight_ts + (_s + 1) * minute + 1_000
        ema_fw_before = await mfail_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
    assert ema_fw_before > 103.0
    orig_atomic = mfail_w._atomic_write_bytes

    def _fail_once_atomic(path, data):
        mfail_w._atomic_write_bytes = orig_atomic
        raise OSError("transient disk error")

    mfail_w._atomic_write_bytes = _fail_once_atomic
    fw_fix0 = np.array([(midnight_ts, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    with pytest.raises(OSError, match="transient disk error"):
        async with mfail_w._acquire_fetch_lock(symbol, "1m"):
            mfail_w._persist_rest_minute_batch(symbol, fw_fix0, fw_fix0, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False)
    # Retry encounters index-lock contention -> MUST still publish rewrite dirty marker!
    idx_fw = mfail_w._index_path(symbol, tf="1m")
    h_fw = portalocker.Lock(idx_fw + ".lock", timeout=0, fail_when_locked=True)
    h_fw.acquire()
    try:
        assert mfail_w._save_index(symbol, tf="1m") is False
    finally:
        h_fw.release()
    assert await mfail_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(100.0)

    # 1k. Real filesystem error (EIO) while writing or reading dirty markers MUST clean up temp
    #     files, propagate OSError, and NEVER let an append erase or overwrite a peer's rewrite channel.
    import builtins as _builtins
    import errno as _errno

    orig_replace = os.replace

    def _fail_replace_dirty(src, dst):
        if ".dirty." in str(dst):
            raise OSError(_errno.EIO, "dirty marker EIO")
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_replace_dirty)
    with pytest.raises(OSError) as eio_exc:
        mfail_w._touch_index_dirty_marker(idx_fw, kind="rewrite")
    assert eio_exc.value.errno == _errno.EIO
    monkeypatch.setattr(os, "replace", orig_replace)
    assert not [p for p in os.listdir(os.path.dirname(idx_fw)) if p.endswith(".tmp")]

    # 1l. Concurrent append after rewrite (even with EIO on reading .dirty.rewrite) MUST NOT touch
    #     or erase .dirty.rewrite, and reading .dirty.rewrite on EIO MUST propagate OSError.
    orig_open = _builtins.open
    rw_before = mfail_w._read_dirty_channel_ns(f"{idx_fw}.dirty.rewrite")
    assert rw_before > 0

    def _fail_open_rewrite(file, *args, **kwargs):
        if str(file).endswith(".dirty.rewrite"):
            raise OSError(_errno.EIO, "rewrite marker read EIO")
        return orig_open(file, *args, **kwargs)

    monkeypatch.setattr(_builtins, "open", _fail_open_rewrite)
    # Append channel succeeds without touching .dirty.rewrite; rewrite channel read propagates EIO.
    mfail_w._touch_index_dirty_marker(idx_fw, kind="append")
    with pytest.raises(OSError) as rw_eio:
        mfail_w._read_dirty_channel_ns(f"{idx_fw}.dirty.rewrite")
    assert rw_eio.value.errno == _errno.EIO
    monkeypatch.setattr(_builtins, "open", orig_open)
    assert mfail_w._read_dirty_channel_ns(f"{idx_fw}.dirty.rewrite") == rw_before

    # 1m. Out-of-order delayed rewrite publication (R1 replacing newer R3 after reader consumed R2)
    #     MUST STILL invalidate reader scalar EMA even though R1 < R2.
    mo_w = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "ooo"), archive_enabled=False)
    mo_r = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "ooo"), archive_enabled=False)
    o_rows = np.array(
        [(midnight_ts + i * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(40)],
        dtype=CANDLE_DTYPE,
    )
    o_rows[0]["c"] = 50_000.0
    async with mo_w._acquire_fetch_lock(symbol, "1m"):
        mo_w._persist_rest_minute_batch(symbol, o_rows, o_rows, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False)
    idx_o = mo_w._index_path(symbol, tf="1m")
    h_o = portalocker.Lock(idx_o + ".lock", timeout=0, fail_when_locked=True)
    h_o.acquire()
    try:
        # Publish R2, warm reader past 2-span window so bar 0 is outside bootstrap window.
        _, _, _, r2_ns = mo_w._touch_index_dirty_marker(idx_o, kind="rewrite")
        for step in (19, 29, 39):
            mo_r._now_ms_callback = lambda _s=step: midnight_ts + (_s + 1) * minute + 1_000
            ema_o_before = await mo_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
        assert ema_o_before > 103.0
        # Live rewrite removes outlier bar 0 (publishes R3), then delayed writer replaces .dirty.rewrite with R1 < R2.
        o_fix0 = np.array([(midnight_ts, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        async with mo_w._acquire_fetch_lock(symbol, "1m"):
            mo_w._persist_rest_minute_batch(symbol, o_fix0, o_fix0, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False)
        delayed_tmp = f"{idx_o}.dirty.rewrite.delayed.tmp"
        with open(delayed_tmp, "wb") as f:
            f.write(f"{r2_ns - 10}\n".encode("ascii"))
        os.replace(delayed_tmp, f"{idx_o}.dirty.rewrite")
        assert await mo_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(100.0)
    finally:
        h_o.release()

    # 1n. Deferred local tail append + unseen peer contended rewrite before flush_deferred_index()
    #     MUST invalidate local manager's scalar EMA before acknowledging the peer's rewrite marker.
    md_local = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "def"), archive_enabled=False)
    md_peer = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "def"), archive_enabled=False)
    d_rows = np.array(
        [(midnight_ts + i * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(40)],
        dtype=CANDLE_DTYPE,
    )
    d_rows[0]["c"] = 50_000.0
    async with md_local._acquire_fetch_lock(symbol, "1m"):
        md_local._persist_rest_minute_batch(symbol, d_rows[:39], d_rows[:39], last_refresh_ms=midnight_ts + 38 * minute, defer_index=False)
    for step in (19, 29, 38):
        md_local._now_ms_callback = lambda _s=step: midnight_ts + (_s + 1) * minute + 1_000
        ema_d_before = await md_local.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
    assert ema_d_before > 103.0
    # Local deferred append of bar 39 (does NOT save index yet).
    async with md_local._acquire_fetch_lock(symbol, "1m"):
        md_local._persist_rest_minute_batch(symbol, d_rows[39:40], d_rows[39:40], last_refresh_ms=midnight_ts + 39 * minute, defer_index=True)
    # Peer corrects bar 0 under index-lock contention BEFORE local calls flush_deferred_index().
    idx_d = md_local._index_path(symbol, tf="1m")
    h_d = portalocker.Lock(idx_d + ".lock", timeout=0, fail_when_locked=True)
    h_d.acquire()
    try:
        d_fix0 = np.array([(midnight_ts, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        async with md_peer._acquire_fetch_lock(symbol, "1m"):
            md_peer._persist_rest_minute_batch(symbol, d_fix0, d_fix0, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False)
    finally:
        h_d.release()
    md_local.flush_deferred_index(symbol, tf="1m")
    md_local._now_ms_callback = lambda: midnight_ts + 40 * minute + 1_000
    assert await md_local.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(100.0)

    # 1n. Three-manager deferred append vs uncontended peer rewrite (Codex R15):
    #     Reader consumes an earlier contended rewrite marker and warms its scalar EMA;
    #     writer B defers a tail append; peer C then performs an uncontended historical
    #     correction and publishes a newer index.json. Writer B's subsequent deferred
    #     flush MUST NOT overwrite peer C's newer index or mask the correction behind the
    #     old rewrite marker.
    m15_r = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "r15"), archive_enabled=False)
    m15_b = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "r15"), archive_enabled=False)
    m15_c = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "r15"), archive_enabled=False)
    r15_rows = np.array(
        [(midnight_ts + i * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(42)],
        dtype=CANDLE_DTYPE,
    )
    r15_rows[0]["c"] = 50_000.0
    async with m15_b._acquire_fetch_lock(symbol, "1m"):
        m15_b._persist_rest_minute_batch(symbol, r15_rows[:39], r15_rows[:39], last_refresh_ms=midnight_ts + 38 * minute, defer_index=False)
    # Create an earlier contended rewrite marker that m15_r consumes before warming its EMA.
    idx_r15 = m15_b._index_path(symbol, tf="1m")
    h_r15 = portalocker.Lock(idx_r15 + ".lock", timeout=0, fail_when_locked=True)
    h_r15.acquire()
    try:
        r15_contended = np.array([(midnight_ts + minute, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
        async with m15_c._acquire_fetch_lock(symbol, "1m"):
            m15_c._persist_rest_minute_batch(symbol, r15_contended, r15_contended, last_refresh_ms=midnight_ts + 38 * minute, defer_index=False)
    finally:
        h_r15.release()
    for step in (19, 29, 38):
        m15_r._now_ms_callback = lambda _s=step: midnight_ts + (_s + 1) * minute + 1_000
        ema_r15_before = await m15_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
    assert ema_r15_before > 103.0
    # Writer B loads index and defers a tail append of bar 39.
    async with m15_b._acquire_fetch_lock(symbol, "1m"):
        m15_b._persist_rest_minute_batch(symbol, r15_rows[39:40], r15_rows[39:40], last_refresh_ms=midnight_ts + 39 * minute, defer_index=True)
    # Peer C corrects bar 0 (beyond 2*span) and publishes a newer index.json uncontended.
    r15_fix0 = np.array([(midnight_ts, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    async with m15_c._acquire_fetch_lock(symbol, "1m"):
        m15_c._persist_rest_minute_batch(symbol, r15_fix0, r15_fix0, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False)
    # Writer B flushes its stale deferred append: must preserve peer C's newer index.
    m15_b.flush_deferred_index(symbol, tf="1m")
    # Even a subsequent reload + append by B must not re-tag C's uncontended rewrite with the old marker.
    async with m15_b._acquire_fetch_lock(symbol, "1m"):
        m15_b._persist_rest_minute_batch(symbol, r15_rows[40:41], r15_rows[40:41], last_refresh_ms=midnight_ts + 40 * minute, defer_index=False)
    m15_r._now_ms_callback = lambda: midnight_ts + 41 * minute + 1_000
    assert await m15_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(100.0)
    m15_fresh = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "r15"), archive_enabled=False)
    m15_fresh._now_ms_callback = lambda: midnight_ts + 41 * minute + 1_000
    assert await m15_fresh.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(100.0)

    # 1o. A-B-A shard CRC reversion (Codex R16):
    #     Publish flat shard (CRC C1), rewrite bar 0 -> 50_000 under lock contention (CRC C2 on disk,
    #     index still C1), warm reader consumes .dirty.rewrite and caches EMA > 103, then writer
    #     uncontendedly restores bar 0 -> 100 (CRC C1 again, newer dirty_rewrite_ns). Warm reader
    #     MUST invalidate and match fresh reader at 100.0 despite identical indexed shard CRC.
    m16_w = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "r16"), archive_enabled=False)
    m16_r = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "r16"), archive_enabled=False)
    r16_flat = np.array(
        [(midnight_ts + i * minute, 100.0, 101.0, 99.0, 100.0, 10.0) for i in range(40)],
        dtype=CANDLE_DTYPE,
    )
    async with m16_w._acquire_fetch_lock(symbol, "1m"):
        m16_w._persist_rest_minute_batch(symbol, r16_flat, r16_flat, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False)
    # Prime reader's cached index with flat CRC C1.
    m16_r._now_ms_callback = lambda: midnight_ts + 40 * minute + 1_000
    assert await m16_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(100.0)
    idx_r16 = m16_w._index_path(symbol, tf="1m")
    h_r16 = portalocker.Lock(idx_r16 + ".lock", timeout=0, fail_when_locked=True)
    h_r16.acquire()
    try:
        r16_spike = np.array([(midnight_ts, 100.0, 50_000.0, 99.0, 50_000.0, 10.0)], dtype=CANDLE_DTYPE)
        async with m16_w._acquire_fetch_lock(symbol, "1m"):
            m16_w._persist_rest_minute_batch(symbol, r16_spike, r16_spike, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False)
    finally:
        h_r16.release()
    for step in (19, 29, 39):
        m16_r._now_ms_callback = lambda _s=step: midnight_ts + (_s + 1) * minute + 1_000
        ema_r16_spiked = await m16_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False)
    assert ema_r16_spiked > 103.0
    # Uncontended restore of bar 0 -> 100.0 brings indexed CRC back to C1 with newer dirty_rewrite_ns.
    r16_revert = np.array([(midnight_ts, 100.0, 101.0, 99.0, 100.0, 10.0)], dtype=CANDLE_DTYPE)
    async with m16_w._acquire_fetch_lock(symbol, "1m"):
        m16_w._persist_rest_minute_batch(symbol, r16_revert, r16_revert, last_refresh_ms=midnight_ts + 39 * minute, defer_index=False)
    m16_r._now_ms_callback = lambda: midnight_ts + 40 * minute + 1_000
    assert await m16_r.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(100.0)
    m16_fresh = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "r16"), archive_enabled=False)
    m16_fresh._now_ms_callback = lambda: midnight_ts + 40 * minute + 1_000
    assert await m16_fresh.get_latest_ema_close(symbol, span, allow_remote_fetch=False) == pytest.approx(100.0)

    # 2. Stable unindexed UTC midnight shard: read #1 discovers & certifies it; subsequent
    #    same-cutoff RMS reads MUST reuse the memo with ZERO directory globs (instrumenting Path.glob).
    prev_day = np.array(
        [(midnight_ts - (110 - i) * minute, 100.0, 101.0, 99.0, 100.0 + i * 0.2, 10.0) for i in range(110)],
        dtype=CANDLE_DTYPE,
    )
    row_0000 = np.array([(midnight_ts, 120.0, 122.0, 70.0, 72.0, 50.0)], dtype=CANDLE_DTYPE)
    mu_w = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "unidx"), archive_enabled=False)
    mu_r = CandlestickManager(exchange=FakeExchange(), cache_dir=str(tmp_path / "unidx"), archive_enabled=False)
    for m in (mu_w, mu_r):
        m._now_ms_callback = lambda: midnight_ts + 2 * minute
    async with mu_w._acquire_fetch_lock(symbol, "1m"):
        mu_w._persist_rest_minute_batch(symbol, prev_day, prev_day, last_refresh_ms=midnight_ts - minute, defer_index=False)
    await mu_r.get_rms_emas(
        symbol, {"forager": {5.0}}, end_ts=midnight_ts - minute, forager_max_age_ms=10 * minute, allow_remote_fetch=False
    )
    idx_u = mu_w._index_path(symbol, tf="1m")
    h_u = portalocker.Lock(idx_u + ".lock", timeout=0, fail_when_locked=True)
    h_u.acquire()
    try:
        async with mu_w._acquire_fetch_lock(symbol, "1m"):
            mu_w._persist_rest_minute_batch(symbol, row_0000, row_0000, last_refresh_ms=midnight_ts, defer_index=False)
    finally:
        h_u.release()
    # Read #1 discovers & certifies unindexed 00:00 shard.
    first_res = await mu_r.get_rms_emas(
        symbol, {"forager": {5.0}}, end_ts=midnight_ts, forager_max_age_ms=10 * minute, allow_remote_fetch=False
    )
    assert first_res["forager"][5.0][1] == midnight_ts
    # Reads #2..#4 at the same cutoff with no further writes MUST do zero Path.glob or glob.glob scans.
    from pathlib import Path as _Path

    glob_calls = 0
    orig_glob = _glob.glob
    orig_path_glob = _Path.glob

    def _counting_glob(*args, **kwargs):
        nonlocal glob_calls
        glob_calls += 1
        return orig_glob(*args, **kwargs)

    def _counting_path_glob(self_p, pattern, *args, **kwargs):
        nonlocal glob_calls
        glob_calls += 1
        return orig_path_glob(self_p, pattern, *args, **kwargs)

    monkeypatch.setattr(_glob, "glob", _counting_glob)
    monkeypatch.setattr(_Path, "glob", _counting_path_glob)
    for _ in range(3):
        rep_res = await mu_r.get_rms_emas(
            symbol, {"forager": {5.0}}, end_ts=midnight_ts, forager_max_age_ms=10 * minute, allow_remote_fetch=False
        )
        assert rep_res["forager"][5.0][0] == pytest.approx(first_res["forager"][5.0][0])
    assert glob_calls == 0
