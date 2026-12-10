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
async def test_rms_revalidates_peer_shard_write_under_index_contention_and_atomic_write_preserves_eio(
    tmp_path, monkeypatch
):
    """RMS memos revalidate when a peer updates an indexed shard under contention, and cleanup preserves EIO."""
    import errno
    import os
    import portalocker
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    symbol = "BTC/USDT:USDT"
    base_ts = 1_704_067_200_000  # 2024-01-01T00:00:00Z
    span = 5.0
    n_rows = 40
    end_ts = base_ts + (n_rows - 1) * ONE_MIN_MS

    def _make_rows(start_idx: int, count: int, price_fn):
        arr = np.zeros(count, dtype=CANDLE_DTYPE)
        for i in range(count):
            idx = start_idx + i
            p = float(price_fn(idx))
            arr[i] = (base_ts + idx * ONE_MIN_MS, p, p, p, p, 1.0)
        return arr

    cm_reader = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path))
    cm_peer = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path))
    seed = _make_rows(0, n_rows, lambda i: 100.0 + (i % 2) * 1.0)
    cm_peer._persist_batch(symbol, seed, last_refresh_ms=end_ts + ONE_MIN_MS)

    # 1. Warm current-scope memo on cm_reader, then peer rewrites same shard under index contention.
    before = await cm_reader.get_rms_emas(
        symbol, {"current": {span}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    index_lock_path = cm_peer._index_path(symbol, tf="1m") + ".lock"
    rewritten = _make_rows(0, n_rows, lambda i: 100.0 + i * 2.0)
    with portalocker.Lock(index_lock_path, timeout=0, fail_when_locked=True):
        cm_peer._persist_batch(symbol, rewritten, last_refresh_ms=end_ts + ONE_MIN_MS)
    after = await cm_reader.get_rms_emas(
        symbol, {"current": {span}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    fresh = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path))
    expected = await fresh.get_rms_emas(
        symbol, {"current": {span}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    assert after["current"][span][0] != pytest.approx(before["current"][span][0])
    assert after["current"][span][0] == pytest.approx(expected["current"][span][0])

    # 2. Forager carry-forward detects same-day peer append under index contention.
    next_end = end_ts + ONE_MIN_MS
    await cm_reader.get_rms_emas(
        symbol, {"forager": {span}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    appended = _make_rows(n_rows, 1, lambda _i: 250.0)
    with portalocker.Lock(index_lock_path, timeout=0, fail_when_locked=True):
        cm_peer._persist_batch(symbol, appended, last_refresh_ms=next_end + ONE_MIN_MS)
    forager_after = await cm_reader.get_rms_emas(
        symbol, {"forager": {span}}, end_ts=next_end, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    assert forager_after["forager"][span][1] == next_end

    # 3. _atomic_write_bytes preserves original EIO even if .tmp unlink raises EACCES.
    target = str(tmp_path / "atomic_test.json")
    monkeypatch.setattr(os, "replace", lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.EIO, "disk I/O")))
    monkeypatch.setattr(os, "unlink", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied")))
    with pytest.raises(OSError) as exc_info:
        cm_reader._atomic_write_bytes(target, b"{}")
    assert exc_info.value.errno == errno.EIO


@pytest.mark.asyncio
async def test_peer_rewrite_races_deleted_shard_deferred_index_ordinary_ema_and_cache_only_failures(
    tmp_path, monkeypatch
):
    """Verify R2 concurrency invariants: mid-read rewrite, shard deletion, deferred index, scalar EMA, and failure retention."""
    import portalocker
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    symbol = "BTC/USDT:USDT"
    base_ts = 1_704_067_200_000  # 2024-01-01T00:00:00Z
    span = 5.0
    n_rows = 40
    end_ts = base_ts + (n_rows - 1) * ONE_MIN_MS

    def _make_rows(start_idx: int, count: int, price_fn):
        arr = np.zeros(count, dtype=CANDLE_DTYPE)
        for i in range(count):
            idx = start_idx + i
            p = float(price_fn(idx))
            arr[i] = (base_ts + idx * ONE_MIN_MS, p, p, p, p, 1.0)
        return arr

    cm_reader = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path))
    cm_peer = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path))
    seed = _make_rows(0, n_rows, lambda i: 100.0 + (i % 2) * 1.0)
    cm_peer._persist_batch(symbol, seed, last_refresh_ms=end_ts + ONE_MIN_MS)

    # 1. Peer rewrite racing the initial 1m read in get_rms_emas must retry and not cache stale rows.
    raced_once = False
    orig_get_candles = cm_reader.get_candles
    rewritten = _make_rows(0, n_rows, lambda i: 100.0 + i * 2.5)

    async def _racing_get_candles(*args, **kwargs):
        nonlocal raced_once
        rows = await orig_get_candles(*args, **kwargs)
        if not raced_once:
            raced_once = True
            cm_peer._persist_batch(symbol, rewritten, last_refresh_ms=end_ts + ONE_MIN_MS)
        return rows

    monkeypatch.setattr(cm_reader, "get_candles", _racing_get_candles)
    raced_res = await cm_reader.get_rms_emas(
        symbol, {"current": {span}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    monkeypatch.undo()
    fresh = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path))
    expected = await fresh.get_rms_emas(
        symbol, {"current": {span}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    assert raced_once
    assert raced_res["current"][span][0] == pytest.approx(expected["current"][span][0])

    # 2. Ordinary scalar EMA invalidates on contended peer correction on an indexed shard.
    cm_reader._now_ms_callback = lambda: end_ts + ONE_MIN_MS
    ema_before = await cm_reader.get_latest_ema_close(
        symbol, span=span, allow_remote_fetch=False
    )
    index_lock_path = cm_peer._index_path(symbol, tf="1m") + ".lock"
    corrected = _make_rows(0, n_rows, lambda i: 200.0 + i * 0.5)
    with portalocker.Lock(index_lock_path, timeout=0, fail_when_locked=True):
        cm_peer._persist_batch(symbol, corrected, last_refresh_ms=end_ts + ONE_MIN_MS)
    ema_after = await cm_reader.get_latest_ema_close(
        symbol, span=span, allow_remote_fetch=False
    )
    fresh2 = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path))
    fresh2._now_ms_callback = lambda: end_ts + ONE_MIN_MS
    ema_expected = await fresh2.get_latest_ema_close(
        symbol, span=span, allow_remote_fetch=False
    )
    assert ema_after != pytest.approx(ema_before)
    assert ema_after == pytest.approx(ema_expected)

    # 3. Deferred _save_index must not overwrite newer peer authoritative_start_ts.
    cm_reader._ensure_symbol_index(symbol, tf="1m")
    cm_peer._ensure_symbol_index(symbol, tf="1m")["meta"]["authoritative_start_ts"] = base_ts
    assert cm_peer._save_index(symbol, tf="1m") is True
    assert cm_reader._save_index(symbol, tf="1m") is False
    reloaded = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path))
    assert reloaded._ensure_symbol_index(symbol, tf="1m")["meta"]["authoritative_start_ts"] == base_ts

    # 4. Warm reader evicts deleted 1m shard from RAM after observing peer's updated index.
    warm_rows = await cm_reader.get_candles(
        symbol, start_ts=base_ts, end_ts=end_ts, allow_remote_fetch=False, standardize=False
    )
    assert warm_rows.size == n_rows
    shard_path = cm_peer._shard_path(symbol, "2024-01-01", tf="1m")
    os.remove(shard_path)
    peer_idx = cm_peer._ensure_symbol_index(symbol, tf="1m")
    peer_idx["shards"].pop("2024-01-01", None)
    assert cm_peer._save_index(symbol, tf="1m") is True
    cm_reader._ensure_symbol_index(symbol, tf="1m")
    after_del = await cm_reader.get_candles(
        symbol, start_ts=base_ts, end_ts=end_ts, allow_remote_fetch=False, standardize=False
    )
    assert after_del.size == 0

    # 5. Cache-only RMS retry preserves prior _rms_supplement_failures when coarse cache is empty.
    cm_reader._rms_supplement_failures[symbol] = {"15m": "TimeoutError"}
    empty_series = cm_reader._rms_series(symbol, np.empty(0, dtype=CANDLE_DTYPE), base_ts, end_ts)
    await cm_reader._rms_supplemented_series(
        symbol, empty_series, base_ts, end_ts, allow_remote_fetch=False
    )
    assert cm_reader._rms_supplement_failures[symbol].get("15m") == "TimeoutError"


@pytest.mark.asyncio
async def test_r3_remote_rms_race_and_contended_peer_append_preserves_scalar_ema(
    tmp_path, monkeypatch
):
    """Remote-enabled RMS retries on local+peer rewrite; contended peer append preserves scalar EMA continuation."""
    import portalocker
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    symbol = "BTC/USDT:USDT"
    base_ts = 1_704_067_200_000  # 2024-01-01T00:00:00Z
    span = 10.0
    n_rows = 40
    end_ts = base_ts + (n_rows - 1) * ONE_MIN_MS

    def _make_rows(start_idx: int, count: int, price_fn):
        arr = np.zeros(count, dtype=CANDLE_DTYPE)
        for i in range(count):
            idx = start_idx + i
            p = float(price_fn(idx))
            arr[i] = (base_ts + idx * ONE_MIN_MS, p, p, p, p, 1.0)
        return arr

    # 1. Remote-enabled first RMS read advances local generation AND a peer rewrites under index contention.
    cm_reader = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "rms"))
    cm_peer = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "rms"))
    initial_rows = _make_rows(0, n_rows, lambda i: 100.0 + (i % 3) * 1.5)
    rewritten_rows = _make_rows(0, n_rows, lambda i: 100.0 + i * 3.0)
    index_lock_path = cm_peer._index_path(symbol, tf="1m") + ".lock"
    orig_get_candles = cm_reader.get_candles
    raced = False

    async def _remote_then_peer_overwrite(*args, **kwargs):
        nonlocal raced
        if kwargs.get("allow_remote_fetch") and not raced:
            raced = True
            cm_reader._persist_batch(symbol, initial_rows, last_refresh_ms=end_ts + ONE_MIN_MS)
            rows = await orig_get_candles(*args, **{**kwargs, "allow_remote_fetch": False})
            with portalocker.Lock(index_lock_path, timeout=0, fail_when_locked=True):
                cm_peer._persist_batch(symbol, rewritten_rows, last_refresh_ms=end_ts + ONE_MIN_MS)
            return rows
        return await orig_get_candles(*args, **kwargs)

    monkeypatch.setattr(cm_reader, "get_candles", _remote_then_peer_overwrite)
    rms_out = await cm_reader.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=True
    )
    monkeypatch.undo()
    fresh = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "rms"))
    expected = await fresh.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    assert raced
    assert rms_out["current"][5.0][0] == pytest.approx(expected["current"][5.0][0])

    # 2. Contended peer append preserves warm scalar EMA continuation instead of resetting.
    cm_ema = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "ema"))
    cm_ema_peer = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "ema"))
    seed_ema = _make_rows(0, 20, lambda i: 100.0 + (20.0 if i < 10 else 0.0))
    t_warm = base_ts + 19 * ONE_MIN_MS
    cm_ema_peer._persist_batch(symbol, seed_ema, last_refresh_ms=t_warm + ONE_MIN_MS)
    cm_ema._now_ms_callback = lambda: t_warm + ONE_MIN_MS
    warm_ema = await cm_ema.get_latest_ema_close(symbol, span=span, allow_remote_fetch=False)

    t_next = t_warm + ONE_MIN_MS
    appended_bar = _make_rows(20, 1, lambda _i: 100.0)
    ema_lock_path = cm_ema_peer._index_path(symbol, tf="1m") + ".lock"
    with portalocker.Lock(ema_lock_path, timeout=0, fail_when_locked=True):
        cm_ema_peer._persist_batch(symbol, appended_bar, last_refresh_ms=t_next + ONE_MIN_MS)
    cm_ema._now_ms_callback = lambda: t_next + ONE_MIN_MS
    continued_ema = await cm_ema.get_latest_ema_close(symbol, span=span, allow_remote_fetch=False)
    alpha = 2.0 / (span + 1.0)
    assert continued_ema == pytest.approx(warm_ema * (1.0 - alpha) + 100.0 * alpha)


@pytest.mark.asyncio
async def test_r4_prior_day_seed_unindexed_older_repair_index_catchup_and_partial_failure_retention(
    tmp_path,
):
    """Verify R4 invariants: prior-day seed fingerprint, older unindexed repair, index catch-up, and failure retention."""
    import portalocker
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, GAP_REASON_NO_TRADES, ONE_MIN_MS

    symbol = "BTC/USDT:USDT"
    day2 = 1_704_153_600_000  # 2024-01-02T00:00:00Z
    day1_end = day2 - ONE_MIN_MS  # 2024-01-01T23:59:00Z

    def _rows(ts_price_pairs):
        arr = np.zeros(len(ts_price_pairs), dtype=CANDLE_DTYPE)
        for i, (ts, p) in enumerate(ts_price_pairs):
            arr[i] = (ts, p, p, p, p, 1.0)
        return arr

    # 1. _rms_source_fingerprint includes the prior-day seed shard when window starts at 00:01.
    cm_seed = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "seed"))
    fp_keys = cm_seed._rms_fingerprint_day_keys(symbol, day2 + ONE_MIN_MS, day2 + 10 * ONE_MIN_MS, "1m")
    assert "2024-01-01" in fp_keys
    assert "2024-01-02" in fp_keys

    # 2. Repair to an older unindexed shard invalidates scalar EMA warmed on a newer day.
    cm_r = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "older"))
    cm_p = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "older"))
    lock_path = cm_p._index_path(symbol, tf="1m") + ".lock"
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    with portalocker.Lock(lock_path, timeout=0, fail_when_locked=True):
        cm_p._persist_batch(symbol, _rows([(day1_end - ONE_MIN_MS, 200.0)]), last_refresh_ms=day2)
    cm_p._persist_batch(
        symbol, _rows([(day2 + i * ONE_MIN_MS, 100.0) for i in range(15)]), last_refresh_ms=day2 + 15 * ONE_MIN_MS
    )
    cm_r._now_ms_callback = lambda: day2 + 15 * ONE_MIN_MS
    ema_before = await cm_r.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    with portalocker.Lock(lock_path, timeout=0, fail_when_locked=True):
        cm_p._persist_batch(symbol, _rows([(day1_end, 50.0)]), last_refresh_ms=day2 + 15 * ONE_MIN_MS)
    ema_after = await cm_r.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    fresh = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "older"))
    fresh._now_ms_callback = lambda: day2 + 15 * ONE_MIN_MS
    ema_fresh = await fresh.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    assert ema_after != pytest.approx(ema_before)
    assert ema_after == pytest.approx(ema_fresh)

    # 3. Publishing an index for rows already consumed by the reader preserves warm scalar EMA.
    cm_c = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "catchup"))
    cm_cp = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "catchup"))
    catch_lock = cm_cp._index_path(symbol, tf="1m") + ".lock"
    seed2 = _rows([(day2 + i * ONE_MIN_MS, 100.0 + (20.0 if i < 10 else 0.0)) for i in range(20)])
    cm_cp._persist_batch(symbol, seed2, last_refresh_ms=day2 + 20 * ONE_MIN_MS)
    cm_c._now_ms_callback = lambda: day2 + 20 * ONE_MIN_MS
    await cm_c.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    # Peer appends under contention, reader consumes and advances EMA, then peer publishes index.
    with portalocker.Lock(catch_lock, timeout=0, fail_when_locked=True):
        cm_cp._persist_batch(symbol, _rows([(day2 + 20 * ONE_MIN_MS, 100.0)]), last_refresh_ms=day2 + 21 * ONE_MIN_MS)
    cm_c._now_ms_callback = lambda: day2 + 21 * ONE_MIN_MS
    ema_consumed = await cm_c.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    assert cm_cp._save_index(symbol, tf="1m") is True
    ema_after_pub = await cm_c.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    assert ema_after_pub == pytest.approx(ema_consumed)

    # 4. Cache-only retry retains prior 15m fetch failure even when partial cached 15m rows exist.
    cm_f = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "fail"))
    bar_15m = _rows([(day2, 100.0)])
    cm_f._save_shard(symbol, "2024-01-02", bar_15m, tf="15m")
    cm_f.__dict__.setdefault("_rms_supplement_failures", {})[symbol] = {"15m": "OhlcvFetchError"}
    empty_series = cm_f._rms_series(symbol, np.empty(0, dtype=CANDLE_DTYPE), day2, day2 + 60 * ONE_MIN_MS)
    await cm_f._rms_supplemented_series(symbol, empty_series, day2, day2 + 60 * ONE_MIN_MS, allow_remote_fetch=False)
    assert cm_f.rms_supplement_failures(symbol).get("15m") == "OhlcvFetchError"


@pytest.mark.asyncio
async def test_r5_post_catchup_rewrite_empty_refresh_revoked_proof_and_legacy_retry(
    tmp_path, monkeypatch
):
    """Verify R5 fixes: post-catchup rewrite, empty-refresh checkpoint, revoked no-trade proof, legacy retry."""
    import portalocker
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, GAP_REASON_NO_TRADES, ONE_MIN_MS

    symbol = "BTC/USDT:USDT"
    day2 = 1_704_153_600_000  # 2024-01-02T00:00:00Z

    def _rows(ts_price_pairs):
        arr = np.zeros(len(ts_price_pairs), dtype=CANDLE_DTYPE)
        for i, (ts, p) in enumerate(ts_price_pairs):
            arr[i] = (ts, p, p, p, p, 1.0)
        return arr

    # 1. Index catch-up preserves warm EMA, then a subsequent historical rewrite rebuilds it;
    #    and a contended rewrite followed by an empty-refresh checkpoint still invalidates.
    cm_r = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "rw"))
    cm_p = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "rw"))
    lock_path = cm_p._index_path(symbol, tf="1m") + ".lock"
    seed = _rows([(day2 + i * ONE_MIN_MS, 200.0 if i < 5 else 100.0) for i in range(25)])
    cm_p._persist_batch(symbol, seed, last_refresh_ms=day2 + 25 * ONE_MIN_MS)
    cm_r._now_ms_callback = lambda: day2 + 25 * ONE_MIN_MS
    ema_warm = await cm_r.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    assert ema_warm > 100.0

    # Ordinary rewrite removing the historical spike must rebuild EMA to 100.0.
    flat = _rows([(day2 + i * ONE_MIN_MS, 100.0) for i in range(25)])
    cm_p._persist_batch(symbol, flat, last_refresh_ms=day2 + 25 * ONE_MIN_MS)
    ema_flat = await cm_r.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    assert ema_flat == pytest.approx(100.0)

    # Contended rewrite followed by empty-refresh checkpoint (metadata-only index write) still invalidates.
    with portalocker.Lock(lock_path, timeout=0, fail_when_locked=True):
        cm_p._persist_batch(symbol, seed, last_refresh_ms=day2 + 26 * ONE_MIN_MS)
    cm_p._set_last_refresh_meta(symbol, day2 + 27 * ONE_MIN_MS)
    ema_after_meta = await cm_r.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    assert ema_after_meta == pytest.approx(ema_warm)

    # 2. Revoking a no-trade proof invalidates/recomputes RMS on the 1m-only fast path.
    cm_g = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "gap"))
    cm_gp = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "gap"))
    end_ts = day2 + 39 * ONE_MIN_MS
    g_rows = _rows([(day2, 100.0), (end_ts, 120.0)])
    cm_gp._persist_batch(symbol, g_rows, last_refresh_ms=end_ts + ONE_MIN_MS)
    idx_g = cm_gp._ensure_symbol_index(symbol, tf="1m")
    idx_g["meta"]["known_gaps"] = [
        {"start_ts": day2 + ONE_MIN_MS, "end_ts": end_ts - ONE_MIN_MS, "reason": GAP_REASON_NO_TRADES}
    ]
    assert cm_gp._save_index(symbol, tf="1m") is True
    r1 = await cm_g.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    assert 5.0 in r1["current"]
    # Retract no-trade proof in index without touching .npy shard.
    idx_g["meta"]["known_gaps"] = []
    assert cm_gp._save_index(symbol, tf="1m") is True
    r2 = await cm_g.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    fresh_g = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "gap"))
    r_fresh = await fresh_g.get_rms_emas(
        symbol, {"current": {5.0}}, end_ts=end_ts, forager_max_age_ms=600_000, allow_remote_fetch=False
    )
    assert r2["current"] == r_fresh["current"]

    # 3. Cold get_latest_ema_close reading a contended shard preserves EMA on later index catch-up.
    cm_cold = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "cold"))
    cm_cold_p = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "cold"))
    cold_lock = cm_cold_p._index_path(symbol, tf="1m") + ".lock"
    base_flat = _rows([(day2 + i * ONE_MIN_MS, 100.0) for i in range(15)])
    spiked = _rows([(day2 + i * ONE_MIN_MS, 200.0 if i < 5 else 100.0) for i in range(15)])
    cm_cold_p._persist_batch(symbol, base_flat, last_refresh_ms=day2 + 15 * ONE_MIN_MS)
    with portalocker.Lock(cold_lock, timeout=0, fail_when_locked=True):
        cm_cold_p._persist_batch(symbol, spiked, last_refresh_ms=day2 + 15 * ONE_MIN_MS)
    cm_cold._now_ms_callback = lambda: day2 + 15 * ONE_MIN_MS
    cold_ema = await cm_cold.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    assert cold_ema > 105.0
    assert cm_cold_p._save_index(symbol, tf="1m") is True
    after_catchup = await cm_cold.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    assert after_catchup == pytest.approx(cold_ema)

    # 4. Candle-only warmed reader sees a durable midnight shard written under index contention.
    cm_mid = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "midnight"))
    cm_mid_p = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "midnight"))
    mid_lock = cm_mid_p._index_path(symbol, tf="1m") + ".lock"
    cm_mid_p._persist_batch(symbol, _rows([(day2 - ONE_MIN_MS, 100.0)]), last_refresh_ms=day2)
    r_before = await cm_mid.get_candles(
        symbol, start_ts=day2 - ONE_MIN_MS, end_ts=day2, allow_remote_fetch=False, standardize=False
    )
    assert r_before["ts"].tolist() == [day2 - ONE_MIN_MS]
    with portalocker.Lock(mid_lock, timeout=0, fail_when_locked=True):
        cm_mid_p._persist_batch(symbol, _rows([(day2, 105.0)]), last_refresh_ms=day2 + ONE_MIN_MS)
    r_after = await cm_mid.get_candles(
        symbol, start_ts=day2 - ONE_MIN_MS, end_ts=day2, allow_remote_fetch=False, standardize=False
    )
    assert r_after["ts"].tolist() == [day2 - ONE_MIN_MS, day2]


@pytest.mark.asyncio
async def test_r7_bounded_1m_and_1h_pure_append_preserve_ema_and_pruned_shard_evicts_ram(tmp_path):
    """Pure appends preserve warm EMA under bounded 1m cap and native 1h; pruned missing shard evicts deleted day from RAM."""
    import portalocker
    from candlestick_manager import CANDLE_DTYPE, CandlestickManager, ONE_MIN_MS

    symbol = "BTC/USDT:USDT"
    day2 = 1_704_153_600_000  # 2024-01-02T00:00:00Z

    def _rows(ts_price_pairs):
        arr = np.zeros(len(ts_price_pairs), dtype=CANDLE_DTYPE)
        for i, (ts, p) in enumerate(ts_price_pairs):
            arr[i] = (ts, p, p * 1.05, p * 0.95, p, 1.0)
        return arr

    # 1. Bounded 1m RAM cap (24 rows < 40 rows on disk): contended pure append preserves EMA continuation.
    cm_b = CandlestickManager(
        exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "bounded"), max_memory_candles_per_symbol=24
    )
    cm_bp = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "bounded"))
    seed40 = _rows([(day2 + i * ONE_MIN_MS, 200.0 if i < 15 else 100.0) for i in range(40)])
    t40 = day2 + 39 * ONE_MIN_MS
    cm_bp._persist_batch(symbol, seed40, last_refresh_ms=t40 + ONE_MIN_MS)
    cm_b._now_ms_callback = lambda: t40 + ONE_MIN_MS
    ema_before = await cm_b.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    b_lock = cm_bp._index_path(symbol, tf="1m") + ".lock"
    with portalocker.Lock(b_lock, timeout=0, fail_when_locked=True):
        cm_bp._persist_batch(symbol, _rows([(t40 + ONE_MIN_MS, 100.0)]), last_refresh_ms=t40 + 2 * ONE_MIN_MS)
    cm_b._now_ms_callback = lambda: t40 + 2 * ONE_MIN_MS
    ema_after = await cm_b.get_latest_ema_close(symbol, span=10.0, allow_remote_fetch=False)
    alpha = 2.0 / 11.0
    assert ema_after == pytest.approx(ema_before * (1.0 - alpha) + 100.0 * alpha)

    # 2. Native 1h pure append under index contention preserves warm 1h log-range EMA continuation.
    hour = 60 * ONE_MIN_MS
    cm_h = CandlestickManager(exchange=object(), exchange_name="fake", cache_dir=str(tmp_path / "tf1h"))
    cm_hp = CandlestickManager(exchange=object(), exchange_name="fake", cache_dir=str(tmp_path / "tf1h"))
    seed_h = np.array(
        [
            (day2 + i * hour, 100.0, 120.0 if i < 20 else 105.0, 100.0, 100.0, 1.0)
            for i in range(35)
        ],
        dtype=CANDLE_DTYPE,
    )
    t_h = day2 + 34 * hour
    cm_hp._persist_batch(symbol, seed_h, timeframe="1h", last_refresh_ms=t_h + hour)
    cm_h._now_ms_callback = lambda: t_h + hour
    lr_before = await cm_h.get_latest_ema_log_range(symbol, span=10.0, timeframe="1h", allow_remote_fetch=False)
    assert np.isfinite(lr_before)
    h_lock = cm_hp._index_path(symbol, tf="1h") + ".lock"
    appended_h = np.array([(t_h + hour, 100.0, 105.0, 100.0, 100.0, 1.0)], dtype=CANDLE_DTYPE)
    with portalocker.Lock(h_lock, timeout=0, fail_when_locked=True):
        cm_hp._persist_batch(symbol, appended_h, timeframe="1h", last_refresh_ms=t_h + 2 * hour)
    cm_h._now_ms_callback = lambda: t_h + 2 * hour
    lr_after = await cm_h.get_latest_ema_log_range(symbol, span=10.0, timeframe="1h", allow_remote_fetch=False)
    fresh_h = CandlestickManager(exchange=object(), exchange_name="fake", cache_dir=str(tmp_path / "tf1h"))
    fresh_h._now_ms_callback = lambda: t_h + 2 * hour
    lr_fresh_reboot = await fresh_h.get_latest_ema_log_range(
        symbol, span=10.0, timeframe="1h", allow_remote_fetch=False
    )
    assert lr_after > lr_fresh_reboot

    # 3. Candle-only reader evicts deleted day from RAM when index check prunes missing shard.
    cm_d = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "del"))
    cm_dp = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "del"))
    day1_ts = day2 - ONE_MIN_MS
    cm_dp._persist_batch(symbol, _rows([(day1_ts, 100.0), (day2, 105.0)]), last_refresh_ms=day2 + ONE_MIN_MS)
    warm = await cm_d.get_candles(
        symbol, start_ts=day1_ts, end_ts=day2, allow_remote_fetch=False, standardize=False
    )
    assert warm["ts"].tolist() == [day1_ts, day2]
    os.remove(cm_dp._shard_path(symbol, "2024-01-01", tf="1m"))
    cm_d._ensure_symbol_index(symbol, tf="1m")
    surviving = await cm_d.get_candles(
        symbol, start_ts=day1_ts, end_ts=day2, allow_remote_fetch=False, standardize=False
    )
    assert surviving["ts"].tolist() == [day2]

    # 4. Deleting a primary shard when a valid partial legacy shard survives on the same day
    #    evicts the deleted primary row from RAM while retaining surviving legacy rows.
    cm_leg = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "leg"))
    cm_leg_p = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "leg"))
    legacy_dir = tmp_path / "leg" / "legacy" / "1m" / "BTC"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    cm_leg._legacy_shard_dirs = lambda *_a: [str(legacy_dir)]
    cm_leg_p._legacy_shard_dirs = lambda *_a: [str(legacy_dir)]
    cm_leg._legacy_shard_paths_cache.clear()
    cm_leg_p._legacy_shard_paths_cache.clear()
    leg_row = _rows([(day1_ts - ONE_MIN_MS, 91.0)])
    np.save(legacy_dir / "2024-01-01.npy", leg_row)
    cm_leg_p._persist_batch(symbol, _rows([(day1_ts, 100.0), (day2, 105.0)]), last_refresh_ms=day2 + ONE_MIN_MS)
    warm_leg = await cm_leg.get_candles(
        symbol, start_ts=day1_ts - ONE_MIN_MS, end_ts=day2, allow_remote_fetch=False, standardize=False
    )
    assert warm_leg["ts"].tolist() == [day1_ts - ONE_MIN_MS, day1_ts, day2]
    os.remove(cm_leg_p._shard_path(symbol, "2024-01-01", tf="1m"))
    cm_leg._ensure_symbol_index(symbol, tf="1m")
    after_leg = await cm_leg.get_candles(
        symbol, start_ts=day1_ts - ONE_MIN_MS, end_ts=day2, allow_remote_fetch=False, standardize=False
    )
    assert after_leg["ts"].tolist() == [day1_ts - ONE_MIN_MS, day2]

    # 5. With a warm scalar EMA, corrupting a shard must NOT clear cached 1m RAM rows
    #    before strict WebSocket ingestion raises.
    cm_ws = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "ws_corrupt"))
    rows12 = _rows([(day2 + i * ONE_MIN_MS, 100.0 + i) for i in range(12)])
    t12 = day2 + 11 * ONE_MIN_MS
    cm_ws._persist_batch(symbol, rows12, last_refresh_ms=t12 + ONE_MIN_MS, merge_cache=True)
    cm_ws._now_ms_callback = lambda: t12 + ONE_MIN_MS
    assert np.isfinite(await cm_ws.get_latest_ema_close(symbol, span=5.0, allow_remote_fetch=False))
    corrupt_path = Path(cm_ws._shard_path(symbol, "2024-01-02", tf="1m"))
    corrupt_path.write_bytes(b"corrupt shard bytes")
    cm_ws._ensure_symbol_index(symbol, tf="1m")
    np.testing.assert_array_equal(cm_ws._ensure_symbol_cache(symbol), rows12)

    # Also preserve cached 1m RAM rows when primary contains a malformed scalar .npy array.
    cm_scalar = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "ws_scalar"))
    cm_scalar._persist_batch(symbol, rows12, last_refresh_ms=t12 + ONE_MIN_MS, merge_cache=True)
    cm_scalar._now_ms_callback = lambda: t12 + ONE_MIN_MS
    assert np.isfinite(await cm_scalar.get_latest_ema_close(symbol, span=5.0, allow_remote_fetch=False))
    np.save(cm_scalar._shard_path(symbol, "2024-01-02", tf="1m"), np.array(42))
    cm_scalar._ensure_symbol_index(symbol, tf="1m")
    np.testing.assert_array_equal(cm_scalar._ensure_symbol_cache(symbol), rows12)

    # Also preserve cached 1m RAM rows when a scalar legacy shard survives primary deletion,
    # or when a corrupt legacy shard appears after warmup alongside a peer primary rewrite.
    cm_sleg = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "ws_sleg"))
    sleg_dir = tmp_path / "ws_sleg_legacy"
    sleg_dir.mkdir(parents=True, exist_ok=True)
    cm_sleg._legacy_shard_dirs = lambda *_a: [str(sleg_dir)]
    cm_sleg._persist_batch(symbol, rows12, last_refresh_ms=t12 + ONE_MIN_MS, merge_cache=True)
    np.save(sleg_dir / "2024-01-02.npy", np.array(42))
    os.remove(cm_sleg._shard_path(symbol, "2024-01-02", tf="1m"))
    cm_sleg._ensure_symbol_index(symbol, tf="1m")
    np.testing.assert_array_equal(cm_sleg._ensure_symbol_cache(symbol), rows12)

    cm_late = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "ws_late"))
    cm_late_p = CandlestickManager(exchange=None, exchange_name="fake", cache_dir=str(tmp_path / "ws_late"))
    late_leg_dir = tmp_path / "ws_late_legacy"
    late_leg_dir.mkdir(parents=True, exist_ok=True)
    cm_late._legacy_shard_dirs = lambda *_a: [str(late_leg_dir)]
    cm_late._persist_batch(symbol, rows12, last_refresh_ms=t12 + ONE_MIN_MS, merge_cache=True)
    cm_late._now_ms_callback = lambda: t12 + ONE_MIN_MS
    assert np.isfinite(await cm_late.get_latest_ema_close(symbol, span=5.0, allow_remote_fetch=False))
    (late_leg_dir / "2024-01-02.npy").write_bytes(b"corrupt late legacy")
    late_lock = cm_late_p._index_path(symbol, tf="1m") + ".lock"
    with portalocker.Lock(late_lock, timeout=0, fail_when_locked=True):
        cm_late_p._persist_batch(symbol, _rows([(day2 + i * ONE_MIN_MS, 200.0 + i) for i in range(12)]), last_refresh_ms=t12 + ONE_MIN_MS)
    cm_late._ensure_symbol_index(symbol, tf="1m")
    np.testing.assert_array_equal(cm_late._ensure_symbol_cache(symbol), rows12)
