"""Retry eligibility must never certify a missing observation."""

import asyncio

import numpy as np
import pytest

from candlestick_manager import (
    CANDLE_DTYPE,
    CandlestickManager,
    GAP_REASON_FETCH_FAILED,
    ONE_MIN_MS,
    _GAP_MAX_RETRIES,
    _GAP_PERSISTENT_RETRY_MS,
)

M = ONE_MIN_MS
H = 60 * M
SYMBOL = "TEST/USDT:USDT"


def row(ts, volume=1):
    return (ts, 100, 103, 99, 102, volume)


class Source:
    id = "demo"

    def __init__(self):
        self.calls = []
        self.rows = []

    async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
        self.calls.append((timeframe, since, limit))
        await asyncio.sleep(0)
        return self.rows


@pytest.mark.asyncio
@pytest.mark.parametrize("volume", [0, 7])
@pytest.mark.parametrize("ttl", [None, 1])
async def test_empty_minute_coalesces_without_inventing_coverage(tmp_path, volume, ttl):
    source = Source()
    source.id = "hyperliquid"
    now = 500 * M + 21_000
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: now
    cm._persist_batch(SYMBOL, np.array([row(498 * M)], dtype=CANDLE_DTYPE), timeframe="1m")

    async def read():
        return await cm.get_candles(SYMBOL, start_ts=498 * M, max_age_ms=ttl)

    for rows in await asyncio.gather(read(), read(), read()):
        assert rows["ts"].tolist() == [498 * M]
    assert len(source.calls) == 1

    async def current_rms():
        return (await cm.get_rms_emas(
            SYMBOL, {"current": {2.0}}, end_ts=499 * M,
            forager_max_age_ms=0, allow_remote_fetch=False,
        ))["current"]

    assert not await current_rms()
    assert not cm._get_known_gaps_enhanced(SYMBOL)
    assert not cm.get_completed_candle_health(SYMBOL, {"1m": 2}, now_ms=now)["timeframes"]["1m"]["coverage_ok"]
    now += 1_999
    source.rows = [row(499 * M, volume)]
    assert (await read()).size == 1
    assert len(source.calls) == 1
    now += 1
    recovered = await read()
    assert recovered["ts"].tolist() == [498 * M, 499 * M]
    assert recovered["bv"][-1] == volume
    assert (await current_rms())[2.0][1] == 499 * M
    assert len(source.calls) == 2
    assert not cm._synthetic_timestamps.get(SYMBOL)
    cold = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cold._now_ms_callback = lambda: now
    np.testing.assert_array_equal(
        await cold.get_candles(SYMBOL, start_ts=498 * M, allow_remote_fetch=False), recovered
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("bypass", ["minute", "strict", "force", "audit", "gap", "urgent"])
async def test_empty_minute_bypass(tmp_path, bypass):
    source = Source()
    now = 500 * M + (59_999 if bypass == "minute" else 1_999)
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: now
    cm._persist_batch(SYMBOL, np.array([row(498 * M)], dtype=CANDLE_DTYPE), timeframe="1m")
    await cm.refresh(SYMBOL)
    assert len(source.calls) == 1
    now += 1
    latest = now // M * M - M
    source.rows = [row(ts) for ts in range(499 * M, latest + M, M)]
    if bypass == "audit":
        await cm.refresh(SYMBOL, force_overlap=True)
    else:
        if bypass == "urgent":
            cm._urgent_1m_symbols_provider = lambda: [SYMBOL]
        rows = await cm.get_candles(
            SYMBOL, start_ts=498 * M, force_refetch_gaps=bypass == "gap",
            max_age_ms={"force": 0, "urgent": M}.get(bypass), strict=bypass == "strict",
        )
        assert rows["ts"][-1] == latest
    assert len(source.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("tf,step", [("1m", M), ("1h", H)])
async def test_malformed_page_does_not_buy_empty_page_cooldown(tmp_path, tf, step):
    source = Source()
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path), default_window_candles=1)
    cm._now_ms_callback = lambda: 101 * step
    source.rows = [row(100 * step, -1)]
    if tf == "1m":
        await cm.refresh(SYMBOL)
        assert not cm.get_last_refresh_ms(SYMBOL)
    else:
        assert not (await cm.get_candles(SYMBOL, start_ts=100 * step, timeframe=tf)).size
    source.rows = [row(100 * step)]
    rows = await cm.get_candles(SYMBOL, start_ts=100 * step, timeframe=tf)
    assert rows["ts"].tolist() == [100 * step]
    assert len(source.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("cached_end", [False, True])
async def test_empty_native_page_leaves_unprobed_history_reachable(tmp_path, cached_end):
    source = Source()
    source.id = "bitunix"
    now = 600 * H
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: now
    if cached_end:
        cm._persist_batch(SYMBOL, np.array([row(599 * H)], dtype=CANDLE_DTYPE), timeframe="1h")

    async def read(**kwargs):
        return await cm.get_candles(SYMBOL, start_ts=100 * H, timeframe="1h", **kwargs)

    def health():
        return cm.get_completed_candle_health(SYMBOL, {"1h": 500}, now_ms=now)["timeframes"]["1h"]

    assert (await read()).size == int(cached_end)
    assert health()["refreshable_missing_spans"] == [(300 * H, (598 if cached_end else 599) * H)]
    await read()
    source.rows = [row(i * H) for i in range(500, 600)]
    assert (await read()).size == 100
    assert not health()["refresh_needed"]
    assert health()["missing_candles"] == health()["deferred_missing_candles"] == 400
    assert not health()["coverage_ok"]
    await read()
    assert source.calls == [("1h", n * H, 200) for n in (100, 300, 500)]


@pytest.mark.asyncio
@pytest.mark.parametrize("bypass", ["expiry", "force_refetch_gaps", "strict"])
async def test_native_interior_cooldown_expiry_and_bypass(tmp_path, bypass):
    now = 110 * H
    source = Source()
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: now
    initial = np.array([row(100 * H), row(105 * H), row(109 * H)], dtype=CANDLE_DTYPE)
    cm._persist_batch(SYMBOL, initial, timeframe="1h")

    async def read(**kwargs):
        return await cm.get_candles(SYMBOL, start_ts=100 * H, timeframe="1h", **kwargs)

    for rows in await asyncio.gather(read(), read()):
        np.testing.assert_array_equal(rows, initial)
    assert len(source.calls) == 1
    now += 1
    report = cm.get_completed_candle_health(SYMBOL, {"1h": 10}, now_ms=now)["timeframes"]["1h"]
    assert report["missing_candles"] == report["deferred_missing_candles"] == 7
    assert not report["refresh_needed"]
    assert not report["coverage_ok"]
    if bypass == "expiry":
        now += 5 * M
        await read()
    else:
        await read(**{bypass: True})
    assert len(source.calls) == 2


@pytest.mark.asyncio
async def test_native_internal_holes_and_new_suffix_progress_independently(tmp_path):
    source = Source()
    source.id = "kucoinfutures"
    now = 112 * H - 1
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: now
    source.rows = [row(100 * H), row(104 * H), row(110 * H)]
    request = dict(start_ts=100 * H, timeframe="1h")
    assert (await cm.get_candles(SYMBOL, **request)).size == 3
    assert (await cm.get_candles(SYMBOL, **request)).size == 3
    assert len(source.calls) == 1
    now += 1
    report = cm.get_completed_candle_health(SYMBOL, {"1h": 12}, now_ms=now)["timeframes"]["1h"]
    assert report["refreshable_missing_spans"] == [(111 * H, 111 * H)]
    source.rows = []
    assert (await cm.get_candles(SYMBOL, **request)).size == 3
    source.rows = [row(111 * H)]
    assert (await cm.get_candles(SYMBOL, **request)).size == 4
    assert source.calls == [("1h", n * H, 200) for n in (99, 109, 109)]


@pytest.mark.parametrize("width,bracketed", [(198, True), (7, False), (7, True)])
def test_contextual_health_requires_a_complete_bounded_page(tmp_path, width, bracketed):
    source = Source()
    source.id = "kucoinfutures"
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    now = (101 + width + int(bracketed)) * M
    cm._now_ms_callback = lambda: now
    rows = [row(ts * M) for ts in range(101)]
    if bracketed:
        rows.append(row(now - M))
    cm._cache[SYMBOL] = np.array(rows, dtype=CANDLE_DTYPE)
    cm._add_known_gap(
        SYMBOL, 101 * M, (100 + width) * M, reason=GAP_REASON_FETCH_FAILED,
        retry_count=_GAP_MAX_RETRIES,
    )

    def health():
        return cm.get_completed_candle_health(
            SYMBOL, {"1m": width + 1 + int(bracketed)}, now_ms=now
        )["timeframes"]["1m"]

    assert health()["missing_candles"] == width
    assert not health()["coverage_ok"]
    assert health()["refresh_needed"] == (bracketed and width == 7)
    expected = (101 * M, 107 * M) if bracketed and width == 7 else None
    assert cm.plan_rms_history_repair(SYMBOL, 20, now_ms=now) == expected
    gaps = cm._get_known_gaps_enhanced(SYMBOL)
    gaps[0]["last_retry_at"] = now - _GAP_PERSISTENT_RETRY_MS
    cm._save_known_gaps_enhanced(SYMBOL, gaps)
    assert health()["refresh_needed"]


@pytest.mark.asyncio
async def test_live_tail_recovers_past_an_empty_forward_page(tmp_path):
    class Window(Source):
        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            self.calls.append(since)
            return [row(ts) for ts in range(since, since + limit * M, M) if 119 * M <= ts <= 120 * M]

    source = Window()
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: 121 * M
    cm._ccxt_limit_default = 8
    cm._persist_batch(SYMBOL, np.array([row(100 * M)], dtype=CANDLE_DTYPE), timeframe="1m")
    rows = await cm.get_candles(SYMBOL, start_ts=100 * M)
    assert source.calls[:2] == [101 * M, 113 * M]
    assert rows["ts"].tolist() == [100 * M, 119 * M, 120 * M]
    assert not cm._get_known_gaps_enhanced(SYMBOL)


@pytest.mark.asyncio
async def test_partial_native_page_cannot_defer_a_rejected_followup(tmp_path):
    class Partial(Source):
        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            self.calls.append(since)
            return [row(100 * H)] if since == 100 * H else [row(101 * H, -1)]

    source = Partial()
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: 105 * H
    cm._persist_batch(SYMBOL, np.array([row(104 * H)], dtype=CANDLE_DTYPE), timeframe="1h")
    rows = await cm.get_candles(SYMBOL, start_ts=100 * H, timeframe="1h")
    assert rows["ts"].tolist() == [100 * H, 104 * H]
    assert source.calls == [100 * H, 101 * H]
    report = cm.get_completed_candle_health(SYMBOL, {"1h": 5}, now_ms=105 * H)["timeframes"]["1h"]
    assert report["refreshable_missing_spans"] == [(101 * H, 103 * H)]
