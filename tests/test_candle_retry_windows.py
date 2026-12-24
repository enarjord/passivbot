"""Retry eligibility must never certify a missing observation."""

import asyncio

import numpy as np
import pytest

from candlestick_manager import (
    CANDLE_DTYPE,
    CandlestickManager,
    GAP_REASON_FETCH_FAILED,
    ONE_MIN_MS,
    OhlcvFetchError,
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


@pytest.mark.asyncio
@pytest.mark.parametrize("basis", ["indexed", "reopened", "arrives_later"])
async def test_narrow_hour_poll_keeps_latest_hour_available_to_strategy(tmp_path, basis):
    source = Source()
    latest = 144 * H  # Earlier rows occupy a different shard.
    now = latest + H + 10_000
    history = np.array([row(ts) for ts in range(latest - 24 * H, latest, H)], dtype=CANDLE_DTYPE)
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    if basis != "arrives_later":
        cm._persist_batch(SYMBOL, history, timeframe="1h")
    if basis == "reopened":
        cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: now

    def due():
        report = cm.get_completed_candle_health(SYMBOL, {"1h": 1}, now_ms=now)
        return report["timeframes"]["1h"]["refreshable_missing_spans"]

    narrow = await cm.get_candles(
        SYMBOL, start_ts=latest, end_ts=latest, timeframe="1h", standardize=False
    )
    assert not narrow.size
    if basis == "arrives_later":
        assert not due()
        writer = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
        writer._persist_batch(SYMBOL, history, timeframe="1h")
    now += 1_000
    assert due() == [(latest, latest)]
    source.rows = [row(latest)]
    metrics = await cm.get_latest_ema_metric_spans(
        SYMBOL, {"log_range": [8.0]}, timeframe="1h", max_age_ms=M,
        allow_local_hour_preview=False, held_hour_rollups={},
    )
    assert np.isfinite(metrics["log_range"][8.0])
    assert len(source.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("returned", [[], [158, 159], [151, 158, 159]])
async def test_historical_request_end_is_not_the_latest_finalized_hour(tmp_path, returned):
    source = Source()
    source.id = "bybit"
    source.rows = [row(n * H) for n in returned]
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: 160 * H
    cm._persist_batch(
        SYMBOL, np.array([row(150 * H), row(158 * H)], dtype=CANDLE_DTYPE), timeframe="1h"
    )
    for attempt in range(3):
        data = await cm.get_candles(SYMBOL, start_ts=150 * H, end_ts=153 * H, timeframe="1h")
        assert data["ts"].tolist() == [150 * H] + [n * H for n in returned if n <= 153]
        if attempt == 0:
            initial_calls = len(source.calls)
    assert len(source.calls) == initial_calls > 0
    report = cm.get_completed_candle_health(SYMBOL, {"1h": 10}, now_ms=160 * H)
    assert report["timeframes"]["1h"]["refreshable_missing_spans"] == [
        (154 * H, 157 * H), (159 * H, 159 * H)
    ]


@pytest.mark.asyncio
async def test_ladder_does_not_repeat_coarse_probe_past_historical_end(tmp_path):
    class Market(Source):
        id = "bybit"
        timeframes = {"1m": "1m", "5m": "5m"}

        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            self.calls.append((timeframe, since, limit))
            step = M if timeframe == "1m" else 5 * M
            return [row(t) for t in range(10 * H + 15 * M, 10 * H + 35 * M, step) if t >= since][:limit]

    source = Market()
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    now = 10 * H + 35 * M
    cm._now_ms_callback = lambda: now
    for _ in range(3):
        result = await cm.get_candles_with_resolution_ladder(SYMBOL, start_ts=10 * H + 4 * M)
        assert result.source_counts == {"1m": 20}
        now += 5_000
    assert sum(tf == "5m" for tf, _, _ in source.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent", [False, True])
@pytest.mark.parametrize(
    "venue,forming", [("bybit", True), ("kucoinfutures", True), ("kucoinfutures", False), ("demo", False)]
)
async def test_empty_suffix_of_overlap_poll_is_shared(tmp_path, venue, forming, concurrent):
    class Overlap(Source):
        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            self.calls.append(since)
            await asyncio.sleep(0)
            lower = since + M if venue == "kucoinfutures" else since
            upper = params.get("until", now)
            return [r for r in self.rows if lower <= r[0] <= upper][:limit]

    source = Overlap()
    source.id = venue
    now = 300 * M + 15_000
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path), overlap_candles=2)
    cm._now_ms_callback = lambda: now
    seed = [row(n * M) for n in range(290, 297)]
    cm._persist_batch(SYMBOL, np.array(seed, dtype=CANDLE_DTYPE), timeframe="1m")
    # The overlap corrects the last stored volume. Only some endpoints
    # honor the exclusive end bound and omit the still-forming candle.
    corrected = seed[:-1] + [row(296 * M, 9)]
    source.rows = corrected + ([row(300 * M)] if forming else [])

    async def read():
        return await cm.get_candles(SYMBOL, start_ts=290 * M, max_age_ms=M)

    results = await asyncio.gather(*(read() for _ in range(4))) if concurrent else [
        await read() for _ in range(4)
    ]
    for result in results:
        assert result["ts"].tolist() == [n * M for n in range(290, 297)]
        assert result["bv"][-1] == 9
    expected = [293 * M, 295 * M] if venue == "kucoinfutures" else [294 * M, 297 * M]
    assert source.calls == expected
    assert not cm._get_known_gaps_enhanced(SYMBOL)
    source.rows = corrected + [row(n * M) for n in range(297, 301)]
    now += 1_999
    assert (await read())["ts"][-1] == 296 * M
    assert source.calls == expected
    now += 1
    assert (await read())["ts"][-1] == 299 * M
    assert source.calls == expected + expected[:1]


@pytest.mark.asyncio
async def test_empty_followup_does_not_hide_rejected_minute_in_overlap(tmp_path):
    class MixedPage(Source):
        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            self.calls.append(since)
            if len(self.calls) == 1:
                return [row(98 * M, 7), row(99 * M, -1), row(100 * M)]
            return [] if len(self.calls) == 2 else [row(99 * M)]

    source = MixedPage()
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path), overlap_candles=1)
    cm._now_ms_callback = lambda: 100 * M
    cm._persist_batch(SYMBOL, np.array([row(98 * M)], dtype=CANDLE_DTYPE), timeframe="1m")
    await cm.refresh(SYMBOL)
    result = await cm.get_candles(SYMBOL, start_ts=98 * M)
    assert result["bv"].tolist() == [7, 1]
    assert len(source.calls) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("tf,step", [("1m", M), ("1h", H)])
@pytest.mark.parametrize("kind", ["forming", "future", "rejected"])
async def test_only_valid_forming_page_can_defer_missing_completed_rows(tmp_path, tf, step, kind):
    source = Source()
    source.id = "bybit"
    now = 200 * step + 3_000
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: now
    source.rows = [row((201 if kind == "future" else 200) * step)]
    if kind == "rejected":
        source.rows.insert(0, row(199 * step, -1))
    for _ in range(2):
        data = await cm.get_candles(SYMBOL, start_ts=199 * step, timeframe=tf)
        assert not data.size
    assert len(source.calls) == (1 if kind == "forming" else 2)


@pytest.mark.asyncio
async def test_forming_hour_cannot_defer_an_unprobed_page(tmp_path):
    source = Source()
    source.id = "bybit"
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: 200 * H
    cm._ccxt_limit_default = 4
    source.rows = [row(200 * H)]
    await cm.get_candles(SYMBOL, start_ts=190 * H, timeframe="1h")
    report = cm.get_completed_candle_health(SYMBOL, {"1h": 10}, now_ms=200 * H)
    assert report["timeframes"]["1h"]["refreshable_missing_spans"] == [(194 * H, 199 * H)]


@pytest.mark.asyncio
async def test_native_prefix_progress_when_provider_ignores_upper_bound(tmp_path):
    source = Source()
    source.rows = [row(n * H) for n in range(16, 20)]
    cm = CandlestickManager(exchange=source, cache_dir=str(tmp_path))
    cm._now_ms_callback = lambda: 20 * H
    cm._ccxt_limit_default = 4
    for _ in range(4):
        data = await cm.get_candles(SYMBOL, start_ts=8 * H, timeframe="1h")
        assert data["ts"].tolist() == [n * H for n in range(16, 20)]
    assert source.calls == [("1h", 8 * H, 4), ("1h", 12 * H, 4)]


@pytest.mark.asyncio
@pytest.mark.parametrize("polls", ["shared", "concurrent", "separate"])
@pytest.mark.parametrize("interior_gap", [False, True])
async def test_long_window_counts_only_real_polls(tmp_path, polls, interior_gap):
    source = Source()
    source.id = "bitunix"
    midnight = 3 * 1440
    now = (midnight + 3) * M + 1_000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        hole = midnight - 2
        cm._cache[SYMBOL] = np.array(
            [row(n * M) for n in range(100, midnight) if not interior_gap or n != hole],
            dtype=CANDLE_DTYPE,
        )

        def retries():
            return [
                (g["start_ts"] // M, g["end_ts"] // M, g["retry_count"])
                for g in cm._get_known_gaps_enhanced(SYMBOL)
            ]

        async def read():
            return await cm.get_candles(SYMBOL, start_ts=100 * M, standardize=False)

        # The window includes historical repair, but its final UTC day is still open.
        if polls == "concurrent":
            results = await asyncio.gather(read(), read(), read())
        else:
            results = []
            for _ in range(3):
                if polls == "separate":
                    now += 2_000
                results.append(await read())
        assert all(data["ts"][-1] == (midnight - 1) * M for data in results)
        requests = 3 if polls == "separate" else 1
        assert len(source.calls) == requests
        assert retries() == ([(hole, hole, requests)] if interior_gap else [])
        source.rows = [row(n * M) for n in range(midnight, midnight + 3)]
        now += 2_000
        recovered = await read()
        np.testing.assert_array_equal(recovered[-3:], np.array(source.rows, dtype=CANDLE_DTYPE))
        assert len(source.calls) == requests + 1
        assert retries() == ([(hole, hole, min(requests + 1, 3))] if interior_gap else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("missing", [1, 3])
async def test_held_hour_page_edge_gets_one_repair_with_overlap(tmp_path, warm, missing):
    calls = []

    class Venue:
        id = "kucoinfutures"

        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            start = since // H + 1
            calls.append(start)
            return [
                row(i * H) for i in range(start, min(start + limit, 1000))
                if i not in range(801, 801 + missing)
            ]

    now = 1000 * H + 10_000
    with CandlestickManager(
        exchange=Venue(), cache_dir=str(tmp_path), archive_enabled=False,
        gap_tolerance_ohlcvs_minutes=120,
    ) as cm:
        cm._now_ms_callback = lambda: now
        if warm:
            cm._persist_batch(
                SYMBOL, np.array([row(i * H) for i in range(500, 801)], dtype=CANDLE_DTYPE),
                timeframe="1h",
            )

        async def read():
            turn = await cm.prepare_held_hour(SYMBOL, 250.0, max_age_ms=600_000)
            values = await cm.get_latest_ema_metric_spans(
                SYMBOL, {"log_range": [250.0]}, timeframe="1h",
                max_age_ms=600_000, held_hour_turn=turn,
            )
            return values["log_range"][250.0]

        # Hour 800 is outside the first page. Cached rows alone cannot prove a gap.
        assert np.isnan(await read())
        assert calls[0] == 801 and calls.count(801) == 1
        calls.clear()
        now += 10_000
        value = await read()
        assert calls == [800]
        assert np.isfinite(value) if missing == 1 else np.isnan(value)
        calls.clear()
        now += 10_000
        await read()
        assert not calls


@pytest.mark.asyncio
@pytest.mark.parametrize("venue", ["bitunix", "bybit", "hyperliquid"])
async def test_refresh_counts_newly_bounded_hole_before_poll_reuse(tmp_path, venue):
    class Market(Source):
        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            self.calls.append(since)
            return [
                row(i * M) for i in range(since // M, min(4322, since // M + limit))
                if i != 4320
            ]

    source = Market()
    source.id = venue
    now = 4325 * M + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        cm._cache[SYMBOL] = np.array([row(n * M) for n in range(100, 4320)], dtype=CANDLE_DTYPE)
        for _ in range(2):
            data = await cm.get_candles(SYMBOL, start_ts=100 * M, standardize=False, max_age_ms=1)
            assert data["ts"][-1] == 4321 * M
            assert [
                (g["start_ts"], g["end_ts"], g["retry_count"])
                for g in cm._get_known_gaps_enhanced(SYMBOL)
            ] == [(4320 * M, 4320 * M, 1)]
        # A deferred Hyperliquid gap splits correction overlap from the tail.
        assert source.calls.count(4322 * M) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [1, 2])
async def test_empty_held_page_contradicting_cached_hours_retries_promptly(tmp_path, cached):
    class Market(Source):
        id = "bitunix"

        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            self.calls.append(since)
            if len(self.calls) == 1:
                return []
            return [row(i * H) for i in range(since // H, 1000)]

    source = Market()
    now = 1000 * H + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        cm._persist_batch(
            SYMBOL, np.array([row(i * H) for i in range(999 - cached, 999)], dtype=CANDLE_DTYPE),
            timeframe="1h",
        )

        async def read():
            turn = await cm.prepare_held_hour(SYMBOL, 48.0, max_age_ms=600_000)
            values = await cm.get_latest_ema_metric_spans(
                SYMBOL, {"log_range": [48.0]}, timeframe="1h", max_age_ms=600_000,
                held_hour_turn=turn,
            )
            return values["log_range"][48.0]

        assert np.isnan(await read())
        now += M
        assert np.isnan(await read())
        now += 4 * M
        assert np.isfinite(await read())


@pytest.mark.asyncio
@pytest.mark.parametrize("tf,step", [("1m", M), ("1h", H)])
async def test_checked_tail_delays_only_the_background_scan(tmp_path, tf, step):
    source = Source()
    now = 100 * step + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        cm._persist_batch(SYMBOL, np.array([row(98 * step)], dtype=CANDLE_DTYPE), timeframe=tf)
        await cm.get_candles(SYMBOL, start_ts=98 * step, timeframe=tf)

        def health():
            count = now // step - 98
            return cm.get_completed_candle_health(SYMBOL, {tf: count}, now_ms=now)["timeframes"][tf]

        now += 3000
        assert health()["refresh_needed"]
        assert not health()["candidate_refresh_needed"]
        now = 100 * step + 5000 + 15 * M - 1
        assert not health()["candidate_refresh_needed"]
        now += 1
        assert health()["candidate_refresh_needed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [199, 300])
async def test_empty_prefix_delay_depends_on_cached_row_in_attempted_page(tmp_path, cached):
    source = Source()
    source.id = "bitunix"
    now = 301 * H
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        cm._persist_batch(SYMBOL, np.array([row(cached * H)], dtype=CANDLE_DTYPE), timeframe="1h")
        await cm.get_candles(SYMBOL, start_ts=0, end_ts=cached * H, timeframe="1h")
        assert len(source.calls) == 1
        now += 5 * M
        await cm.get_candles(SYMBOL, start_ts=0, end_ts=cached * H, timeframe="1h")
        assert source.calls[1][1] == (0 if cached == 199 else 200 * H)


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier", ["fetch", "partial", "sibling", "none"])
async def test_backfill_reclassifies_only_the_internal_part_of_a_prefix(tmp_path, earlier):
    source = Source()
    source.id = "bitunix"
    now = 101 * H + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now

        async def read(lo, hi):
            rows = await cm.get_candles(SYMBOL, start_ts=lo * H, end_ts=hi * H, timeframe="1h")
            return (rows["ts"] // H).tolist()

        def health():
            return cm.get_completed_candle_health(SYMBOL, {"1h": 11}, now_ms=now)["timeframes"]["1h"]

        source.rows = [row(100 * H)]
        assert await read(90, 100) == [100]
        now += 2 * M
        if earlier == "fetch":
            source.rows = [row(n * H) for n in range(80, 90)]
            assert await read(80, 89) == list(range(80, 90))
        elif earlier == "partial":
            cm._persist_batch(SYMBOL, np.array([row(95 * H)], dtype=CANDLE_DTYPE), timeframe="1h")
        elif earlier == "sibling":
            with CandlestickManager(exchange=source, cache_dir=str(tmp_path)) as writer:
                writer._persist_batch(
                    SYMBOL, np.array([row(60 * H)], dtype=CANDLE_DTYPE), timeframe="1h"
                )

        source.calls.clear()
        start = 95 if earlier == "partial" else 90
        source.rows = [row(n * H) for n in range(start, 101)]
        now += 3 * M - 1
        assert not health()["refreshable_missing_spans"]
        assert await read(90, 100) == ([95, 100] if earlier == "partial" else [100])
        assert not source.calls

        # Five minutes from the original probe, including time before the backfill.
        now += 1
        report = health()
        if earlier == "none":
            assert not report["candidate_refresh_needed"]
            assert await read(90, 100) == [100]
            assert not source.calls
        else:
            first_due = 96 if earlier == "partial" else 90
            assert report["refreshable_missing_spans"] == [(first_due * H, 99 * H)]
            assert report["candidate_refresh_needed"]
            assert await read(90, 100) == list(range(start, 101))
            assert [since for _, since, _ in source.calls] == [start * H]


@pytest.mark.asyncio
@pytest.mark.parametrize("venue", ["bitunix", "bybit", "hyperliquid"])
async def test_empty_refresh_counts_a_cached_hole_once_on_the_attempted_page(tmp_path, venue):
    source = Source()
    source.id = venue
    now = 4325 * M + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        rows = [row(n * M) for n in range(100, 4320) if n != 4318]
        cm._persist_batch(SYMBOL, np.array(rows, dtype=CANDLE_DTYPE), timeframe="1m", merge_cache=True)
        for _ in range(2):
            data = await cm.get_candles(SYMBOL, start_ts=100 * M, standardize=False, max_age_ms=1)
            assert data["ts"][-1] == 4319 * M
            assert [
                (g["start_ts"], g["end_ts"], g["retry_count"])
                for g in cm._get_known_gaps_enhanced(SYMBOL)
            ] == [(4318 * M, 4318 * M, 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("venue", ["bybit", "bitunix", "hyperliquid"])
@pytest.mark.parametrize("window", [120, 3000])
async def test_correction_overlap_recovers_late_minutes_after_restart(tmp_path, venue, window):
    class Market(Source):
        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            return [
                row(n * M) for n in range(since // M, min(since // M + limit, now // M))
                if n < 4320 or n >= 4332 or elapsed >= 150
            ]

    source = Market()
    source.id = venue
    now = 4333 * M + 5000
    for times in (range(0, 140, 10), (140, 150)):
        with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
            cm._now_ms_callback = lambda: now
            if times[0] == 0:
                rows = np.array([row(n * M) for n in range(1300, 4320)], dtype=CANDLE_DTYPE)
                cm._persist_batch(SYMBOL, rows, timeframe="1m", merge_cache=True)
            for elapsed in times:
                now = 4333 * M + 5000 + elapsed * 1000
                data = await cm.get_candles(
                    SYMBOL, start_ts=(now // M - window) * M, max_age_ms=M, standardize=False,
                    skip_historical_gap_fill=window > 120,
                )
                late = data[(data["ts"] >= 4320 * M) & (data["ts"] < 4332 * M)]
                assert late.size == (12 if elapsed >= 150 else 0)
                assert not cm._get_known_gaps_enhanced(SYMBOL)


@pytest.mark.asyncio
@pytest.mark.parametrize("contextual", [False, True])
async def test_invalid_page_uses_fetch_failure_policy_without_gap_evidence(tmp_path, contextual):
    source = Source()
    source.id = "kucoinfutures"
    source.rows = None
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 101 * M
        pages = []
        with pytest.raises(OhlcvFetchError) as error:
            if contextual:
                await cm._fetch_kucoin_contextual_gap_page(
                    SYMBOL, left_boundary_ts=98 * M, right_boundary_ts=100 * M,
                    gap_start_ts=99 * M, gap_end_ts=99 * M, retry=False,
                )
            else:
                await cm._fetch_ohlcv_paginated(
                    SYMBOL, 98 * M, 101 * M, single_page=True, attempted_pages=pages
                )
        assert isinstance(error.value.__cause__, ValueError)
        assert not pages
        assert not cm._get_known_gaps_enhanced(SYMBOL)


@pytest.mark.asyncio
@pytest.mark.parametrize("venue,prefix", [("bitunix", True), ("bitunix", False), ("hyperliquid", False)])
async def test_present_completion_charges_only_existing_due_minutes(tmp_path, venue, prefix):
    source = Source()
    source.id = venue
    now = 512 * M + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        rows = [row(n * M) for n in range(390, 506 if prefix else 508)]
        cm._persist_batch(SYMBOL, np.array(rows, dtype=CANDLE_DTYPE), timeframe="1m", merge_cache=True)
        if prefix:
            for _ in range(_GAP_MAX_RETRIES):
                await cm.repair_completed_minute_page(SYMBOL, 506 * M, 507 * M)
        plan = cm.plan_rms_history_repair(SYMBOL, 60.0, now_ms=now)
        assert plan == (508 * M, 510 * M)
        await cm.repair_completed_minute_page(SYMBOL, *plan)
        if venue == "hyperliquid":
            now += 5 * M

        async def read(expected_calls, retry_count):
            source.calls.clear()
            await cm.get_candles(
                SYMBOL, start_ts=(now // M - 120) * M, standardize=False,
                max_age_ms=1 if prefix else None,
            )
            assert [since // M for _, since, _ in source.calls] == expected_calls
            gaps = cm._get_known_gaps_enhanced(SYMBOL)
            assert gaps[-1]["end_ts"] == 510 * M  # The open suffix has no retry record.
            assert gaps[-1]["retry_count"] == retry_count

        await read([508], 2)
        await read([], 2)
        now += 5000
        if venue == "hyperliquid":
            await read([511], 2)
        else:
            await read([508], 3)
            now += 5000
            await read([511], 3)


@pytest.mark.asyncio
async def test_empty_wide_tail_leaves_unprobed_due_minutes_unchanged(tmp_path):
    source = Source()
    source.id = "bitunix"
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 1000 * M
        cm._persist_batch(SYMBOL, np.array([row(499 * M)], dtype=CANDLE_DTYPE), timeframe="1m")
        for start in (502, 702, 902):
            await cm.repair_completed_minute_page(SYMBOL, start * M, (start + 2) * M)

        source.calls.clear()
        await cm.get_candles(SYMBOL, start_ts=499 * M, standardize=False)
        assert [(since // M, limit) for _, since, limit in source.calls] == [(500, 200), (800, 200)]
        assert [
            (g["start_ts"] // M, g["end_ts"] // M, g["retry_count"])
            for g in cm._get_known_gaps_enhanced(SYMBOL)
        ] == [(502, 504, 2), (702, 704, 1), (902, 904, 2)]


@pytest.mark.asyncio
async def test_quiet_candidate_delay_yields_to_history_and_new_observations(tmp_path):
    source = Source()
    now = 100 * M + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        cm._persist_batch(SYMBOL, np.array([row(98 * M)], dtype=CANDLE_DTYPE), timeframe="1m")
        await cm.get_candles(SYMBOL, start_ts=98 * M)
        now += 3 * M

        def needed(length):
            report = cm.get_completed_candle_health(SYMBOL, {"1m": length}, now_ms=now)
            return report["timeframes"]["1m"]["candidate_refresh_needed"]

        assert not needed(5)
        assert needed(6)  # Minute 97 was never checked.
        cm._add_known_gap(SYMBOL, 99 * M, 99 * M)
        assert needed(5)  # A recorded gap is now due in the checked tail.
        source.rows = [row(n * M) for n in (99, 100, 101)]
        data = await cm.get_candles(SYMBOL, start_ts=98 * M)
        assert data["ts"][-1] == 101 * M
        assert len(source.calls) > 1
        cm._persist_batch(SYMBOL, np.array([row(102 * M)], dtype=CANDLE_DTYPE), timeframe="1m")
        now += M
        assert needed(6)


@pytest.mark.asyncio
@pytest.mark.parametrize("venue", ["bybit", "bitunix"])
async def test_history_planner_does_not_repeat_the_refresh_in_the_same_read(tmp_path, venue):
    class Market(Source):
        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            self.calls.append(since // M)
            return [
                row(n * M) for n in range(since // M, min(4333, since // M + limit))
                if n < 4320 or n >= 4332 or elapsed >= 15
            ]

    source = Market()
    source.id = venue
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        now = 4333 * M + 5000
        cm._now_ms_callback = lambda: now
        initial = np.array([row(n * M) for n in range(1300, 4320)], dtype=CANDLE_DTYPE)
        cm._persist_batch(SYMBOL, initial, timeframe="1m", merge_cache=True)
        for elapsed in (0, 10, 20):
            now = 4333 * M + 5000 + elapsed * 1000
            data = await cm.get_candles(SYMBOL, start_ts=1333 * M, standardize=False, max_age_ms=M)
            assert data.size == (2988 if elapsed < 15 else 3000)
        assert source.calls == [4289, 4320, 4320]
        assert not cm._get_known_gaps_enhanced(SYMBOL)


@pytest.mark.asyncio
@pytest.mark.parametrize("basis", ["disk", "memory", "missing", "synthetic"])
async def test_kucoin_rms_proof_uses_real_neighbor_outside_window(tmp_path, basis):
    source = Source()
    source.id = "kucoinfutures"
    now = 4000 * M + 5000
    left, right = 3878 * M, 3999 * M
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        for _ in range(_GAP_MAX_RETRIES):
            await cm.repair_completed_minute_page(SYMBOL, left + M, right - M)
        cm._persist_batch(SYMBOL, np.array([row(right)], dtype=CANDLE_DTYPE), timeframe="1m")
        predecessor = np.array([row(left)], dtype=CANDLE_DTYPE)
        if basis == "disk":
            cm._persist_batch(SYMBOL, predecessor, timeframe="1m")
        elif basis != "missing":
            cm._cache[SYMBOL] = predecessor
            if basis == "synthetic":
                cm._synthetic_timestamps[SYMBOL] = {left}

        plan = cm.plan_rms_history_repair(SYMBOL, 6, now_ms=now)
        if basis in {"missing", "synthetic"}:
            assert plan is None
            return
        assert plan == (left + M, right - M)
        source.rows = [row(left), row(right)]
        await cm.repair_completed_minute_page(SYMBOL, *plan)
        assert source.calls[-1] == ("1m", left - M, 123)
        scores = await cm.get_rms_emas(
            SYMBOL, {"forager": {6.0}}, end_ts=right, forager_max_age_ms=0,
            allow_remote_fetch=False,
        )
        assert scores["forager"][6.0][1] == right


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [190, 201, 400, 401])
async def test_quiet_wait_requires_contiguous_checked_tail(tmp_path, width):
    source = Source()
    source.id = "bitunix"
    now = 1000 * M + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        rows = [row(i * M) for i in range(500, 1000 - width)]
        cm._persist_batch(SYMBOL, np.array(rows, dtype=CANDLE_DTYPE), timeframe="1m", merge_cache=True)
        await cm.get_candles(SYMBOL, start_ts=500 * M, max_age_ms=1)
        for minutes in (0, 1, 3, 15):
            now = (1000 + minutes) * M + 5000
            report = cm.get_completed_candle_health(SYMBOL, {"1m": 500}, now_ms=now)["timeframes"]["1m"]
            assert report["candidate_refresh_needed"] == (width > 400 or minutes == 15)
            assert report["refresh_needed"] and not report["coverage_ok"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tf,step", [("1m", M), ("1h", H)])
async def test_late_bucket_after_progress_is_not_quiet(tmp_path, tf, step):
    class Market(Source):
        id = "bybit"

        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            return [r for r in self.rows if since <= r[0] < since + limit * step]

    source = Market()
    now = 1000 * step
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        cm._persist_batch(SYMBOL, np.array([row(994 * step)], dtype=CANDLE_DTYPE), timeframe=tf)
        for _ in range(3):
            end = now // step - 1
            kwargs = dict(start_ts=(end - 5) * step, timeframe=tf, max_age_ms=1)
            source.rows = [row(n * step) for n in range(end - 5, end)]
            await cm.get_candles(SYMBOL, **kwargs)
            now += 10_000
            report = cm.get_completed_candle_health(SYMBOL, {tf: 6}, now_ms=now)["timeframes"][tf]
            assert report["candidate_refresh_needed"]
            source.rows.append(row(end * step))
            assert (await cm.get_candles(SYMBOL, **kwargs))["ts"][-1] == end * step
            now = (end + 6) * step


@pytest.mark.asyncio
async def test_quiet_latest_hour_does_not_extend_older_retry(tmp_path):
    source = Source()
    now = 100 * H + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        cm._persist_batch(SYMBOL, np.array([row(97 * H)], dtype=CANDLE_DTYPE), timeframe="1h")
        await cm.get_candles(SYMBOL, start_ts=97 * H, timeframe="1h")

        def needed():
            report = cm.get_completed_candle_health(SYMBOL, {"1h": 3}, now_ms=now)
            return report["timeframes"]["1h"]["candidate_refresh_needed"]

        assert not needed()
        now += 5 * M
        assert needed()
