"""Offline checks for sharing a completed, empty live minute poll."""

import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest

from candlestick_manager import (
    CANDLE_DTYPE,
    ONE_MIN_MS as M,
    CandlestickManager,
    OhlcvFetchCooldown,
    OhlcvFetchError,
    OhlcvTerminalEmptyPage,
)


def row(minute, volume=1):
    return (minute * M, 10, 12, 9, 11, volume)


class Market:
    id = "bitunix"

    def __init__(self):
        self.now = 5000 * M + 1_999
        self.calls = []
        self.rows = []

    async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
        assert timeframe == "1m"
        self.calls.append((symbol, since // M))
        await asyncio.sleep(0)
        return self.rows


@pytest.fixture
def cm(tmp_path):
    source = Market()
    with CandlestickManager(
        exchange=source, cache_dir=str(tmp_path), archive_enabled=False, overlap_candles=2
    ) as manager:
        manager._now_ms_callback = lambda: source.now
        yield manager


def seed(cm, first=4996, stop=4999, omit=()):
    rows = np.array([row(n) for n in range(first, stop) if n not in omit], dtype=CANDLE_DTYPE)
    cm._persist_batch("X", rows, timeframe="1m", merge_cache=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl", [None, 1])
async def test_concurrent_empty_poll_expires_from_real_attempt(cm, ttl):
    seed(cm)
    source = cm.exchange

    async def read():
        return await cm.get_candles("X", start_ts=4996 * M, max_age_ms=ttl)

    for rows in await asyncio.gather(read(), read(), read()):
        assert rows["ts"].tolist() == [4996 * M, 4997 * M, 4998 * M]
    assert len(source.calls) == 1
    checkpoint = cm.get_last_refresh_ms("X")
    source.rows = [row(4999, 0)]
    source.now += 1999
    assert (await read()).size == 3
    assert cm.get_last_refresh_ms("X") == checkpoint
    assert not cm._get_known_gaps_enhanced("X")
    assert not cm._synthetic_timestamps.get("X")
    health = cm.get_completed_candle_health("X", {"1m": 4}, now_ms=source.now)
    assert not health["timeframes"]["1m"]["coverage_ok"]
    source.now += 1
    assert (await read())[-1].tolist() == row(4999, 0)
    assert len(source.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["rollover", "strict", "forced", "gaps", "urgent", "audit", "other"])
async def test_bypass(cm, mode):
    source = cm.exchange
    if mode == "rollover":
        source.now = 5001 * M - 1
    seed(cm)
    await cm.refresh("X")
    source.now += 1
    source.rows = [row(n) for n in range(4999, source.now // M)]
    if mode == "audit":
        await cm.refresh("X", force_overlap=True)
    else:
        if mode == "urgent":
            cm._urgent_1m_symbols_provider = lambda: ["X"]
        rows = await cm.get_candles(
            "Y" if mode == "other" else "X", start_ts=4999 * M,
            strict=mode == "strict", force_refetch_gaps=mode == "gaps",
            max_age_ms={"forced": 0, "urgent": M}.get(mode),
        )
        assert rows["ts"][-1] == (source.now // M - 1) * M
    assert len(source.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_page", [None, [row(4999, -1)], [row(5001)]])
async def test_rejection_cannot_create_empty_checkpoint(cm, bad_page, monkeypatch):
    seed(cm)
    source = cm.exchange
    source.rows = bad_page
    checkpoint = cm.get_last_refresh_ms("X")
    if bad_page is None:
        monkeypatch.setattr(cm, "_sleep_interruptible", AsyncMock())
        with pytest.raises(OhlcvFetchError):
            await cm.refresh("X")
    else:
        await cm.refresh("X")
    assert cm.get_last_refresh_ms("X") == checkpoint
    source.rows = [row(4999)]
    if bad_page is None:
        with pytest.raises(OhlcvFetchCooldown):
            await cm.refresh("X")
    else:
        assert (await cm.get_candles("X", start_ts=4999 * M)).size == 1


@pytest.mark.asyncio
async def test_cancelled_checkpoint_leaves_next_poll_eligible(cm, monkeypatch):
    seed(cm)
    staging = asyncio.Event()

    async def checkpoint(*args):
        staging.set()
        await asyncio.Future()

    monkeypatch.setattr(cm, "_save_empty_refresh_checkpoint", checkpoint)
    task = asyncio.create_task(cm.refresh("X"))
    await asyncio.wait_for(staging.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    cm.exchange.rows = [row(4999)]
    await cm.refresh("X")
    assert len(cm.exchange.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["clean", "mixed", "strict", "forming"])
async def test_overlap_correction_survives_terminal_page(cm, kind):
    seed(cm)
    source = cm.exchange
    pages = [[row(4998, 8)], [row(5000)] if kind == "forming" else []]
    if kind == "mixed":
        pages[0].append(row(4999, -1))

    async def fetch(*args, **kwargs):
        return pages.pop(0) if pages else [row(4999)]

    source.fetch_ohlcv = fetch
    if kind == "strict":
        with pytest.raises(OhlcvTerminalEmptyPage):
            await cm.refresh("X", raise_on_partial_empty_page=True)
    else:
        await cm.refresh("X")
    assert not pages
    rows = await cm.get_candles("X", start_ts=4998 * M)
    assert rows["bv"].tolist() == ([8] if kind in {"clean", "forming"} else [8, 1])


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl", [None, 1])
async def test_long_read_charges_internal_hole_only_once(cm, ttl):
    seed(cm, first=1000, stop=4998, omit={4996})
    source = cm.exchange

    async def read():
        return await cm.get_candles("X", start_ts=1000 * M, max_age_ms=ttl, standardize=False)

    for rows in await asyncio.gather(read(), read(), read()):
        assert rows["ts"][-1] == 4997 * M
    assert len(source.calls) == 1
    gaps = cm._get_known_gaps_enhanced("X")
    assert [(g["start_ts"], g["end_ts"], g["retry_count"]) for g in gaps] == [
        (4996 * M, 4996 * M, 1)
    ]
    source.now += 2000
    source.rows = [row(n) for n in range(4996, 5000)]
    assert (await read()).size == 4000
    assert not cm._get_known_gaps_enhanced("X")


@pytest.mark.asyncio
async def test_wide_empty_page_does_not_cover_or_charge_unprobed_minutes(cm):
    seed(cm, first=4499, stop=4500)
    for n in (4510, 4710, 4910):
        cm._add_known_gap("X", n * M, n * M)
    await cm.get_candles("X", start_ts=4499 * M)
    assert cm.exchange.calls == [("X", 4500), ("X", 4800)]
    assert [g["retry_count"] for g in cm._get_known_gaps_enhanced("X")] == [2, 1, 2]
    # The checked suffix cannot suppress a wider poll.
    await cm.refresh("X")
    assert cm.exchange.calls[-1] == ("X", 4497)


@pytest.mark.asyncio
async def test_kucoin_between_pages_and_short_overlap_count_once(tmp_path):
    class Sparse(Market):
        id = "kucoinfutures"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            self.calls.append(since // M)
            return [[row(4995)], [row(4998)], [row(4998, 7)]][len(self.calls) - 1]

    source = Sparse()
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), overlap_candles=2) as cm:
        cm._now_ms_callback = lambda: source.now
        seed(cm, first=4993, stop=4996)
        cm._add_known_gap("X", 4996 * M, 4997 * M)
        await cm.refresh("X")
        await cm.refresh("X")
        assert source.calls == [4992, 4994, 4997]
        assert cm._cache["X"]["bv"][-1] == 7
        gaps = cm._get_known_gaps_enhanced("X")
        assert [(g["start_ts"], g["end_ts"], g["retry_count"]) for g in gaps] == [
            (4996 * M, 4997 * M, 2)
        ]


@pytest.mark.asyncio
async def test_exclusive_cursor_does_not_charge_overlapping_tail_twice(tmp_path):
    source = Market()
    source.id = "kucoinfutures"
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: source.now
        seed(cm, first=4798, stop=4799)
        cm._add_known_gap("X", 4900 * M, 4999 * M)
        await cm.get_candles("X", start_ts=4798 * M)
        # Capacity is 199 finalized rows after allowing for the exclusive
        # cursor. The second probe checks just the two remaining minutes.
        assert source.calls == [("X", 4798), ("X", 4997)]
        gaps = cm._get_known_gaps_enhanced("X")
        assert [(g["start_ts"], g["end_ts"], g["retry_count"]) for g in gaps] == [
            (4900 * M, 4999 * M, 2)
        ]


def bounded_market(cm):
    source = cm.exchange

    async def bounded(symbol, timeframe, since, limit, params):
        source.calls.append(since // M)
        return [r for r in source.rows if since <= r[0] < since + limit * M]

    source.fetch_ohlcv = bounded
    return source


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl", [None, 1])
async def test_partial_tail_and_targeted_repair_share_one_retry(cm, ttl):
    seed(cm, first=4994, stop=4996)
    cm._add_known_gap("X", 4996 * M, 4997 * M)
    source = bounded_market(cm)

    source.rows = [row(4998)]
    await cm.get_candles("X", start_ts=4994 * M, max_age_ms=ttl, standardize=False)
    assert [(g["start_ts"], g["end_ts"], g["retry_count"])
            for g in cm._get_known_gaps_enhanced("X")] == [(4996 * M, 4997 * M, 2)]

    source.now += 5000
    source.rows = [row(n) for n in range(4996, 5000)]
    cm._urgent_1m_symbols_provider = lambda: ["X"]
    rows = await cm.get_candles("X", start_ts=4994 * M, max_age_ms=ttl, standardize=False)
    assert rows["ts"].tolist() == [n * M for n in range(4994, 5000)]
    assert not cm._get_known_gaps_enhanced("X")


@pytest.mark.asyncio
@pytest.mark.parametrize("overlap_row", [False, True])
async def test_long_read_does_not_recharge_the_overlap_while_repairing_older_holes(cm, overlap_row):
    seed(cm, first=1000, stop=4999, omit={4992, 4996})
    source = bounded_market(cm)

    async def read():
        return await cm.get_candles("X", start_ts=1000 * M, max_age_ms=1, standardize=False)

    source.rows = [row(4998)] if overlap_row else []
    for count in (1, 2):
        await read()
        assert {g["start_ts"] // M: g["retry_count"] for g in cm._get_known_gaps_enhanced("X")} == {
            4992: count, 4996: count,
        }
        source.now += 5000
        seed(cm, first=4999, stop=5000)
    source.rows = [row(4992), row(4996)]
    cm._urgent_1m_symbols_provider = lambda: ["X"]
    assert (await read()).size == 4000
    assert not cm._get_known_gaps_enhanced("X")


@pytest.mark.asyncio
@pytest.mark.parametrize("start", [1000, 4994])
@pytest.mark.parametrize("mode", ["ordinary", "urgent", "forced", "strict", "repair"])
async def test_refresh_and_repair_share_retries_even_when_poll_reuse_is_bypassed(cm, start, mode):
    seed(cm, first=start, stop=4999, omit={4996})
    cm._add_known_gap("X", 4996 * M, 4996 * M)
    source = bounded_market(cm)
    source.now += 1  # The urgent boundary grace has elapsed.
    if mode == "urgent":
        cm._urgent_1m_symbols_provider = lambda: ["X"]

    await cm.get_candles(
        "X", start_ts=start * M, max_age_ms=0 if mode == "forced" else 1,
        strict=mode == "strict", force_refetch_gaps=mode == "repair", standardize=False,
    )
    assert source.calls[0] == 4996
    counts = [
        gap["retry_count"] for gap in cm._get_known_gaps_enhanced("X")
        if gap["start_ts"] <= 4996 * M <= gap["end_ts"]
    ]
    if mode == "repair":
        # Reset clears the record. Only the long-history planner creates one.
        assert counts == ([1] if start == 1000 else [])
    else:
        assert counts == [2]

    source.now += 5000
    source.rows = [row(4996), row(4999)]
    cm._urgent_1m_symbols_provider = lambda: ["X"]
    rows = await cm.get_candles("X", start_ts=start * M, max_age_ms=1, standardize=False)
    assert rows.size == 5000 - start
    assert not cm._get_known_gaps_enhanced("X")


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["invalid", "stale", "duplicate"])
@pytest.mark.parametrize("long_read", [False, True])
async def test_rejected_repairs_yield_to_other_missing_minutes(cm, bad, long_read):
    source = cm.exchange
    start = 1000 if long_read else 4700
    holes = [4800, 4810, 4820, 4830] if not long_read else [1100, 2100, 3100, 4100]
    seed(cm, first=start, stop=5000, omit=holes)
    for n in holes:
        cm._add_known_gap("X", n * M, n * M)

    async def fetch(symbol, timeframe, since, limit, params):
        n = since // M
        source.calls.append(n)
        if n == holes[-1]:
            return [row(n)]
        if bad == "duplicate":
            return [row(n - 1), row(n - 1)]
        return [row(n, -1) if bad == "invalid" else row(n - 1)]

    source.fetch_ohlcv = fetch
    for _ in range(4):
        rows = await cm.get_candles("X", start_ts=start * M, standardize=False)
        source.now += 5000
    assert holes[-1] * M in rows["ts"]
    assert source.calls == (holes if long_read else holes[:-1]) + holes[:-1] + (
        [] if long_read else [holes[-1]]
    )
    assert [g["retry_count"] for g in cm._get_known_gaps_enhanced("X")] == [3, 3, 3]


@pytest.mark.asyncio
async def test_rejected_refresh_charges_only_the_attempted_page(cm):
    seed(cm, first=4499, stop=4500)
    for n in (4510, 4710, 4910):
        cm._add_known_gap("X", n * M, n * M)
    cm.exchange.rows = [row(4510, -1)]
    checkpoint = cm.get_last_refresh_ms("X")
    await cm.refresh("X")
    assert len(cm.exchange.calls) == 1
    assert [g["retry_count"] for g in cm._get_known_gaps_enhanced("X")] == [2, 1, 1]
    assert cm.get_last_refresh_ms("X") == checkpoint
    await cm.refresh("X")
    assert len(cm.exchange.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["empty", "invalid", "stale", "duplicate"])
@pytest.mark.parametrize("initial", [1, 3])
async def test_partly_recorded_repairs_yield_to_later_gaps(cm, bad, initial):
    holes = [4800, 4810, 4820]
    seed(cm, first=4700, stop=5000, omit={4830, *holes, *(n + 1 for n in holes)})
    for n in holes:
        cm._add_known_gap("X", n * M, n * M, retry_count=initial)

    async def fetch(symbol, timeframe, since, limit, params):
        n = since // M
        cm.exchange.calls.append(n)
        if n == 4830:
            return [row(n)]
        # Repeat the preceding real candle without filling the recorded prefix.
        previous = row(n - 2 if initial == 3 else n - 1)
        return {
            "empty": [], "invalid": [row(n, -1)], "stale": [previous],
            "duplicate": [previous, previous],
        }[bad]

    cm.exchange.fetch_ohlcv = fetch
    for _ in range(4):
        rows = await cm.get_candles("X", start_ts=4700 * M, standardize=False)
        cm.exchange.now += 2500
    assert 4830 * M in rows["ts"], cm.exchange.calls
    assert len(cm.exchange.calls) <= 10


@pytest.mark.asyncio
@pytest.mark.parametrize("venue", ["bybit", "kucoinfutures"])
async def test_sparse_leading_history_does_not_create_failed_ema_gaps(tmp_path, venue):
    source = Market()
    source.id = venue
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: source.now
        seed(cm, first=4900, stop=5000)
        for _ in range(8):
            values = await cm.get_latest_ema_metric_spans(
                "X", {metric: [150] for metric in ("close", "volume", "log_range")},
                max_age_ms=M, allow_provisional_internal_gaps=True,
            )
            assert all(np.isfinite(values[k][150]) for k in ("close", "volume", "log_range"))
            assert not cm._get_known_gaps_enhanced("X")
            source.now += 5000
        assert source.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("synthetic", [False, True])
async def test_leading_gap_extends_existing_history_once_per_minute(cm, synthetic):
    seed(cm, first=4900, stop=5000)
    if synthetic:
        # A provisional row exists only in RAM. A persisted row would
        # replace it with an authoritative candle during the read.
        cm._cache["X"] = np.concatenate((
            np.array([row(4890, 0)], dtype=CANDLE_DTYPE), cm._cache["X"]
        ))
        cm._track_synthetic_timestamps("X", [4890 * M])
    cm._add_known_gap("X", 4895 * M, 4895 * M)
    await cm.get_candles("X", start_ts=4890 * M, standardize=False)
    assert [
        (g["start_ts"] // M, g["end_ts"] // M, g["retry_count"])
        for g in cm._get_known_gaps_enhanced("X")
    ] == [(4891 if synthetic else 4890, 4894, 1), (4895, 4895, 2), (4896, 4899, 1)]


@pytest.mark.asyncio
async def test_forward_jump_charges_both_pages_but_not_the_skipped_minutes(tmp_path):
    class Jump(Market):
        id = "bybit"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M
            self.calls.append((first, limit))
            if first == 2500:
                first = 3998 if turn == 0 else first
                return [row(i) for i in range(first, first + limit)]
            if turn == 3 and first == 3500:
                return [row(i) for i in range(3500, 3998)]
            return []

    source = Jump()
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: source.now
        seed(cm, first=2499, stop=2500)
        seed(cm, first=4999, stop=5000)
        for minute in (2500, 4998):
            cm._add_known_gap("X", minute * M, minute * M)
        for turn in range(4):
            rows = await cm.get_candles("X", start_ts=2499 * M, standardize=False)
            if turn == 0:
                assert source.calls == [(2500, 1000), (4998, 1000)]
                assert [
                    (g["start_ts"] // M, g["end_ts"] // M, g["retry_count"])
                    for g in cm._get_known_gaps_enhanced("X")
                ] == [(2500, 2500, 2), (2501, 3499, 1), (4998, 4998, 2)]
            source.now += 5000
        assert rows.size == 2500
        assert source.calls[-1] == (3500, 1000)


@pytest.mark.asyncio
async def test_forming_row_beyond_page_cap_still_advances_known_retries(tmp_path):
    class Jump(Market):
        id = "bybit"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M
            if first < 3500:
                return [row(self.now // M)]
            return [row(i) for i in range(first, min(first + limit, self.now // M))]

    source = Jump()
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: source.now
        seed(cm, first=2499, stop=2500)
        cm._add_known_gap("X", 2500 * M, 3499 * M)
        for turn in range(3):
            rows = await cm.get_candles("X", start_ts=2499 * M, max_age_ms=1, standardize=False)
            if turn == 0:
                assert [
                    (g["start_ts"] // M, g["end_ts"] // M, g["retry_count"])
                    for g in cm._get_known_gaps_enhanced("X")
                ] == [(2500, 3499, 2)]
            source.now += 5000
        assert rows["ts"][-1] == 4999 * M


@pytest.mark.asyncio
@pytest.mark.parametrize("urgent", [False, True])
@pytest.mark.parametrize("venue", ["bybit", "okx", "bitget", "hyperliquid"])
async def test_short_unrecorded_gap_recovers_on_publication(tmp_path, urgent, venue):
    source = Market()
    source.id = venue
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: source.now
        if urgent:
            cm._urgent_1m_symbols_provider = lambda: ["X"]
        seed(cm, first=4000, stop=5000, omit=range(4900, 4920))
        bounded_market(cm)
        metrics = {name: [150] for name in ("close", "volume", "log_range")}
        for turn in range(5):
            if turn == 4:
                source.rows = [row(i) for i in range(4900, 5001)]
            values = await cm.get_latest_ema_metric_spans(
                "X", metrics, max_age_ms=M, allow_provisional_internal_gaps=True,
            )
            assert all(np.isfinite(values[name][150]) == (turn == 4) for name in metrics)
            source.now += 15_000
        assert not cm._get_known_gaps_enhanced("X")


@pytest.mark.asyncio
async def test_partial_recovery_separates_recorded_and_unrecorded_minutes(cm):
    seed(cm, first=4900, stop=5000, omit=range(4940, 4950))
    cm._add_known_gap("X", 4940 * M, 4940 * M)
    source = bounded_market(cm)
    source.rows = [row(4945)]
    await cm.get_candles("X", start_ts=4900 * M, standardize=False)
    assert [
        (g["start_ts"] // M, g["end_ts"] // M, g["retry_count"])
        for g in cm._get_known_gaps_enhanced("X")
    ] == [(4940, 4940, 2), (4941, 4944, 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("urgent", [False, True])
@pytest.mark.parametrize("first", [4600, 4700])
async def test_recorded_gap_on_ema_boundary_yields_to_published_gap(cm, urgent, first):
    # The span-150 window starts at 4700. A cold reader can lack its predecessor.
    seed(cm, first=first, stop=5000, omit={*range(4700, 4750), 4760, 4780, *range(4930, 4950)})
    cm._add_known_gap("X", 4700 * M, 4700 * M, retry_count=3)
    if urgent:
        cm._urgent_1m_symbols_provider = lambda: ["X"]
    source = cm.exchange

    async def fetch(symbol, timeframe, since, limit, params):
        source.calls.append(since // M)
        return [row(i) for i in range(4930, 4950)] if since == 4930 * M else []

    source.fetch_ohlcv = fetch
    metrics = {name: [150] for name in ("close", "volume", "log_range")}
    for _ in range(4):
        values = await cm.get_latest_ema_metric_spans(
            "X", metrics, max_age_ms=1, allow_provisional_internal_gaps=True,
        )
        source.now += 5000
    assert source.calls.count(4701) == 3
    assert source.calls[-1] == 4930
    assert all(np.isfinite(values[name][150]) for name in metrics)
