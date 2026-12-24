"""Offline request and persistence checks for sparse historical minute repairs."""

import numpy as np
import pytest

from candlestick_manager import CANDLE_DTYPE, ONE_MIN_MS as M, CandlestickManager


def rows(lo, hi, absent=()):
    return np.array(
        [(i * M, 10, 12, 9, 11, 1) for i in range(lo, hi) if i not in absent],
        dtype=CANDLE_DTYPE,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [2700, 3300])
async def test_present_sparse_tail_never_replays_populated_islands(tmp_path, size):
    end = 3900
    published = False
    gaps = {2950, 3120, 3500, 3770}
    calls = []

    class Exchange:
        id = "kucoinfutures"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M + 1
            calls.append(first)
            return rows(first, min(first + limit, end if published else end - 3), gaps).tolist()

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: end * M + 5000
        cm._cache["X"] = rows(end - size, end - 3, gaps)
        for i in gaps:
            cm._record_verified_gap("X", i * M, i * M)

        async def read():
            return await cm.get_candles(
                "X", start_ts=(end - size) * M, end_ts=(end - 1) * M, max_age_ms=60_000,
                fill_trailing_gaps=False, allow_provisional_internal_gaps=True,
            )

        partial = await read()
        assert partial["ts"][-1] == (end - 4) * M
        assert calls and min(calls) >= end - 60
        assert cm._observed_hour_tail("X", (end - 60) * M) is None
        assert all(gap["end_ts"] < (end - 3) * M for gap in cm._get_known_gaps_enhanced("X"))
        published = True
        cm._now_ms_callback = lambda: (end + 2) * M
        assert (await read())["ts"][-1] == (end - 1) * M
        assert cm._observed_hour_tail("X", (end - 60) * M) is not None
        assert min(calls) >= end - 60


@pytest.mark.asyncio
async def test_sparse_history_batches_only_due_work_and_resumes_after_timeout(tmp_path):
    class Exchange:
        id = "bitunix"

    calls = []
    deferred = {1450, 1455, 1470}
    due = {1439, 1440, 1445, 1500, 1800}

    async def fetch(symbol, since, until, *, on_batch, **kwargs):
        lo, hi = since // M, until // M
        calls.append((lo, hi))
        batch = rows(lo, hi)
        on_batch(batch)
        if len(calls) == 2:
            raise TimeoutError
        return batch

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 2000 * M
        cm._fetch_ohlcv_paginated = fetch
        cm._cache["X"] = rows(1400, 1900, deferred | due)
        for i in deferred:
            cm._record_verified_gap("X", i * M, i * M)

        async def read():
            return await cm.get_candles("X", start_ts=1400 * M, end_ts=1899 * M, standardize=False)

        with pytest.raises(TimeoutError):
            await read()
        assert calls == [(1439, 1446), (1500, 1501)]
        np.testing.assert_array_equal(await read(), rows(1400, 1900, deferred))
        assert calls[2:] == [(1800, 1801)]


@pytest.mark.asyncio
async def test_sparse_history_keeps_real_context_across_midnight(tmp_path):
    calls = []

    class Exchange:
        id = "kucoinfutures"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            calls.append(since // M)
            return rows(since // M + 1, 1500, {1439, 1440}).tolist()

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 1600 * M
        cm._cache["X"] = rows(1400, 1500, {1439, 1440})
        result = await cm.get_candles("X", start_ts=1400 * M, end_ts=1499 * M)
        assert calls == [1437]
        assert result.size == 100
        assert cm._get_known_gaps_enhanced("X")[0]["reason"] == "no_trades"


@pytest.mark.asyncio
async def test_empty_leading_day_does_not_strand_later_minutes_or_forced_retry(tmp_path):
    class Exchange:
        id = "test"

    calls = []

    async def fetch(symbol, since, until, *, raise_on_partial_empty_page, **kwargs):
        assert raise_on_partial_empty_page
        lo, hi = since // M, until // M
        calls.append((lo, hi))
        return rows(lo, hi) if lo >= 1440 else rows(0, 0)

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 2500 * M
        cm._fetch_ohlcv_paginated = fetch
        cm._record_verified_gap("X", 1500 * M, 1500 * M)
        result = await cm.get_candles(
            "X", start_ts=100 * M, end_ts=1800 * M, standardize=False,
            max_age_ms=0, force_refetch_gaps=True,
        )
        assert calls == [(100, 1440), (1100, 1440), (1440, 1801)]
        np.testing.assert_array_equal(result, rows(1440, 1801))


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [False, True])
async def test_fixed_page_outage_keeps_newer_rows_reachable(tmp_path, live):
    absent = range(2920, 3350)
    end = 3830
    calls = []

    class Exchange:
        id = "kucoinfutures"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M
            calls.append(first)
            return rows(first, min(first + limit, end), absent).tolist()

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: (end if live else end + 50) * M
        result = await cm.get_candles("X", start_ts=100 * M, end_ts=(end - 1) * M, standardize=False)
        np.testing.assert_array_equal(result, rows(100, end, absent))
        assert len(calls) < 30
        for gap in cm._get_known_gaps_enhanced("X"):
            assert gap["reason"] != "no_trades"
            assert absent.start * M <= gap["start_ts"] <= gap["end_ts"] < absent.stop * M


@pytest.mark.asyncio
async def test_history_does_not_spend_a_page_on_context_or_restamp_deferred_minutes(tmp_path):
    class Exchange:
        id = "kucoinfutures"

    calls = []

    async def fetch(symbol, since, until, **kwargs):
        calls.append((since // M, until // M))
        return rows(0, 0)

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 1000 * M
        cm._fetch_ohlcv_paginated = fetch
        cm._cache["X"] = rows(100, 500, range(130, 340))
        cm._record_verified_gap("X", 329 * M, 334 * M)
        await cm.get_candles("X", start_ts=100 * M, end_ts=499 * M, standardize=False)
        # The first page includes 129 for proof. An empty response can
        # account for only 199 buckets, so 328 still needs its own attempt.
        assert calls == [(129, 329), (328, 329), (335, 341)]
        assert [
            (g["start_ts"] // M, g["end_ts"] // M, g["reason"])
            for g in cm._get_known_gaps_enhanced("X")
        ] == [(130, 328, "fetch_failed"), (329, 334, "no_trades"), (335, 339, "fetch_failed")]


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [1, 80, 199])
async def test_long_empty_live_history_keeps_a_rolling_page_for_late_rows(tmp_path, extra):
    calls = []
    end = 8000
    published_from = end

    class Exchange:
        id = "bitunix"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M
            calls.append(first)
            return rows(max(first, published_from), min(first + limit, end)).tolist()

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: end * M
        capacity = cm._ohlcv_page_capacity()
        width = 17 * capacity + extra
        for attempt in range(5):
            calls.clear()
            published_from = end if attempt < 4 else end - 75
            result = await cm.get_candles("X", start_ts=(end - width) * M, standardize=False)
            gaps = cm._get_known_gaps_enhanced("X")
            # Until publication the full suffix stays open. Once the late rows
            # arrive, only the holes before them can receive a retry stamp.
            latest_gap = max(g["end_ts"] for g in gaps)
            if attempt < 4:
                assert latest_gap < (end - capacity) * M
            else:
                assert latest_gap == (published_from - 1) * M
            if attempt == 3:
                assert len(calls) <= 2
            if attempt < 4:
                assert not result.size
            else:
                np.testing.assert_array_equal(result, rows(published_from, end))
            end += 1


@pytest.mark.asyncio
async def test_successful_empty_pages_survive_later_timeout_and_restart(tmp_path):
    class Exchange:
        id = "test"

    async def fetch(symbol, since, until, **kwargs):
        if since >= 2100 * M:
            raise TimeoutError
        return rows(0, 0) if since == 100 * M else rows(1500, 1510)

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 6000 * M
        cm._fetch_ohlcv_paginated = fetch
        cm._set_authoritative_start_ts("X", 1100 * M, source="test")
        with pytest.raises(TimeoutError):
            await cm.get_candles("X", start_ts=100 * M, end_ts=4000 * M, standardize=False)

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 6000 * M
        assert [
            (g["start_ts"] // M, g["end_ts"] // M, g["reason"], g["retry_count"])
            for g in cm._get_known_gaps_enhanced("X")
        ] == [(100, 1099, "pre_inception", 3), (1100, 1499, "fetch_failed", 1),
              (1510, 2099, "fetch_failed", 1)]
        stored = await cm.get_candles(
            "X", start_ts=100 * M, end_ts=4000 * M, allow_remote_fetch=False, standardize=False
        )
        np.testing.assert_array_equal(stored, rows(1500, 1510))


@pytest.mark.asyncio
async def test_empty_histories_stop_starving_a_later_ema_under_one_deadline(tmp_path):
    calls = []
    end = 8000

    class Exchange:
        id = "test"

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: end * M
        cm._cache["C"] = rows(end - 3400, end - 1)

        async def fetch(symbol, since, until, **kwargs):
            # Deterministic transport budget shared across all three symbols.
            if len(calls) == 5:
                cm._remote_fetch_deadline.set(0.0)
            cm._remote_fetch_time_remaining()
            calls.append(symbol)
            return rows(since // M, until // M) if symbol == "C" else rows(0, 0)

        cm._fetch_ohlcv_paginated = fetch
        for cycle in range(10):
            calls.clear()
            with cm.remote_fetch_budget(10.0):
                for symbol in ("A", "B", "C"):
                    try:
                        result = await cm.get_latest_ema_metric_spans(
                            symbol, {"close": [1700.0]}, timeframe="1m"
                        )
                    except TimeoutError:
                        assert cycle < 9
                        continue
                    value = result["close"][1700.0]
                    if symbol == "C":
                        assert cycle > 0
                        assert value == pytest.approx(11)
                    else:
                        assert np.isnan(value)
            if cycle == 0:
                assert "C" not in calls
            if cycle == 9:
                assert calls[-1] == "C"
            end += 1


@pytest.mark.asyncio
async def test_history_evidence_can_move_the_authoritative_start_earlier(tmp_path):
    class Exchange:
        id = "test"

    async def fetch(symbol, since, until, **kwargs):
        return rows(200, 201)

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 6000 * M
        cm._fetch_ohlcv_paginated = fetch
        cm._set_authoritative_start_ts("X", 500 * M, source="test")
        await cm.get_candles("X", start_ts=100 * M, end_ts=400 * M, standardize=False)
        assert cm._get_authoritative_start_ts("X") == 200 * M
        assert [
            (g["start_ts"] // M, g["end_ts"] // M, g["reason"])
            for g in cm._get_known_gaps_enhanced("X")
        ] == [(100, 199, "pre_inception"), (201, 400, "fetch_failed")]


@pytest.mark.asyncio
@pytest.mark.parametrize("late", [0, 3])
async def test_live_retry_limit_applies_before_last_observed_minute(tmp_path, late):
    end = 5000
    hole = end - 80
    calls = []

    class Exchange:
        id = "bitunix"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            calls.append(since // M)
            return []

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: end * M
        cm._cache["X"] = rows(end - 3100, end - late, {hole})
        for _ in range(2):
            cm._add_known_gap("X", hole * M, hole * M, reason="fetch_failed")

        async def read():
            await cm.get_candles("X", start_ts=(end - 3100) * M, standardize=False)

        await read()
        assert hole in calls
        cm._now_ms_callback = lambda: end * M + 3_000
        calls.clear()
        await read()
        assert hole not in calls
        assert bool(calls) == bool(late)
        assert [
            (g["start_ts"], g["end_ts"], g["retry_count"])
            for g in cm._get_known_gaps_enhanced("X")
        ] == [(hole * M, hole * M, 3)]


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_forced_historical_audit_rechecks_cached_boundary(tmp_path, strict):
    from candlestick_manager import OhlcvTerminalEmptyPage

    class Exchange:
        id = "bitunix"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M
            return rows(first, min(first + limit, 300)).tolist()

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 2000 * M
        cm._cache["X"] = rows(100, 300)
        with pytest.raises(OhlcvTerminalEmptyPage):
            await cm.get_candles(
                "X", start_ts=100 * M, end_ts=1199 * M, max_age_ms=0, strict=strict
            )


@pytest.mark.asyncio
async def test_empty_audit_page_continues_before_deferring_later_minutes(tmp_path):
    calls = []

    class Exchange:
        id = "bitunix"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            calls.append(since // M)
            return []

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 2000 * M
        cm._cache["X"] = rows(100, 300)
        result = await cm.get_candles("X", start_ts=100 * M, end_ts=1199 * M, max_age_ms=0)
        np.testing.assert_array_equal(result, rows(100, 300))
        assert calls == list(range(100, 1200, 200))
        cached = await cm.get_candles(
            "X", start_ts=100 * M, end_ts=1199 * M, allow_remote_fetch=False
        )
        np.testing.assert_array_equal(cached, rows(100, 300))


@pytest.mark.asyncio
async def test_new_live_rows_bound_gaps_across_completed_pages(tmp_path):
    calls = []
    holes = {4850, 4899, 4920}

    class Exchange:
        id = "bitunix"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M
            calls.append(first)
            return rows(first, min(first + limit, 5000), holes).tolist()

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 5000 * M
        for hole in holes:
            for _ in range(2):
                cm._add_known_gap("X", hole * M, hole * M, reason="fetch_failed")
        initial = await cm.get_candles("X", start_ts=1900 * M, standardize=False)
        np.testing.assert_array_equal(initial, rows(1900, 5000, holes))
        calls.clear()
        await cm.get_candles("X", start_ts=1900 * M, standardize=False)
        assert not calls
        assert [(g["start_ts"] // M, g["retry_count"]) for g in cm._get_known_gaps_enhanced("X")] == [
            (4850, 3), (4899, 3), (4920, 3)
        ]


@pytest.mark.asyncio
async def test_empty_audit_page_does_not_defer_an_interrupted_remainder(tmp_path):
    class Exchange:
        id = "bitunix"

    async def fetch(symbol, since, until, **kwargs):
        if since >= 300 * M:
            raise TimeoutError
        return rows(0, 0)

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 2000 * M
        cm._fetch_ohlcv_paginated = fetch
        with pytest.raises(TimeoutError):
            await cm.get_candles("X", start_ts=100 * M, end_ts=1199 * M, max_age_ms=0)
        assert [(g["start_ts"], g["end_ts"]) for g in cm._get_known_gaps_enhanced("X")] == [
            (100 * M, 299 * M)
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [0, 2, 3])
@pytest.mark.parametrize("late", [0, 2])
async def test_short_live_suffix_uses_due_spans_and_counts_bounded_holes(tmp_path, failures, late):
    calls = []
    published = 5000 - late

    class Exchange:
        id = "bitunix"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M
            stop = min(first + limit, (params["until"] + 1) // M)
            calls.append((first, stop))
            return rows(first, min(stop, published), {4900}).tolist()

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        now = 5000 * M + 3000
        cm._now_ms_callback = lambda: now
        cm._cache["X"] = rows(1900, 4800)
        for minute, count in [(4800, 3), (4900, failures)]:
            for _ in range(count):
                cm._add_known_gap("X", minute * M, minute * M, reason="fetch_failed")

        async def read():
            return await cm.get_candles("X", start_ts=1900 * M, max_age_ms=60_000)

        initial = await read()
        np.testing.assert_array_equal(initial, rows(1900, published, {4800, 4900}))
        expected = [(4801, 4900), (4901, 5000)] if failures == 3 else [(4801, 5000)]
        if late:
            # Pagination checks for the unpublished remainder once.
            expected.append((published, 5000))
        assert calls == expected
        assert [
            (g["start_ts"] // M, g["end_ts"] // M, g["retry_count"])
            for g in cm._get_known_gaps_enhanced("X")
        ] == [(4800, 4800, 3), (4900, 4900, min(3, failures + 1))]
        calls.clear()
        now += 3000
        published = 5000
        recovered = await read()
        np.testing.assert_array_equal(recovered, rows(1900, published, {4800, 4900}))
        if failures >= 2:
            assert all(not first <= 4900 < stop for first, stop in calls)
            if not late:
                assert not calls


@pytest.mark.asyncio
async def test_long_read_respects_fresh_single_minute_tail(tmp_path):
    class Exchange:
        id = "bitunix"

        async def fetch_ohlcv(self, *args, **kwargs):
            pytest.fail("fresh one-minute tail should wait for TTL")

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        now = 5000 * M
        cm._now_ms_callback = lambda: now
        cm._cache["X"] = rows(1900, 4999)
        cm._ensure_symbol_index("X")["meta"]["last_refresh_ms"] = now - 100
        result = await cm.get_candles("X", start_ts=1900 * M, max_age_ms=60_000)
        np.testing.assert_array_equal(result, rows(1900, 4999))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "width, holes",
    [
        (None, {297}), (None, {298}), (None, {299}), (None, {297, 298, 299, 300}),
        (197, {297}), (198, {101}), (198, {298}), (199, {101}), (200, {300}),
        (300, {400}), (397, {497}), (500, set(range(101, 106))), (500, set(range(596, 601))),
    ],
)
@pytest.mark.parametrize("exclusive", [True, False])
async def test_sparse_history_keeps_same_response_proof_at_page_edge(tmp_path, width, holes, exclusive):
    end = 600 if width is None else 700
    calls = []

    class Exchange:
        id = "kucoinfutures"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M
            calls.append(first)
            if not published:
                return []
            # A bounded, trade-only response can include the right neighbour
            # even if it falls just beyond the nominal page of timestamps.
            return rows(first + int(exclusive), first + limit + 1, holes)[:limit].tolist()

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 1000 * M

        if width is not None:
            cm._persist_batch("X", rows(100, end, range(101, 101 + width)), timeframe="1m")

        async def read():
            return await cm.get_candles("X", start_ts=100 * M, end_ts=(end - 1) * M)

        published = False
        for _ in range(2):
            calls.clear()
            partial = await read()
            assert partial.size == (0 if width is None else end - 100 - width)
            # Include the cached left bound, but never start a new page
            # solely to re-read the cached right bound.
            through_hole = 500 if width is None else width + 1
            assert len(calls) == len(range(0, through_hole, cm._ohlcv_page_capacity()))
        published = True
        calls.clear()
        data = await read()
        np.testing.assert_array_equal(data["ts"], np.arange(100, end) * M)
        if width is None:
            assert len(calls) == 3
        assert [
            (g["start_ts"] // M, g["end_ts"] // M, g["reason"])
            for g in cm._get_known_gaps_enhanced("X")
        ] == [(min(holes), max(holes), "no_trades")]
        calls.clear()
        np.testing.assert_array_equal(await read(), data)
        assert not calls


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [False, True])
async def test_page_boundary_needs_two_real_bounds_in_one_response(tmp_path, invalid):
    calls = []

    class Exchange:
        id = "kucoinfutures"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M + 1
            calls.append(first)
            if len(calls) == 1:
                page = rows(first, 300 if invalid else 298)
                if invalid:
                    page["bv"][page["ts"] == 298 * M] = -1
                return page.tolist()
            # Right boundary only. The cached left row is not evidence.
            return rows(max(first, 299), min(first + limit, 600)).tolist()

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 1000 * M
        result = await cm.get_candles("X", start_ts=100 * M, end_ts=599 * M)
        np.testing.assert_array_equal(result, rows(100, 600, {298}))
        assert all(g["reason"] != "no_trades" for g in cm._get_known_gaps_enhanced("X"))


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("exclusive", [True, False])
async def test_context_only_page_counts_toward_wide_gap_retries(tmp_path, live, exclusive):
    absent = range(4200, 4650)
    calls = []

    class Exchange:
        id = "kucoinfutures"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            first = since // M + int(exclusive)
            calls.append(first)
            return rows(first, min(first + limit, 5000), absent).tolist()

    with CandlestickManager(exchange=Exchange(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        now = (5000 if live else 5050) * M
        cm._now_ms_callback = lambda: now
        seed = rows(1000, 5000, absent)
        cm._persist_batch("X", seed, timeframe="1m", merge_cache=True)
        for _ in range(6):
            calls.clear()
            result = await cm.get_candles(
                "X", start_ts=1000 * M, end_ts=4999 * M, standardize=False,
            )
            np.testing.assert_array_equal(result, seed)
            now += 5000
        assert not calls
        gaps = cm._get_known_gaps_enhanced("X")
        assert gaps and all(g["retry_count"] == 3 and g["reason"] != "no_trades" for g in gaps)
