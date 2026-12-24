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
    CandidateProbe,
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
@pytest.mark.parametrize("cached_end", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
async def test_native_page_leaves_unprobed_history_reachable(tmp_path, cached_end, invalid):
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

    if invalid:
        source.rows = [row(100 * H, -1)]
    assert (await read()).size == int(cached_end)
    assert health()["refreshable_missing_spans"] == [(300 * H, (598 if cached_end else 599) * H)]
    if invalid:
        source.rows = [row(300 * H, -1)]
    await read()
    source.rows = [row(i * H) for i in range(500, 600)]
    assert (await read()).size == 100
    assert not health()["refresh_needed"]
    assert health()["missing_candles"] == health()["deferred_missing_candles"] == 400
    assert not health()["coverage_ok"]
    await read()
    assert source.calls == [("1h", n * H, 200) for n in (100, 300, 500)]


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
            rows = await cm.probe_candidate(
                CandidateProbe(lambda: None),
                cm.get_candles(SYMBOL, start_ts=lo * H, end_ts=hi * H, timeframe="1h"),
            )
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
            assert not report["refresh_needed"]
            assert await read(90, 100) == [100]
            assert not source.calls
        else:
            first_due = 96 if earlier == "partial" else 90
            assert report["refreshable_missing_spans"] == [(first_due * H, 99 * H)]
            assert report["refresh_needed"]
            assert await read(90, 100) == list(range(start, 101))
            assert [since for _, since, _ in source.calls] == [start * H]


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
async def test_between_page_retry_leaves_room_for_late_minutes_after_restart(tmp_path):
    class Market(Source):
        id = "kucoinfutures"

        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            first = since // M + 1
            self.calls.append(first)
            # Page two lacks the overlap candle. No single response proves
            # the intervening 198 minutes were quiet.
            return [
                row(n * M) for n in range(first, min(499, first + limit))
                if (published or n <= 299 or n == 498)
                and not (len(self.calls) == 2 and n == 299)
            ]

    source = Market()
    now = 499 * M + 10_000
    for published in (False, True):
        with CandlestickManager(
            exchange=source, cache_dir=str(tmp_path), archive_enabled=False,
            default_window_candles=399,
        ) as cm:
            cm._now_ms_callback = lambda: now
            report = cm.get_completed_candle_health(SYMBOL, {"1m": 399}, now_ms=now)
            assert report["timeframes"]["1m"]["refresh_needed"]
            data = await cm.get_candles(SYMBOL, start_ts=100 * M, max_age_ms=1, standardize=False)
            if published:
                assert data.size == 399
                assert not cm._get_known_gaps_enhanced(SYMBOL)
            else:
                assert data.size == 201
                assert source.calls == [100, 299, 300]
                gap, = cm._get_known_gaps_enhanced(SYMBOL)
                assert (gap["start_ts"], gap["end_ts"]) == (300 * M, 497 * M)
                assert gap["retry_count"] == 1  # Pagination and targeted repair share the acquisition.
        now += 15_000


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", [0, 1])
async def test_sparse_repair_counts_each_missing_minute_once(tmp_path, prior):
    source = Source()
    source.id = "kucoinfutures"
    source.rows = [row(100 * M), row(101 * M, -1), row(102 * M)]
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 200 * M
        if prior:
            cm._add_known_gap(SYMBOL, 99 * M, 103 * M)
        assert await cm.repair_completed_minute_page(SYMBOL, 99 * M, 103 * M) == 2
        assert {
            n: gap["retry_count"]
            for gap in cm._get_known_gaps_enhanced(SYMBOL)
            for n in range(gap["start_ts"] // M, gap["end_ts"] // M + 1)
        } == {99: prior + 1, 101: prior + 1, 103: prior + 1}


@pytest.mark.asyncio
async def test_rejected_first_requested_minute_has_one_charge(tmp_path):
    source = Source()
    source.id = "kucoinfutures"
    source.rows = [row(99 * M), row(100 * M, -1), row(101 * M), row(102 * M)]
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 200 * M
        assert await cm.repair_completed_minute_page(SYMBOL, 100 * M, 102 * M) == 2
        assert len(source.calls) == 1
        assert cm._get_known_gaps_enhanced(SYMBOL)[0]["retry_count"] == 1


@pytest.mark.asyncio
async def test_candidate_cooldown_does_not_hide_held_internal_hours(tmp_path):
    source = Source()
    source.id = "bitunix"
    now = 1000 * H + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        seed = [row(n * H) for n in range(904, 1000) if n not in range(995, 999)]
        cm._persist_batch(SYMBOL, np.array(seed, dtype=CANDLE_DTYPE), timeframe="1h")
        charges = []
        async def read():
            return await cm.probe_candidate(
                CandidateProbe(lambda: charges.append(now)),
                cm.get_candles(SYMBOL, start_ts=904 * H, timeframe="1h", max_age_ms=1),
            )
        await read()
        now += 10_000
        source.rows = [row(n * H) for n in range(994, 1000)]
        await read()
        assert len(charges) == len(source.calls) == 1
        turn = await cm.prepare_held_hour(SYMBOL, 48., max_age_ms=600000)
        metrics = await cm.get_latest_ema_metric_spans(
            SYMBOL, {"log_range": [48.]}, timeframe="1h", max_age_ms=600000, held_hour_turn=turn
        )
        assert np.isfinite(metrics["log_range"][48.])
        assert len(source.calls) == 2


class Bot:
    config = {"bot": {"portfolio": {"warmup": {"max_minutes": None}}},
              "live": {"candles": {"max_forager_candle_staleness_minutes": 10,
                                   "max_ohlcv_fetches_per_minute": 12,
                                   "max_forager_candle_refresh_seconds": 0}}}
    approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    stop_signal_received = False
    start_time_ms = 0

    def is_forager_mode(self, pside=None):
        return pside in (None, "long")

    def get_max_n_positions(self, pside):
        return int(pside == "long")

    def get_current_n_positions(self, pside):
        return 0

    def bp(self, *args):
        return 0.0

    def _get_fetch_delay_seconds(self):
        return 0.0


def candidate_bot(pb):
    class TestBot(Bot):
        _forager_refresh_budget = pb.Passivbot._forager_refresh_budget
        _token_bucket_budget = pb.Passivbot._token_bucket_budget
        _forager_target_staleness_ms = pb.Passivbot._forager_target_staleness_ms
        _shutdown_requested = pb.Passivbot._shutdown_requested

    return TestBot()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["late", "middle", "hourly_overlap"])
async def test_candidate_progress(tmp_path, monkeypatch, case):
    import passivbot as pb

    now = 1000 * (H if case == "hourly_overlap" else M) + 5000
    count = 500 if case == "middle" else 120
    hours = 10 if case == "hourly_overlap" else 0
    calls = []

    class Market:
        id = {"late": "bybit", "middle": "bitunix", "hourly_overlap": "kucoinfutures"}[case]

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            calls.append((timeframe, since))
            if timeframe == "1h":
                return [row(n * H) for n in range(since // H, 999)]
            if case == "middle":
                return [row(775 * M)] if since <= 775 * M < since + limit * M else []
            return [row(n * M) for n in range(since // M, min(since // M + limit, (now - 1500) // M))]

    bot = candidate_bot(pb)
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(pb, "compute_live_warmup_windows",
                        lambda *a, **k: ({SYMBOL: count}, {SYMBOL: hours}, {}))
    monkeypatch.setattr(pb.Passivbot, "_urgent_active_candle_symbols", lambda self: [])
    with CandlestickManager(exchange=Market(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        bot.cm = cm
        if hours:
            now += 15 * M
            cm._persist_batch(SYMBOL, np.array([row(n * H) for n in range(990, 999)],
                                                 dtype=CANDLE_DTYPE), timeframe="1h")
        end = now // M
        seed = [row(n * M) for n in range(end - count, 550 if case == "middle" else end)
                if case != "late" or n != end - 40]
        cm._persist_batch(SYMBOL, np.array(seed, dtype=CANDLE_DTYPE), timeframe="1m", merge_cache=True)
        if case == "late":
            cm._add_known_gap(SYMBOL, (end - 40) * M, (end - 40) * M, retry_count=3)
            now -= 5000
        for _ in range({"late": 150, "middle": 5, "hourly_overlap": 24}[case]):
            await pb.Passivbot._refresh_forager_candidate_candles(bot)
            health = cm.get_completed_candle_health(SYMBOL, {"1m": count}, now_ms=now)["timeframes"]["1m"]
            if case == "late":
                assert health["last_cached_age_ms"] <= 10 * M
            now += 10_000
        if case == "middle":
            assert health["last_cached_ts"] == 775 * M, calls
        elif hours:
            assert len([c for c in calls if c[0] == "1h"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("basis", [False, True])
async def test_candidate_wait_does_not_hide_newly_available_prefix(tmp_path, basis):
    source = Source()
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 101 * H
        if basis:
            cm._persist_batch(SYMBOL, np.array([row(100 * H)], dtype=CANDLE_DTYPE), timeframe="1h")

        def read():
            return cm.get_candles(SYMBOL, start_ts=95 * H, timeframe="1h", max_age_ms=1)

        await cm.probe_candidate(CandidateProbe(lambda: None), read())
        source.rows = [row(n * H) for n in range(95, 101)]
        await cm.probe_candidate(CandidateProbe(lambda: None), read())
        assert len(source.calls) == 1
        assert (await read()).size == 6
        assert len(source.calls) == 2


@pytest.mark.asyncio
async def test_probe_charges_only_the_first_actual_request_and_restores_context(tmp_path):
    from candlestick_manager import CandidateBudgetExhausted

    source = Source()
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: 200 * M
        charges = []

        def deny():
            raise CandidateBudgetExhausted()

        def read():
            return cm.get_candles(SYMBOL, start_ts=195 * M, max_age_ms=None)

        with pytest.raises(CandidateBudgetExhausted):
            await cm.probe_candidate(CandidateProbe(deny), read())
        assert not source.calls
        await cm.probe_candidate(CandidateProbe(lambda: charges.append(1)), read())
        await cm.probe_candidate(CandidateProbe(deny), read())
        assert charges == [1]
        assert len(source.calls) == 1
        assert cm._candidate_probe.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["rejected", "quiet", "inclusive", "exclusive", "bad_prefix"])
async def test_stale_candidate_attempts_leave_unprobed_hours_eligible(tmp_path, monkeypatch, case):
    import passivbot as pb

    now = 1000 * H + 15 * M
    wide = case in ("inclusive", "exclusive", "bad_prefix")
    hours = 202 if wide else 10 if case == "quiet" else 0
    visits = []

    class Market:
        id = "bitunix" if case == "bad_prefix" else "kucoinfutures" if wide else "bybit"

        async def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
            if timeframe == "1m":
                if hours:
                    return [row(i * M) for i in range(since // M, min(since // M + limit, now // M))]
                visits.append(now)
                return [row(now // M * M - M, -1)]
            visits.append(now)
            start = since // H + int(case == "exclusive")
            if case == "bad_prefix" and start == 798:
                return [row(798 * H, -1)]
            return [row(i * H) for i in (798, 999) if wide and start <= i < start + limit]

    bot = candidate_bot(pb)
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(pb, "compute_live_warmup_windows",
                        lambda *a, **k: ({SYMBOL: 120}, {SYMBOL: hours} if hours else {}, {}))
    monkeypatch.setattr(pb.Passivbot, "_urgent_active_candle_symbols", lambda self: [])
    with CandlestickManager(exchange=Market(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        bot.cm = cm
        if hours:
            cached = [998] if case == "bad_prefix" else [798] if wide else range(990, 998)
            seed = [row(i * H) for i in cached]
            cm._persist_batch(SYMBOL, np.array(seed, dtype=CANDLE_DTYPE), timeframe="1h")
        end = now // M
        seed = [row(i * M) for i in range(end - 120, end if hours else end - 12)]
        cm._persist_batch(SYMBOL, np.array(seed, dtype=CANDLE_DTYPE), timeframe="1m", merge_cache=True)
        for _ in range(8 if wide else 65):
            await pb.Passivbot._refresh_forager_candidate_candles(bot)
            now += 15_000
        if wide:
            report = cm.get_completed_candle_health(SYMBOL, {"1h": hours}, now_ms=now)
            assert report["timeframes"]["1h"]["last_cached_ts"] == 999 * H
            assert len(visits) <= 3
        else:
            assert sorted(set(visits)) == [1000 * H + n * M for n in (15, 30)]


@pytest.mark.asyncio
@pytest.mark.parametrize("retries", [1, 2, _GAP_MAX_RETRIES])
async def test_rms_keeps_verified_part_of_contextual_proof_window(tmp_path, retries):
    source = Source()
    source.id = "kucoinfutures"
    source.rows = [row(3879 * M), row(3999 * M)]
    now = 4000 * M + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        cm._persist_batch(SYMBOL, np.array(source.rows, dtype=CANDLE_DTYPE),
                          timeframe="1m", merge_cache=True)
        cm._record_verified_gap(SYMBOL, 3880 * M, 3900 * M)
        cm._add_known_gap(SYMBOL, 3901 * M, 3998 * M, retry_count=retries)
        plan = cm.plan_rms_history_repair(SYMBOL, 6, now_ms=now)
        assert plan == (3880 * M, 3998 * M)
        await cm.repair_completed_minute_page(SYMBOL, *plan)
        assert len(source.calls) == 1
        assert cm.plan_rms_history_repair(SYMBOL, 6, now_ms=now) is None


@pytest.mark.asyncio
async def test_forward_jump_does_not_defer_skipped_native_hours(tmp_path):
    class Jump(Source):
        id = "bitunix"

        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            self.calls.append((since // H, limit))
            return [row(500 * H)] if len(self.calls) == 1 else []

    source = Jump()
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        now = 1000 * H + 5000
        cm._now_ms_callback = lambda: now
        cm._persist_batch(SYMBOL, np.array([row(0), row(999 * H)], dtype=CANDLE_DTYPE), timeframe="1h")
        probe = CandidateProbe(lambda: None)
        await cm.probe_candidate(probe, cm.get_candles(SYMBOL, start_ts=0, timeframe="1h", max_age_ms=1))
        assert source.calls == [(0, 200), (501, 200)]
        assert probe.attempted_ranges == [(0, 199 * H), (501 * H, 700 * H)]
        report = cm.get_completed_candle_health(SYMBOL, {"1h": 1000}, now_ms=now)
        due = report["timeframes"]["1h"]["refreshable_missing_spans"]
        assert any(lo <= 200 * H and hi >= 499 * H for lo, hi in due)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,retries",
    [("cache_only", 0), ("lock_error", 0)]
    + [(kind, n) for kind in ("proof", "mixed_proof") for n in (1, 2, _GAP_MAX_RETRIES)],
)
async def test_candidate_rotation_and_contextual_repair(tmp_path, monkeypatch, case, retries):
    import passivbot as pb

    now = 5000 * M + 5000
    other = "ZZZ/USDT:USDT"
    calls = []

    class Market:
        id = "kucoinfutures"

        async def fetch_ohlcv(self, symbol, *, timeframe, since, limit, params):
            first = since // M + 1
            calls.append((now, symbol, first))
            if symbol == other:
                return [row(n * M) for n in range(first, min(first + limit, now // M))]
            if first > 4944:
                return []
            if now < 5003 * M:
                return [row(4939 * M), row(4943 * M, -1), row(4945 * M)]
            return [row(n * M) for n in range(4939, 4946) if n >= first]

    bot = candidate_bot(pb)
    monkeypatch.setitem(bot.config["live"]["candles"], "max_ohlcv_fetches_per_minute", 4)
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL, other}, "short": set()}
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(pb, "compute_live_warmup_windows",
                        lambda *a, **k: ({SYMBOL: 120, other: 120}, {}, {}))
    monkeypatch.setattr(pb.Passivbot, "_urgent_active_candle_symbols", lambda self: [])
    with CandlestickManager(exchange=Market(), cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        bot.cm = cm

        def seed(symbol, minutes):
            cm._persist_batch(symbol, np.array([row(n * M) for n in minutes], dtype=CANDLE_DTYPE),
                              timeframe="1m", merge_cache=True, last_refresh_ms=now)

        if case == "lock_error":
            acquire = cm._acquire_fetch_lock

            def lock(symbol, timeframe):
                if symbol == SYMBOL:
                    raise PermissionError()
                return acquire(symbol, timeframe)

            monkeypatch.setattr(cm, "_acquire_fetch_lock", lock)
            for sym in (SYMBOL, other):
                seed(sym, range(4870, 4989))
        elif case == "cache_only":
            seed(SYMBOL, range(4901, 5000))
            cm._record_verified_gap(SYMBOL, 4880 * M, 4900 * M)
            seed(other, [n for n in range(4880, 5000) if not 4940 <= n < 4950])
        else:
            seed(SYMBOL, [n for n in range(4870, 4989) if not 4940 <= n <= 4944])
            if case == "mixed_proof":
                cm._record_verified_gap(SYMBOL, 4940 * M, 4941 * M)
            start = 4942 if case == "mixed_proof" else 4940
            cm._add_known_gap(SYMBOL, start * M, 4944 * M, retry_count=retries)
            seed(other, range(4870, 4990))

        for _ in range(2 if not retries else 24):
            await pb.Passivbot._refresh_forager_candidate_candles(bot)
            now += 15_000
        assert any(sym == other for _, sym, _ in calls)
        assert "long" in bot._forager_startup_ready_sides
        if not retries:
            assert all(sym == other for _, sym, _ in calls)
        else:
            proofs = [t for t, sym, first in calls if sym == SYMBOL and first == 4939]
            assert len(proofs) == 2 and proofs[1] - proofs[0] == 5 * M
            assert cm._cached_minute(SYMBOL, 4943 * M).size == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, True])
async def test_rejected_hourly_prefix_has_only_a_short_local_delay(tmp_path, cached):
    source = Source()
    source.id = "bybit"
    now = 100 * H + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        if cached:
            cm._persist_batch(SYMBOL, np.array([row(99 * H)], dtype=CANDLE_DTYPE), timeframe="1h")
        source.rows = [row(90 * H, -1)]

        async def read():
            return await cm.get_candles(SYMBOL, start_ts=90 * H, timeframe="1h")

        await cm.probe_candidate(CandidateProbe(lambda: None), read())
        await read()  # A candidate wait must not block a held read.
        assert len(source.calls) == 2
        now += 5 * M - 1
        await read()
        assert len(source.calls) == 2
        now += 1
        source.rows = [row(n * H) for n in range(90, 100)]
        assert (await read()).size == 10
        assert len(source.calls) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_unstarted_turn_keeps_startup_pending(tmp_path, monkeypatch, cancel):
    import passivbot as pb

    now = 5000 * M + 5000
    bot = candidate_bot(pb)
    source = Source()
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(pb, "compute_live_warmup_windows", lambda *a, **k: ({SYMBOL: 120}, {}, {}))
    monkeypatch.setattr(pb.Passivbot, "_urgent_active_candle_symbols", lambda self: [])
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        bot.cm = cm
        cm._now_ms_callback = lambda: now
        if cancel:
            def cancel_lock(symbol, timeframe):
                raise asyncio.CancelledError()

            monkeypatch.setattr(cm, "_acquire_fetch_lock", cancel_lock)
            with pytest.raises(asyncio.CancelledError):
                await pb.Passivbot._refresh_forager_candidate_candles(bot)
        else:
            reservations = []

            def budget(*args, consume, **kwargs):
                reservations.append(consume)
                return 0 if consume else 1

            monkeypatch.setattr(bot, "_forager_refresh_budget", budget)
            await pb.Passivbot._refresh_forager_candidate_candles(bot)
            assert True in reservations
        assert not source.calls
        assert (SYMBOL, "1m") not in bot._forager_surface_attempt_ms
        assert "long" not in bot._forager_startup_ready_sides


@pytest.mark.asyncio
async def test_due_contextual_retry_yields_to_untried_page(tmp_path):
    source = Source()
    source.id = "kucoinfutures"
    now = 5000 * M + 5000
    with CandlestickManager(exchange=source, cache_dir=str(tmp_path), archive_enabled=False) as cm:
        cm._now_ms_callback = lambda: now
        rows = [row(n * M) for n in range(4900, 5000) if n not in (4940, 4960)]
        cm._persist_batch(SYMBOL, np.array(rows, dtype=CANDLE_DTYPE), timeframe="1m", merge_cache=True)
        for n in (4940, 4960):
            cm._add_known_gap(SYMBOL, n * M, n * M, retry_count=_GAP_MAX_RETRIES)

        def due():
            health = cm.get_completed_candle_health(SYMBOL, {"1m": 100}, now_ms=now)
            return health["timeframes"]["1m"]["contextual_repairs"]

        first, second = due()
        source.rows = [row(4939 * M), row(4940 * M, -1), row(4941 * M)]
        await cm.repair_completed_minute_page(SYMBOL, *first)
        assert due() == [second]
        now += 5 * M
        assert due() == [second, first]
        source.rows = [row(n * M) for n in range(4959, 4962)]
        await cm.repair_completed_minute_page(SYMBOL, *due()[0])
        assert due() == [first]
