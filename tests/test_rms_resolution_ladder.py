"""Best-effort live RMS directionality from the 1m -> 15m -> 1h resolution ladder."""

import asyncio
import itertools
import json
import logging
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

from candlestick_manager import (
    CANDLE_DTYPE,
    ONE_MIN_MS,
    CandlestickManager,
    _rms_directionality_score,
    fetch_candles_with_resolution_ladder,
    ohlcv_xm_to_1m,
    synthesize_1m_from_higher_tf,
)
from live import held_entry_availability, rms_directionality
from live.event_bus import (
    ConsoleSummarySink,
    EventTypes,
    ListEventSink,
    LiveEvent,
    LiveEventPipeline,
    format_held_entry_availability_console,
    format_rms_degraded_inputs_console,
)
from live.rms_directionality import read_required

SYMBOL = "APT/USDT:USDT"
SPAN = 50.0
COUNT = CandlestickManager.rms_history_candle_count(SPAN)
BASE = 1_800_000_000_000  # Hour aligned.
END = BASE + (COUNT - 1) * ONE_MIN_MS


def _price(minute):
    return 100.0 * np.exp(0.0004 * minute + 0.01 * np.sin(minute / 37.0))


def _one_minute(minutes):
    minutes = np.asarray(list(minutes), dtype=np.int64)
    rows = np.zeros(minutes.size, dtype=CANDLE_DTYPE)
    rows["ts"] = BASE + minutes * ONE_MIN_MS
    close = _price(minutes)
    rows["o"] = _price(minutes - 1)
    rows["c"] = close
    rows["h"] = np.maximum(rows["o"], rows["c"]) * 1.0005
    rows["l"] = np.minimum(rows["o"], rows["c"]) * 0.9995
    rows["bv"] = 1.0
    return rows


def _coarse(start_minute, stop_minute, tf_minutes):
    """Aggregate full 1m history into closed coarse buckets."""
    rows = []
    for bucket in range(start_minute, stop_minute, tf_minutes):
        fine = _one_minute(range(bucket, bucket + tf_minutes))
        rows.append((
            BASE + bucket * ONE_MIN_MS, fine["o"][0], fine["h"].max(),
            fine["l"].min(), fine["c"][-1], fine["bv"].sum(),
        ))
    return np.array(rows, dtype=CANDLE_DTYPE)


def _manager(tmp_path, *, exact_minutes, coarse=()):
    manager = CandlestickManager(exchange_name="fixture", cache_dir=str(tmp_path))
    manager._now_ms_callback = lambda: END + ONE_MIN_MS + 30_000
    manager._persist_batch(SYMBOL, _one_minute(exact_minutes), timeframe="1m")
    for start, stop, tf_minutes in coarse:
        manager._persist_batch(
            SYMBOL, _coarse(start, stop, tf_minutes), timeframe=f"{tf_minutes}m"
            if tf_minutes < 60 else "1h",
        )
    return manager


def _record_timeframes(manager, monkeypatch):
    calls = []
    original = manager.get_candles

    async def get_candles(symbol, **kwargs):
        calls.append((kwargs.get("timeframe"), kwargs.get("allow_remote_fetch")))
        return await original(symbol, **kwargs)

    monkeypatch.setattr(manager, "get_candles", get_candles)
    return calls


def _bot(manager, *, clock=None):
    sink = ListEventSink()
    pipeline = LiveEventPipeline(console_sink=ConsoleSummarySink(), structured_sinks=[sink])
    bot = SimpleNamespace(
        cm=manager,
        get_exchange_time=clock or (lambda: END + ONE_MIN_MS + 30_000),
        is_pside_enabled=lambda side: side == "long",
        is_forager_mode=lambda side: True,
        is_approved=lambda side, symbol: True,
        bot_value=lambda side, key: (
            {"rms_directionality": 1.0} if key == "forager_score_weights" else SPAN
        ),
        bp=lambda side, key, symbol: {
            "entry_cooldown_weights_minutes": {
                "exposure_ratio": 0.0, "adverse_directionality": 1.0,
            },
            "risk_entry_cooldown_minutes": 0.0,
            "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
        }[key],
        _live_event_pipeline=pipeline,
        _live_event_console_available=lambda: True,
    )
    return bot, pipeline, sink


async def _read(bot, pipeline):
    try:
        return await read_required(bot, [SYMBOL], {SYMBOL})
    finally:
        assert pipeline.flush()


def _degraded_events(sink):
    return [e for e in sink.events if e.event_type == EventTypes.EMA_RMS_DEGRADED_INPUTS]


async def _raw_one_minute(manager):
    return await manager.get_candles(
        SYMBOL, start_ts=BASE - 2000 * ONE_MIN_MS, end_ts=END, timeframe="1m",
        allow_remote_fetch=False, standardize=False,
    )


@pytest.mark.asyncio
async def test_complete_exact_history_is_unchanged_and_reads_no_coarse_tier(
    tmp_path, monkeypatch, caplog
):
    import passivbot_rust as pbr

    manager = _manager(
        tmp_path, exact_minutes=range(COUNT),
        coarse=[(0, COUNT - 15, 15), (0, COUNT - 60, 60)],
    )
    calls = _record_timeframes(manager, monkeypatch)
    bot, pipeline, sink = _bot(manager)
    try:
        with caplog.at_level(logging.INFO):
            current, ranking, missing = await _read(bot, pipeline)
    finally:
        pipeline.close()
        manager.close()
    expected = pbr.calc_signed_rms_directionality(_one_minute(range(COUNT))["c"].tolist(), SPAN)
    assert current == ranking == {SYMBOL: {SPAN: expected}}
    assert not missing
    assert {timeframe for timeframe, _ in calls} == {"1m"}
    assert manager.rms_input_quality(SYMBOL, "current", SPAN) is None
    assert not _degraded_events(sink)
    assert "best-effort" not in caplog.text


@pytest.mark.asyncio
async def test_bounded_one_minute_history_is_supplemented_without_persisting(
    tmp_path, monkeypatch, caplog
):
    exact = range(COUNT - 300, COUNT)
    manager = _manager(
        tmp_path, exact_minutes=exact, coarse=[(0, COUNT - 15, 15), (0, COUNT - 60, 60)],
    )
    calls = _record_timeframes(manager, monkeypatch)
    bot, pipeline, sink = _bot(manager)
    try:
        with caplog.at_level(logging.INFO):
            current, ranking, missing = await _read(bot, pipeline)
            read_timeframes = [timeframe for timeframe, _ in calls]
            raw = await _raw_one_minute(manager)
    finally:
        pipeline.close()
        manager.close()
    assert not missing
    assert np.isfinite(current[SYMBOL][SPAN]) and abs(current[SYMBOL][SPAN]) <= 1.0
    assert ranking[SYMBOL][SPAN] == current[SYMBOL][SPAN]
    quality = manager.rms_input_quality(SYMBOL, "current", SPAN)
    assert quality == {
        "exact_1m_minutes": 300, "synthetic_15m_minutes": COUNT - 300,
        "synthetic_1h_minutes": 0, "bridged_minutes": 0,
        "lookback_minutes": COUNT, "ideal_lookback_minutes": COUNT,
    }
    # 15m filled everything, so 1h was never read; nothing synthetic reached 1m shards.
    assert read_timeframes == ["1m", "15m"]
    np.testing.assert_array_equal(raw, _one_minute(exact))
    (event,) = _degraded_events(sink)
    assert event.level == "warning"
    assert event.data["kinds"] == ["synthetic_15m"]
    assert event.data["degraded_windows"] == 2
    assert event.data["samples"][0]["scope"] == "current"
    assert event.data["samples"][0]["synthetic_15m_minutes"] == COUNT - 300
    lines = [line for line in caplog.messages if "RMS directionality best-effort" in line]
    assert len(lines) == 1
    assert f"15m={COUNT - 300}" in lines[0] and f"lookback={COUNT}/{COUNT}m" in lines[0]
    assert len(lines[0]) <= 240


@pytest.mark.asyncio
async def test_internal_unrepairable_gap_is_bridged_from_15m_then_1h(tmp_path, monkeypatch):
    exact = [*range(400), *range(700, COUNT)]
    # 15m covers only the newer part of the gap; 1h supplies the remainder.
    manager = _manager(
        tmp_path, exact_minutes=exact, coarse=[(450, 705, 15), (0, COUNT - 60, 60)],
    )
    calls = _record_timeframes(manager, monkeypatch)
    bot, pipeline, sink = _bot(manager)
    try:
        current, _, missing = await _read(bot, pipeline)
        read_timeframes = [timeframe for timeframe, _ in calls]
        raw = await _raw_one_minute(manager)
    finally:
        pipeline.close()
        manager.close()
    assert not missing and np.isfinite(current[SYMBOL][SPAN])
    assert manager.rms_input_quality(SYMBOL, "current", SPAN) == {
        "exact_1m_minutes": COUNT - 300, "synthetic_15m_minutes": 250,
        "synthetic_1h_minutes": 50, "bridged_minutes": 0,
        "lookback_minutes": COUNT, "ideal_lookback_minutes": COUNT,
    }
    assert read_timeframes == ["1m", "15m", "1h"]
    np.testing.assert_array_equal(raw, _one_minute(exact))
    (event,) = _degraded_events(sink)
    assert event.data["kinds"] == ["synthetic_15m", "synthetic_1h"]


@pytest.mark.asyncio
async def test_short_total_history_replays_best_effort_and_warns(tmp_path, caplog):
    exact = range(COUNT - 60, COUNT)
    manager = _manager(tmp_path, exact_minutes=exact)
    bot, pipeline, sink = _bot(manager)
    try:
        with caplog.at_level(logging.INFO):
            current, ranking, missing = await _read(bot, pipeline)
            # An unchanged degraded state is not repeated on the console.
            await _read(bot, pipeline)
    finally:
        pipeline.close()
        manager.close()
    closes = _one_minute(exact)["c"].tolist()
    expected = _rms_directionality_score(closes, SPAN, COUNT)
    assert current == ranking == {SYMBOL: {SPAN: expected}}
    assert not missing
    assert manager.rms_input_quality(SYMBOL, "forager", SPAN)["lookback_minutes"] == 60
    (event,) = _degraded_events(sink)
    assert event.data["kinds"] == ["short_lookback"]
    lines = [line for line in caplog.messages if "RMS directionality best-effort" in line]
    assert len(lines) == 1 and f"lookback=60/{COUNT}m" in lines[0]


def test_best_effort_padding_equals_replaying_available_returns():
    import passivbot_rust as pbr

    closes = _one_minute(range(40))["c"].astype(float).tolist()
    alpha = 2.0 / (SPAN + 1.0)
    mean = square = 0.0
    for previous, close in zip(closes, closes[1:]):
        r = np.log(close) - np.log(previous)
        mean += alpha * (r - mean)
        square += alpha * (r * r - square)
    padded = [closes[0]] * (COUNT - len(closes)) + closes
    assert pbr.calc_signed_rms_directionality(padded, SPAN) == pytest.approx(
        mean / np.sqrt(square), rel=1e-12
    )


@pytest.mark.asyncio
async def test_coarse_supplement_remote_fetch_is_spaced(tmp_path, monkeypatch):
    manager = _manager(tmp_path, exact_minutes=range(COUNT - 60, COUNT))
    calls = _record_timeframes(manager, monkeypatch)
    options = dict(end_ts=END, forager_max_age_ms=0, allow_remote_fetch=True)
    for _ in range(2):
        manager._ema_cache.clear()
        await manager.get_rms_emas(SYMBOL, {"current": {SPAN}}, **options)
    manager.close()
    coarse = [call for call in calls if call[0] != "1m"]
    assert coarse == [("15m", True), ("1h", True), ("15m", False), ("1h", False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("elapsed_minutes, kept", [(0, True), (1, True), (2, False)])
async def test_minute_boundary_straddle_keeps_current_values(tmp_path, elapsed_minutes, kept):
    manager = _manager(tmp_path, exact_minutes=range(COUNT))
    first = END + ONE_MIN_MS + 30_000
    clock = iter([first, first + elapsed_minutes * ONE_MIN_MS])
    bot, pipeline, _ = _bot(manager, clock=lambda: next(clock))
    try:
        current, ranking, missing = await _read(bot, pipeline)
    finally:
        pipeline.close()
        manager.close()
    if elapsed_minutes == 0:
        assert set(current[SYMBOL]) == set(ranking[SYMBOL]) == {SPAN} and not missing
    elif kept:
        # One-minute rollover grace keeps current scope, while Forager with
        # max_age_ms=0 strictly enforces its final-cutoff age bound.
        assert set(current[SYMBOL]) == {SPAN}
        assert ranking[SYMBOL] == {}
        assert missing == {SYMBOL: {"current": [], "forager": [SPAN]}}
    else:
        # A read lasting more than one boundary is checked at its final minute.
        assert current[SYMBOL] == {} and missing[SYMBOL]["current"] == [SPAN]


@pytest.mark.asyncio
async def test_ladder_fills_internal_gaps_with_exact_precedence():
    calls = []

    def candles(minutes, close_offset=0.0, tf_minutes=1):
        rows = np.zeros(len(minutes), dtype=CANDLE_DTYPE)
        rows["ts"] = np.asarray(minutes, dtype=np.int64) * ONE_MIN_MS
        rows["o"] = rows["h"] = rows["l"] = rows["c"] = 100.0 + close_offset
        rows["bv"] = tf_minutes
        return rows

    async def fetch(*, timeframe, start_ts, end_ts):
        calls.append((timeframe, start_ts, end_ts))
        if timeframe == "1m":
            return candles([*range(0, 5), *range(10, 15)])
        if timeframe == "5m":
            return candles([0, 5, 10], close_offset=500.0, tf_minutes=5)
        raise AssertionError(timeframe)

    result = await fetch_candles_with_resolution_ladder(
        fetch, start_ts=0, end_ts=14 * ONE_MIN_MS, fill_internal_gaps=True,
    )
    assert calls == [("1m", 0, 14 * ONE_MIN_MS), ("5m", 5 * ONE_MIN_MS, 9 * ONE_MIN_MS)]
    assert result.candles["ts"].tolist() == [m * ONE_MIN_MS for m in range(15)]
    assert result.source_minutes.tolist() == [1] * 5 + [5] * 5 + [1] * 5
    assert result.source_counts == {"1m": 10, "5m": 5}
    assert set(result.candles["c"][result.source_minutes == 1]) == {100.0}
    assert set(result.candles["c"][result.source_minutes == 5]) == {600.0}

    calls.clear()

    async def complete(*, timeframe, start_ts, end_ts):
        calls.append(timeframe)
        return candles(range(15))

    result = await fetch_candles_with_resolution_ladder(
        complete, start_ts=0, end_ts=14 * ONE_MIN_MS, fill_internal_gaps=True,
    )
    assert calls == ["1m"] and result.source_counts == {"1m": 15}


@pytest.mark.parametrize("tf_minutes", [4, 5, 15, 60])
def test_vectorized_coarse_synthesis_matches_scalar_expansion(tf_minutes):
    rng = np.random.default_rng(tf_minutes)
    rows = np.zeros(64, dtype=CANDLE_DTYPE)
    rows["ts"] = np.arange(64) * tf_minutes * ONE_MIN_MS
    for field in ("o", "h", "l", "c"):
        rows[field] = rng.uniform(90.0, 110.0, 64)
    rows["bv"] = rng.uniform(0.0, 10.0, 64)
    rows["c"][0] = rows["o"][0]  # Flat body.
    scalar = np.sort(
        np.concatenate([ohlcv_xm_to_1m(row, tf_minutes) for row in rows]), order="ts"
    )
    assert synthesize_1m_from_higher_tf(rows, tf_minutes).tobytes() == scalar.tobytes()


def test_degraded_inputs_report_transitions_with_bounded_reminder(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    quality = {
        "exact_1m_minutes": 60, "synthetic_15m_minutes": 0, "synthetic_1h_minutes": 0,
        "bridged_minutes": 0, "lookback_minutes": 60, "ideal_lookback_minutes": COUNT,
    }
    symbols = [f"S{i}/USDT:USDT" for i in range(5)]
    degraded = {(symbol, "forager", SPAN): quality for symbol in symbols}
    degraded[("Z/USDT:USDT", "current", SPAN)] = quality
    failures = {"S0/USDT:USDT": {"15m": "NetworkError"}}
    rms_directionality._record_degraded_inputs(bot, degraded, failures)
    clock[0] = 60.0
    rms_directionality._record_degraded_inputs(bot, degraded, failures)
    clock[0] = rms_directionality.DEGRADED_REMINDER_SECONDS
    rms_directionality._record_degraded_inputs(bot, degraded, failures)
    rms_directionality._record_degraded_inputs(
        bot, {}, {}, complete=set(degraded)
    )
    assert [(e["level"], e["data"]["transition"]) for e in events] == [
        ("warning", "entered"), ("warning", "reminder"), ("info", "cleared"),
    ]
    first = events[0]["data"]
    # Current-scope windows sample first; the payload stays bounded.
    assert first["samples"][0]["symbol"] == "Z/USDT:USDT"
    assert len(first["samples"]) == 3 and first["more_windows"] == 3
    assert first["samples"][1]["supplement_failures"] == {"15m": "NetworkError"}
    assert "inputs complete again | cleared=6" in format_rms_degraded_inputs_console(
        events[-1]["data"]
    )


def _orchestrator(sizes, warned, entries=()):
    symbols = [
        {
            "symbol_idx": idx,
            "rms_directionality_unavailable": {"current": [SPAN], "forager": []},
            "long": {"position": {"size": sizes.get((idx, "long"), 0.0)}},
            "short": {"position": {"size": sizes.get((idx, "short"), 0.0)}},
        }
        for idx in range(2)
    ]
    out = {
        "orders": [
            {"symbol_idx": idx, "pside": pside, "order_type": f"entry_grid_normal_{pside}"}
            for idx, pside in entries
        ],
        "diagnostics": {
            "warnings": [
                {"strategy_input_unavailable": {
                    "symbol_idx": idx, "pside": pside, "scope": "strategy_orders",
                }}
                for idx, pside in warned
            ],
        },
    }
    return out, {"symbols": symbols}


def test_held_entry_suppression_is_reported_on_transition():
    events = []
    bot = SimpleNamespace(_emit_live_event=lambda event_type, **kwargs: events.append(
        LiveEvent(event_type, **kwargs)
    ))
    names = {0: "AAA/USDT:USDT", 1: "BBB/USDT:USDT"}
    held = {(0, "long"): 1.0, (1, "short"): -1.0}
    # Flat sides and sides that still planned an entry are not suppressed held entries.
    out, inp = _orchestrator(held, [(0, "long"), (1, "long"), (1, "short")], entries=[(1, "short")])
    assert held_entry_availability.observe(bot, out, inp, names, now=0.0) == {
        ("AAA/USDT:USDT", "long")
    }
    held_entry_availability.observe(bot, out, inp, names, now=60.0)
    held_entry_availability.observe(
        bot, out, inp, names, now=held_entry_availability.REMINDER_SECONDS
    )
    out, inp = _orchestrator(held, [])
    held_entry_availability.observe(bot, out, inp, names, now=1200.0)
    out, inp = _orchestrator(held, [(0, "long")])
    held_entry_availability.observe(bot, out, inp, names, now=1300.0)
    out, inp = _orchestrator({}, [])
    held_entry_availability.observe(bot, out, inp, names, now=1400.0)
    assert [(e.level, e.data["status"], e.data["transition"]) for e in events] == [
        ("warning", "suppressed", "entered"),
        ("warning", "suppressed", "reminder"),
        ("info", "resumed", "recovered"),
        ("warning", "suppressed", "entered"),
        ("info", "cleared", "position_closed"),
    ]
    assert all(e.event_type == EventTypes.HELD_ENTRY_AVAILABILITY for e in events)
    assert events[0].symbol == "AAA/USDT:USDT" and events[0].pside == "long"
    assert events[0].data["rms_current_unavailable_spans"] == [SPAN]
    assert events[2].data["suppressed_seconds"] == 1200.0
    assert format_held_entry_availability_console(
        events[0].symbol, events[0].pside, events[0].data
    ) == (
        "[entry] AAA/USDT:USDT long held entries suppressed: strategy inputs unavailable "
        "(RMS directionality unavailable)"
    )
    assert format_held_entry_availability_console(
        events[2].symbol, events[2].pside, events[2].data
    ) == "[entry] AAA/USDT:USDT long held entries resumed after suppression for 20m"


def test_held_entry_event_reaches_console_projection(caplog):
    sink = ConsoleSummarySink()
    with caplog.at_level(logging.INFO):
        sink.write(LiveEvent(
            EventTypes.HELD_ENTRY_AVAILABILITY, level="warning", symbol="AAA/USDT:USDT",
            pside="long", reason_code="strategy_input_unavailable",
            data={"status": "suppressed", "transition": "entered",
                  "rms_current_unavailable_spans": [], "suppressed_seconds": 0.0},
        ))
    assert any(
        "AAA/USDT:USDT long held entries suppressed" in message for message in caplog.messages
    )


# ---------------------------------------------------------------------------
# Review-finding regressions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_coarse_addition_and_correction_invalidate_degraded_rms_memos(tmp_path):
    exact = range(COUNT - 30, COUNT)
    manager = _manager(tmp_path, exact_minutes=exact)
    options = dict(end_ts=END, forager_max_age_ms=0, allow_remote_fetch=False)
    requests = {"current": {SPAN}, "forager": {SPAN}}
    try:
        # Short exact suffix memo (degraded with synthetic_15m_minutes == 0).
        short = await manager.get_rms_emas(SYMBOL, requests, **options)
        assert manager.rms_input_quality(SYMBOL, "current", SPAN)["synthetic_15m_minutes"] == 0
        assert manager.rms_input_quality(SYMBOL, "current", SPAN)["lookback_minutes"] == 30

        # Persisting 15m history must invalidate the degraded same-cutoff memo.
        coarse = _coarse(0, COUNT - 15, 15)
        manager._persist_batch(SYMBOL, coarse, timeframe="15m")
        supplemented = await manager.get_rms_emas(SYMBOL, requests, **options)
        assert supplemented["current"][SPAN][0] != short["current"][SPAN][0]
        assert manager.rms_input_quality(SYMBOL, "current", SPAN) == {
            "exact_1m_minutes": 30, "synthetic_15m_minutes": COUNT - 30,
            "synthetic_1h_minutes": 0, "bridged_minutes": 0,
            "lookback_minutes": COUNT, "ideal_lookback_minutes": COUNT,
        }

        # Correcting an existing 15m bucket must invalidate the supplemented memo
        # (both via direct _persist_batch and via another manager sharing disk).
        corrected = coarse.copy()
        corrected["c"][-5:] = corrected["c"][-5:] * 0.85
        corrected["l"][-5:] = np.minimum(corrected["l"][-5:], corrected["c"][-5:])
        with CandlestickManager(exchange_name="fixture", cache_dir=str(tmp_path)) as writer:
            writer._now_ms_callback = manager._now_ms_callback
            writer._persist_batch(SYMBOL, corrected[-5:], timeframe="15m")
        after_correction = await manager.get_rms_emas(SYMBOL, requests, **options)
        assert after_correction["current"][SPAN][0] != supplemented["current"][SPAN][0]
        manager._ema_cache.clear()
        reloaded = await manager.get_rms_emas(SYMBOL, requests, **options)
        assert after_correction == reloaded
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_complete_exact_rms_memo_is_retained_across_coarse_writes(tmp_path):
    manager = _manager(tmp_path, exact_minutes=range(COUNT))
    options = dict(end_ts=END, forager_max_age_ms=0, allow_remote_fetch=False)
    try:
        initial = await manager.get_rms_emas(SYMBOL, {"current": {SPAN}}, **options)
        assert manager.rms_input_quality(SYMBOL, "current", SPAN) is None
        key = manager._rms_ema_key("current", SPAN)
        memo_before = manager._ema_cache[SYMBOL][key]
        manager._persist_batch(SYMBOL, _coarse(0, COUNT - 15, 15), timeframe="15m")
        assert manager._ema_cache[SYMBOL][key] == memo_before
        assert await manager.get_rms_emas(SYMBOL, {"current": {SPAN}}, **options) == initial
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_concurrent_one_minute_repair_during_coarse_await_rebuilds_exact_score(
    tmp_path, monkeypatch
):
    import passivbot_rust as pbr

    exact_tail = range(COUNT - 60, COUNT)
    manager = _manager(
        tmp_path, exact_minutes=exact_tail, coarse=[(0, COUNT - 15, 15)],
    )
    original_get_candles = manager.get_candles
    repair_started = asyncio.Event()
    release_coarse = asyncio.Event()

    async def delayed_coarse_get_candles(symbol, **kwargs):
        if kwargs.get("timeframe") == "15m":
            repair_started.set()
            await release_coarse.wait()
        return await original_get_candles(symbol, **kwargs)

    monkeypatch.setattr(manager, "get_candles", delayed_coarse_get_candles)
    options = dict(end_ts=END, forager_max_age_ms=0, allow_remote_fetch=False)
    requests = {"current": {SPAN}, "forager": {SPAN}}
    try:
        in_flight = asyncio.create_task(manager.get_rms_emas(SYMBOL, requests, **options))
        await asyncio.wait_for(repair_started.wait(), timeout=2.0)
        # Complete canonical 1m prefix lands while 15m coarse I/O is awaiting.
        manager._persist_batch(SYMBOL, _one_minute(range(COUNT - 60)), timeframe="1m")
        release_coarse.set()
        observed = await asyncio.wait_for(in_flight, timeout=2.0)
        # Both the in-flight call and the next same-cutoff read must serve the
        # exact complete 1m score, never a stale pre-await supplemented memo.
        expected = pbr.calc_signed_rms_directionality(_one_minute(range(COUNT))["c"].tolist(), SPAN)
        assert observed == {"current": {SPAN: (expected, END)}, "forager": {SPAN: (expected, END)}}
        assert manager.rms_input_quality(SYMBOL, "current", SPAN) is None
        assert manager.rms_input_quality(SYMBOL, "forager", SPAN) is None
        assert await manager.get_rms_emas(SYMBOL, requests, **options) == observed
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_remote_enabled_caller_upgrades_cache_only_degraded_memo_at_same_cutoff(
    tmp_path, monkeypatch
):
    exact = range(COUNT - 60, COUNT)
    coarse_15m = _coarse(0, COUNT - 15, 15)

    class RemoteCoarseExchange:
        id = "fixture"
        timeframes = {"1m": "1m", "15m": "15m", "1h": "1h"}

        def __init__(self):
            self.calls = []

        async def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=None, params=None):
            self.calls.append(timeframe)
            if timeframe == "15m":
                rows = coarse_15m[coarse_15m["ts"] >= int(since)]
                return [
                    [int(r["ts"]), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"]), float(r["bv"])]
                    for r in rows[:limit]
                ]
            return []

    exchange = RemoteCoarseExchange()
    manager = CandlestickManager(exchange=exchange, exchange_name="fixture", cache_dir=str(tmp_path))
    manager._now_ms_callback = lambda: END + ONE_MIN_MS + 30_000
    manager._persist_batch(SYMBOL, _one_minute(exact), timeframe="1m")
    try:
        # Cache-only read produces a short degraded memo at END.
        cache_only = await manager.get_rms_emas(
            SYMBOL, {"forager": {SPAN}}, end_ts=END, forager_max_age_ms=0, allow_remote_fetch=False,
        )
        assert manager.rms_input_quality(SYMBOL, "forager", SPAN)["lookback_minutes"] == 60
        assert not exchange.calls

        # Remote-enabled caller at the SAME cutoff must upgrade instead of returning
        # the cache-only degraded memo.
        upgraded = await manager.get_rms_emas(
            SYMBOL, {"forager": {SPAN}}, end_ts=END, forager_max_age_ms=0, allow_remote_fetch=True,
        )
        assert "15m" in exchange.calls
        assert upgraded["forager"][SPAN][0] != cache_only["forager"][SPAN][0]
        assert manager.rms_input_quality(SYMBOL, "forager", SPAN)["lookback_minutes"] == COUNT
        assert manager.rms_input_quality(SYMBOL, "forager", SPAN)["synthetic_15m_minutes"] == COUNT - 60
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_forager_rejects_synthetic_only_window_and_synthetic_endpoint(tmp_path):
    span = 1.0
    end_ts = BASE + 60 * ONE_MIN_MS
    manager = CandlestickManager(exchange_name="fixture", cache_dir=str(tmp_path))
    manager._now_ms_callback = lambda: end_ts + ONE_MIN_MS
    try:
        # Exact 1m candle ONLY at minute 60; 15m buckets cover minutes 15..44.
        # Within a 20m age allowance, minutes 15..44 have 30 synthetic rows and
        # zero exact 1m rows — Forager must NOT accept that synthetic-only window.
        manager._persist_batch(SYMBOL, _one_minute([60]), timeframe="1m")
        manager._persist_batch(SYMBOL, _coarse(15, 45, 15), timeframe="15m")
        scores = await manager.get_rms_emas(
            SYMBOL,
            {"current": {span}, "forager": {span}},
            end_ts=end_ts,
            forager_max_age_ms=20 * ONE_MIN_MS,
            allow_remote_fetch=False,
        )
        assert scores == {"current": {}, "forager": {}}

        # Once minute 44 is an authoritative exact 1m candle, the window ending
        # at minute 44 has an exact endpoint inside the 20m age allowance.
        manager._persist_batch(SYMBOL, _one_minute([44]), timeframe="1m")
        scores = await manager.get_rms_emas(
            SYMBOL,
            {"current": {span}, "forager": {span}},
            end_ts=end_ts,
            forager_max_age_ms=20 * ONE_MIN_MS,
            allow_remote_fetch=False,
        )
        assert scores["current"] == {}
        assert scores["forager"][span][1] == BASE + 44 * ONE_MIN_MS
        assert manager.rms_input_quality(SYMBOL, "forager", span)["exact_1m_minutes"] == 1
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_minute_rollover_grace_does_not_exceed_forager_max_age_ms(tmp_path):
    # Exact 1m ends 2 minutes before END (at END - 2m), with Forager max age = 2m.
    # Crossing one minute boundary makes it 3 minutes old at final_end -> must be rejected.
    manager = _manager(tmp_path, exact_minutes=range(COUNT - 2))
    first = END + ONE_MIN_MS + 30_000
    clock = iter([first, first + ONE_MIN_MS])
    bot, pipeline, _ = _bot(manager, clock=lambda: next(clock))
    try:
        _, ranking, missing = await read_required(
            bot, [SYMBOL], {SYMBOL}, {SYMBOL: 2 * ONE_MIN_MS}
        )
        assert pipeline.flush()
        assert ranking[SYMBOL] == {}
        assert missing[SYMBOL]["forager"] == [SPAN]

        # With a 3-minute allowance, the same 2m-at-read / 3m-at-final window is accepted.
        clock2 = iter([first, first + ONE_MIN_MS])
        bot.get_exchange_time = lambda: next(clock2)
        _, ranking_3m, missing_3m = await read_required(
            bot, [SYMBOL], {SYMBOL}, {SYMBOL: 3 * ONE_MIN_MS}
        )
        assert pipeline.flush()
        assert SPAN in ranking_3m[SYMBOL]
        assert SPAN not in missing_3m.get(SYMBOL, {}).get("forager", [])
    finally:
        pipeline.close()
        manager.close()


@pytest.mark.parametrize("span", [1.0, 50.0, 2160.0])
def test_short_history_bias_correction_eliminates_length_attenuation(span):
    import passivbot_rust as pbr

    count = CandlestickManager.rms_history_candle_count(span)
    # Constant upward and downward log-return trends: length 2 and full window both score ±1.0.
    up_full = [100.0 * math.exp(0.001 * i) for i in range(count)]
    down_full = [100.0 * math.exp(-0.001 * i) for i in range(count)]
    assert _rms_directionality_score(up_full, span, count) == pbr.calc_signed_rms_directionality(
        up_full, span
    )
    assert _rms_directionality_score(up_full[:2], span, count) == pytest.approx(1.0, abs=1e-12)
    assert _rms_directionality_score(up_full[:10], span, count) == pytest.approx(1.0, abs=1e-12)
    assert _rms_directionality_score(down_full[:2], span, count) == pytest.approx(-1.0, abs=1e-12)
    assert _rms_directionality_score(down_full, span, count) == pytest.approx(-1.0, abs=1e-12)

    # Flat closes always score exact 0.0 regardless of lookback length.
    assert _rms_directionality_score([100.0, 100.0], span, count) == 0.0
    assert _rms_directionality_score([100.0] * 15, span, count) == 0.0
    assert _rms_directionality_score([100.0] * count, span, count) == 0.0

    # Alternating returns remain strictly inside (-1, 1) and match normalized EMA moments.
    alt = [100.0 * math.exp(0.002 * (1 if i % 2 else -1)) for i in range(12)]
    alpha = 2.0 / (span + 1.0)
    mean = square = 0.0
    for prev, cur in zip(alt, alt[1:]):
        r = math.log(cur) - math.log(prev)
        mean += alpha * (r - mean)
        square += alpha * (r * r - square)
    w = 1.0 if alpha >= 1.0 else -math.expm1((len(alt) - 1) * math.log1p(-alpha))
    expected_alt = (mean / w) / math.sqrt(square / w)
    observed_alt = _rms_directionality_score(alt, span, count)
    assert -1.0 <= observed_alt <= 1.0
    assert observed_alt == pytest.approx(expected_alt, rel=1e-12)


@pytest.mark.asyncio
async def test_forager_two_close_trend_does_not_outrank_full_window_choppy_coin(tmp_path):
    import passivbot_rust as pbr
    from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

    short_sym = "SHORT/USDT:USDT"
    choppy_sym = "CHOPPY/USDT:USDT"
    manager = CandlestickManager(exchange_name="fixture", cache_dir=str(tmp_path))
    manager._now_ms_callback = lambda: END + ONE_MIN_MS
    try:
        # SHORT has only 2 exact closes with a strong constant trend (previously
        # attenuated to ~0.198 at span 50, beating a full-window coin!).
        two_closes = np.zeros(2, dtype=CANDLE_DTYPE)
        two_closes["ts"] = [END - ONE_MIN_MS, END]
        two_closes["o"] = two_closes["h"] = two_closes["l"] = two_closes["c"] = [100.0, 101.0]
        two_closes["bv"] = 1.0
        manager._persist_batch(short_sym, two_closes, timeframe="1m")

        # CHOPPY has a full exact 1m window with alternating returns (genuinely
        # non-directional, abs(RMS) << 1.0).
        choppy = np.zeros(COUNT, dtype=CANDLE_DTYPE)
        choppy["ts"] = BASE + np.arange(COUNT, dtype=np.int64) * ONE_MIN_MS
        choppy_c = 100.0 * np.exp(0.002 * np.where(np.arange(COUNT) % 2 == 0, 1.0, -1.0))
        choppy["o"] = choppy["h"] = choppy["l"] = choppy["c"] = choppy_c
        choppy["bv"] = 1.0
        manager._persist_batch(choppy_sym, choppy, timeframe="1m")

        short_score = (
            await manager.get_rms_emas(
                short_sym, {"forager": {SPAN}}, end_ts=END, forager_max_age_ms=0, allow_remote_fetch=False
            )
        )["forager"][SPAN][0]
        choppy_score = (
            await manager.get_rms_emas(
                choppy_sym, {"forager": {SPAN}}, end_ts=END, forager_max_age_ms=0, allow_remote_fetch=False
            )
        )["forager"][SPAN][0]
        assert abs(short_score) == pytest.approx(1.0, abs=1e-12)
        assert abs(choppy_score) < 0.2

        # Real Rust 1-slot RMS-only Forager selects CHOPPY, not the 2-close trend.
        bp = {
            "n_positions": 1,
            "rms_directionality_ema_span_minutes": SPAN,
            "forager_score_weights": {
                "volume": 0.0,
                "log_range": 0.0,
                "ema_readiness": 0.0,
                "rms_directionality": 1.0,
            },
        }
        symbols = [make_symbol(i, bid=100.0, ask=100.0, long_bp=bp) for i in range(2)]
        for sym_dict, score in zip(symbols, (short_score, choppy_score)):
            sym_dict["long"]["mode"] = None
            sym_dict["emas"]["m1"]["signed_rms_directionality"] = [[SPAN, score]]
        inp = make_input(balance=1000.0, global_bp=bot_params_pair(long_overrides=bp), symbols=symbols)
        out = compute(pbr, inp)
        selection = next(
            s for s in out["diagnostics"]["forager_selections"] if s["pside"] == "long"
        )
        assert selection["selected_symbol_indices"] == [1]  # CHOPPY (idx 1), not SHORT (idx 0)
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_prune_rms_emas_retains_coarse_attempt_cooldown_across_remove_and_readd(
    tmp_path, monkeypatch
):
    now = [END + ONE_MIN_MS + 30_000]
    manager = _manager(tmp_path, exact_minutes=range(COUNT - 60, COUNT))
    manager._now_ms_callback = lambda: now[0]
    calls = _record_timeframes(manager, monkeypatch)
    options = dict(end_ts=END, forager_max_age_ms=0, allow_remote_fetch=True)
    try:
        await manager.get_rms_emas(SYMBOL, {"forager": {SPAN}}, **options)
        assert [c for c in calls if c[0] != "1m"] == [("15m", True), ("1h", True)]

        # Remove SYMBOL from active universe via prune_rms_emas, then re-add it
        # at the same clock time: remote coarse reads must stay on cooldown.
        manager.prune_rms_emas({})
        calls.clear()
        await manager.get_rms_emas(SYMBOL, {"forager": {SPAN}}, **options)
        assert [c for c in calls if c[0] != "1m"] == [("15m", False), ("1h", False)]

        # After 15 minutes pass, the cooldown expires and remote coarse reads resume.
        now[0] += 15 * ONE_MIN_MS
        manager.prune_rms_emas({})
        calls.clear()
        await manager.get_rms_emas(SYMBOL, {"forager": {SPAN}}, **options)
        assert [c for c in calls if c[0] != "1m"] == [("15m", True), ("1h", True)]
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_managed_forager_background_refresher_warms_coarse_rms_history(
    tmp_path, monkeypatch
):
    import passivbot as pb
    from config.schema import get_expanded_config_prototype

    # Simulate a 5,000-candle venue (Hyperliquid) with a span whose ideal
    # lookback (6,001m) exceeds the 1m cap: plan_rms_history_repair returns None
    # once the recent 5,000 1m candles exist, while native 15m covers the rest.
    long_span = 300.0
    long_count = CandlestickManager.rms_history_candle_count(long_span)  # 6,001
    long_end = BASE + (long_count - 1) * ONE_MIN_MS
    now = long_end + ONE_MIN_MS
    exact = range(long_count - 5000, long_count)
    coarse_15m = _coarse(0, long_count - 15, 15)

    class BoundedVenueExchange:
        id = "hyperliquid"
        timeframes = {"1m": "1m", "15m": "15m", "1h": "1h"}

        def __init__(self):
            self.calls = []

        async def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=None, params=None):
            self.calls.append(timeframe)
            if timeframe == "15m":
                rows = coarse_15m[coarse_15m["ts"] >= int(since)]
                return [
                    [int(r["ts"]), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"]), float(r["bv"])]
                    for r in rows[:limit]
                ]
            return []

    exchange = BoundedVenueExchange()
    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(pb, "compute_live_warmup_windows", lambda *a, **k: ({SYMBOL: 6}, {}, {}))

    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.config = get_expanded_config_prototype()
    bot.config["live"]["candles"].update(
        max_ohlcv_fetches_per_minute=4, max_forager_candle_refresh_seconds=0
    )
    bot.config["bot"]["long"]["forager"]["score_weights"]["rms_directionality"] = 1.0
    bot.cm = CandlestickManager(
        exchange=exchange, exchange_name="hyperliquid", cache_dir=str(tmp_path), default_window_candles=6
    )
    bot.cm._now_ms_callback = lambda: now
    bot.stop_signal_received = bot._shutdown_in_progress = False
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot.positions = bot.open_orders = {}
    bot.is_forager_mode = lambda side=None: side in (None, "long")
    bot.is_pside_enabled = lambda side: side == "long"
    bot.is_approved = lambda side, coin: side == "long"
    bot.get_max_n_positions = lambda side: 1
    bot.get_current_n_positions = lambda side: 0
    bot.get_exchange_time = lambda: now
    bot.bot_value = lambda side, key: (
        {"rms_directionality": 1.0} if key == "forager_score_weights" else long_span
    )
    bot.bp = lambda side, key, coin: (
        {"adverse_directionality": 0.0}
        if key == "entry_cooldown_weights_minutes"
        else 0.0
    )
    bot._get_fetch_delay_seconds = lambda: 0.0
    bot._forager_target_staleness_ms = lambda surface_count, max_calls: 0
    bot._forager_refresh_budget = lambda *a, **k: 1
    try:
        bot.cm._persist_batch(SYMBOL, _one_minute(exact), timeframe="1m", last_refresh_ms=now)
        assert bot.cm.plan_rms_history_repair(SYMBOL, long_span, now_ms=now) is None
        # Cache-only planning initially gets only the 5,000-minute short lookback.
        _, ranking_before, _ = await read_required(bot, [SYMBOL], {SYMBOL})
        assert bot.cm.rms_input_quality(SYMBOL, "forager", long_span)["lookback_minutes"] == 5000
        assert not exchange.calls

        # Background candidate refresh warms 15m coarse shards on its own budget.
        await bot._refresh_forager_candidate_candles()
        assert exchange.calls == ["15m"]

        # Next cache-only planning read immediately gets full lookback with zero
        # remote fetches during planning, and 1m shards remain untouched.
        exchange.calls.clear()
        _, ranking_after, missing = await read_required(bot, [SYMBOL], {SYMBOL})
        assert not missing and not exchange.calls
        assert ranking_after[SYMBOL][long_span] != ranking_before[SYMBOL][long_span]
        assert bot.cm.rms_input_quality(SYMBOL, "forager", long_span) == {
            "exact_1m_minutes": 5000, "synthetic_15m_minutes": long_count - 5000,
            "synthetic_1h_minutes": 0, "bridged_minutes": 0,
            "lookback_minutes": long_count, "ideal_lookback_minutes": long_count,
        }
        raw = await bot.cm.get_candles(
            SYMBOL, start_ts=BASE - 100 * ONE_MIN_MS, end_ts=long_end, timeframe="1m",
            allow_remote_fetch=False, standardize=False,
        )
        np.testing.assert_array_equal(raw, _one_minute(exact))

        # A subsequent background refresh sees 15m already covers the missing prefix.
        await bot._refresh_forager_candidate_candles()
        assert not exchange.calls
    finally:
        bot.cm.close()


def test_degraded_inputs_distinguishes_unavailable_and_dropped_from_recovery(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    quality = {
        "exact_1m_minutes": 60, "synthetic_15m_minutes": 0, "synthetic_1h_minutes": 0,
        "bridged_minutes": 0, "lookback_minutes": 60, "ideal_lookback_minutes": COUNT,
    }
    key = (SYMBOL, "forager", SPAN)

    # degraded -> sustained unavailable -> degraded -> complete -> degraded -> dropped
    rms_directionality._record_degraded_inputs(bot, {key: quality}, {})
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    clock[0] += rms_directionality.DEGRADED_UNAVAILABLE_DEBOUNCE_SECONDS
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    rms_directionality._record_degraded_inputs(bot, {key: quality}, {})
    rms_directionality._record_degraded_inputs(bot, {}, {}, complete={key})
    rms_directionality._record_degraded_inputs(bot, {key: quality}, {})
    rms_directionality._record_degraded_inputs(bot, {}, {})

    assert [(e["level"], e["status"], e["data"]["transition"]) for e in events] == [
        ("warning", "degraded", "entered"),
        ("warning", "unavailable", "unavailable"),
        ("warning", "degraded", "entered"),
        ("info", "recovered", "cleared"),
        ("warning", "degraded", "entered"),
        ("info", "cleared", "dropped"),
    ]
    unavail_line = format_rms_degraded_inputs_console(events[1]["data"])
    assert "inputs complete again" not in unavail_line
    assert "now unavailable" in unavail_line
    recovered_line = format_rms_degraded_inputs_console(events[3]["data"])
    assert "inputs complete again" in recovered_line
    dropped_line = format_rms_degraded_inputs_console(events[5]["data"])
    assert "inputs complete again" not in dropped_line
    assert "tracking cleared" in dropped_line


def test_held_entry_availability_ignores_tp_only_and_close_only_warnings():
    import passivbot_rust as pbr
    from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

    events = []
    bot = SimpleNamespace(_emit_live_event=lambda event_type, **kwargs: events.append(
        LiveEvent(event_type, **kwargs)
    ))
    names = {0: "AAA/USDT:USDT"}

    def held_missing_close_ema(mode):
        close_bp = {"close_log_range_1m_slope": 0.5}
        sym = make_symbol(
            0, bid=100.0, ask=100.0, long_pos_size=1.0, long_pos_price=100.0,
            long_mode=mode, long_bp=close_bp,
        )
        sym["allow_missing_strategy_inputs"] = True
        sym["emas"]["m1"]["log_range"] = []
        inp = make_input(balance=1000.0, global_bp=bot_params_pair(long_overrides=close_bp), symbols=[sym])
        return inp, compute(pbr, inp)

    # Real Rust output: held tp_only side with missing close EMA produces a
    # strategy_orders warning and close_unavailable (entries_suppressed=False).
    # Entries were never requested, so held_entry_availability must stay silent.
    inp, out = held_missing_close_ema("tp_only")
    assert any(
        w.get("strategy_input_unavailable", {}).get("scope") == "strategy_orders"
        for w in out["diagnostics"]["warnings"]
    )
    assert held_entry_availability.observe(bot, out, inp, names, now=0.0) == frozenset()
    assert events == []

    # Held normal side with a close-only failure (no unavailable current RMS) is
    # owned by strategy.close_availability, not misattributed to held entries.
    inp_normal_close_fail, out_normal_close_fail = held_missing_close_ema("normal")
    assert any(
        r["status"] == "close_unavailable" and r["entries_suppressed"]
        for r in out_normal_close_fail["diagnostics"]["close_availability"]
    )
    assert (
        held_entry_availability.observe(
            bot, out_normal_close_fail, inp_normal_close_fail, names, now=10.0
        )
        == frozenset()
    )
    assert events == []

    # Suppressing on a held normal side then switching to tp_only clears with
    # transition="entries_disabled" rather than claiming entries resumed.
    out_suppressed, inp_suppressed = _orchestrator({(0, "long"): 1.0}, [(0, "long")])
    assert held_entry_availability.observe(
        bot, out_suppressed, inp_suppressed, names, now=20.0
    ) == {("AAA/USDT:USDT", "long")}
    inp_tp = {
        "symbols": [
            {
                **inp_suppressed["symbols"][0],
                "long": {"position": {"size": 1.0}, "mode": "tp_only"},
            }
        ]
    }
    assert held_entry_availability.observe(
        bot, out_suppressed, inp_tp, names, now=80.0
    ) == frozenset()
    assert [(e.data["status"], e.data["transition"]) for e in events] == [
        ("suppressed", "entered"),
        ("cleared", "entries_disabled"),
    ]
    assert "entries disabled" in format_held_entry_availability_console(
        events[-1].symbol, events[-1].pside, events[-1].data
    )


@pytest.mark.parametrize("tf_minutes", [4, 5, 15, 60])
def test_vectorized_coarse_synthesis_matches_scalar_on_signed_zeros(tf_minutes):
    combos = list(itertools.product((-0.0, 0.0), repeat=5))
    rows = np.zeros(len(combos), dtype=CANDLE_DTYPE)
    rows["ts"] = np.arange(len(combos), dtype=np.int64) * tf_minutes * ONE_MIN_MS
    for idx, (o, h, l, c, bv) in enumerate(combos):
        rows[idx]["o"] = o
        rows[idx]["h"] = h
        rows[idx]["l"] = l
        rows[idx]["c"] = c
        rows[idx]["bv"] = bv
    scalar = np.sort(
        np.concatenate([ohlcv_xm_to_1m(row, tf_minutes) for row in rows]), order="ts"
    )
    assert synthesize_1m_from_higher_tf(rows, tf_minutes).tobytes() == scalar.tobytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("advance_cutoff", [False, True])
async def test_warm_reader_sees_newly_added_indexed_and_unindexed_coarse_shards(
    tmp_path, indexed, advance_cutoff
):
    exact = range(COUNT - 30, COUNT)
    coarse_15m = _coarse(0, COUNT - 15, 15)
    reader = _manager(tmp_path, exact_minutes=exact)
    writer = CandlestickManager(
        exchange=None,
        exchange_name="fixture",
        cache_dir=str(tmp_path),
        default_window_candles=60,
    )
    writer._now_ms_callback = lambda: END + ONE_MIN_MS + 30_000
    fresh = None
    try:
        # Warm the reader against a cold (non-existent) 15m directory so its
        # shard-path cache records {} and a 30-close degraded memo is stored.
        warm_before = await reader.get_rms_emas(
            SYMBOL,
            {"current": {SPAN}, "forager": {SPAN}},
            end_ts=END,
            forager_max_age_ms=5 * ONE_MIN_MS,
            allow_remote_fetch=False,
        )
        assert reader.rms_input_quality(SYMBOL, "forager", SPAN)["lookback_minutes"] == 30
        assert reader.rms_input_quality(SYMBOL, "forager", SPAN)["synthetic_15m_minutes"] == 0
        assert reader._shard_paths_cache.get((SYMBOL, "15m")) == {}

        # A separate writer creates the first 15m shard (either indexed via
        # _persist_batch or written raw as an unindexed .npy shard).
        if indexed:
            writer._persist_batch(SYMBOL, coarse_15m, timeframe="15m")
        else:
            day_groups: dict[str, list] = {}
            for row in coarse_15m:
                day_groups.setdefault(writer._date_key(int(row["ts"])), []).append(row)
            for day_key, day_rows in day_groups.items():
                shard_path = writer._shard_path(SYMBOL, day_key, tf="15m")
                os.makedirs(os.path.dirname(shard_path), exist_ok=True)
                np.save(shard_path, np.array(day_rows, dtype=CANDLE_DTYPE))

        fresh = CandlestickManager(
            exchange=None,
            exchange_name="fixture",
            cache_dir=str(tmp_path),
            default_window_candles=60,
        )
        check_end = END + ONE_MIN_MS if advance_cutoff else END
        reader._now_ms_callback = lambda: check_end + ONE_MIN_MS
        fresh._now_ms_callback = lambda: check_end + ONE_MIN_MS
        scopes = {"forager": {SPAN}} if advance_cutoff else {"current": {SPAN}, "forager": {SPAN}}
        read_opts = dict(
            end_ts=check_end,
            forager_max_age_ms=5 * ONE_MIN_MS,
            allow_remote_fetch=False,
        )

        warm_after = await reader.get_rms_emas(SYMBOL, scopes, **read_opts)
        fresh_after = await fresh.get_rms_emas(SYMBOL, scopes, **read_opts)

        assert warm_after["forager"][SPAN] == fresh_after["forager"][SPAN]
        assert warm_after["forager"][SPAN][0] != warm_before["forager"][SPAN][0]
        expected_quality = {
            "exact_1m_minutes": 30,
            "synthetic_15m_minutes": COUNT - 30,
            "synthetic_1h_minutes": 0,
            "bridged_minutes": 0,
            "lookback_minutes": COUNT,
            "ideal_lookback_minutes": COUNT,
        }
        assert reader.rms_input_quality(SYMBOL, "forager", SPAN) == expected_quality
        assert fresh.rms_input_quality(SYMBOL, "forager", SPAN) == expected_quality
        if not advance_cutoff:
            assert warm_after["current"][SPAN] == fresh_after["current"][SPAN]
    finally:
        reader.close()
        writer.close()
        if fresh is not None:
            fresh.close()


@pytest.mark.asyncio
async def test_forager_coarse_fetch_preserves_provisional_current_scope_memo_in_read_required(
    tmp_path,
):
    # Current span=1.0 needs 21 closes and completes on 1m with 1 allowed
    # bridged internal gap minute. Forager span=50.0 needs 1,001 closes and
    # fetches native 15m history during the same read_required call.
    current_span = 1.0
    forager_span = 50.0
    gap_minute = COUNT - 10
    exact = [m for m in range(COUNT - 21, COUNT) if m != gap_minute]
    coarse_15m = _coarse(0, COUNT - 15, 15)

    class CoarseExchange:
        id = "binance"
        timeframes = {"1m": "1m", "15m": "15m", "1h": "1h"}

        def __init__(self):
            self.calls = []

        async def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=None, params=None):
            self.calls.append(timeframe)
            if timeframe == "15m":
                rows = coarse_15m[coarse_15m["ts"] >= int(since)]
                return [
                    [int(r["ts"]), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"]), float(r["bv"])]
                    for r in rows[:limit]
                ]
            return []

    now = END + ONE_MIN_MS + 30_000
    exchange = CoarseExchange()
    cm = CandlestickManager(
        exchange=exchange,
        exchange_name="binance",
        cache_dir=str(tmp_path),
        default_window_candles=60,
        provisional_internal_gap_tolerance_minutes=5,
    )
    cm._now_ms_callback = lambda: now
    cm._persist_batch(SYMBOL, _one_minute(exact), timeframe="1m", last_refresh_ms=now)
    bot = SimpleNamespace(
        cm=cm,
        get_exchange_time=lambda: now,
        is_pside_enabled=lambda side: side in ("long", "short"),
        is_forager_mode=lambda side=None: side == "short",
        is_approved=lambda side, sym: True,
        positions={SYMBOL: {"long": {"size": 1.0}}},
        PB_modes={"long": {SYMBOL: "normal"}, "short": {SYMBOL: "normal"}},
        get_max_n_positions=lambda side: 1,
        get_current_n_positions=lambda side: 0,
        bot_value=lambda side, key: (
            {"rms_directionality": 1.0 if side == "short" else 0.0}
            if key == "forager_score_weights"
            else (current_span if side == "long" else forager_span)
        ),
        bp=lambda side, key, sym: (
            {"adverse_directionality": 10.0 if side == "long" else 0.0}
            if key == "entry_cooldown_weights_minutes"
            else (60.0 if key == "entry_cooldown_max_duration_minutes" else 0.0)
        ),
    )
    try:
        current, ranking, missing = await read_required(
            bot,
            [SYMBOL],
            cache_only_symbols=set(),
            forager_age_by_symbol={SYMBOL: 5 * ONE_MIN_MS},
        )
        assert "15m" in exchange.calls
        assert current_span in current[SYMBOL]
        assert forager_span in ranking[SYMBOL]
        assert missing == {}
        assert cm.rms_unverified_gap_minutes(SYMBOL, "current", current_span) == 1
        assert cm.cached_rms_ema(SYMBOL, "current", current_span)[0] == current[SYMBOL][current_span]

        # A subsequent background 15m write must also preserve the complete
        # provisional 1m memo while invalidating the coarse-dependent forager memo.
        updated_15m = coarse_15m.copy()
        updated_15m["c"][0] *= 1.05
        cm._persist_batch(SYMBOL, updated_15m, timeframe="15m")
        cm._invalidate_ema_cache(SYMBOL, timeframe="15m", changed_from_ts=int(updated_15m["ts"][0]))
        assert cm.cached_rms_ema(SYMBOL, "current", current_span) is not None
        assert cm.cached_rms_ema(SYMBOL, "forager", forager_span) is None
    finally:
        cm.close()


@pytest.mark.asyncio
async def test_rms_coarse_respects_single_page_budget_and_defers_to_required_1m_work(
    tmp_path, monkeypatch
):
    import passivbot as pb
    from config.schema import get_expanded_config_prototype

    # 1. One rms_coarse job on a 1-token budget must issue at most ONE native
    #    fetch_ohlcv page even when the 2,000-minute span needs multiple 15m pages.
    long_span = 2000.0
    long_count = CandlestickManager.rms_history_candle_count(long_span)  # 40,001
    long_end = BASE + (long_count - 1) * ONE_MIN_MS
    now = long_end + ONE_MIN_MS
    exact = range(long_count - 5000, long_count)
    coarse_15m = _coarse(0, long_count - 15, 15)

    class SinglePageTestExchange:
        id = "hyperliquid"
        timeframes = {"1m": "1m", "15m": "15m", "1h": "1h"}

        def __init__(self):
            self.calls = []

        async def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=None, params=None):
            self.calls.append((symbol, timeframe, int(since), int(limit or 0)))
            if timeframe == "15m":
                rows = coarse_15m[coarse_15m["ts"] >= int(since)]
                return [
                    [int(r["ts"]), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"]), float(r["bv"])]
                    for r in rows[: min(int(limit or 1000), 1000)]
                ]
            return []

    def make_bot(exchange, symbols, span, cache_dir):
        bot = pb.Passivbot.__new__(pb.Passivbot)
        bot.config = get_expanded_config_prototype()
        bot.config["live"]["candles"].update(
            max_ohlcv_fetches_per_minute=1, max_forager_candle_refresh_seconds=0
        )
        bot.config["bot"]["long"]["forager"]["score_weights"]["rms_directionality"] = 1.0
        bot.cm = CandlestickManager(
            exchange=exchange,
            exchange_name="hyperliquid",
            cache_dir=str(cache_dir),
            default_window_candles=6,
        )
        bot.cm._now_ms_callback = lambda: now
        bot.stop_signal_received = bot._shutdown_in_progress = False
        bot.approved_coins_minus_ignored_coins = {"long": set(symbols), "short": set()}
        bot.positions = bot.open_orders = {}
        bot.is_forager_mode = lambda side=None: side in (None, "long")
        bot.is_pside_enabled = lambda side: side == "long"
        bot.is_approved = lambda side, coin: side == "long" and coin in symbols
        bot.get_max_n_positions = lambda side: 1
        bot.get_current_n_positions = lambda side: 0
        bot.get_exchange_time = lambda: now
        bot.bot_value = lambda side, key: (
            {"rms_directionality": 1.0} if key == "forager_score_weights" else span
        )
        bot.bp = lambda side, key, coin: (
            {"adverse_directionality": 0.0}
            if key == "entry_cooldown_weights_minutes"
            else 0.0
        )
        bot._get_fetch_delay_seconds = lambda: 0.0
        bot._forager_target_staleness_ms = lambda surface_count, max_calls: 0
        bot._forager_refresh_budget = lambda *a, **k: 1
        return bot

    monkeypatch.setattr(pb, "utc_ms", lambda: now)
    monkeypatch.setattr(pb, "compute_live_warmup_windows", lambda *a, **k: ({SYMBOL: 6}, {}, {}))
    ex1 = SinglePageTestExchange()
    bot1 = make_bot(ex1, [SYMBOL], long_span, tmp_path / "single_page")
    try:
        bot1.cm._persist_batch(SYMBOL, _one_minute(exact), timeframe="1m", last_refresh_ms=now)
        await bot1._refresh_forager_candidate_candles()
        assert len(ex1.calls) == 1
        assert ex1.calls[0][:2] == (SYMBOL, "15m")
    finally:
        bot1.cm.close()

    # 2. Cold start with 3 warm candidates (wanting 15m supplements) and a 4th
    #    candidate lacking 1m data on a 1-token budget: required 1m tail of the
    #    4th candidate must run before any optional 15m supplement.
    symbols = ["AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT", "DDD/USDT:USDT"]
    monkeypatch.setattr(
        pb, "compute_live_warmup_windows", lambda *a, **k: ({s: 6 for s in symbols}, {}, {})
    )
    ex2 = SinglePageTestExchange()
    bot2 = make_bot(ex2, symbols, 300.0, tmp_path / "cold_start_priority")
    try:
        warm_rows = _one_minute(range(long_count - 5000, long_count))
        for sym in symbols[:3]:
            bot2.cm._persist_batch(sym, warm_rows, timeframe="1m", last_refresh_ms=now)
        await bot2._refresh_forager_candidate_candles()
        assert ex2.calls
        assert ex2.calls[0][:2] == ("DDD/USDT:USDT", "1m")
        assert all(tf != "15m" for _, tf, _, _ in ex2.calls)
    finally:
        bot2.cm.close()

    # 3. Steady state after startup readiness: a stale required 1m refresh with
    #    a nonzero prior attempt timestamp must still beat an unattempted
    #    optional rms_coarse supplement.
    monkeypatch.setattr(
        pb, "compute_live_warmup_windows", lambda *a, **k: ({SYMBOL: 6}, {}, {})
    )
    ex3 = SinglePageTestExchange()
    bot3 = make_bot(ex3, [SYMBOL], 300.0, tmp_path / "steady_priority")
    try:
        stale_1m = _one_minute(range(long_count - 5000, long_count - 10))
        bot3.cm._persist_batch(
            SYMBOL, stale_1m, timeframe="1m", last_refresh_ms=now - 10 * ONE_MIN_MS
        )
        bot3._forager_startup_ready_sides = {"long"}
        bot3._forager_surface_attempt_ms = {(SYMBOL, "1m"): now - 10 * ONE_MIN_MS}
        await bot3._refresh_forager_candidate_candles()
        assert ex3.calls
        assert ex3.calls[0][:2] == (SYMBOL, "1m")
        assert all(tf != "15m" for _, tf, _, _ in ex3.calls)
    finally:
        bot3.cm.close()


def test_held_entry_availability_real_rust_side_attribution_and_close_gating():
    import passivbot_rust as pbr
    from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

    names = {0: "AAA/USDT:USDT"}
    adverse_bp = {
        "risk_entry_cooldown_minutes": 0.0,
        "entry_cooldown_min_duration_minutes": 0.0,
        "entry_cooldown_max_duration_minutes": 60.0,
        "entry_cooldown_weights_minutes": {
            "exposure_ratio": 0.0,
            "adverse_directionality": 10.0,
        },
        "rms_directionality_ema_span_minutes": 50.0,
    }

    # (a) Held long with close-only EMA failure and NO adverse RMS cooldown on
    #     long must stay quiet even when the short side has a missing current
    #     RMS span in symbol["rms_directionality_unavailable"]["current"].
    events_a = []
    bot_a = SimpleNamespace(
        _emit_live_event=lambda event_type, **kwargs: events_a.append(
            LiveEvent(event_type, **kwargs)
        )
    )
    close_bp = {"close_log_range_1m_slope": 0.5}
    sym_a = make_symbol(
        0,
        bid=100.0,
        ask=100.0,
        long_pos_size=1.0,
        long_pos_price=100.0,
        long_mode="normal",
        long_bp=close_bp,
        short_bp=adverse_bp,
    )
    sym_a["allow_missing_strategy_inputs"] = True
    sym_a["emas"]["m1"]["log_range"] = []
    sym_a["rms_directionality_unavailable"] = {"current": [50.0], "forager": []}
    inp_a = make_input(
        balance=1000.0,
        global_bp=bot_params_pair(long_overrides=close_bp, short_overrides=adverse_bp),
        symbols=[sym_a],
    )
    out_a = compute(pbr, inp_a)
    assert any(
        w.get("strategy_input_unavailable")
        == {"symbol_idx": 0, "pside": "long", "scope": "strategy_orders"}
        for w in out_a["diagnostics"]["warnings"]
    )
    assert any(
        r["pside"] == "long" and r["status"] == "close_unavailable" and r["entries_suppressed"]
        for r in out_a["diagnostics"]["close_availability"]
    )
    assert held_entry_availability.observe(bot_a, out_a, inp_a, names, now=0.0) == frozenset()
    assert events_a == []

    # (b) Real-Rust transition: held long has both missing long RMS span (50.0)
    #     and close-branch unavailability (entries_suppressed=True). Clearing
    #     RMS while native close gating STILL suppresses entries (and 0 entry
    #     orders exist) must NOT emit status="resumed"; it emits cleared with
    #     transition="close_suppressed".
    events_b = []
    bot_b = SimpleNamespace(
        _emit_live_event=lambda event_type, **kwargs: events_b.append(
            LiveEvent(event_type, **kwargs)
        )
    )
    long_both_bp = {**close_bp, **adverse_bp}
    sym_b1 = make_symbol(
        0,
        bid=100.0,
        ask=100.0,
        long_pos_size=1.0,
        long_pos_price=100.0,
        long_mode="normal",
        long_bp=long_both_bp,
    )
    sym_b1["allow_missing_strategy_inputs"] = True
    sym_b1["emas"]["m1"]["log_range"] = []
    sym_b1["rms_directionality_unavailable"] = {"current": [50.0], "forager": []}
    inp_b1 = make_input(
        balance=1000.0,
        global_bp=bot_params_pair(long_overrides=long_both_bp),
        symbols=[sym_b1],
    )
    out_b1 = compute(pbr, inp_b1)
    assert not any(
        o["pside"] == "long" and o["order_type"].startswith("entry_") for o in out_b1["orders"]
    )
    assert held_entry_availability.observe(bot_b, out_b1, inp_b1, names, now=0.0) == {
        ("AAA/USDT:USDT", "long")
    }
    assert events_b[-1].data["status"] == "suppressed"
    assert events_b[-1].data["rms_current_unavailable_spans"] == [50.0]

    # Plan 2: restore long RMS directionality, keep close EMA missing.
    sym_b2 = make_symbol(
        0,
        bid=100.0,
        ask=100.0,
        long_pos_size=1.0,
        long_pos_price=100.0,
        long_mode="normal",
        long_bp=long_both_bp,
    )
    sym_b2["allow_missing_strategy_inputs"] = True
    sym_b2["emas"]["m1"]["log_range"] = []
    sym_b2["emas"]["m1"]["signed_rms_directionality"] = [[50.0, 0.25]]
    sym_b2["rms_directionality_unavailable"] = {"current": [], "forager": []}
    inp_b2 = make_input(
        balance=1000.0,
        global_bp=bot_params_pair(long_overrides=long_both_bp),
        symbols=[sym_b2],
    )
    out_b2 = compute(pbr, inp_b2)
    assert any(
        r["pside"] == "long" and r["status"] == "close_unavailable" and r["entries_suppressed"]
        for r in out_b2["diagnostics"]["close_availability"]
    )
    assert not any(
        o["pside"] == "long" and o["order_type"].startswith("entry_") for o in out_b2["orders"]
    )
    assert held_entry_availability.observe(bot_b, out_b2, inp_b2, names, now=60.0) == frozenset()
    assert [(e.level, e.data["status"], e.data["transition"]) for e in events_b] == [
        ("warning", "suppressed", "entered"),
        ("info", "cleared", "close_suppressed"),
    ]
    assert "close availability still suppresses entries" in format_held_entry_availability_console(
        events_b[-1].symbol, events_b[-1].pside, events_b[-1].data
    )


@pytest.mark.asyncio
async def test_rms_coarse_wall_time_cap_isolation_and_15m_spacing(tmp_path, monkeypatch):
    import asyncio
    import passivbot as pb
    from config.schema import get_expanded_config_prototype

    long_span = 2000.0
    long_count = CandlestickManager.rms_history_candle_count(long_span)  # 40,001
    long_end = BASE + (long_count - 1) * ONE_MIN_MS
    clock = [long_end + ONE_MIN_MS]
    exact = range(long_count - 5000, long_count)
    coarse_15m = _coarse(0, long_count - 15, 15)

    class TwoSurfaceExchange:
        id = "hyperliquid"
        timeframes = {"1m": "1m", "15m": "15m", "1h": "1h"}

        def __init__(self):
            self.calls = []

        async def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=None, params=None):
            self.calls.append((symbol, timeframe, int(since), int(limit or 0)))
            if timeframe == "15m":
                rows = coarse_15m[coarse_15m["ts"] >= int(since)]
                return [
                    [int(r["ts"]), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"]), float(r["bv"])]
                    for r in rows[: min(int(limit or 1000), 1000)]
                ]
            rows = _one_minute(range(long_count - 20, long_count))
            return [
                [int(r["ts"]), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"]), float(r["bv"])]
                for r in rows
            ]

    sym_req = "AAA/USDT:USDT"
    sym_opt = "BBB/USDT:USDT"
    symbols = [sym_req, sym_opt]
    monkeypatch.setattr(pb, "utc_ms", lambda: clock[0])
    monkeypatch.setattr(
        pb, "compute_live_warmup_windows", lambda *a, **k: ({s: 6 for s in symbols}, {}, {})
    )

    ex = TwoSurfaceExchange()
    bot = pb.Passivbot.__new__(pb.Passivbot)
    bot.config = get_expanded_config_prototype()
    bot.config["live"]["candles"].update(
        max_ohlcv_fetches_per_minute=8, max_forager_candle_refresh_seconds=10
    )
    bot.config["bot"]["long"]["forager"]["score_weights"]["rms_directionality"] = 1.0
    bot.config["bot"]["short"]["forager"]["score_weights"]["rms_directionality"] = 0.0
    bot.cm = CandlestickManager(
        exchange=ex,
        exchange_name="hyperliquid",
        cache_dir=str(tmp_path / "wall_time"),
        default_window_candles=6,
    )
    bot.cm._now_ms_callback = lambda: clock[0]
    bot.stop_signal_received = bot._shutdown_in_progress = False
    bot.approved_coins_minus_ignored_coins = {"long": {sym_opt}, "short": {sym_req}}
    bot.positions = bot.open_orders = {}
    bot.is_forager_mode = lambda side=None: side in (None, "long", "short")
    bot.is_pside_enabled = lambda side: side in ("long", "short")
    bot.is_approved = lambda side, coin: (
        (side == "long" and coin == sym_opt) or (side == "short" and coin == sym_req)
    )
    bot.get_max_n_positions = lambda side: 1
    bot.get_current_n_positions = lambda side: 0
    bot.get_exchange_time = lambda: clock[0]
    bot.bot_value = lambda side, key: (
        {"rms_directionality": 1.0 if side == "long" else 0.0}
        if key == "forager_score_weights"
        else long_span
    )
    bot.bp = lambda side, key, coin: (
        {"adverse_directionality": 0.0}
        if key == "entry_cooldown_weights_minutes"
        else 0.0
    )
    bot._get_fetch_delay_seconds = lambda: 0.0
    bot._forager_target_staleness_ms = lambda surface_count, max_calls: 5 * ONE_MIN_MS
    bot._forager_startup_ready_sides = {"long", "short"}

    tokens_left = [2]

    def fake_budget(max_calls, *, max_cycle_budget, initial_tokens=None, consume=True):
        grant = min(tokens_left[0], int(max_cycle_budget))
        if consume:
            tokens_left[0] -= grant
        return grant

    bot._forager_refresh_budget = fake_budget

    events = []
    timeouts = []
    real_wait = asyncio.wait
    real_plan = bot.cm.plan_rms_coarse_supplement
    real_get_candles = bot.cm.get_candles

    async def tracked_wait(fs, *, timeout=None, **kwargs):
        timeouts.append(timeout)
        return await real_wait(fs, timeout=timeout, **kwargs)

    async def tracked_get_candles(sym, *args, **kwargs):
        events.append(("required_fetch", sym, kwargs.get("timeframe")))
        return await real_get_candles(sym, *args, **kwargs)

    def tracked_plan(sym, span, *, now_ms=None):
        events.append(("optional_plan", sym))
        return real_plan(sym, span, now_ms=now_ms)

    monkeypatch.setattr(pb.asyncio, "wait", tracked_wait)
    monkeypatch.setattr(bot.cm, "get_candles", tracked_get_candles)
    monkeypatch.setattr(bot.cm, "plan_rms_coarse_supplement", tracked_plan)

    try:
        # sym_req is stale on required 1m; sym_opt is fresh on 1m and needs 15m coarse history.
        bot.cm._persist_batch(
            sym_req,
            _one_minute(range(long_count - 5000, long_count - 10)),
            timeframe="1m",
            last_refresh_ms=clock[0] - 10 * ONE_MIN_MS,
        )
        bot.cm._persist_batch(
            sym_opt,
            _one_minute(exact),
            timeframe="1m",
            last_refresh_ms=clock[0],
        )
        await bot._refresh_forager_candidate_candles()

        # Required 1m ran BEFORE optional coarse planning and received the full 10s slice.
        assert events[0] == ("required_fetch", sym_req, "1m")
        assert any(ev[0] == "optional_plan" for ev in events[1:])
        assert timeouts[0] == pytest.approx(10.0)
        assert [(s, tf) for s, tf, _, _ in ex.calls] == [(sym_req, "1m"), (sym_opt, "15m")]

        # 15-minute spacing applies to successful full background 15m pages too:
        # 1 minute later, sym_opt must NOT plan a second 15m page (falls through
        # to 1h); after 1h is also attempted, nothing is planned until 15 minutes pass.
        clock[0] += ONE_MIN_MS
        plan_1m = real_plan(sym_opt, long_span, now_ms=clock[0])
        assert plan_1m is not None and plan_1m[0] == "1h"
        await bot.cm.supplement_rms_coarse_history(sym_opt, *plan_1m)
        assert real_plan(sym_opt, long_span, now_ms=clock[0]) is None
        clock[0] += 14 * ONE_MIN_MS
        plan_15m = real_plan(sym_opt, long_span, now_ms=clock[0])
        assert plan_15m is not None and plan_15m[0] == "15m"
    finally:
        bot.cm.close()

    # When optional planning consumes the remaining wall-time cap, a due required
    # 1m fetch must still have completed first (never blocked by optional scanning).
    ex2 = TwoSurfaceExchange()
    clock2 = [long_end + ONE_MIN_MS]
    monkeypatch.setattr(pb, "utc_ms", lambda: clock2[0])
    bot2 = pb.Passivbot.__new__(pb.Passivbot)
    bot2.config = get_expanded_config_prototype()
    bot2.config["live"]["candles"].update(
        max_ohlcv_fetches_per_minute=8, max_forager_candle_refresh_seconds=10
    )
    bot2.config["bot"]["long"]["forager"]["score_weights"]["rms_directionality"] = 1.0
    bot2.config["bot"]["short"]["forager"]["score_weights"]["rms_directionality"] = 0.0
    bot2.cm = CandlestickManager(
        exchange=ex2,
        exchange_name="hyperliquid",
        cache_dir=str(tmp_path / "wall_time_exhaust"),
        default_window_candles=6,
    )
    bot2.cm._now_ms_callback = lambda: clock2[0]
    bot2.stop_signal_received = bot2._shutdown_in_progress = False
    bot2.approved_coins_minus_ignored_coins = {"long": {sym_opt}, "short": {sym_req}}
    bot2.positions = bot2.open_orders = {}
    bot2.is_forager_mode = lambda side=None: side in (None, "long", "short")
    bot2.is_pside_enabled = lambda side: side in ("long", "short")
    bot2.is_approved = lambda side, coin: (
        (side == "long" and coin == sym_opt) or (side == "short" and coin == sym_req)
    )
    bot2.get_max_n_positions = lambda side: 1
    bot2.get_current_n_positions = lambda side: 0
    bot2.get_exchange_time = lambda: clock2[0]
    bot2.bot_value = lambda side, key: (
        {"rms_directionality": 1.0 if side == "long" else 0.0}
        if key == "forager_score_weights"
        else long_span
    )
    bot2.bp = lambda side, key, coin: (
        {"adverse_directionality": 0.0}
        if key == "entry_cooldown_weights_minutes"
        else 0.0
    )
    bot2._get_fetch_delay_seconds = lambda: 0.0
    bot2._forager_target_staleness_ms = lambda surface_count, max_calls: 5 * ONE_MIN_MS
    bot2._forager_startup_ready_sides = {"long", "short"}
    tokens2 = [2]

    def fake_budget2(max_calls, *, max_cycle_budget, initial_tokens=None, consume=True):
        grant = min(tokens2[0], int(max_cycle_budget))
        if consume:
            tokens2[0] -= grant
        return grant

    bot2._forager_refresh_budget = fake_budget2
    real_plan2 = bot2.cm.plan_rms_coarse_supplement

    def slow_plan(sym, span, *, now_ms=None):
        clock2[0] += 11_000  # Exceeds the 10s wall-time cap during optional scan.
        return real_plan2(sym, span, now_ms=now_ms)

    monkeypatch.setattr(bot2.cm, "plan_rms_coarse_supplement", slow_plan)
    try:
        bot2.cm._persist_batch(
            sym_req,
            _one_minute(range(long_count - 5000, long_count - 10)),
            timeframe="1m",
            last_refresh_ms=clock2[0] - 10 * ONE_MIN_MS,
        )
        bot2.cm._persist_batch(
            sym_opt,
            _one_minute(exact),
            timeframe="1m",
            last_refresh_ms=clock2[0],
        )
        await bot2._refresh_forager_candidate_candles()
        assert [(s, tf) for s, tf, _, _ in ex2.calls] == [(sym_req, "1m")]
    finally:
        bot2.cm.close()

    # 3. Foreground 15m attempt recorded 500ms into the required phase must NOT
    #    be erased by optional planning or bypassed by a pre-planned coarse page.
    ex3 = TwoSurfaceExchange()
    clock3 = [long_end + ONE_MIN_MS]
    monkeypatch.setattr(pb, "utc_ms", lambda: clock3[0])
    bot3 = pb.Passivbot.__new__(pb.Passivbot)
    bot3.config = get_expanded_config_prototype()
    bot3.config["live"]["candles"].update(
        max_ohlcv_fetches_per_minute=8, max_forager_candle_refresh_seconds=10
    )
    bot3.config["bot"]["long"]["forager"]["score_weights"]["rms_directionality"] = 1.0
    bot3.config["bot"]["short"]["forager"]["score_weights"]["rms_directionality"] = 0.0
    bot3.cm = CandlestickManager(
        exchange=ex3,
        exchange_name="hyperliquid",
        cache_dir=str(tmp_path / "fg_cooldown_race"),
        default_window_candles=6,
    )
    bot3.cm._now_ms_callback = lambda: clock3[0]
    bot3.stop_signal_received = bot3._shutdown_in_progress = False
    bot3.approved_coins_minus_ignored_coins = {"long": {sym_opt}, "short": {sym_req}}
    bot3.positions = bot3.open_orders = {}
    bot3.is_forager_mode = lambda side=None: side in (None, "long", "short")
    bot3.is_pside_enabled = lambda side: side in ("long", "short")
    bot3.is_approved = lambda side, coin: (
        (side == "long" and coin == sym_opt) or (side == "short" and coin == sym_req)
    )
    bot3.get_max_n_positions = lambda side: 1
    bot3.get_current_n_positions = lambda side: 0
    bot3.get_exchange_time = lambda: clock3[0]
    bot3.bot_value = lambda side, key: (
        {"rms_directionality": 1.0 if side == "long" else 0.0}
        if key == "forager_score_weights"
        else long_span
    )
    bot3.bp = lambda side, key, coin: (
        {"adverse_directionality": 0.0}
        if key == "entry_cooldown_weights_minutes"
        else 0.0
    )
    bot3._get_fetch_delay_seconds = lambda: 0.0
    bot3._forager_target_staleness_ms = lambda surface_count, max_calls: 5 * ONE_MIN_MS
    bot3._forager_startup_ready_sides = {"long", "short"}
    tokens3 = [2]

    def fake_budget3(max_calls, *, max_cycle_budget, initial_tokens=None, consume=True):
        grant = min(tokens3[0], int(max_cycle_budget))
        if consume:
            tokens3[0] -= grant
        return grant

    bot3._forager_refresh_budget = fake_budget3
    real_get_candles3 = bot3.cm.get_candles

    async def get_candles_with_fg_race(sym, *args, **kwargs):
        res = await real_get_candles3(sym, *args, **kwargs)
        if sym == sym_req and kwargs.get("timeframe") == "1m":
            clock3[0] += 500
            bot3.cm._record_rms_supplement_attempt(sym_opt, "15m", clock3[0])
        return res

    monkeypatch.setattr(bot3.cm, "get_candles", get_candles_with_fg_race)
    try:
        bot3.cm._persist_batch(
            sym_req,
            _one_minute(range(long_count - 5000, long_count - 10)),
            timeframe="1m",
            last_refresh_ms=clock3[0] - 10 * ONE_MIN_MS,
        )
        bot3.cm._persist_batch(
            sym_opt,
            _one_minute(exact),
            timeframe="1m",
            last_refresh_ms=clock3[0],
        )
        # Pre-plan a 15m page BEFORE the foreground attempt starts.
        preplanned = bot3.cm.plan_rms_coarse_supplement(sym_opt, long_span, now_ms=clock3[0])
        assert preplanned is not None and preplanned[0] == "15m"

        # Cycle runs required 1m (during which a foreground 15m attempt lands at +500ms);
        # optional scan must NOT erase that attempt or issue a 15m request.
        await bot3._refresh_forager_candidate_candles()
        assert all(
            not (s == sym_opt and tf == "15m") for s, tf, _, _ in ex3.calls
        )

        # Dispatching the already-planned 15m page after the cooldown started must
        # recheck under the fetch lock, skip network I/O completely, and preserve
        # any foreground failure tag until a real fetch succeeds.
        bot3.cm._rms_supplement_failures = {sym_opt: {"15m": "NetworkError"}}
        calls_before = len(ex3.calls)
        assert await bot3.cm.supplement_rms_coarse_history(sym_opt, *preplanned) == 0
        assert len(ex3.calls) == calls_before
        assert bot3.cm.rms_supplement_failures(sym_opt) == {"15m": "NetworkError"}
    finally:
        bot3.cm.close()


# ---------------------------------------------------------------------------
# Minute-rollover grace & degraded-input churn regressions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("elapsed_ms", [0, 5_000, 14_000, rms_directionality.CURRENT_ROLLOVER_GRACE_MS - 1])
async def test_current_rms_rollover_grace_keeps_previous_closed_minute_without_held_entry_flap(
    tmp_path, elapsed_ms
):
    import passivbot_rust as pbr
    from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

    # Complete exact 1m history ends at END (the immediately preceding closed minute),
    # while the newly closed minute END + ONE_MIN_MS is still in flight at :00..:19.
    manager = _manager(tmp_path, exact_minutes=range(COUNT))
    rollover_end = END + ONE_MIN_MS
    now = rollover_end + ONE_MIN_MS + elapsed_ms
    manager._now_ms_callback = lambda: now
    bot, pipeline, sink = _bot(manager, clock=lambda: now)
    try:
        current, ranking, missing = await read_required(
            bot, [SYMBOL], {SYMBOL}, {SYMBOL: 0}
        )
        assert pipeline.flush()

        # Current scope remains available using END with full exact lookback (no
        # spurious degradation to COUNT-1), while Forager with max_age_ms=0 stays strict.
        expected = pbr.calc_signed_rms_directionality(
            _one_minute(range(COUNT))["c"].tolist(), SPAN
        )
        assert current == {SYMBOL: {SPAN: expected}}
        assert ranking == {SYMBOL: {}}
        assert missing == {SYMBOL: {"current": [], "forager": [SPAN]}}
        assert manager.rms_input_quality(SYMBOL, "current", SPAN) is None
        assert not _degraded_events(sink)

        # Feed into real Rust orchestrator + held_entry_availability: held side
        # keeps its entries with zero suppression flap.
        adverse_bp = {
            "risk_entry_cooldown_minutes": 0.0,
            "entry_cooldown_min_duration_minutes": 0.0,
            "entry_cooldown_max_duration_minutes": 60.0,
            "entry_cooldown_weights_minutes": {
                "exposure_ratio": 0.0,
                "adverse_directionality": 10.0,
            },
            "rms_directionality_ema_span_minutes": SPAN,
        }
        sym = make_symbol(
            0,
            bid=100.0,
            ask=100.0,
            long_pos_size=1.0,
            long_pos_price=100.0,
            long_mode="normal",
            long_bp=adverse_bp,
        )
        sym["allow_missing_strategy_inputs"] = True
        sym["emas"]["m1"]["signed_rms_directionality"] = sorted(current[SYMBOL].items())
        sym["rms_directionality_unavailable"] = missing.get(SYMBOL, {})
        inp = make_input(
            balance=1000.0,
            global_bp=bot_params_pair(long_overrides=adverse_bp),
            symbols=[sym],
        )
        out = compute(pbr, inp)
        held_events = []
        observer = SimpleNamespace(
            _emit_live_event=lambda event_type, **kwargs: held_events.append(
                LiveEvent(event_type, **kwargs)
            )
        )
        assert held_entry_availability.observe(observer, out, inp, {0: SYMBOL}, now=0.0) == frozenset()
        assert held_events == []

        # As soon as the newly closed candle arrives during grace, cache-only
        # reads invalidate the grace memo and immediately upgrade to rollover_end.
        late = _one_minute([COUNT]).copy()
        late["c"] *= 0.92
        late["l"] = np.minimum(late["l"], late["c"])
        manager._persist_batch(SYMBOL, late, timeframe="1m")
        upgraded_current, upgraded_ranking, upgraded_missing = await read_required(
            bot, [SYMBOL], {SYMBOL}, {SYMBOL: 0}
        )
        assert pipeline.flush()
        assert upgraded_missing == {}
        assert upgraded_current == upgraded_ranking
        assert upgraded_current[SYMBOL][SPAN] != expected
        assert manager.cached_rms_ema(SYMBOL, "current", SPAN)[1] == rollover_end
    finally:
        pipeline.close()
        manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["past_grace_boundary", "past_grace_35s", "older_than_one_minute", "grace_expires_mid_read", "straddle_two_minutes_stale"],
)
async def test_current_rms_rollover_grace_fails_closed_after_expiry_or_stale_cache(tmp_path, case):
    manager = _manager(tmp_path, exact_minutes=range(COUNT))
    rollover_end = END + ONE_MIN_MS
    if case == "past_grace_boundary":
        # Seed a rollover-grace memo at :05 first to verify expiry never reuses it.
        now_seed = rollover_end + ONE_MIN_MS + 5_000
        manager._now_ms_callback = lambda: now_seed
        bot_seed, pipe_seed, _ = _bot(manager, clock=lambda: now_seed)
        try:
            cur_seed, _, _ = await read_required(bot_seed, [SYMBOL], {SYMBOL}, {SYMBOL: 0})
            assert pipe_seed.flush()
            assert SPAN in cur_seed[SYMBOL]
        finally:
            pipe_seed.close()
        ticks = [
            rollover_end + ONE_MIN_MS + rms_directionality.CURRENT_ROLLOVER_GRACE_MS,
            rollover_end + ONE_MIN_MS + rms_directionality.CURRENT_ROLLOVER_GRACE_MS,
        ]
    elif case == "past_grace_35s":
        ticks = [rollover_end + ONE_MIN_MS + 35_000, rollover_end + ONE_MIN_MS + 35_000]
    elif case == "older_than_one_minute":
        # Within grace (:05), but cache ends at end - 2 * ONE_MIN_MS.
        two_min_later = END + 2 * ONE_MIN_MS
        ticks = [two_min_later + ONE_MIN_MS + 5_000, two_min_later + ONE_MIN_MS + 5_000]
    elif case == "grace_expires_mid_read":
        # Starts within grace (:19), finishes past grace (:21).
        ticks = [
            rollover_end + ONE_MIN_MS + rms_directionality.CURRENT_ROLLOVER_GRACE_MS - 1_000,
            rollover_end + ONE_MIN_MS + rms_directionality.CURRENT_ROLLOVER_GRACE_MS + 1_000,
        ]
    else:
        # Starts within grace (:05) using END (rollover_end - 1m), finishes in the
        # next minute so END is now 2 minutes behind final_end -> must fail closed.
        ticks = [
            rollover_end + ONE_MIN_MS + 5_000,
            rollover_end + 2 * ONE_MIN_MS + 5_000,
        ]

    manager._now_ms_callback = lambda: ticks[0]
    clock = iter(ticks)
    bot, pipeline, _ = _bot(manager, clock=lambda: next(clock))
    try:
        current, _, missing = await read_required(bot, [SYMBOL], {SYMBOL}, {SYMBOL: 0})
        assert pipeline.flush()
        assert current == {SYMBOL: {}}
        assert missing[SYMBOL]["current"] == [SPAN]
    finally:
        pipeline.close()
        manager.close()


@pytest.mark.asyncio
async def test_no_degraded_input_churn_across_minute_rollover_with_in_flight_candle(
    tmp_path, monkeypatch
):
    mono = [100.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: mono[0])

    # Short/supplemented degraded history ending at END (minute COUNT - 1).
    exact = range(COUNT - 300, COUNT)
    manager = _manager(tmp_path, exact_minutes=exact, coarse=[(0, COUNT - 15, 15)])
    rollover_end = END + ONE_MIN_MS
    now = [END + ONE_MIN_MS + 55_000]  # :55 of previous minute -> end = END
    manager._now_ms_callback = lambda: now[0]
    bot, pipeline, sink = _bot(manager, clock=lambda: now[0])
    try:
        # 1. Before minute boundary (:55): initial degraded warning emitted once.
        cur1, rank1, miss1 = await read_required(
            bot, [SYMBOL], {SYMBOL}, {SYMBOL: 5 * ONE_MIN_MS}
        )
        assert pipeline.flush()
        assert not miss1 and SPAN in cur1[SYMBOL] and SPAN in rank1[SYMBOL]
        assert len(_degraded_events(sink)) == 1
        assert _degraded_events(sink)[0].data["transition"] == "entered"

        # 2. Cross minute boundary (:05, :12): newly closed candle still in flight.
        #    Rollover grace keeps current scope available with identical kinds ->
        #    zero clear/unavailable/re-enter churn.
        for offset_s in (5, 12):
            now[0] = rollover_end + ONE_MIN_MS + offset_s * 1_000
            mono[0] += 7.0
            cur_g, rank_g, miss_g = await read_required(
                bot, [SYMBOL], {SYMBOL}, {SYMBOL: 5 * ONE_MIN_MS}
            )
            assert pipeline.flush()
            assert not miss_g and SPAN in cur_g[SYMBOL] and SPAN in rank_g[SYMBOL]
        assert len(_degraded_events(sink)) == 1

        # 3. Newly closed candle arrives at :14: still degraded with identical kinds ->
        #    still zero extra degraded-input events.
        manager._persist_batch(SYMBOL, _one_minute([COUNT]), timeframe="1m")
        now[0] = rollover_end + ONE_MIN_MS + 14_000
        mono[0] += 2.0
        cur_after, rank_after, miss_after = await read_required(
            bot, [SYMBOL], {SYMBOL}, {SYMBOL: 5 * ONE_MIN_MS}
        )
        assert pipeline.flush()
        assert not miss_after and SPAN in cur_after[SYMBOL] and SPAN in rank_after[SYMBOL]
        assert manager.cached_rms_ema(SYMBOL, "current", SPAN)[1] == rollover_end
        assert len(_degraded_events(sink)) == 1
    finally:
        pipeline.close()
        manager.close()


def test_degraded_inputs_debounce_transient_unavailable_while_preserving_genuine_transitions(
    monkeypatch,
):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    short_q = {
        "exact_1m_minutes": 60, "synthetic_15m_minutes": 0, "synthetic_1h_minutes": 0,
        "bridged_minutes": 0, "lookback_minutes": 60, "ideal_lookback_minutes": COUNT,
    }
    coarse_q = {
        "exact_1m_minutes": 60, "synthetic_15m_minutes": COUNT - 60, "synthetic_1h_minutes": 0,
        "bridged_minutes": 0, "lookback_minutes": COUNT, "ideal_lookback_minutes": COUNT,
    }
    cur_key = (SYMBOL, "current", SPAN)
    fgr_key = (SYMBOL, "forager", SPAN)
    dropped_key = ("ETH/USDT:USDT", "forager", SPAN)

    # Initial entry with both scopes degraded.
    rms_directionality._record_degraded_inputs(bot, {cur_key: short_q, fgr_key: short_q}, {})
    assert len(events) == 1 and events[0]["data"]["transition"] == "entered"

    # Transient unavailability of cur_key (10s and 25s < debounce) followed by return
    # with identical kinds produces zero clear/re-enter churn.
    clock[0] = 10.0
    rms_directionality._record_degraded_inputs(
        bot, {fgr_key: short_q}, {}, unavailable={cur_key}
    )
    clock[0] = 35.0  # 25s elapsed since first unavailable (< 30s debounce)
    rms_directionality._record_degraded_inputs(
        bot, {fgr_key: short_q}, {}, unavailable={cur_key}
    )
    clock[0] = 38.0
    rms_directionality._record_degraded_inputs(bot, {cur_key: short_q, fgr_key: short_q}, {})
    assert len(events) == 1

    # Returning from transient unavailability with CHANGED kinds still reports immediately.
    clock[0] = 50.0
    rms_directionality._record_degraded_inputs(
        bot, {fgr_key: short_q}, {}, unavailable={cur_key}
    )
    clock[0] = 55.0
    rms_directionality._record_degraded_inputs(
        bot, {cur_key: coarse_q, fgr_key: short_q, dropped_key: short_q}, {}
    )
    assert len(events) == 2
    assert events[-1]["data"]["transition"] == "entered"
    assert set(events[-1]["data"]["kinds"]) == {"short_lookback", "synthetic_15m"}

    # Mixed transition with 3 degraded windows: cur_key becomes transiently
    # unavailable (inside 30s debounce), fgr_key genuinely recovers, and
    # dropped_key leaves scope. Both genuine recovery and scope-drop counts must
    # emit immediately as a partial clear without claiming all inputs are complete.
    clock[0] = 70.0
    rms_directionality._record_degraded_inputs(
        bot, {}, {}, complete={fgr_key}, unavailable={cur_key}
    )
    assert len(events) == 3
    partial = events[-1]
    assert (partial["level"], partial["status"], partial["data"]["transition"]) == (
        "info", "degraded", "partial_cleared",
    )
    assert partial["data"]["degraded_windows"] == 0
    assert partial["data"]["cleared_windows"] == 2
    assert partial["data"]["recovered_windows"] == 1
    assert partial["data"]["dropped_windows"] == 1
    assert partial["data"]["unavailable_windows"] == 0
    assert partial["data"]["pending_unavailable_windows"] == 1
    partial_line = format_rms_degraded_inputs_console(partial["data"])
    assert "inputs complete again" not in partial_line
    assert "partially cleared" in partial_line
    assert "recovered=1" in partial_line
    assert "dropped=1" in partial_line
    assert "pending_unavailable=1" in partial_line

    # A subsequent tick while cur_key is still inside debounce emits nothing new.
    clock[0] = 85.0
    rms_directionality._record_degraded_inputs(
        bot, {}, {}, complete={fgr_key}, unavailable={cur_key}
    )
    assert len(events) == 3

    # Once cur_key stays unavailable past debounce, unavailable warning fires cleanly.
    clock[0] = 70.0 + rms_directionality.DEGRADED_UNAVAILABLE_DEBOUNCE_SECONDS
    rms_directionality._record_degraded_inputs(
        bot, {}, {}, complete={fgr_key}, unavailable={cur_key}
    )
    assert len(events) == 4
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "warning", "unavailable", "unavailable",
    )
    assert events[-1]["data"]["pending_unavailable_windows"] == 0

    # Genuine recovery to complete exact 1m always reports immediately (no debounce).
    clock[0] = 120.0
    rms_directionality._record_degraded_inputs(bot, {cur_key: short_q}, {})
    clock[0] = 121.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, complete={cur_key})
    assert len(events) == 6
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "info", "recovered", "cleared",
    )
    assert "inputs complete again" in format_rms_degraded_inputs_console(events[-1]["data"])


def _quality_fixture(
    *,
    exact_1m=60,
    synthetic_15m=0,
    synthetic_1h=0,
    bridged=0,
    lookback=COUNT,
    ideal=COUNT,
):
    return {
        "exact_1m_minutes": exact_1m,
        "synthetic_15m_minutes": synthetic_15m,
        "synthetic_1h_minutes": synthetic_1h,
        "bridged_minutes": bridged,
        "lookback_minutes": lookback,
        "ideal_lookback_minutes": ideal,
    }


def test_degraded_inputs_debounce_transient_bridged_kind_flaps(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    key = (SYMBOL, "forager", SPAN)
    synth_15m = _quality_fixture(exact_1m=60, synthetic_15m=COUNT - 60)
    synth_15m_bridged = _quality_fixture(exact_1m=59, synthetic_15m=COUNT - 60, bridged=1)

    # Initial steady ('synthetic_15m',) emits immediately.
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == 1
    assert (events[0]["level"], events[0]["data"]["transition"], events[0]["data"]["kinds"]) == (
        "warning", "entered", ["synthetic_15m"],
    )

    # Single-minute transient flap ('synthetic_15m',) -> ('synthetic_15m', 'bridged') -> ('synthetic_15m',)
    # within the debounce window emits zero extra warnings.
    clock[0] = 10.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    clock[0] = 70.0  # 60s elapsed (< 90s bridged debounce)
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    clock[0] = 75.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == 1

    # Sustained ('synthetic_15m', 'bridged') past debounce promotes and emits one warning.
    clock[0] = 100.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    clock[0] = 100.0 + rms_directionality.DEGRADED_BRIDGED_DEBOUNCE_SECONDS - 1.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 1
    clock[0] = 100.0 + rms_directionality.DEGRADED_BRIDGED_DEBOUNCE_SECONDS
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 2
    assert (events[-1]["level"], events[-1]["data"]["transition"], events[-1]["data"]["kinds"]) == (
        "warning", "entered", ["bridged", "synthetic_15m"],
    )

    # Brief clearance of 'bridged' back to ('synthetic_15m',) and return within debounce
    # emits zero extra warnings.
    clock[0] = 250.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    clock[0] = 310.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 2

    # Sustained clearance of 'bridged' past debounce settles once back to ['synthetic_15m'].
    clock[0] = 320.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    clock[0] = 320.0 + rms_directionality.DEGRADED_BRIDGED_DEBOUNCE_SECONDS
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == 3
    assert (events[-1]["level"], events[-1]["data"]["transition"], events[-1]["data"]["kinds"]) == (
        "warning", "entered", ["synthetic_15m"],
    )


def test_degraded_inputs_debounce_transient_sole_bridged_and_report_sustained_recovery(
    monkeypatch,
):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    key = (SYMBOL, "current", SPAN)
    other_key = ("ETH/USDT:USDT", "forager", SPAN)
    bridged_only = _quality_fixture(exact_1m=COUNT - 1, bridged=1)
    synth_15m = _quality_fixture(exact_1m=60, synthetic_15m=COUNT - 60)

    # Transient exact -> ('bridged',) -> exact blip within debounce emits zero events.
    rms_directionality._record_degraded_inputs(bot, {key: bridged_only}, {})
    clock[0] = 60.0
    rms_directionality._record_degraded_inputs(bot, {key: bridged_only}, {})
    clock[0] = 65.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, complete={key})
    assert events == []

    # A pending sole-bridged blip does not trigger its own warning, and another window's
    # recovery reports partial_cleared (status=degraded) while bridged inputs remain active.
    clock[0] = 100.0
    rms_directionality._record_degraded_inputs(bot, {other_key: synth_15m}, {})
    assert len(events) == 1
    clock[0] = 110.0
    rms_directionality._record_degraded_inputs(
        bot, {key: bridged_only, other_key: synth_15m}, {}
    )
    assert len(events) == 1
    clock[0] = 120.0
    rms_directionality._record_degraded_inputs(
        bot, {key: bridged_only}, {}, complete={other_key}
    )
    assert len(events) == 2
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "info", "degraded", "partial_cleared",
    )
    assert events[-1]["data"]["pending_bridged_windows"] == 1
    assert events[-1]["data"]["degraded_windows"] == 0
    assert events[-1]["data"]["kinds"] == []

    # If the pending sole-bridged window becomes unavailable, a transient blip emits
    # nothing immediately, and persistent unavailability (>= 30s) emits the outage
    # warning and clears the pending bridged state.
    clock[0] = 130.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    assert len(events) == 2
    clock[0] = 130.0 + rms_directionality.DEGRADED_UNAVAILABLE_DEBOUNCE_SECONDS
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    assert len(events) == 3
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "warning", "unavailable", "unavailable",
    )

    # Sustained sole-bridged lasting >= debounce emits warning, and recovery reports immediately.
    clock[0] = 200.0
    rms_directionality._record_degraded_inputs(bot, {key: bridged_only}, {})
    clock[0] = 200.0 + rms_directionality.DEGRADED_BRIDGED_DEBOUNCE_SECONDS - 1.0
    rms_directionality._record_degraded_inputs(bot, {key: bridged_only}, {})
    assert len(events) == 3
    clock[0] = 200.0 + rms_directionality.DEGRADED_BRIDGED_DEBOUNCE_SECONDS
    rms_directionality._record_degraded_inputs(bot, {key: bridged_only}, {})
    assert len(events) == 4
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "warning", "degraded", "entered",
    )
    assert events[-1]["data"]["kinds"] == ["bridged"]
    assert events[-1]["data"]["degraded_windows"] == 1
    assert "bridged=1" in format_rms_degraded_inputs_console(events[-1]["data"])

    clock[0] += 1.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, complete={key})
    assert len(events) == 5
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "info", "recovered", "cleared",
    )
    assert "inputs complete again" in format_rms_degraded_inputs_console(events[-1]["data"])


def test_degraded_inputs_non_bridged_transitions_still_emit_immediately(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    key = (SYMBOL, "forager", SPAN)
    bridged_only = _quality_fixture(exact_1m=COUNT - 1, bridged=1)
    synth_15m = _quality_fixture(exact_1m=60, synthetic_15m=COUNT - 60)
    synth_1h = _quality_fixture(exact_1m=60, synthetic_15m=100, synthetic_1h=COUNT - 160)
    short_q = _quality_fixture(exact_1m=60, lookback=60)
    synth_15m_bridged = _quality_fixture(exact_1m=59, synthetic_15m=COUNT - 60, bridged=1)

    # Pending sole-bridged escalates immediately when a non-bridged kind appears.
    rms_directionality._record_degraded_inputs(bot, {key: bridged_only}, {})
    assert events == []
    clock[0] = 1.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 1
    assert events[-1]["data"]["kinds"] == ["bridged", "synthetic_15m"]

    # Non-bridged kind transitions (synthetic_15m -> synthetic_1h -> short_lookback -> complete)
    # all emit immediately without waiting for debounce.
    clock[0] = 2.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_1h}, {})
    assert len(events) == 2
    assert events[-1]["data"]["kinds"] == ["synthetic_15m", "synthetic_1h"]

    clock[0] = 3.0
    rms_directionality._record_degraded_inputs(bot, {key: short_q}, {})
    assert len(events) == 3
    assert events[-1]["data"]["kinds"] == ["short_lookback"]

    clock[0] = 4.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == 4
    assert events[-1]["data"]["kinds"] == ["synthetic_15m"]

    clock[0] = 5.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, complete={key})
    assert len(events) == 5
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "info", "recovered", "cleared",
    )


def test_degraded_inputs_pending_sole_bridged_emits_outage_after_unavailable_debounce(
    monkeypatch,
):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    key = (SYMBOL, "current", SPAN)
    bridged_only = _quality_fixture(exact_1m=COUNT - 1, bridged=1)

    # Exact at t=0, sole-bridged at t=1 (inside 90s debounce), unavailable at t=5, 35, 500.
    rms_directionality._record_degraded_inputs(bot, {}, {}, complete={key})
    clock[0] = 1.0
    rms_directionality._record_degraded_inputs(bot, {key: bridged_only}, {})
    assert events == []

    clock[0] = 5.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    assert events == []

    clock[0] = 35.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    assert len(events) == 1
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "warning", "unavailable", "unavailable",
    )
    assert events[-1]["data"]["unavailable_windows"] == 1

    # Persistently unavailable at t=500 does not repeat.
    clock[0] = 500.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    assert len(events) == 1

    # Brief outage (<30s) followed by return to exact clears silently.
    clock[0] = 600.0
    rms_directionality._record_degraded_inputs(bot, {key: bridged_only}, {})
    clock[0] = 605.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    clock[0] = 615.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, complete={key})
    assert len(events) == 1


def test_degraded_inputs_reminder_uses_observed_kinds_consistent_with_source_breakdown(
    monkeypatch,
):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    key = (SYMBOL, "forager", SPAN)
    synth_15m_bridged = _quality_fixture(exact_1m=59, synthetic_15m=COUNT - 60, bridged=1)
    synth_15m = _quality_fixture(exact_1m=60, synthetic_15m=COUNT - 60)

    # Report synthetic_15m+bridged at t=0, clear gap 20s before reminder is due.
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 1
    assert events[-1]["data"]["kinds"] == ["bridged", "synthetic_15m"]

    clock[0] = rms_directionality.DEGRADED_REMINDER_SECONDS - 20.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == 1

    clock[0] = rms_directionality.DEGRADED_REMINDER_SECONDS
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == 2
    assert events[-1]["data"]["transition"] == "reminder"
    assert events[-1]["data"]["kinds"] == ["synthetic_15m"]
    assert events[-1]["data"]["samples"][0]["kinds"] == ["synthetic_15m"]
    assert events[-1]["data"]["samples"][0]["bridged_minutes"] == 0

    # Reminder must not prematurely commit the pending bridge clearance: if bridged
    # returns within the debounce window, no spurious transition warning fires.
    clock[0] = rms_directionality.DEGRADED_REMINDER_SECONDS + 10.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    clock[0] = rms_directionality.DEGRADED_REMINDER_SECONDS + 120.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 2

    # Inverse flap: gap appears 20s before next reminder -> reminder reports bridged + bridged_minutes=1.
    next_rem = 2 * rms_directionality.DEGRADED_REMINDER_SECONDS
    clock[0] = next_rem - 20.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 2

    clock[0] = next_rem
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 3
    assert events[-1]["data"]["transition"] == "reminder"
    assert events[-1]["data"]["kinds"] == ["bridged", "synthetic_15m"]
    assert events[-1]["data"]["samples"][0]["kinds"] == ["synthetic_15m", "bridged"]
    assert events[-1]["data"]["samples"][0]["bridged_minutes"] == 1


def test_degraded_inputs_mixed_scope_recovery_reports_partial_cleared_while_sole_bridged_pending(
    monkeypatch,
):
    from live.event_bus import format_rms_degraded_inputs_console

    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    forager_key = (SYMBOL, "forager", SPAN)
    current_key = (SYMBOL, "current", SPAN)
    synth_15m = _quality_fixture(exact_1m=60, synthetic_15m=COUNT - 60)
    bridged_only = _quality_fixture(exact_1m=COUNT - 1, bridged=1)

    rms_directionality._record_degraded_inputs(bot, {forager_key: synth_15m}, {})
    assert len(events) == 1

    # Current window enters sole-bridged inside its 90s debounce while forager recovers.
    clock[0] = 10.0
    rms_directionality._record_degraded_inputs(
        bot,
        {current_key: bridged_only},
        {},
        complete={forager_key},
    )
    assert len(events) == 2
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "info", "degraded", "partial_cleared",
    )
    assert events[-1]["data"]["recovered_windows"] == 1
    assert events[-1]["data"]["pending_bridged_windows"] == 1
    console_line = format_rms_degraded_inputs_console(events[-1]["data"])
    assert "partially cleared" in console_line
    assert "pending_bridged=1" in console_line
    assert "complete again" not in console_line


@pytest.mark.asyncio
@pytest.mark.parametrize("with_coarse", [False, True])
async def test_current_rms_rollover_grace_prefers_newest_endpoint_with_shifted_leading_gap(
    tmp_path, with_coarse
):
    # Minute 1 is a single bridgeable gap. At rollover_end (minute COUNT), the
    # window [1..COUNT] has that gap at index 0 (disqualified from complete 1m),
    # whereas the preceding minute END has a complete 1m window [0..COUNT-1]
    # with minute 1 interior. During rollover grace (:05), current scope must
    # still run the normal resolution ladder at rollover_end first instead of
    # falling back to END.
    rollover_end = END + ONE_MIN_MS
    now = rollover_end + ONE_MIN_MS + 5_000
    exact = [0] + list(range(2, COUNT))
    coarse = [(0, COUNT - 15, 15)] if with_coarse else ()
    manager = _manager(tmp_path, exact_minutes=exact, coarse=coarse)
    manager.provisional_internal_gap_tolerance_minutes = 5
    fresh_candle = _one_minute([COUNT]).copy()
    fresh_candle["c"] *= 0.88
    fresh_candle["l"] = np.minimum(fresh_candle["l"], fresh_candle["c"])
    manager._persist_batch(SYMBOL, fresh_candle, timeframe="1m")
    manager._now_ms_callback = lambda: now
    bot, pipeline, _ = _bot(manager, clock=lambda: now)
    try:
        # Baseline score from the normal age=0 resolution ladder at rollover_end.
        strict_baseline = await manager.get_rms_emas(
            SYMBOL,
            {"current": {SPAN}},
            end_ts=rollover_end,
            forager_max_age_ms=0,
            allow_remote_fetch=False,
            current_max_age_ms=0,
        )
        assert strict_baseline["current"][SPAN][1] == rollover_end
        expected_score = strict_baseline["current"][SPAN][0]

        # Score at the older complete 1m window END (for contrast).
        older_score = (
            await manager.get_rms_emas(
                SYMBOL,
                {"current": {SPAN}},
                end_ts=END,
                forager_max_age_ms=0,
                allow_remote_fetch=False,
                current_max_age_ms=0,
            )
        )["current"][SPAN][0]
        assert expected_score != older_score

        # Clear memo so read_required at :05 (current_max_age_ms=ONE_MIN_MS)
        # evaluates from scratch.
        manager._ema_cache.clear()
        current, _, missing = await read_required(
            bot, [SYMBOL], {SYMBOL}, {SYMBOL: 0}
        )
        assert pipeline.flush()
        assert missing.get(SYMBOL, {}).get("current", []) == []
        assert manager.cached_rms_ema(SYMBOL, "current", SPAN) == (expected_score, rollover_end)
        assert current[SYMBOL][SPAN] == expected_score
        quality = manager.rms_input_quality(SYMBOL, "current", SPAN)
        assert quality is not None
        if with_coarse:
            assert quality["synthetic_15m_minutes"] == 1
            assert quality["lookback_minutes"] == COUNT
        else:
            assert quality["lookback_minutes"] == COUNT - 1
    finally:
        pipeline.close()
        manager.close()


@pytest.mark.asyncio
async def test_current_rms_rollover_grace_rereads_in_flight_invalidated_memo(
    tmp_path, monkeypatch
):
    import passivbot_rust as pbr

    sym1 = "BTC/USDT:USDT"
    sym2 = "ETH/USDT:USDT"
    rollover_end = END + ONE_MIN_MS
    now = [rollover_end + ONE_MIN_MS + 5_000]  # :05 inside rollover grace

    manager = CandlestickManager(
        exchange=None,
        exchange_name="fixture",
        cache_dir=str(tmp_path),
        default_window_candles=60,
    )
    manager._now_ms_callback = lambda: now[0]
    base_rows = _one_minute(range(COUNT))
    manager._persist_batch(sym1, base_rows, timeframe="1m")
    manager._persist_batch(sym2, base_rows, timeframe="1m")

    late_sym1 = _one_minute([COUNT]).copy()
    late_sym1["c"] *= 0.90
    late_sym1["l"] = np.minimum(late_sym1["l"], late_sym1["c"])

    expected_sym1_fresh = pbr.calc_signed_rms_directionality(
        np.concatenate((base_rows[1:], late_sym1))["c"].tolist(), SPAN
    )
    expected_grace = pbr.calc_signed_rms_directionality(base_rows["c"].tolist(), SPAN)
    assert expected_sym1_fresh != expected_grace

    recorded_calls = []
    real_get_rms_emas = manager.get_rms_emas
    injected = False

    async def intercept_get_rms_emas(symbol, spans_by_scope, **kwargs):
        nonlocal injected
        recorded_calls.append(
            (
                symbol,
                {scope: set(spans) for scope, spans in spans_by_scope.items()},
                kwargs.get("allow_remote_fetch"),
            )
        )
        if symbol == sym2 and not injected:
            # While reading sym2, sym1's newly closed candle arrives and
            # invalidates sym1's rollover-grace memo in-flight.
            injected = True
            manager._persist_batch(sym1, late_sym1, timeframe="1m")
        return await real_get_rms_emas(symbol, spans_by_scope, **kwargs)

    monkeypatch.setattr(manager, "get_rms_emas", intercept_get_rms_emas)
    bot, pipeline, _ = _bot(manager, clock=lambda: now[0])
    try:
        current, _, missing = await read_required(
            bot, [sym1, sym2], {sym1, sym2}, {sym1: 0, sym2: 0}
        )
        assert pipeline.flush()

        # sym1 immediately upgrades to rollover_end via one bounded cache-only
        # re-read with zero missing-input flap; sym2 keeps its grace score.
        assert missing.get(sym1, {}).get("current", []) == []
        assert missing.get(sym2, {}).get("current", []) == []
        assert current[sym1][SPAN] == pytest.approx(expected_sym1_fresh, rel=1e-12)
        assert current[sym2][SPAN] == pytest.approx(expected_grace, rel=1e-12)
        assert manager.cached_rms_ema(sym1, "current", SPAN)[1] == rollover_end
        assert manager.cached_rms_ema(sym2, "current", SPAN)[1] == END
        assert recorded_calls == [
            (sym1, {"current": {SPAN}, "forager": {SPAN}}, False),
            (sym2, {"current": {SPAN}, "forager": {SPAN}}, False),
            (sym1, {"current": {SPAN}}, False),
        ]

        # Negative check: if the minute cutoff advances before final validation
        # (final_end != end), an in-flight invalidation must NOT trigger a
        # re-read and must fail closed instead.
        recorded_calls.clear()
        manager._ema_cache.clear()
        injected_expired = False

        async def intercept_expired(symbol, spans_by_scope, **kwargs):
            nonlocal injected_expired
            recorded_calls.append((symbol, kwargs.get("allow_remote_fetch")))
            res = await real_get_rms_emas(symbol, spans_by_scope, **kwargs)
            if symbol == sym2 and not injected_expired:
                injected_expired = True
                manager._invalidate_ema_cache(sym2, timeframe="1m")
                # Advance clock into the next minute before final validation.
                now[0] = rollover_end + 2 * ONE_MIN_MS + 1_000
            return res

        now[0] = rollover_end + ONE_MIN_MS + rms_directionality.CURRENT_ROLLOVER_GRACE_MS - 1_000
        monkeypatch.setattr(manager, "get_rms_emas", intercept_expired)
        cur_exp, _, miss_exp = await read_required(
            bot, [sym2], {sym2}, {sym2: 0}
        )
        assert pipeline.flush()
        assert cur_exp == {sym2: {}}
        assert miss_exp[sym2]["current"] == [SPAN]
        assert recorded_calls == [(sym2, False)]
    finally:
        pipeline.close()
        manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["persisted_fresh_candle", "unpersisted_no_invalidation", "unpersisted_invalidated"],
)
async def test_current_rms_rollover_grace_expiry_at_20s_rereads_cached_fresh_candle_or_fails_closed(
    tmp_path, monkeypatch, case
):
    import passivbot_rust as pbr

    sym1 = "BTC/USDT:USDT"
    sym2 = "ETH/USDT:USDT"
    rollover_end = END + ONE_MIN_MS
    start_ts_ms = rollover_end + ONE_MIN_MS + rms_directionality.CURRENT_ROLLOVER_GRACE_MS - 1_000
    expiry_ts_ms = rollover_end + ONE_MIN_MS + rms_directionality.CURRENT_ROLLOVER_GRACE_MS
    now = [start_ts_ms]  # :19 inside rollover grace

    manager = CandlestickManager(
        exchange=None,
        exchange_name="fixture",
        cache_dir=str(tmp_path),
        default_window_candles=60,
    )
    manager._now_ms_callback = lambda: now[0]
    base_rows = _one_minute(range(COUNT))
    manager._persist_batch(sym1, base_rows, timeframe="1m")
    manager._persist_batch(sym2, base_rows, timeframe="1m")

    late_sym1 = _one_minute([COUNT]).copy()
    late_sym1["c"] *= 0.90
    late_sym1["l"] = np.minimum(late_sym1["l"], late_sym1["c"])
    expected_sym1_fresh = pbr.calc_signed_rms_directionality(
        np.concatenate((base_rows[1:], late_sym1))["c"].tolist(), SPAN
    )

    recorded_calls = []
    real_get_rms_emas = manager.get_rms_emas
    transitioned = False

    async def intercept_get_rms_emas(symbol, spans_by_scope, **kwargs):
        nonlocal transitioned
        recorded_calls.append(
            (
                symbol,
                {scope: set(spans) for scope, spans in spans_by_scope.items()},
                kwargs.get("allow_remote_fetch"),
                kwargs.get("current_max_age_ms"),
                kwargs.get("end_ts"),
            )
        )
        if symbol == sym2 and not transitioned:
            transitioned = True
            if case == "persisted_fresh_candle":
                # sym1's newly closed candle lands while reading sym2, then
                # final validation lands exactly at :20.000 (grace expired).
                manager._persist_batch(sym1, late_sym1, timeframe="1m")
            elif case == "unpersisted_invalidated":
                # sym1's grace memo is invalidated without persisting the fresh
                # rollover_end candle, then final validation lands at :20.000.
                manager._invalidate_ema_cache(sym1, timeframe="1m")
            now[0] = expiry_ts_ms
        return await real_get_rms_emas(symbol, spans_by_scope, **kwargs)

    monkeypatch.setattr(manager, "get_rms_emas", intercept_get_rms_emas)
    bot, pipeline, _ = _bot(manager, clock=lambda: now[0])
    try:
        current, _, missing = await read_required(
            bot, [sym1, sym2], {sym1, sym2}, {sym1: 0, sym2: 0}
        )
        assert pipeline.flush()

        # sym2 never received rollover_end and grace expired at :20.000.
        assert current[sym2] == {}
        assert missing[sym2]["current"] == [SPAN]

        if case == "persisted_fresh_candle":
            assert missing.get(sym1, {}).get("current", []) == []
            assert current[sym1][SPAN] == pytest.approx(expected_sym1_fresh, rel=1e-12)
            assert manager.cached_rms_ema(sym1, "current", SPAN)[1] == rollover_end
            assert recorded_calls == [
                (sym1, {"current": {SPAN}, "forager": {SPAN}}, False, ONE_MIN_MS, rollover_end),
                (sym2, {"current": {SPAN}, "forager": {SPAN}}, False, ONE_MIN_MS, rollover_end),
                (sym1, {"current": {SPAN}}, False, 0, rollover_end),
            ]
        elif case == "unpersisted_no_invalidation":
            assert current[sym1] == {}
            assert missing[sym1]["current"] == [SPAN]
            assert recorded_calls == [
                (sym1, {"current": {SPAN}, "forager": {SPAN}}, False, ONE_MIN_MS, rollover_end),
                (sym2, {"current": {SPAN}, "forager": {SPAN}}, False, ONE_MIN_MS, rollover_end),
            ]
        else:
            assert current[sym1] == {}
            assert missing[sym1]["current"] == [SPAN]
            assert recorded_calls == [
                (sym1, {"current": {SPAN}, "forager": {SPAN}}, False, ONE_MIN_MS, rollover_end),
                (sym2, {"current": {SPAN}, "forager": {SPAN}}, False, ONE_MIN_MS, rollover_end),
                (sym1, {"current": {SPAN}}, False, 0, rollover_end),
            ]
    finally:
        pipeline.close()
        manager.close()


def test_degraded_inputs_emits_final_clear_after_partial_cleared_pending_bridged(monkeypatch):
    from live.event_bus import format_rms_degraded_inputs_console

    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    key_forager = ("ETH/USDT:USDT", "forager", SPAN)
    key_current = (SYMBOL, "current", SPAN)
    synth_15m = _quality_fixture(exact_1m=60, synthetic_15m=COUNT - 60)
    bridged_only = _quality_fixture(exact_1m=COUNT - 1, bridged=1)

    # 1. Final exact recovery after partial_cleared(pending_bridged_windows=1).
    rms_directionality._record_degraded_inputs(bot, {key_forager: synth_15m}, {})
    assert len(events) == 1
    clock[0] = 10.0
    rms_directionality._record_degraded_inputs(
        bot, {key_current: bridged_only}, {}, complete={key_forager}
    )
    assert len(events) == 2
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "info", "degraded", "partial_cleared",
    )
    assert events[-1]["data"]["pending_bridged_windows"] == 1

    clock[0] = 20.0
    rms_directionality._record_degraded_inputs(
        bot, {}, {}, complete={key_forager, key_current}
    )
    assert len(events) == 3
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "info", "recovered", "cleared",
    )
    assert events[-1]["data"]["recovered_windows"] == 1
    assert "inputs complete again" in format_rms_degraded_inputs_console(events[-1]["data"])

    # 2. Final scope drop after partial_cleared(pending_unavailable_windows=1 for pending bridged).
    clock[0] = 100.0
    rms_directionality._record_degraded_inputs(bot, {key_forager: synth_15m}, {})
    clock[0] = 105.0
    rms_directionality._record_degraded_inputs(
        bot, {key_forager: synth_15m, key_current: bridged_only}, {}
    )
    clock[0] = 110.0
    rms_directionality._record_degraded_inputs(
        bot, {}, {}, complete={key_forager}, unavailable={key_current}
    )
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "info", "degraded", "partial_cleared",
    )
    assert events[-1]["data"]["pending_unavailable_windows"] == 1

    clock[0] = 120.0
    rms_directionality._record_degraded_inputs(bot, {}, {})
    assert (events[-1]["level"], events[-1]["status"], events[-1]["data"]["transition"]) == (
        "info", "cleared", "dropped",
    )
    assert events[-1]["data"]["dropped_windows"] == 1

    # 3. Isolated, unreported sole-bridged blip still emits zero events on recovery or scope drop.
    baseline_len = len(events)
    clock[0] = 200.0
    rms_directionality._record_degraded_inputs(bot, {key_current: bridged_only}, {})
    clock[0] = 210.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, complete={key_current})
    clock[0] = 220.0
    rms_directionality._record_degraded_inputs(bot, {key_current: bridged_only}, {})
    clock[0] = 230.0
    rms_directionality._record_degraded_inputs(bot, {}, {})
    assert len(events) == baseline_len


def test_degraded_inputs_preserves_pending_bridge_timer_across_brief_outage_on_reported_window(
    monkeypatch,
):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    key = (SYMBOL, "current", SPAN)
    synth_15m = _quality_fixture(exact_1m=60, synthetic_15m=COUNT - 60)
    synth_15m_bridged = _quality_fixture(exact_1m=59, synthetic_15m=COUNT - 60, bridged=1)
    debounce = rms_directionality.DEGRADED_BRIDGED_DEBOUNCE_SECONDS

    # 1. Adding bridged on an already-reported synthetic_15m window survives a 10s outage.
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == 1
    clock[0] = 1.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 1
    clock[0] = 50.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    assert len(events) == 1
    clock[0] = 60.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 1
    clock[0] = 1.0 + debounce
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 2
    assert events[-1]["data"]["kinds"] == ["bridged", "synthetic_15m"]

    # 2. Clearing bridged on an already-reported synthetic_15m+bridged window survives a 10s outage.
    clock[0] = 1000.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    baseline_len = len(events)
    clock[0] = 1001.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == baseline_len
    clock[0] = 1050.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    assert len(events) == baseline_len
    clock[0] = 1060.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == baseline_len
    clock[0] = 1001.0 + debounce
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == baseline_len + 1
    assert events[-1]["data"]["kinds"] == ["synthetic_15m"]


def test_degraded_inputs_expires_bridge_timer_when_return_lands_at_outage_deadline(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    key = (SYMBOL, "current", SPAN)
    synth_15m = _quality_fixture(exact_1m=60, synthetic_15m=COUNT - 60)
    synth_15m_bridged = _quality_fixture(exact_1m=59, synthetic_15m=COUNT - 60, bridged=1)
    bridged_only = _quality_fixture(exact_1m=COUNT - 1, bridged=1)
    debounce = rms_directionality.DEGRADED_BRIDGED_DEBOUNCE_SECONDS
    unavail_debounce = rms_directionality.DEGRADED_UNAVAILABLE_DEBOUNCE_SECONDS

    # 1. Adding bridged: return at exactly t = 50 + unavail_debounce (80) resets timer to t=80.
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m}, {})
    assert len(events) == 1
    clock[0] = 1.0
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    clock[0] = 50.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key})
    clock[0] = 50.0 + unavail_debounce
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    # At t = 1 + debounce (91), only 11s have elapsed since return -> MUST NOT warn yet.
    clock[0] = 1.0 + debounce
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 1
    # At t = 80 + debounce (170), full debounce elapsed since return -> warns now.
    clock[0] = 50.0 + unavail_debounce + debounce
    rms_directionality._record_degraded_inputs(bot, {key: synth_15m_bridged}, {})
    assert len(events) == 2
    assert events[-1]["data"]["kinds"] == ["bridged", "synthetic_15m"]

    # 2. Sole-bridged entry: return at outage deadline also resets timer.
    key2 = ("ETH/USDT:USDT", "forager", SPAN)
    clock[0] = 1000.0
    rms_directionality._record_degraded_inputs(bot, {key2: bridged_only}, {}, complete={key})
    baseline = len(events)
    clock[0] = 1050.0
    rms_directionality._record_degraded_inputs(bot, {}, {}, unavailable={key2})
    clock[0] = 1050.0 + unavail_debounce
    rms_directionality._record_degraded_inputs(bot, {key2: bridged_only}, {})
    clock[0] = 1000.0 + debounce
    rms_directionality._record_degraded_inputs(bot, {key2: bridged_only}, {})
    assert len(events) == baseline
    clock[0] = 1050.0 + unavail_debounce + debounce
    rms_directionality._record_degraded_inputs(bot, {key2: bridged_only}, {})
    assert len(events) == baseline + 1


def test_degraded_inputs_preserves_pending_debounce_across_unrelated_window_emissions(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(rms_directionality.time, "monotonic", lambda: clock[0])
    events = []
    bot = SimpleNamespace(
        _live_event_pipeline=SimpleNamespace(emit=lambda event, **kwargs: events.append(event) or event),
        _live_event_console_available=lambda: True,
    )
    key_a = (SYMBOL, "current", SPAN)
    key_b = ("ETH/USDT:USDT", "forager", SPAN)
    synth_15m = _quality_fixture(exact_1m=60, synthetic_15m=COUNT - 60)
    synth_15m_bridged = _quality_fixture(exact_1m=59, synthetic_15m=COUNT - 60, bridged=1)
    debounce = rms_directionality.DEGRADED_BRIDGED_DEBOUNCE_SECONDS

    # A reports synthetic_15m at t=0, adds bridged transiently at t=10, B enters at t=20,
    # then A returns to synthetic_15m at t=30. B's event must NOT commit A's transient bridged.
    rms_directionality._record_degraded_inputs(bot, {key_a: synth_15m}, {})
    assert len(events) == 1
    clock[0] = 10.0
    rms_directionality._record_degraded_inputs(bot, {key_a: synth_15m_bridged}, {})
    assert len(events) == 1
    clock[0] = 20.0
    rms_directionality._record_degraded_inputs(
        bot, {key_a: synth_15m_bridged, key_b: synth_15m}, {}
    )
    assert len(events) == 2
    # Emitted payload for A still reflects observed kinds consistent with bridged_minutes=1.
    sample_a = next(s for s in events[-1]["data"]["samples"] if s["symbol"] == SYMBOL)
    assert "bridged" in sample_a["kinds"] and sample_a["bridged_minutes"] == 1
    # A settles back to synthetic_15m at t=30 -> no extra warning at t=30+debounce!
    clock[0] = 30.0
    rms_directionality._record_degraded_inputs(
        bot, {key_a: synth_15m, key_b: synth_15m}, {}
    )
    clock[0] = 30.0 + debounce
    rms_directionality._record_degraded_inputs(
        bot, {key_a: synth_15m, key_b: synth_15m}, {}
    )
    assert len(events) == 2
