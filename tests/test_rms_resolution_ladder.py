"""Best-effort live RMS directionality from the 1m -> 15m -> 1h resolution ladder."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from candlestick_manager import (
    CANDLE_DTYPE,
    ONE_MIN_MS,
    CandlestickManager,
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
    import passivbot_rust as pbr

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
    expected = pbr.calc_signed_rms_directionality([closes[0]] * (COUNT - 60) + closes, SPAN)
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
    if kept:
        assert set(current[SYMBOL]) == set(ranking[SYMBOL]) == {SPAN} and not missing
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
    rms_directionality._record_degraded_inputs(bot, {}, {})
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
