"""Offline console replay: scope transitions survive while detail churn stays durable."""

from dataclasses import replace
import logging

import pytest

from live.console_admission import ConsoleAdmission
from live.event_bus import (
    ConsoleSummarySink,
    EventTypes,
    ListEventSink,
    LiveEvent,
    LiveEventPipeline,
)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class Logger:
    def __init__(self):
        self.lines = []
        self.fail = False

    def log(self, level, message):
        if self.fail:
            raise OSError("sink unavailable")
        self.lines.append((level, message))


def event(**overrides):
    data = dict(
        engine="hsl",
        signal_mode="coin",
        observation_status="current",
        account_unavailable=[],
        console_state="a" * 64,
        counts=dict(green=2, red=0, inactive=0, unavailable=0, estimated=2),
        candle_sources=dict(failure_count=0),
        scopes=[
            dict(symbol="BTC/USDT:USDT", pside="long", estimates=["snapshot_skew"])
        ],
    )
    data.update(overrides.pop("data", {}))
    return LiveEvent(EventTypes.HSL_STATUS, status="degraded", data=data, **overrides)


def test_estimation_churn_is_durable_and_reminders_are_bounded():
    clock, logger, durable = Clock(), Logger(), ListEventSink()
    sink = ConsoleSummarySink(logger, admission=ConsoleAdmission(clock=clock))
    pipeline = LiveEventPipeline(console_sink=sink, structured_sinks=[durable])
    try:
        for n in range(201):
            clock.now = n * 3
            pipeline.emit(
                event(
                    cycle_id=f"cy_{n}",
                    data={
                        "scopes": [
                            dict(
                                estimates=[
                                    "snapshot_skew" if n % 2 else "prices_before_mark"
                                ]
                            )
                        ]
                    },
                )
            )
        assert pipeline.flush()
        assert len(durable.events) == 201
        assert len(logger.lines) == 3  # initial, 5m, 10m
        assert "repeats=100 over=300s" in logger.lines[1][1]
        assert "repeats=100 over=300s" in logger.lines[2][1]
        assert all("cycle=" not in line for _, line in logger.lines)
        assert all(
            len("2026-09-25T00:00:00Z WARNING  [hyperliquid] " + line) <= 240
            for _, line in logger.lines
        )
        assert pipeline.health_snapshot()["event_dropped_total"] == 0
    finally:
        pipeline.close()


@pytest.mark.parametrize(
    "change",
    [
        {
            "console_state": "b" * 64
        },  # a different affected scope, even with equal counts
        {"observation_status": "stale"},
        {"account_unavailable": ["positions"]},
    ],
)
def test_transitions_and_recoveries_bypass_reminder_window(change):
    logger = Logger()
    sink = ConsoleSummarySink(logger)
    sink.write(event())
    sink.write(event(data=change))
    sink.write(event())
    assert len(logger.lines) == 3


def test_severity_and_bot_identity_do_not_share_suppression():
    logger = Logger()
    sink = ConsoleSummarySink(logger)
    sink.write(event(bot_id="one"))
    sink.write(event(bot_id="one", level="warning"))
    sink.write(event(bot_id="two", level="warning"))
    assert len(logger.lines) == 3


@pytest.mark.parametrize(
    "data",
    [
        {"console_state": None},
        {"console_state": "old-schema"},
        {"account_unavailable": [{}]},
        {"observation_status": "future-state"},
    ],
)
def test_unclassifiable_state_stays_visible(data):
    logger = Logger()
    sink = ConsoleSummarySink(logger)
    sink.write(event(data=data))
    sink.write(event(data=data))
    assert len(logger.lines) == 2


def test_failed_delivery_does_not_consume_transition_or_reminder():
    clock, logger = Clock(), Logger()
    sink = ConsoleSummarySink(logger, admission=ConsoleAdmission(clock=clock))
    for timestamp in [0, 300]:
        clock.now = timestamp
        logger.fail = True
        with pytest.raises(OSError):
            sink.write(event())
        logger.fail = False
        sink.write(event())
    assert len(logger.lines) == 2


def test_scope_storage_is_bounded_and_eviction_and_restart_reemit():
    clock, logger = Clock(), Logger()
    sink = ConsoleSummarySink(
        logger, admission=ConsoleAdmission(clock=clock, capacity=2)
    )
    for bot in ["one", "two", "three", "one"]:
        sink.write(event(bot_id=bot))
    assert len(sink.admission._states) == 2
    assert len(logger.lines) == 4
    ConsoleSummarySink(logger).write(event(bot_id="one"))
    assert len(logger.lines) == 5


@pytest.mark.parametrize(
    "kind",
    [
        EventTypes.FILL_INGESTED,
        EventTypes.EXECUTION_CREATE_FAILED,
        EventTypes.HSL_TRANSITION,
        EventTypes.RISK_INPUT_STATUS,
    ],
)
def test_action_and_numbered_recovery_events_are_never_coalesced(kind):
    logger = Logger()
    sink = ConsoleSummarySink(logger)
    other = replace(event(), event_type=kind)
    sink.write(other)
    sink.write(other)
    assert len(logger.lines) == 2


def test_healthy_state_has_no_extra_periodic_reminder():
    clock, logger = Clock(), Logger()
    sink = ConsoleSummarySink(logger, admission=ConsoleAdmission(clock=clock))
    healthy = replace(
        event(
            data={
                "counts": dict(green=2, red=0, inactive=0, unavailable=0, estimated=0)
            }
        ),
        status="succeeded",
    )
    sink.write(healthy)
    clock.now = 3600
    sink.write(healthy)
    assert len(logger.lines) == 1


def test_missing_account_surface_and_record_budget_are_visible():
    from live.event_bus import format_console_event

    logger = Logger()
    sink = ConsoleSummarySink(logger)
    sink.write(
        event(
            data={
                "observation_status": "stale",
                "account_unavailable": ["positions", "open_orders"],
                "scopes": [
                    dict(symbol="X" * 512, pside="long", unavailable_reason="Y" * 512)
                ],
            }
        )
    )
    assert any("account=positions,open_orders" in line for _, line in logger.lines)
    assert all(
        len("2026-09-25T00:00:00Z WARNING  [" + "x" * 32 + "] " + line) <= 240
        for _, line in logger.lines
    )


def test_repeat_is_admitted_exactly_at_boundary():
    clock, logger = Clock(), Logger()
    sink = ConsoleSummarySink(logger, admission=ConsoleAdmission(clock=clock))
    sink.write(event())
    clock.now = 299.999
    assert sink.write(event()) is None
    clock.now = 300
    assert "repeats=2 over=300s" in sink.write(event())


def test_replaced_observation_is_durable_and_does_not_fake_current_outage():
    clock, logger, durable = Clock(), Logger(), ListEventSink()
    sink = ConsoleSummarySink(logger, admission=ConsoleAdmission(clock=clock))
    pipeline = LiveEventPipeline(console_sink=sink, structured_sinks=[durable])
    current = event(level="info")
    try:
        pipeline.emit(current)
        for n in range(1, 101):
            clock.now = n * 3
            pipeline.emit(
                event(
                    level="warning",
                    data=dict(
                        observation_status="stale",
                        console_replaced_observation=True,
                        stale_reasons=["input_expired"],
                        age_ms=12000,
                    ),
                )
            )
            pipeline.emit(current)
            assert pipeline.flush()
        visible = [line for level, line in logger.lines if level >= 20]
        assert len(durable.events) == 201
        assert all(
            prior.level == "warning" and prior.status == "degraded"
            for prior in durable.events[1::2]
        )
        assert len(visible) == 2
        assert all("observation=current" in line for line in visible)
        assert all("unavailable_scopes=0" in line for line in visible)
        assert any("count=100 max_sample_age=12.0s" in line for _, line in logger.lines)
        # Current staleness and recovery are still immediate.
        pipeline.emit(
            event(
                level="warning",
                data=dict(
                    observation_status="stale", stale_reasons=["input_expired"]
                ),
            )
        )
        pipeline.emit(current)
        assert pipeline.flush()
        visible = [line for level, line in logger.lines if level >= 20]
        assert any("observation=stale" in line for line in visible)
        assert "observation=current" in visible[-1]
    finally:
        pipeline.close()


@pytest.mark.parametrize(
    "change, expected_level",
    [
        ({}, logging.DEBUG),
        (dict(counts=dict(red=1, unavailable=0)), logging.WARNING),
        (dict(account_unavailable=["positions"]), logging.WARNING),
        (dict(stale_reasons=["clock_before_capture"]), logging.WARNING),
        (
            dict(stale_reasons=["input_expired", "account_generation_changed"]),
            logging.WARNING,
        ),
        (dict(counts=dict(red=0, unavailable=1)), logging.WARNING),
        (dict(candle_sources=dict(failure_count=1)), logging.WARNING),
        (dict(raw_pending_scope_count=1), logging.WARNING),
        (dict(raw_pending_scope_count="1"), logging.WARNING),
    ],
)
def test_replacement_marker_only_compacts_pure_expiry(change, expected_level):
    logger = Logger()
    data = dict(
        observation_status="stale",
        console_replaced_observation=True,
        stale_reasons=["input_expired"],
    )
    data.update(change)
    ConsoleSummarySink(logger).write(event(level="warning", data=data))
    assert logger.lines[0][0] == expected_level


def test_routine_refresh_summary_moves_only_console_to_debug():
    logger, durable = Logger(), ListEventSink()
    pipeline = LiveEventPipeline(
        console_sink=ConsoleSummarySink(logger), structured_sinks=[durable]
    )
    try:
        pipeline.emit(
            LiveEvent(
                EventTypes.STATE_REFRESH_TIMING,
                level="info",
                status="succeeded",
                data=dict(summary=True),
            )
        )
        assert pipeline.flush()
        assert durable.events[0].level == "info"
        assert logger.lines[0][0] == 10
    finally:
        pipeline.close()


def test_hsl_complete_reason_survives_console_continuation():
    logger = Logger()
    sink = ConsoleSummarySink(logger)
    reason = "current_balance_does_not_match_required_observation"
    sink.write(
        event(
            data=dict(
                observation_status="stale",
                stale_reasons=[reason],
                scopes=[
                    dict(
                        symbol="BTC/USDT:USDT", pside="long", unavailable_reason=reason
                    )
                ],
            )
        )
    )
    visible = " ".join(line for level, line in logger.lines if level >= 20)
    assert "unavailable_reason=" + reason in visible
    assert "stale_reason=" + reason in visible


def test_long_trailing_records_fit_exchange_user_prefix_without_losing_fields():
    logger = Logger()
    sink = ConsoleSummarySink(logger)
    sink.write(
        LiveEvent(
            EventTypes.TRAILING_STATUS,
            level="info",
            status="succeeded",
            symbol="BTC/USDT:USDT",
            pside="long",
            cycle_id="cy_1234",
            data=dict(
                kind="close",
                trailing_status="waiting_threshold",
                selected_mode="trailing",
                threshold_met=False,
                retracement_met=True,
                threshold_fraction=0.01,
                threshold_price=0.000012345,
                retracement_fraction=0.005,
                retracement_price=0.000012,
                current_price=0.0000123,
            ),
        )
    )
    assert all(
        len("2026-01-01T00:00:00Z WARNING  [" + "x" * 32 + "] " + line) <= 240
        for _, line in logger.lines
    )
    assert "symbol=BTC/USDT:USDT" in " ".join(line for _, line in logger.lines)
    assert "pside=long" in " ".join(line for _, line in logger.lines)
    assert not any(line == "[trailing] pside=long" for _, line in logger.lines)
    assert len(logger.lines) == 1


def test_replaced_samples_do_not_trigger_healthy_reminder():
    clock, logger = Clock(), Logger()
    sink = ConsoleSummarySink(logger, admission=ConsoleAdmission(clock=clock))
    current = replace(event(), status="succeeded")
    stale = event(level="warning", data={
        "observation_status": "stale", "stale_reasons": ["input_expired"],
        "console_replaced_observation": True,
    })
    sink.write(current)
    clock.now = 301
    sink.write(stale)
    sink.write(current)
    assert [level for level, _ in logger.lines] == [logging.INFO, logging.DEBUG]


def test_debug_superseded_pure_expiry_tracks_replaced_samples_without_churn():
    clock, logger, durable = Clock(), Logger(), ListEventSink()
    sink = ConsoleSummarySink(logger, admission=ConsoleAdmission(clock=clock))
    pipeline = LiveEventPipeline(console_sink=sink, structured_sinks=[durable])
    current = replace(event(level="info"), status="succeeded")
    stale = replace(
        event(
            level="debug",
            data={
                "observation_status": "stale",
                "stale_reasons": ["input_expired"],
                "console_replaced_observation": True,
                "age_ms": 9500,
            },
        ),
        status="succeeded",
    )
    try:
        pipeline.emit(current)
        for n in range(1, 5):
            clock.now = n * 100
            pipeline.emit(stale)
            pipeline.emit(current)
            assert pipeline.flush()
        assert [level for level, _ in logger.lines] == [
            logging.INFO,
            logging.DEBUG,
            logging.DEBUG,
            logging.DEBUG,
            logging.DEBUG,
        ]
        assert all(
            item.level == "debug" and item.status == "succeeded"
            for item in durable.events[1::2]
        )
        # Next visible transition still reports the bounded replaced_samples count at DEBUG.
        changed = event(
            level="warning",
            data={"console_state": "b" * 64, "observation_status": "stale", "stale_reasons": ["input_expired"]},
        )
        pipeline.emit(changed)
        assert pipeline.flush()
        assert any(
            level == logging.DEBUG and "count=4 max_sample_age=9.5s" in line
            for level, line in logger.lines
        )
    finally:
        pipeline.close()


def test_hsl_reminder_keeps_repeat_suffix_on_warning_after_superseded_sample():
    clock = Clock()
    logger = Logger()
    sink = ConsoleSummarySink(logger=logger, admission=ConsoleAdmission(clock=clock))
    degraded = event(
        level="warning",
        data={"console_state": "b" * 64, "observation_status": "stale", "stale_reasons": ["input_expired"]},
    )
    superseded = replace(
        event(
            level="debug",
            data={
                "console_state": "b" * 64,
                "observation_status": "stale",
                "stale_reasons": ["input_expired"],
                "console_replaced_observation": True,
                "age_ms": 9500,
            },
        ),
        status="succeeded",
    )
    sink.write(degraded)
    clock.now = 60.0
    sink.write(superseded)
    clock.now = 180.0
    sink.write(degraded)
    clock.now = 300.0
    sink.write(degraded)

    warnings = [line for level, line in logger.lines if level == logging.WARNING]
    debugs = [line for level, line in logger.lines if level == logging.DEBUG]
    assert len(warnings) == 2
    assert "repeats=2 over=300s" in warnings[-1]
    assert any("prior observations replaced; count=1 max_sample_age=9.5s" in line for line in debugs)


def test_emit_event_isolates_debug_breadcrumb_logging_failure(monkeypatch):
    from types import SimpleNamespace
    import live.event_bus as event_bus

    class _FailingPipeline:
        def emit(self, _event, **_kwargs):
            raise RuntimeError("pipeline down")

    def _boom(*_args, **_kwargs):
        raise ValueError("I/O operation on closed file.")

    monkeypatch.setattr(event_bus.logging, "debug", _boom)
    bot = SimpleNamespace(_live_event_pipeline=_FailingPipeline())
    assert event_bus.emit_event(bot, LiveEvent(EventTypes.SNAPSHOT_BUILT)) is None


def test_configure_logging_isolates_closed_stderr_so_file_handler_receives_risk_warning_once(
    tmp_path, monkeypatch
):
    import io
    import sys
    from logging_setup import configure_logging
    from live.event_bus import ConsoleSummarySink, ListEventSink, LiveEventPipeline

    log_path = tmp_path / "bot.log"
    closed_stderr = io.StringIO()
    closed_stderr.close()
    monkeypatch.setattr(sys, "stderr", closed_stderr)
    root = logging.getLogger()
    orig_handlers = list(root.handlers)
    orig_level = root.level
    try:
        configure_logging(debug=1, log_file=str(log_path), stream=True, rotation=True)
        monitor = ListEventSink()
        pipeline = LiveEventPipeline(
            console_sink=ConsoleSummarySink(logger=logging.getLogger("passivbot.test.closed_stderr")),
            monitor_sinks=[monitor],
        )
        try:
            pipeline.emit(
                LiveEvent(
                    EventTypes.RISK_INPUT_STATUS,
                    level="warning",
                    status="degraded",
                    data={"symbol": "BTC/USDT:USDT", "reason": "quote_stale"},
                )
            )
            assert pipeline.flush(timeout=2.0)
        finally:
            assert pipeline.close(timeout=2.0)
        for handler in root.handlers:
            handler.flush()
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            handler.close()
        for handler in orig_handlers:
            root.addHandler(handler)
        root.setLevel(orig_level)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "WARNING" in lines[0]
    assert any(ev.event_type == EventTypes.RISK_INPUT_STATUS for ev in monitor.events)


def test_r7_overlapping_resting_close_throttled_and_debug_detail_failure_does_not_duplicate_hsl():
    import threading
    from live.event_bus import ReasonCodes

    # 1. Two overlapping identical resting-close events emit only ONE console record even when
    #    a concurrent changed signature overlaps in flight.
    entered1 = threading.Event()
    entered_changed = threading.Event()
    release = threading.Event()
    written = []

    class _BlockingConsole:
        def write(self, ev):
            written.append(ev.data.get("orders_digest"))
            if ev.data.get("orders_digest") == "d1":
                entered1.set()
            else:
                entered_changed.set()
            assert release.wait(timeout=2.0)

    pipeline = LiveEventPipeline(console_sink=_BlockingConsole(), start=False)
    ev1 = LiveEvent(
        EventTypes.RESTING_CLOSE_PRESERVED,
        level="warning",
        symbol="BTC/USDT:USDT",
        pside="long",
        reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
        ts_ms=1_700_000_000_000,
        data={"position_qty": 1.0, "order_count": 1, "remaining_qty": 1.0, "orders_digest": "d1"},
    )
    ev_changed = replace(
        ev1,
        ts_ms=1_700_000_000_500,
        data={"position_qty": 1.0, "order_count": 2, "remaining_qty": 1.0, "orders_digest": "d2"},
    )
    ev1_dup = replace(ev1, ts_ms=1_700_000_001_000)
    t1 = threading.Thread(target=pipeline.emit, args=(ev1,))
    t_chg = threading.Thread(target=pipeline.emit, args=(ev_changed,))
    t1.start()
    assert entered1.wait(timeout=2.0)
    t_chg.start()
    assert entered_changed.wait(timeout=2.0)
    pipeline.emit(ev1_dup)
    release.set()
    t1.join(timeout=2.0)
    t_chg.join(timeout=2.0)
    assert sorted(written) == ["d1", "d2"]

    # 2. Failing DEBUG detail after WARNING succeeds must neither raise nor duplicate WARNING.
    clock = Clock()
    warn_lines = []
    fail_debug = [True]

    class _FailDebugLogger:
        def log(self, level, msg):
            if level == logging.DEBUG and "prior observations replaced" in msg and fail_debug[0]:
                fail_debug[0] = False
                raise OSError("debug write failed")
            if level == logging.WARNING:
                warn_lines.append(msg)

    sink = ConsoleSummarySink(logger=_FailDebugLogger(), admission=ConsoleAdmission(clock=clock))
    superseded = replace(
        event(
            level="debug",
            data={
                "console_state": "c" * 64,
                "observation_status": "stale",
                "stale_reasons": ["input_expired"],
                "console_replaced_observation": True,
                "age_ms": 5000,
            },
        ),
        status="succeeded",
    )
    degraded = event(
        level="warning",
        data={"console_state": "c" * 64, "observation_status": "stale", "stale_reasons": ["input_expired"]},
    )
    sink.write(superseded)
    clock.now = 10.0
    assert sink.write(degraded) is not None
    clock.now = 11.0
    sink.write(degraded)
    assert len(warn_lines) == 1
