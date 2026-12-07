"""Startup side activity: structured `bot.started` facts, console projection, and banner parity."""

import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import passivbot as passivbot_module
from live.event_bus import (
    ConsoleSummarySink,
    EventRoute,
    EventTypes,
    ListEventSink,
    LiveEvent,
    LiveEventPipeline,
    format_console_event,
)
from passivbot import Passivbot


def _make_bot(
    *,
    long_enabled: bool,
    short_enabled: bool,
    long_positions: float = 2,
    short_positions: float = 2,
    long_twel: float = 1.0,
    short_twel: float = 1.0,
    bot_value=None,
):
    values = {
        ("long", "n_positions"): long_positions,
        ("short", "n_positions"): short_positions,
        ("long", "total_wallet_exposure_limit_ratio"): long_twel,
        ("short", "total_wallet_exposure_limit_ratio"): short_twel,
    }
    return SimpleNamespace(
        user="offline_fixture",
        exchange="fake",
        config={
            "bot": {
                "long": {"enabled": long_enabled},
                "short": {"enabled": short_enabled},
            }
        },
        bot_value=bot_value or (lambda side, key: values[(side, key)]),
        _live_market_orders_allowed=lambda: False,
        runtime_identity=SimpleNamespace(
            run_id="r" * 32,
            passivbot_version="9.0.0",
            python_git_dirty=False,
            python_git_commit="a" * 40,
            config_sha256="b" * 64,
            rust_source_sha256="c" * 64,
            rust_artifact_sha256="d" * 64,
            to_dict=lambda: {"schema_version": 1, "run_id": "r" * 32},
        ),
    )


def _make_start_bot_instance(
    *,
    long_enabled: bool,
    short_enabled: bool,
    long_positions: float,
    short_positions: float,
    long_twel: float,
    short_twel: float,
    console_sink=None,
    live_event_console_enabled: bool = False,
):
    bot = Passivbot.__new__(Passivbot)
    bot.user = "offline_fixture"
    bot.exchange = "fake"
    bot.quote = "USDT"
    bot.user_info = {"exchange": "fake"}
    bot.start_time_ms = 1_700_000_000_000
    bot.debug_mode = False
    bot.stop_signal_received = False
    bot._runtime_manifest_written = True
    bot._bot_ready = False
    bot._log_silence_watchdog_stage = "idle"
    bot.config = {
        "bot": {
            "long": {
                "enabled": long_enabled,
                "risk": {
                    "max_positions": long_positions,
                    "total_wallet_exposure_limit_ratio": long_twel,
                },
            },
            "short": {
                "enabled": short_enabled,
                "risk": {
                    "max_positions": short_positions,
                    "total_wallet_exposure_limit_ratio": short_twel,
                },
            },
            "portfolio": {
                "execution": {
                    "market_orders_allowed": False,
                }
            },
        },
        "live": {},
    }
    bot.runtime_identity = SimpleNamespace(
        run_id="r" * 32,
        passivbot_version="9.0.0",
        python_git_dirty=False,
        python_git_commit="a" * 40,
        config_sha256="b" * 64,
        rust_source_sha256="c" * 64,
        rust_artifact_sha256="d" * 64,
        to_dict=lambda: {"schema_version": 1, "run_id": "r" * 32},
    )
    list_sink = ListEventSink()
    bot.live_event_console_enabled = live_event_console_enabled
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=(list_sink,),
        console_sink=console_sink,
    )
    monitor_events = []
    bot._monitor_record_event = lambda *args, **kwargs: monitor_events.append((args, kwargs))
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._sleep_unless_shutdown = AsyncMock()
    return bot, list_sink, monitor_events


@pytest.mark.parametrize(
    "long_enabled,short_enabled,mode",
    [
        (True, False, "LONG only"),
        (False, True, "SHORT only"),
        (True, True, "LONG + SHORT"),
        (False, False, "DISABLED"),
    ],
)
def test_startup_banner_reports_active_and_disabled_sides(
    caplog, long_enabled, short_enabled, mode
):
    queried_sides = []

    def bot_value(side, key):
        queried_sides.append(side)
        return {"total_wallet_exposure_limit_ratio": 1.0, "n_positions": 2}[key]

    bot = _make_bot(
        long_enabled=long_enabled,
        short_enabled=short_enabled,
        bot_value=bot_value,
    )
    with caplog.at_level(logging.INFO):
        Passivbot._log_startup_banner(bot)

    assert f"Mode: {mode} " in caplog.text
    long_positions = "2" if long_enabled else "disabled"
    short_positions = "2" if short_enabled else "disabled"
    long_twel = "100%" if long_enabled else "disabled"
    short_twel = "100%" if short_enabled else "disabled"
    assert f"Max positions: L:{long_positions} S:{short_positions}" in caplog.text
    assert f"TWEL: L:{long_twel} S:{short_twel}" in caplog.text
    assert (
        f"Long: {'enabled' if long_enabled else 'disabled'}; "
        f"Short: {'enabled' if short_enabled else 'disabled'}"
    ) in caplog.text
    assert ("held-position management follows configured modes" in caplog.text) is (
        not long_enabled and not short_enabled
    )
    expected_queried = {
        side
        for side, enabled in (("long", long_enabled), ("short", short_enabled))
        if enabled
    }
    assert set(queried_sides) == expected_queried


@pytest.mark.parametrize(
    "long_enabled,short_enabled,long_pos,short_pos,long_twel,short_twel,"
    "expected_mode,expected_positions,expected_twel,expected_activation,expect_no_entries_notice",
    [
        (
            True,
            True,
            14,
            1,
            1.35,
            0.0,
            "LONG only",
            "L:14 S:inactive",
            "L:135% S:inactive",
            "Long: enabled; Short: enabled (inactive: TWEL=0%)",
            False,
        ),
        (
            True,
            True,
            0,
            2,
            1.0,
            0.5,
            "SHORT only",
            "L:inactive S:2",
            "L:inactive S:50%",
            "Long: enabled (inactive: max_positions=0); Short: enabled",
            False,
        ),
        (
            True,
            False,
            2,
            0,
            0.0,
            0.0,
            "DISABLED",
            "L:inactive S:disabled",
            "L:inactive S:disabled",
            "Long: enabled (inactive: TWEL=0%); Short: disabled",
            True,
        ),
        (
            True,
            False,
            0,
            0,
            0.0,
            0.0,
            "DISABLED",
            "L:inactive S:disabled",
            "L:inactive S:disabled",
            "Long: enabled (inactive: max_positions=0, TWEL=0%); Short: disabled",
            True,
        ),
        (
            True,
            True,
            0.4,
            1,
            1.0,
            float("nan"),
            "DISABLED",
            "L:inactive S:inactive",
            "L:inactive S:inactive",
            "Long: enabled (inactive: max_positions=0); Short: enabled (inactive: TWEL=non-finite)",
            True,
        ),
    ],
)
def test_startup_banner_marks_enabled_zero_capacity_sides_inactive(
    caplog,
    long_enabled,
    short_enabled,
    long_pos,
    short_pos,
    long_twel,
    short_twel,
    expected_mode,
    expected_positions,
    expected_twel,
    expected_activation,
    expect_no_entries_notice,
):
    bot = _make_bot(
        long_enabled=long_enabled,
        short_enabled=short_enabled,
        long_positions=long_pos,
        short_positions=short_pos,
        long_twel=long_twel,
        short_twel=short_twel,
    )
    with caplog.at_level(logging.INFO):
        Passivbot._log_startup_banner(bot)

    assert f"Mode: {expected_mode} " in caplog.text
    assert f"Max positions: {expected_positions}" in caplog.text
    assert f"TWEL: {expected_twel}" in caplog.text
    assert f"[boot] side activation | {expected_activation}" in caplog.text
    assert (
        "held-position management follows configured modes" in caplog.text
    ) is expect_no_entries_notice


@pytest.mark.parametrize(
    "enabled,n_positions,twel,expected",
    [
        (True, 2, 1.0, True),
        (False, 2, 1.0, False),
        (True, 1, 0.0, False),
        (True, 0, 1.0, False),
        (True, 0.4, 1.0, False),
        (True, -1, 1.0, False),
        (True, 1, -0.5, False),
        (True, float("inf"), 1.0, False),
        (True, 1, float("inf"), False),
        (True, float("nan"), 1.0, False),
        (True, 1, float("nan"), False),
    ],
)
def test_startup_side_activity_matches_is_pside_enabled(
    enabled, n_positions, twel, expected
):
    bot = _make_bot(
        long_enabled=enabled,
        short_enabled=False,
        long_positions=n_positions,
        long_twel=twel,
    )
    observation = Passivbot._build_startup_side_activity(bot)
    assert Passivbot.is_pside_enabled(bot, "long") is expected
    assert observation["sides"]["long"]["active"] is expected
    assert observation["sides"]["long"]["enabled"] is enabled
    # Bounded payload must always remain strictly JSON-serializable without NaN/Inf.
    json.dumps(observation, allow_nan=False)


def test_format_console_event_bot_started_projection():
    legacy = LiveEvent(EventTypes.BOT_STARTED, status="started", data={})
    assert format_console_event(legacy) == "[bot] started"

    long_only_inactive_short = LiveEvent(
        EventTypes.BOT_STARTED,
        status="started",
        data={
            "side_activity": {
                "mode": "LONG only",
                "entries_active": True,
                "sides": {
                    "long": {
                        "enabled": True,
                        "active": True,
                        "max_positions": 14,
                        "total_wallet_exposure_limit_ratio": 1.35,
                        "inactive_reasons": [],
                    },
                    "short": {
                        "enabled": True,
                        "active": False,
                        "max_positions": 1,
                        "total_wallet_exposure_limit_ratio": 0.0,
                        "inactive_reasons": ["twel_zero"],
                    },
                },
            }
        },
    )
    rendered = format_console_event(long_only_inactive_short)
    assert rendered == "[bot] started | Long: enabled; Short: enabled (inactive: TWEL=0%)"
    assert len(rendered) <= 240

    both_inactive = LiveEvent(
        EventTypes.BOT_STARTED,
        status="started",
        data={
            "side_activity": {
                "mode": "DISABLED",
                "entries_active": False,
                "sides": {
                    "long": {
                        "enabled": True,
                        "active": False,
                        "max_positions": 0,
                        "total_wallet_exposure_limit_ratio": 0.0,
                        "inactive_reasons": ["max_positions_zero", "twel_zero"],
                    },
                    "short": {
                        "enabled": False,
                        "active": False,
                        "max_positions": None,
                        "total_wallet_exposure_limit_ratio": None,
                        "inactive_reasons": ["side_disabled"],
                    },
                },
            }
        },
    )
    rendered_disabled = format_console_event(both_inactive)
    assert (
        rendered_disabled
        == "[bot] started | Long: enabled (inactive: max_positions=0, TWEL=0%); Short: disabled; "
        "entries disabled on both sides; held-position management follows configured modes"
    )
    assert len(rendered_disabled) <= 240


@pytest.mark.asyncio
async def test_start_bot_emits_side_activity_in_bot_started_before_banner_without_console(
    monkeypatch, caplog
):
    bot, list_sink, monitor_events = _make_start_bot_instance(
        long_enabled=True,
        short_enabled=False,
        long_positions=1,
        short_positions=0,
        long_twel=0.0,
        short_twel=0.0,
        console_sink=None,
        live_event_console_enabled=False,
    )
    call_order = []
    original_emit = bot._emit_live_event
    original_banner = bot._log_startup_banner

    def recording_emit(event_type, *args, **kwargs):
        call_order.append(("event", event_type))
        return original_emit(event_type, *args, **kwargs)

    def recording_banner():
        call_order.append(("banner", None))
        return original_banner()

    bot._emit_live_event = recording_emit
    bot._log_startup_banner = recording_banner

    async def stop_after_start(*args, **kwargs):
        bot.stop_signal_received = True

    monkeypatch.setattr(passivbot_module, "format_approved_ignored_coins", stop_after_start)

    try:
        with caplog.at_level(logging.INFO):
            await bot.start_bot()
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
    finally:
        bot._live_event_pipeline.close()

    bot_started_events = [
        ev for ev in list_sink.events if ev.event_type == EventTypes.BOT_STARTED
    ]
    assert len(bot_started_events) == 1
    side_activity = bot_started_events[0].data["side_activity"]
    assert side_activity == {
        "mode": "DISABLED",
        "entries_active": False,
        "sides": {
            "long": {
                "enabled": True,
                "active": False,
                "max_positions": 1,
                "total_wallet_exposure_limit_ratio": 0.0,
                "inactive_reasons": ["twel_zero"],
            },
            "short": {
                "enabled": False,
                "active": False,
                "max_positions": None,
                "total_wallet_exposure_limit_ratio": None,
                "inactive_reasons": ["side_disabled"],
            },
        },
    }
    assert monitor_events[0][0][0] == "bot.start"
    assert monitor_events[0][0][2]["side_activity"] == side_activity
    assert call_order.index(("event", EventTypes.BOT_STARTED)) < call_order.index(
        ("banner", None)
    )
    # Console sink was unavailable, so legacy fallback lines render the same observation.
    assert "Mode: DISABLED " in caplog.text
    assert "Max positions: L:inactive S:disabled" in caplog.text
    assert "[boot] side activation | Long: enabled (inactive: TWEL=0%); Short: disabled" in caplog.text
    assert "held-position management follows configured modes" in caplog.text


@pytest.mark.asyncio
async def test_start_bot_projects_side_activity_via_console_sink_without_duplicate_fallback(
    monkeypatch, caplog
):
    console_logger = logging.getLogger("test.startup.side_activity.console")
    bot, list_sink, _ = _make_start_bot_instance(
        long_enabled=True,
        short_enabled=True,
        long_positions=14,
        short_positions=1,
        long_twel=1.35,
        short_twel=0.0,
        console_sink=ConsoleSummarySink(logger=console_logger),
        live_event_console_enabled=True,
    )

    async def stop_after_start(*args, **kwargs):
        bot.stop_signal_received = True

    monkeypatch.setattr(passivbot_module, "format_approved_ignored_coins", stop_after_start)

    try:
        with caplog.at_level(logging.INFO):
            await bot.start_bot()
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
    finally:
        bot._live_event_pipeline.close()

    bot_started_events = [
        ev for ev in list_sink.events if ev.event_type == EventTypes.BOT_STARTED
    ]
    assert len(bot_started_events) == 1
    assert bot_started_events[0].data["side_activity"]["mode"] == "LONG only"
    assert bot_started_events[0].data["side_activity"]["sides"]["short"]["inactive_reasons"] == [
        "twel_zero"
    ]
    assert (
        "[bot] started | Long: enabled; Short: enabled (inactive: TWEL=0%)"
        in caplog.text
    )
    assert "Mode: LONG only " in caplog.text
    assert "Max positions: L:14 S:inactive" in caplog.text
    assert "TWEL: L:135% S:inactive" in caplog.text
    # No duplicate legacy fallback alongside the healthy structured console projection.
    assert "[boot] side activation |" not in caplog.text


@pytest.mark.asyncio
async def test_start_bot_preserves_fallback_when_console_sink_throws(
    monkeypatch, caplog
):
    class FailingConsoleSink:
        def write(self, event):
            raise RuntimeError("console sink boom")

    bot, list_sink, _ = _make_start_bot_instance(
        long_enabled=True,
        short_enabled=False,
        long_positions=1,
        short_positions=0,
        long_twel=0.0,
        short_twel=0.0,
        console_sink=FailingConsoleSink(),
        live_event_console_enabled=True,
    )

    async def stop_after_start(*args, **kwargs):
        bot.stop_signal_received = True

    monkeypatch.setattr(passivbot_module, "format_approved_ignored_coins", stop_after_start)

    try:
        with caplog.at_level(logging.INFO):
            await bot.start_bot()
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
    finally:
        bot._live_event_pipeline.close()

    bot_started_events = [
        ev for ev in list_sink.events if ev.event_type == EventTypes.BOT_STARTED
    ]
    assert len(bot_started_events) == 1
    assert bot_started_events[0].data["side_activity"]["sides"]["long"][
        "inactive_reasons"
    ] == ["twel_zero"]
    assert "Mode: DISABLED " in caplog.text
    assert (
        "[boot] side activation | Long: enabled (inactive: TWEL=0%); Short: disabled"
        in caplog.text
    )
    assert "held-position management follows configured modes" in caplog.text


@pytest.mark.asyncio
async def test_start_bot_does_not_duplicate_fallback_on_unrelated_worker_console_error(
    monkeypatch, caplog
):
    console_logger = logging.getLogger("test.startup.side_activity.overlap")
    base_console = ConsoleSummarySink(logger=console_logger)
    degraded_counted = threading.Event()
    bot_started_written = threading.Event()

    class FailingMonitorSink:
        def write(self, event):
            if event.event_type == EventTypes.RUNTIME_STARTED:
                raise RuntimeError("monitor write boom")
            return event

    class OverlappingConsoleSink:
        def write(self, event):
            if event.event_type == EventTypes.SINK_DEGRADED:
                bot_started_written.wait(timeout=2.0)
                raise RuntimeError("degraded console write boom")
            written = base_console.write(event)
            if event.event_type == EventTypes.BOT_STARTED:
                bot_started_written.set()
                assert degraded_counted.wait(timeout=2.0)
            return written

    bot, list_sink, _ = _make_start_bot_instance(
        long_enabled=True,
        short_enabled=False,
        long_positions=1,
        short_positions=0,
        long_twel=0.0,
        short_twel=0.0,
        console_sink=None,
        live_event_console_enabled=True,
    )
    bot._live_event_pipeline.close()
    list_sink = ListEventSink()
    pipeline = LiveEventPipeline(
        structured_sinks=(list_sink,),
        monitor_sinks=(FailingMonitorSink(),),
        console_sink=OverlappingConsoleSink(),
    )
    original_record_degraded = pipeline._record_degraded

    def recording_record_degraded(*args, **kwargs):
        try:
            return original_record_degraded(*args, **kwargs)
        finally:
            degraded_counted.set()

    pipeline._record_degraded = recording_record_degraded
    bot._live_event_pipeline = pipeline

    async def stop_after_start(*args, **kwargs):
        bot.stop_signal_received = True

    monkeypatch.setattr(passivbot_module, "format_approved_ignored_coins", stop_after_start)

    try:
        with caplog.at_level(logging.INFO):
            await bot.start_bot()
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
    finally:
        bot._live_event_pipeline.close()

    assert bot._live_event_pipeline.sink_error_counters["console"] >= 1
    assert (
        "[bot] started | Long: enabled (inactive: TWEL=0%); Short: disabled; "
        "entries disabled on both sides; held-position management follows configured modes"
        in caplog.text
    )
    assert "[boot] side activation |" not in caplog.text


@pytest.mark.asyncio
async def test_start_bot_preserves_fallback_when_bot_started_console_is_throttled(
    monkeypatch, caplog
):
    console_logger = logging.getLogger("test.startup.side_activity.throttled")
    bot, list_sink, _ = _make_start_bot_instance(
        long_enabled=True,
        short_enabled=False,
        long_positions=1,
        short_positions=0,
        long_twel=0.0,
        short_twel=0.0,
        console_sink=None,
        live_event_console_enabled=True,
    )
    bot._live_event_pipeline.close()
    list_sink = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=(list_sink,),
        console_sink=ConsoleSummarySink(logger=console_logger),
        routes={
            EventTypes.BOT_STARTED: EventRoute(
                structured=True,
                monitor=True,
                console=True,
                text=True,
                throttle_interval_ms=60_000,
            )
        },
    )
    # Prime the throttle window so the real startup bot.started console write is skipped.
    first = bot._live_event_pipeline.emit(
        LiveEvent(EventTypes.BOT_STARTED, status="started", data={})
    )
    assert bot._live_event_pipeline.was_delivered_to_console(first) is True

    async def stop_after_start(*args, **kwargs):
        bot.stop_signal_received = True

    monkeypatch.setattr(passivbot_module, "format_approved_ignored_coins", stop_after_start)

    try:
        with caplog.at_level(logging.INFO):
            await bot.start_bot()
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
    finally:
        bot._live_event_pipeline.close()

    assert (
        "[boot] side activation | Long: enabled (inactive: TWEL=0%); Short: disabled"
        in caplog.text
    )
    assert "held-position management follows configured modes" in caplog.text
