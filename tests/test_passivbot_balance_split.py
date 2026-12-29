import asyncio
import contextlib
import inspect
import json
import logging
import signal
import sys
import time
import types
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from weakref import ref

import numpy as np
import pytest
from passivbot_exceptions import FatalBotException
from live.event_bus import (
    DEFAULT_ROUTES,
    EventTags,
    EventTypes,
    format_console_event,
    ListEventSink,
    LiveEvent,
    LiveEventPipeline,
    ReasonCodes,
)

# Stub passivbot_rust before importing passivbot to avoid native dependency during unit test.
sys.modules.setdefault(
    "passivbot_rust",
    types.SimpleNamespace(
        qty_to_cost=lambda *args, **kwargs: 0.0,
        round_dynamic=lambda x, y=None: x,
        calc_order_price_gap_fraction=lambda *args, **kwargs: 0.0,
        hysteresis=lambda x, y, z: x,
    ),
)

from passivbot import Passivbot, _parse_balance_override
import passivbot as passivbot_module
import fill_events_manager as fem
from config import get_template_config, prepare_config
from config.schema import get_expanded_config_prototype
from freshness_ledger import ACCOUNT_SURFACES, FreshnessLedger
from logging_setup import DEFAULT_DATEFMT, DEFAULT_FORMAT_WITH_PREFIX
from market_snapshot import MarketSnapshot
from planning_snapshot import (
    PlanningMarketSnapshot,
    PlanningSnapshot,
    PlanningSurfaceStamp,
)
from runtime_identity import RuntimeIdentity
from exchanges.binance import BinanceBot
from live.balance_composition import (
    balance_composition_signature,
    normalize_okx_balance_composition,
)
from live.data_packets import stable_hash
from live.state_refresh import AuthoritativeSurfaceUnavailable


def _unit_config(patch):
    config = get_expanded_config_prototype()

    def merge(target, values):
        for key, value in values.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = deepcopy(value)

    merge(config, patch)
    from config.shared_bot import inject_flattened_shared_bot_side

    for side in ("long", "short"):
        inject_flattened_shared_bot_side(config["bot"][side])
    return config


def _gate_history_config(patch, *, memory_span_minutes=None):
    """Exercise the shared memory through the gate with auto-unstuck disabled."""
    patch = deepcopy(patch)
    bot = patch.setdefault("bot", {})
    policy = bot.setdefault("portfolio", {}).setdefault("risk", {}).setdefault("loss_realization", {})
    policy["loss_gate"] = {"enabled": True, "max_realized_drawdown_fraction": 0.5}
    if memory_span_minutes is not None:
        policy["memory_ema_span_minutes"] = memory_span_minutes
    for side in ("long", "short"):
        risk = bot.setdefault(side, {}).setdefault("risk", {})
        risk.setdefault("unstuck", {})["enabled"] = False
        if memory_span_minutes is not None:
            risk.setdefault("hsl", {})["memory_ema_span_minutes"] = memory_span_minutes
    return _unit_config(patch)


def _unit_bot():
    bot = Passivbot.__new__(Passivbot)
    bot.config = _unit_config({})
    bot.c_mults = {}
    bot.coin_overrides = {}
    return bot


TEST_RUNTIME_IDENTITY = RuntimeIdentity(
    schema_version=1,
    run_id="a" * 32,
    started_at_ms=1_700_000_000_000,
    passivbot_version="test",
    python_git_commit="b" * 40,
    python_git_dirty=False,
    config_sha256="c" * 64,
    rust_crate_version="test",
    rust_source_sha256="d" * 64,
    rust_artifact_sha256="e" * 64,
)


@pytest.mark.parametrize(
    "raw_value",
    [True, False, 0.0, -1.0, float("nan"), float("inf"), "not-a-number"],
)
def test_parse_balance_override_rejects_invalid_raw_values(raw_value):
    with pytest.raises(
        ValueError,
        match="balance_override must be a positive finite numeric value",
    ):
        _parse_balance_override(raw_value)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [(None, None), ("", None), ("100.5", 100.5), (100.5, 100.5)],
)
def test_parse_balance_override_accepts_disabled_and_positive_values(
    raw_value, expected
):
    assert _parse_balance_override(raw_value) == expected


def test_passivbot_init_rejects_boolean_balance_override_before_coercion(monkeypatch):
    config = get_expanded_config_prototype()
    config["live"]["account"]["user"] = "test_user"
    config["live"]["account"]["balance_override"] = True
    monkeypatch.setattr(
        passivbot_module,
        "load_user_info",
        lambda _user: {"exchange": "bitunix"},
    )
    monkeypatch.setattr(passivbot_module, "load_broker_code", lambda _exchange: "")
    monkeypatch.setattr(
        passivbot_module,
        "resolve_custom_endpoint_override",
        lambda _exchange: None,
    )

    with pytest.raises(
        ValueError,
        match="balance_override must be a positive finite numeric value",
    ):
        Passivbot(config)


@pytest.mark.asyncio
async def test_staged_balance_override_bypasses_exchange_fetch_and_deferred_state():
    from live import state_refresh

    bot = SimpleNamespace(
        balance_override=123.0,
        get_raw_balance=lambda: 7.0,
        fetch_balance=AsyncMock(
            side_effect=AuthoritativeSurfaceUnavailable(
                "balance", "balance_consistency_check"
            )
        ),
    )

    raw, composition, balance = await state_refresh.capture_balance_staged_snapshot(bot)

    assert raw is None
    assert balance == 7.0
    assert composition["reason"] == "balance_override"
    bot.fetch_balance.assert_not_awaited()


def _empty_orchestrator_output(payload: dict, diagnostics: dict | None = None) -> str:
    global_bot_params = payload.get("global", {}).get("global_bot_params", {})
    symbol_states = []
    for symbol in payload.get("symbols", []):
        row = {"symbol_idx": symbol["symbol_idx"]}
        for pside in ("long", "short"):
            input_mode = symbol[pside].get("mode")
            position_size = float(symbol[pside]["position"]["size"])
            has_position = position_size != 0.0
            selection_effective_mode = (
                "normal"
                if input_mode is None
                or (input_mode == "graceful_stop" and has_position)
                else input_mode
            )
            side_params = global_bot_params[pside]
            global_side_enabled = (
                float(side_params["total_wallet_exposure_limit_ratio"]) > 0.0
                and int(side_params["n_positions"]) > 0
            )
            effective_mode = (
                selection_effective_mode if global_side_enabled else "manual"
            )
            symbol_side_eligible = (
                bool(symbol.get("tradable", False))
                and float(symbol[pside]["bot_params"]["wallet_exposure_limit_ratio"]) != 0.0
            )
            active = symbol_side_eligible and (
                (has_position and selection_effective_mode != "manual")
                or (
                    not has_position
                    and global_side_enabled
                    and selection_effective_mode == "normal"
                )
            )
            row[pside] = {
                "input_mode": input_mode,
                "effective_mode": effective_mode,
                "active": active,
                "allow_initial": active and effective_mode == "normal",
            }
        symbol_states.append(row)
    out_diagnostics = dict(diagnostics or {})
    out_diagnostics.setdefault("warnings", [])
    out_diagnostics["symbol_states"] = symbol_states
    out_diagnostics.setdefault("loss_gate_blocks", [])
    out_diagnostics.setdefault("close_allocations", [])
    out_diagnostics.setdefault("min_effective_cost_blocks", [])
    out_diagnostics.setdefault("forager_selections", [])
    return json.dumps({"orders": [], "diagnostics": out_diagnostics})


def _set_authoritative_epoch_state(
    bot,
    *,
    epoch: int = 1,
    fresh: set[str] | frozenset[str] = frozenset(),
    changed: set[str] | frozenset[str] = frozenset(),
) -> FreshnessLedger:
    """Seed one internally consistent authoritative cohort for focused tests."""
    fresh_surfaces = set(fresh) | set(changed)
    ledger = FreshnessLedger(now_ms=0)
    previous_epoch = max(0, int(epoch) - 1)
    ledger.epoch = previous_epoch
    for surface in fresh_surfaces:
        ledger.stamp(
            surface,
            (surface, "baseline"),
            now_ms=1,
            epoch=previous_epoch,
        )
    ledger.epoch = int(epoch)
    for surface in fresh_surfaces:
        signature = (surface, "changed" if surface in changed else "baseline")
        ledger.stamp(surface, signature, now_ms=2, epoch=epoch)
    bot.freshness_ledger = ledger
    return ledger


def _hostile_runtime_error(detail: str) -> RuntimeError:
    error_cls = type("ApiKeySecretError", (RuntimeError,), {})
    return error_cls(detail)


def _with_fill_coverage_api(manager):
    if getattr(manager, "cache", None) is None:

        class _CoverageCache:
            def load_metadata(self):
                events = list(manager.get_events())
                timestamps = [
                    int(getattr(event, "timestamp", 0) or 0) for event in events
                ]
                return {
                    "covered_start_ms": 0,
                    "oldest_event_ts": min(timestamps, default=0),
                    "newest_event_ts": max(timestamps, default=0),
                    "history_scope": manager.get_history_scope(),
                    "known_gaps": [],
                }

            def get_known_gaps(self):
                return []

        manager.cache = _CoverageCache()
    if not hasattr(manager, "_events"):
        manager._events = list(manager.get_events())
    manager.get_coverage_status = types.MethodType(
        fem.FillEventsManager.get_coverage_status,
        manager,
    )
    return manager


def test_passivbot_fill_coverage_status_delegates_to_manager():
    expected = {
        "ready": False,
        "reason": "cache_metadata_event_mismatch",
        "history_scope": "window",
        "covered_start_ms": 100,
        "oldest_event_ts": 200,
    }
    get_coverage_status = MagicMock(return_value=expected)
    bot = _unit_bot()
    bot._pnls_manager = SimpleNamespace(get_coverage_status=get_coverage_status)

    assert bot._fill_history_coverage_status(start_ms=100, end_ms=300) == expected
    get_coverage_status.assert_called_once_with(start_ms=100, end_ms=300)


def test_incomplete_history_override_does_not_accept_contradictory_cache_evidence():
    bot = _unit_bot()
    bot._pnls_manager = SimpleNamespace(
        get_coverage_status=lambda **_kwargs: {
            "ready": False,
            "reason": "cache_metadata_event_mismatch",
            "history_scope": "window",
            "covered_start_ms": 100,
            "oldest_event_ts": 200,
        }
    )

    with pytest.raises(fem.FillEventCacheContractError):
        bot._assert_pnl_history_safe_for_risk(
            [],
            context="test",
            start_ms=100,
            end_ms=300,
            allow_incomplete=True,
        )


@pytest.mark.asyncio
async def test_calc_upnl_sum_redacts_failure_and_returns_zero(
    caplog, capsys, monkeypatch
):
    bot = _unit_bot()
    symbol = "BTC/USDT:USDT"
    bot.fetched_positions = [
        {
            "symbol": symbol,
            "position_side": "long",
            "price": 100.0,
            "size": 1.0,
        }
    ]
    bot.inverse = False
    bot.c_mults = {symbol: 1.0}

    async def fake_last_prices(*_args, **_kwargs):
        return {symbol: 101.0}

    bot._get_live_last_prices = fake_last_prices
    hostile_detail = "https://hostile.example.invalid/upnl?credential=secret-token"

    def fail_calc_pnl(*_args, **_kwargs):
        raise _hostile_runtime_error(hostile_detail)

    monkeypatch.setattr(passivbot_module, "calc_pnl", fail_calc_pnl)

    with caplog.at_level(logging.ERROR):
        assert await bot.calc_upnl_sum() == 0.0

    messages = [record.getMessage() for record in caplog.records]
    assert messages == [
        "[balance] upnl calculation failed error_type=RuntimeError action=return_zero"
    ]
    captured = capsys.readouterr()
    rendered = caplog.text + captured.out + captured.err
    for unsafe in (
        hostile_detail,
        "ApiKeySecretError",
        "https://",
        "credential",
        "secret-token",
        "Traceback",
    ):
        assert unsafe not in rendered


class _SafeRiskCache:
    def get_known_gaps(self):
        return []

    def get_covered_start_ms(self):
        return 1

    def get_history_scope(self):
        return "all"

    def load_metadata(self):
        return {
            "known_gaps": [],
            "covered_start_ms": 1,
            "history_scope": "all",
            "oldest_event_ts": 1,
        }


def test_repeated_shutdown_signal_forces_immediate_exit(monkeypatch):
    bot = SimpleNamespace(stop_signal_received=True, _shutdown_in_progress=True)
    monkeypatch.setattr(passivbot_module, "bot", bot)
    monkeypatch.setattr(passivbot_module.logging, "shutdown", lambda: None)

    def fake_exit(code):
        raise SystemExit(code)

    monkeypatch.setattr(passivbot_module.os, "_exit", fake_exit)

    with pytest.raises(SystemExit) as exc_info:
        passivbot_module.signal_handler(signal.SIGINT, None)

    assert exc_info.value.code == 130


def test_binance_execute_to_exchange_accepts_staged_prepare_cycle_kwarg():
    signature = inspect.signature(BinanceBot.execute_to_exchange)

    assert "prepare_cycle" in signature.parameters
    assert signature.parameters["prepare_cycle"].kind is inspect.Parameter.KEYWORD_ONLY


def test_market_snapshot_ticker_strategy_defaults_to_symbols_for_bitget():
    bot = _unit_bot()
    bot.exchange = "bitget"
    bot.config = _unit_config({"live": {}})

    assert bot._market_snapshot_ticker_strategy() == "symbols"


def test_market_snapshot_ticker_strategy_uses_symbols_for_hyperliquid_hip3_labels():
    bot = _unit_bot()
    bot.exchange = "hyperliquid"
    bot.config = _unit_config({"live": {}})

    assert bot._market_snapshot_ticker_strategy() == "symbols"


def test_market_snapshot_ticker_strategy_defaults_to_symbols_for_kucoin():
    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot.config = _unit_config({"live": {}})

    assert bot._market_snapshot_ticker_strategy() == "symbols"


def test_market_snapshot_ticker_strategy_respects_explicit_override():
    bot = _unit_bot()
    bot.exchange = "bitget"
    bot.config = _unit_config(
        {"live": {"api": {"market_snapshot_ticker_strategy": "bulk"}}}
    )

    assert bot._market_snapshot_ticker_strategy() == "bulk"


def test_noncritical_market_snapshot_error_emits_skipped_event(caplog):
    sink = ListEventSink()
    console_sink = ListEventSink()
    text_sink = ListEventSink()
    bot = _unit_bot()
    bot._live_event_current_cycle_id = "cy_market_diag"
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
        console_sink=console_sink,
        text_sink=text_sink,
    )
    exc = _hostile_runtime_error(
        "missing live market snapshots for upnl token=structured-secret "
        "https://example.invalid/structured"
    )

    with caplog.at_level(logging.WARNING):
        assert (
            bot._log_noncritical_market_snapshot_error("upnl diagnostics", exc) is True
        )
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED
    ]
    assert len(events) == 1
    event = events[0]
    assert event.level == "warning"
    assert event.component == "market.snapshot"
    assert event.tags == ("market", "snapshot", "degraded")
    assert event.cycle_id == "cy_market_diag"
    assert event.status == "skipped"
    assert event.reason_code == ReasonCodes.MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED
    assert event.data["context"] == "upnl diagnostics"
    assert event.data["error_type"] == "RuntimeError"
    assert "error" not in event.data
    assert type(exc).__name__ not in str(event.data)
    assert "structured-secret" not in str(event.data)
    assert "example.invalid" not in str(event.data)
    assert DEFAULT_ROUTES[EventTypes.MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED].console is True
    assert DEFAULT_ROUTES[EventTypes.MARKET_SNAPSHOT_DIAGNOSTIC_SKIPPED].text is True
    assert console_sink.events == [event]
    assert text_sink.events == [event]
    assert not caplog.records
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.parametrize("emitter_mode", ["missing", "raises", "returns_none"])
def test_noncritical_market_snapshot_error_keeps_bounded_legacy_warning_without_event_owner(
    caplog, emitter_mode
):
    emitter_failure = _hostile_runtime_error(
        "token=emitter-secret https://example.invalid/emitter"
    )

    def raising_emitter(**_kwargs):
        raise emitter_failure

    emitters = {
        "missing": None,
        "raises": raising_emitter,
        "returns_none": lambda **_kwargs: None,
    }
    bot = _unit_bot()
    bot._live_event_current_cycle_id = "C" * 1_000
    bot.live_event_console_enabled = emitter_mode != "missing"
    bot._live_event_pipeline = (
        None
        if emitter_mode == "missing"
        else SimpleNamespace(emit=lambda *_args, **_kwargs: None, console_sink=object())
    )
    bot._emit_market_snapshot_diagnostic_skipped_event = emitters[emitter_mode]
    exc = _hostile_runtime_error(
        "live market snapshots unavailable token=legacy-secret "
        "https://example.invalid/legacy"
    )

    with caplog.at_level(logging.WARNING):
        assert bot._log_noncritical_market_snapshot_error("X" * 1_000, exc) is True

    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1
    warning = warnings[0]
    assert "error_type=RuntimeError" in warning
    assert "reason=market_snapshot_diagnostic_skipped" in warning
    assert type(exc).__name__ not in warning
    assert "legacy-secret" not in warning
    assert "emitter-secret" not in warning
    assert "example.invalid" not in warning
    assert len("2026-07-15T23:45:40Z WARNING  [hyperliquid] " + warning) <= 240


def test_noncritical_market_snapshot_error_redacts_emitter_failure_debug(caplog):
    diagnostic_error = _hostile_runtime_error(
        "live market snapshots unavailable token=diagnostic-secret "
        "https://example.invalid/diagnostic"
    )
    emitter_failure = _hostile_runtime_error(
        "token=emitter-secret https://example.invalid/emitter-debug"
    )
    bot = _unit_bot()
    bot.live_event_console_enabled = False
    bot._live_event_pipeline = None

    def fail_emitter(**_kwargs):
        raise emitter_failure

    bot._emit_market_snapshot_diagnostic_skipped_event = fail_emitter

    with caplog.at_level(logging.DEBUG):
        assert (
            bot._log_noncritical_market_snapshot_error(
                "position-change diagnostics", diagnostic_error
            )
            is True
        )

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert (
        "failed to emit market snapshot diagnostic skipped event error_type=RuntimeError"
        in messages
    )
    assert "reason=market_snapshot_diagnostic_skipped" in messages
    assert type(diagnostic_error).__name__ not in messages
    assert "diagnostic-secret" not in messages
    assert "emitter-secret" not in messages
    assert "example.invalid" not in messages


@pytest.mark.asyncio
async def test_init_pnls_quarantines_and_rebuilds_unsupported_legacy_cache(monkeypatch):
    managers = []

    class _LegacyManager:
        def __init__(self, **_kwargs):
            self._events = []
            self.refresh_calls = []
            self.history_scope = None
            self.quarantine_reason = None
            managers.append(self)

        async def ensure_loaded(self):
            raise passivbot_module.FillEventCacheContractError("legacy contract")

        async def run_doctor(self, *, auto_repair: bool = False):
            assert auto_repair is True
            return {
                "legacy_contract": True,
                "unsupported_legacy_contract": True,
                "action": "rebuild_cache",
                "anomaly_events": 1,
                "repaired": False,
            }

        def quarantine_cache_for_rebuild(self, *, reason: str):
            self.quarantine_reason = reason
            return "/tmp/fills.backup"

        async def refresh(self, *, start_ms=None, end_ms=None):
            self.refresh_calls.append((start_ms, end_ms))

        def set_history_scope(self, scope: str):
            self.history_scope = scope

    bot = _unit_bot()
    bot.runtime_identity = TEST_RUNTIME_IDENTITY
    bot.exchange = "hyperliquid"
    bot.user = "vps_user"
    bot.config = _gate_history_config({"live": {"startup": {"risk_bootstrap_max_lookback_minutes": 1440.0}}}, memory_span_minutes=288.0)
    bot._pnls_initialized = False
    bot.get_exchange_time = lambda: 1_700_086_400_000
    sink = ListEventSink()
    bot._live_event_current_cycle_id = "cy_init_fills_legacy"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )

    monkeypatch.delenv("PASSIVBOT_FILL_EVENTS_DOCTOR", raising=False)
    monkeypatch.setattr(passivbot_module, "_extract_symbol_pool", lambda *_args: [])
    monkeypatch.setattr(
        passivbot_module, "_build_fetcher_for_bot", lambda *_args: object()
    )
    monkeypatch.setattr(passivbot_module, "FillEventsManager", _LegacyManager)

    await Passivbot.init_pnls(bot)

    manager = managers[0]
    assert bot._pnls_initialized is True
    assert manager.quarantine_reason == "legacy_pnl_contract"
    assert manager.refresh_calls == [(1_700_000_000_000, None)]
    assert manager.history_scope == "window"
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.FILLS_REFRESH_SUMMARY
    ]
    events_by_reason = {event.reason_code: event for event in events}
    assert ReasonCodes.FILL_CACHE_DOCTOR_REPORT in events_by_reason
    assert ReasonCodes.FILL_CACHE_QUARANTINED in events_by_reason
    assert ReasonCodes.FILL_CACHE_REBUILD_STARTED in events_by_reason
    assert ReasonCodes.FILL_CACHE_READY in events_by_reason
    doctor_event = events_by_reason[ReasonCodes.FILL_CACHE_DOCTOR_REPORT]
    assert doctor_event.cycle_id == "cy_init_fills_legacy"
    assert doctor_event.status == "succeeded"
    assert doctor_event.data["source"] == "startup"
    assert doctor_event.data["refresh_mode"] == "doctor"
    assert doctor_event.data["doctor_mode"] == "auto"
    assert doctor_event.data["doctor_action"] == "rebuild_cache"
    assert doctor_event.data["auto_repair"] is True
    assert doctor_event.data["anomaly_events"] == 1
    assert doctor_event.data["repaired"] is False
    quarantine_event = events_by_reason[ReasonCodes.FILL_CACHE_QUARANTINED]
    assert quarantine_event.level == "warning"
    assert quarantine_event.status == "succeeded"
    assert quarantine_event.data["refresh_mode"] == "cache_quarantine"
    assert quarantine_event.data["quarantine_created"] is True
    assert quarantine_event.data["quarantine_reason"] == "legacy_pnl_contract"
    assert "/tmp/fills.backup" not in json.dumps(quarantine_event.data)
    rebuild_event = events_by_reason[ReasonCodes.FILL_CACHE_REBUILD_STARTED]
    assert rebuild_event.status == "succeeded"
    assert rebuild_event.data["refresh_mode"] == "cache_rebuild"
    assert rebuild_event.data["history_scope"] == "window"
    assert rebuild_event.data["start_ms"] == 1_700_000_000_000
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_init_pnls_emits_quarantine_event_when_doctor_repairs_legacy_cache(
    monkeypatch,
):
    managers = []

    class _RepairingManager:
        def __init__(self, **_kwargs):
            self._events = []
            self.refresh_calls = []
            self.history_scope = None
            managers.append(self)

        async def ensure_loaded(self):
            raise passivbot_module.FillEventCacheContractError("legacy contract")

        async def run_doctor(self, *, auto_repair: bool = False):
            assert auto_repair is True
            return {
                "legacy_contract": True,
                "action": "quarantine_legacy_files",
                "anomaly_events": 1,
                "repaired": True,
                "legacy_files_quarantined": 1,
            }

        async def refresh(self, *, start_ms=None, end_ms=None):
            self.refresh_calls.append((start_ms, end_ms))

        def set_history_scope(self, scope: str):
            self.history_scope = scope

    bot = _unit_bot()
    bot.runtime_identity = TEST_RUNTIME_IDENTITY
    bot.exchange = "hyperliquid"
    bot.user = "vps_user"
    bot.config = _gate_history_config({"live": {"startup": {"risk_bootstrap_max_lookback_minutes": 1440.0}}}, memory_span_minutes=288.0)
    bot._pnls_initialized = False
    bot.get_exchange_time = lambda: 1_700_086_400_000
    sink = ListEventSink()
    bot._live_event_current_cycle_id = "cy_init_fills_doctor_repair"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )

    monkeypatch.delenv("PASSIVBOT_FILL_EVENTS_DOCTOR", raising=False)
    monkeypatch.setattr(passivbot_module, "_extract_symbol_pool", lambda *_args: [])
    monkeypatch.setattr(
        passivbot_module, "_build_fetcher_for_bot", lambda *_args: object()
    )
    monkeypatch.setattr(passivbot_module, "FillEventsManager", _RepairingManager)

    await Passivbot.init_pnls(bot)

    manager = managers[0]
    assert manager.refresh_calls == [(1_700_000_000_000, None)]
    assert manager.history_scope == "window"
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.FILLS_REFRESH_SUMMARY
    ]
    events_by_reason = {event.reason_code: event for event in events}
    assert ReasonCodes.FILL_CACHE_DOCTOR_REPORT in events_by_reason
    assert ReasonCodes.FILL_CACHE_QUARANTINED in events_by_reason
    assert ReasonCodes.FILL_CACHE_REBUILD_STARTED in events_by_reason
    quarantine_event = events_by_reason[ReasonCodes.FILL_CACHE_QUARANTINED]
    assert quarantine_event.level == "warning"
    assert quarantine_event.status == "succeeded"
    assert quarantine_event.data["refresh_mode"] == "cache_quarantine"
    assert quarantine_event.data["legacy_files_quarantined"] == 1
    assert quarantine_event.data["quarantine_created"] is True
    assert quarantine_event.data["quarantine_reason"] == "legacy_pnl_contract"
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_init_pnls_emits_cache_ready_event(monkeypatch):
    managers = []

    class _Manager:
        def __init__(self, **_kwargs):
            self._events = [object(), object(), object()]
            self.history_scope = "all"
            managers.append(self)

        async def ensure_loaded(self):
            return None

        def get_history_scope(self):
            return self.history_scope

    sink = ListEventSink()
    console = ListEventSink()
    bot = _unit_bot()
    bot.runtime_identity = TEST_RUNTIME_IDENTITY
    bot.exchange = "binance"
    bot.user = "binance_01"
    bot.bot_id = "bot_1"
    bot.config = _gate_history_config({"live": {}})
    bot._pnls_initialized = False
    bot._live_event_current_cycle_id = "cy_init_fills"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        console_sink=console,
        monitor_sinks=[],
    )

    monkeypatch.delenv("PASSIVBOT_FILL_EVENTS_DOCTOR", raising=False)
    monkeypatch.setattr(passivbot_module, "_extract_symbol_pool", lambda *_args: [])
    monkeypatch.setattr(
        passivbot_module, "_build_fetcher_for_bot", lambda *_args: object()
    )
    monkeypatch.setattr(passivbot_module, "FillEventsManager", _Manager)

    await Passivbot.init_pnls(bot)

    assert bot._pnls_initialized is True
    assert len(managers) == 1
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.FILLS_REFRESH_SUMMARY
    ]
    assert len(events) == 1
    event = events[0]
    assert event.cycle_id == "cy_init_fills"
    assert event.status == "succeeded"
    assert event.reason_code == ReasonCodes.FILL_CACHE_READY
    assert event.data["source"] == "startup"
    assert event.data["refresh_mode"] == "cache_load"
    assert event.data["event_count_after"] == 3
    assert event.data["history_scope"] == "all"
    route = DEFAULT_ROUTES[EventTypes.FILLS_REFRESH_SUMMARY]
    assert route.console is True
    assert not any(row.event_type == event.event_type for row in console.events)
    assert route.text is False

    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_init_pnls_failure_logs_bounded_classification_and_reraises(
    monkeypatch, caplog
):
    secret = "api_key=startup-fill-secret"

    class _StartupFillError(RuntimeError):
        pass

    failure = _StartupFillError(secret)
    failure.status = "503"
    failure.code = "10006"

    class _Manager:
        def __init__(self, **_kwargs):
            self._events = []

        async def ensure_loaded(self):
            raise failure

    bot = _unit_bot()
    bot.runtime_identity = TEST_RUNTIME_IDENTITY
    bot.exchange = "binance"
    bot.user = "binance_01"
    bot.config = _gate_history_config({"live": {}})
    bot._pnls_initialized = False

    monkeypatch.delenv("PASSIVBOT_FILL_EVENTS_DOCTOR", raising=False)
    monkeypatch.setattr(passivbot_module, "_extract_symbol_pool", lambda *_args: [])
    monkeypatch.setattr(
        passivbot_module, "_build_fetcher_for_bot", lambda *_args: object()
    )
    monkeypatch.setattr(passivbot_module, "FillEventsManager", _Manager)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(_StartupFillError) as exc_info:
            await Passivbot.init_pnls(bot)

    assert exc_info.value is failure
    assert "error_type=RuntimeError" in caplog.text
    assert "status=503" in caplog.text
    assert "code=10006" in caplog.text
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.asyncio
async def test_init_pnls_history_scope_failure_is_bounded_and_cache_remains_ready(
    monkeypatch, caplog
):
    secret = "api_key=history-scope-secret"

    class _Manager:
        def __init__(self, **_kwargs):
            self._events = [object()]

        async def ensure_loaded(self):
            return None

        def get_history_scope(self):
            raise RuntimeError(secret)

    bot = _unit_bot()
    bot.runtime_identity = TEST_RUNTIME_IDENTITY
    bot.exchange = "binance"
    bot.user = "binance_01"
    bot.config = _gate_history_config({"live": {}})
    bot._pnls_initialized = False

    monkeypatch.delenv("PASSIVBOT_FILL_EVENTS_DOCTOR", raising=False)
    monkeypatch.setattr(passivbot_module, "_extract_symbol_pool", lambda *_args: [])
    monkeypatch.setattr(
        passivbot_module, "_build_fetcher_for_bot", lambda *_args: object()
    )
    monkeypatch.setattr(passivbot_module, "FillEventsManager", _Manager)

    with caplog.at_level(logging.DEBUG):
        await Passivbot.init_pnls(bot)

    assert bot._pnls_initialized is True
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text


def _counted_staged_account_refresh_bot(
    *,
    balance: float = 100.0,
    positions: list[dict] | None = None,
    open_orders: list[dict] | None = None,
    pending_confirmations: dict[str, int] | None = None,
) -> tuple[Passivbot, dict[str, int]]:
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "fake"
    bot.stop_signal_received = False
    bot.balance_override = None
    bot._balance_override_logged = False
    bot.previous_hysteresis_balance = balance
    bot.balance_hysteresis_snap_fraction = 0.02
    bot.balance_raw = balance
    bot.balance = balance
    bot._exchange_reported_balance_raw = balance
    bot.fetched_positions = list(positions or [])
    bot.positions = {}
    bot.open_orders = {}
    bot.fetched_open_orders = list(open_orders or [])
    bot.active_symbols = []
    bot.state_change_detected_by_symbol = set()
    bot.execution_scheduled = False
    bot._authoritative_pending_confirmations = dict(pending_confirmations or {})
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot.freshness_ledger.begin_epoch(now_ms=1)
    bot.recent_order_cancellations = []
    bot.recent_order_executions = []
    bot.log_position_changes = AsyncMock()
    bot.handle_balance_update = AsyncMock()
    bot.order_matches_bot_cancellation = lambda order: False
    bot.order_was_recently_cancelled = lambda order: 0.0
    bot.order_matches_recent_execution = lambda order, max_age_ms=180_000: False
    bot.log_order_action = lambda *args, **kwargs: None
    bot._detect_foreign_passivbot_orders = AsyncMock()
    bot._reconcile_balance_after_positions_and_balance_refresh = lambda: False
    bot._reconcile_balance_after_open_orders_refresh = lambda: False
    bot._fill_history_coverage_ready = lambda: True

    counts = {
        "fetch_balance": 0,
        "fetch_positions": 0,
        "fetch_open_orders": 0,
        "update_pnls": 0,
    }

    async def counted_fetch_balance():
        counts["fetch_balance"] += 1
        return balance

    async def counted_fetch_positions():
        counts["fetch_positions"] += 1
        return list(positions or [])

    async def counted_fetch_open_orders():
        counts["fetch_open_orders"] += 1
        return list(open_orders or [])

    async def counted_update_pnls(**_kwargs):
        counts["update_pnls"] += 1
        bot._record_authoritative_surface("fills", ())
        return True

    bot.fetch_balance = counted_fetch_balance
    bot.fetch_positions = counted_fetch_positions
    bot.fetch_open_orders = counted_fetch_open_orders
    bot.update_pnls = counted_update_pnls

    # Seed the previous ledger signatures so steady-state request-count tests do not
    # create follow-up confirmations just because the fake bot has no history.
    signatures = {
        "balance": round(float(balance), 12),
        "positions": Passivbot._positions_signature(bot, list(positions or [])),
        "open_orders": Passivbot._open_orders_signature(bot, list(open_orders or [])),
        "fills": (),
    }
    for surface, signature in signatures.items():
        bot.freshness_ledger.stamp(surface, signature, now_ms=1, epoch=1)
    return bot, counts


@pytest.mark.asyncio
async def test_staged_account_refresh_emits_data_packet_diagnostics():
    symbol = "BTC/USDT:USDT"
    bot, _counts = _counted_staged_account_refresh_bot(
        balance=123.45,
        positions=[
            {
                "symbol": symbol,
                "position_side": "long",
                "size": 0.1,
                "price": 100.0,
            }
        ],
        open_orders=[
            {
                "id": "entry-1",
                "symbol": symbol,
                "side": "buy",
                "position_side": "long",
                "qty": 0.01,
                "amount": 0.01,
                "price": 99.0,
                "timestamp": 1,
                "reduce_only": False,
            }
        ],
    )
    _disable_entry_cooldown_delta_guard_for_staged_refresh_test(bot)
    raw_balance = {"total": {"USDT": 123.45}, "exchange_revision": "raw-1"}

    async def capture_balance_snapshot():
        return raw_balance, 123.45

    bot.capture_balance_snapshot = capture_balance_snapshot
    events = []
    bot._monitor_record_event = (
        lambda kind, tags, payload=None, **kwargs: events.append(
            {
                "kind": kind,
                "tags": tuple(tags),
                "payload": dict(payload or {}),
                **kwargs,
            }
        )
    )

    assert await bot._refresh_authoritative_state_staged() is True

    packet_events = [
        event for event in events if event["kind"] == "data_packet.updated"
    ]
    assert {event["payload"]["kind"] for event in packet_events} == {
        "balance",
        "positions",
        "open_orders",
    }
    by_kind = {event["payload"]["kind"]: event["payload"] for event in packet_events}
    assert by_kind["balance"]["revision"] == 1
    assert by_kind["balance"]["scope"] == "global"
    assert by_kind["balance"]["freshness"]["status"] == "fresh"
    assert by_kind["balance"]["quality"] == "ok"
    assert by_kind["balance"]["raw_hash"] == stable_hash(raw_balance)
    assert (
        by_kind["balance"]["response_received_ts_ms"]
        >= by_kind["balance"]["call_started_ts_ms"]
    )
    assert "raw_hash" in by_kind["positions"]
    assert "raw" not in by_kind["positions"]
    assert by_kind["open_orders"]["coverage"]["row_count"] == 1


@pytest.mark.asyncio
async def test_data_packet_capture_failure_does_not_block_authoritative_fetch(caplog):
    from live import state_refresh

    secret = "api_key=data-packet-recorder-secret"

    def failing_recorder(*_args, **_kwargs):
        raise RuntimeError(secret)

    async def fetched_payload():
        return True

    bot = SimpleNamespace(_capture_live_data_packet_fetch_metadata=failing_recorder)
    timings_ms = {}

    with caplog.at_level(logging.DEBUG):
        result = await state_refresh.timed_authoritative_fetch(
            bot, "fills", fetched_payload(), timings_ms
        )

    assert result is True
    assert timings_ms["fills"] >= 0
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text


def test_balance_data_packet_capture_accepts_legacy_raw_normalized_pair():
    bot = _unit_bot()
    bot.exchange = "legacy"
    _set_authoritative_epoch_state(bot, epoch=7)
    raw_balance = {"total": {"USDT": 123.45}, "raw_revision": "legacy-pair"}

    bot._capture_live_data_packet_fetch_metadata(
        "balance",
        (raw_balance, 123.45),
        call_started_ts_ms=100,
        response_received_ts_ms=125,
    )

    packet = bot._pending_live_data_packet_metadata["balance"]
    assert packet.coverage == {"value_present": True}
    assert packet.raw_hash == stable_hash(raw_balance)
    assert packet.call_started_ts_ms == 100
    assert packet.response_received_ts_ms == 125


def test_diagnostic_event_emit_failure_is_noncritical():
    from live.events import DiagnosticEvent, emit_diagnostic_event

    def failing_monitor(*_args, **_kwargs):
        raise RuntimeError("monitor unavailable")

    bot = SimpleNamespace(_monitor_record_event=failing_monitor)
    event = DiagnosticEvent.build(
        "snapshot.built", ("diagnostic",), {"snapshot_id": "x"}
    )

    assert emit_diagnostic_event(bot, event) is None


def test_authoritative_surface_record_survives_data_packet_finalize_failure():
    bot = _unit_bot()
    _set_authoritative_epoch_state(bot)

    def failing_finalize(*_args, **_kwargs):
        raise RuntimeError("diagnostic finalize failed")

    bot._finalize_live_data_packet_metadata_inner = failing_finalize

    assert bot._record_authoritative_surface("balance", ("balance", "fresh")) is True
    assert bot.freshness_ledger.surface_signature("balance") == ("balance", "fresh")
    assert bot.freshness_ledger.surface_epoch("balance") == 1


def test_freshness_ledger_is_only_authoritative_epoch_owner():
    bot = _unit_bot()
    ledger = _set_authoritative_epoch_state(bot, epoch=7)

    bot._begin_authoritative_refresh_epoch()

    assert ledger.epoch == 8
    assert not hasattr(bot, "_authoritative_refresh_epoch")


@pytest.mark.asyncio
async def test_staged_orchestrator_market_snapshot_fetch_uses_headroom_ttl():
    bot = _unit_bot()
    bot.exchange = "bitget"
    bot.config = _unit_config({"live": {}})
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {}
    symbol = "BTC/USDT:USDT"
    seen_max_age_ms = []

    async def fake_get_snapshots(symbols, max_age_ms=None):
        seen_max_age_ms.append(max_age_ms)
        return {
            symbol: MarketSnapshot(
                symbol=symbol,
                bid=100.0,
                ask=101.0,
                last=100.5,
                fetched_ms=passivbot_module.utc_ms() - 4_000,
                source="test",
            )
        }

    bot.market_snapshot_provider = SimpleNamespace(get_snapshots=fake_get_snapshots)
    bot._begin_authoritative_refresh_epoch()

    snapshots = await bot._get_orchestrator_market_snapshots([symbol])

    assert seen_max_age_ms == [5_000]
    assert snapshots[symbol].last == 100.5
    assert (
        bot.freshness_ledger.surface_epoch("market_snapshot")
        == bot.freshness_ledger.epoch
    )
    assert bot._market_snapshot_signature_invalid([symbol]) == []


@pytest.mark.asyncio
async def test_hyperliquid_live_market_snapshot_uses_symbol_fallback_for_hip3():
    bot = _unit_bot()
    bot.exchange = "hyperliquid"
    bot.symbol_ids = {}
    bot.market_snapshot_provider = SimpleNamespace(
        get_snapshots=AsyncMock(return_value={})
    )

    async def fake_fetch(*args, **kwargs):
        return {}

    async def fake_fetch_tickers_for_symbols(symbols):
        assert symbols == ["XYZ-SILVER/USDC:USDC"]
        return {"XYZ-SILVER/USDC:USDC": {"bid": 73.45, "ask": 73.46, "last": 73.455}}

    bot.cca = SimpleNamespace(fetch=fake_fetch)
    bot._hl_info_url = lambda: "https://example.invalid/info"
    bot.fetch_tickers_for_symbols = fake_fetch_tickers_for_symbols

    snapshots = await bot._get_live_market_snapshots(
        ["XYZ-SILVER/USDC:USDC"], context="test"
    )

    snap = snapshots["XYZ-SILVER/USDC:USDC"]
    assert snap.source == "hyperliquid_symbol_tickers"
    assert snap.last == pytest.approx(73.455)


def _hostile_market_unavailable(detail):
    from live.market_snapshot import MarketSnapshotUnavailable

    return type("ApiKeySecretError", (MarketSnapshotUnavailable,), {})(detail)


@pytest.mark.asyncio
async def test_hyperliquid_live_market_snapshot_fallback_logs_are_redacted(caplog):
    bot = _unit_bot()
    bot.exchange = "hyperliquid"
    bot.symbol_ids = {}

    async def fail_primary(*_args, **_kwargs):
        raise _hostile_market_unavailable("primary token=secret-primary")

    async def fail_all_mids(*_args, **_kwargs):
        raise _hostile_market_unavailable("allMids token=secret-mid")

    async def fetch_symbol_tickers(symbols):
        assert symbols == ["BTC/USDC:USDC"]
        return {
            "BTC/USDC:USDC": {
                "bid": 100.0,
                "ask": 101.0,
                "last": 100.5,
            }
        }

    bot.market_snapshot_provider = SimpleNamespace(get_snapshots=fail_primary)
    bot.cca = SimpleNamespace(fetch=fail_all_mids)
    bot._hl_info_url = lambda: "https://example.invalid/info"
    bot.fetch_tickers_for_symbols = fetch_symbol_tickers

    with caplog.at_level(logging.DEBUG):
        snapshots = await bot._get_live_market_snapshots(
            ["BTC/USDC:USDC"], context="test"
        )

    assert snapshots["BTC/USDC:USDC"].last == pytest.approx(100.5)
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "error_type=MarketSnapshotUnavailable action=try_all_mids" in messages
    assert "error_type=MarketSnapshotUnavailable action=try_symbol_tickers" in messages
    assert "ApiKeySecretError" not in messages
    assert "secret-primary" not in messages
    assert "secret-mid" not in messages


@pytest.mark.asyncio
async def test_hyperliquid_symbol_ticker_failure_log_is_redacted(caplog):
    bot = _unit_bot()
    bot.exchange = "hyperliquid"
    bot.symbol_ids = {}
    bot.market_snapshot_provider = SimpleNamespace(
        get_snapshots=AsyncMock(return_value={})
    )
    bot.cca = SimpleNamespace(fetch=AsyncMock(return_value={}))
    bot._hl_info_url = lambda: "https://example.invalid/info"
    bot._log_symbols = lambda symbols, limit=12: ",".join(symbols[:limit])

    async def fail_symbol_tickers(_symbols):
        raise _hostile_market_unavailable("symbol ticker token=secret-symbol")

    bot.fetch_tickers_for_symbols = fail_symbol_tickers

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(RuntimeError, match="missing live market snapshots"):
            await bot._get_live_market_snapshots(["BTC/USDC:USDC"], context="test")

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "error_type=MarketSnapshotUnavailable action=fail_if_incomplete" in messages
    assert "ApiKeySecretError" not in messages
    assert "secret-symbol" not in messages


@pytest.mark.asyncio
async def test_hyperliquid_orchestrator_fallback_preserves_redacted_cause(caplog):
    bot = _unit_bot()
    bot.exchange = "hyperliquid"
    bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
    bot._log_symbols = lambda symbols, limit=12: ",".join(symbols[:limit])

    async def fail_primary(*_args, **_kwargs):
        raise _hostile_market_unavailable("primary token=secret-primary")

    fallback_error = _hostile_market_unavailable("fallback token=secret-fallback")

    async def fail_fallback(*_args, **_kwargs):
        raise fallback_error

    bot.market_snapshot_provider = SimpleNamespace(get_snapshots=fail_primary)
    bot._get_live_market_snapshots = fail_fallback

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(RuntimeError) as raised:
            await bot._get_orchestrator_market_snapshots(["BTC/USDC:USDC"])

    assert raised.value.__cause__ is fallback_error
    assert str(raised.value).endswith("fallback_error=MarketSnapshotUnavailable")
    rendered = f"{raised.value}\n" + "\n".join(
        record.getMessage() for record in caplog.records
    )
    assert (
        "error_type=MarketSnapshotUnavailable action=try_explicit_fallback" in rendered
    )
    assert "ApiKeySecretError" not in rendered
    assert "secret-primary" not in rendered
    assert "secret-fallback" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["all_mids", "symbol_tickers"])
@pytest.mark.parametrize("error_type", [ValueError, TypeError, RuntimeError])
async def test_hyperliquid_fallback_preserves_deterministic_failures(stage, error_type):
    bot = _unit_bot()
    bot.exchange = "hyperliquid"
    bot.symbol_ids = {}
    bot.market_snapshot_provider = SimpleNamespace(
        get_snapshots=AsyncMock(return_value={})
    )
    original = error_type("invalid connector metadata")
    bot.cca = SimpleNamespace(fetch=AsyncMock(return_value={}))
    bot.fetch_tickers_for_symbols = AsyncMock(return_value={})
    operation = bot.cca.fetch if stage == "all_mids" else bot.fetch_tickers_for_symbols
    operation.side_effect = original
    bot._hl_info_url = lambda: "https://example.invalid/info"
    with pytest.raises(error_type) as caught:
        await bot._get_live_market_snapshots(["A"], context="test")
    assert caught.value is original


@pytest.mark.asyncio
async def test_log_position_changes_batches_market_snapshot_request(monkeypatch):
    bot = _unit_bot()
    bot.inverse = False
    bot.c_mults = {
        "BTC/USDT:USDT": 1.0,
        "ETH/USDT:USDT": 1.0,
    }
    bot.get_raw_balance = lambda: 1_000.0
    bot.bp = lambda pside, key, symbol: 1.0 if key == "wallet_exposure_limit_ratio" else 0.0
    bot.bot_value = lambda pside, key: 10.0

    calls = []

    async def _get_live_market_snapshots(symbols, **kwargs):
        calls.append((list(symbols), kwargs))
        return {
            symbol: SimpleNamespace(last=price, source="fetch_tickers",
                                    fetched_ms=passivbot_module.utc_ms(), is_valid=lambda: True)
            for symbol, price in {"BTC/USDT:USDT": 50_000.0, "ETH/USDT:USDT": 3_000.0}.items()
        }

    bot._get_live_market_snapshots = _get_live_market_snapshots
    monkeypatch.setattr(
        passivbot_module.pbr,
        "qty_to_cost",
        lambda qty, price, c_mult: abs(qty) * price * c_mult,
    )

    await bot.log_position_changes(
        [],
        [
            {
                "symbol": "BTC/USDT:USDT",
                "position_side": "long",
                "size": 0.01,
                "price": 49_000.0,
            },
            {
                "symbol": "ETH/USDT:USDT",
                "position_side": "long",
                "size": 0.2,
                "price": 2_900.0,
            },
        ],
    )

    assert len(calls) == 1
    assert calls[0][0] == ["BTC/USDT:USDT", "ETH/USDT:USDT"]
    assert calls[0][1]["context"] == "position_change_log"

    from live.diagnostic_valuation import balance_equity_observation
    now = passivbot_module.utc_ms()
    bot.positions = {
        "BTC/USDT:USDT": {"long": {"size": 0.01, "price": 49_000.0}},
        "ETH/USDT:USDT": {"long": {"size": 0.2, "price": 2_900.0}},
    }
    bot.freshness_ledger = SimpleNamespace(surfaces={
        name: SimpleNamespace(updated_ms=now, epoch=1) for name in ("balance", "positions")
    })
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    assert balance_equity_observation(bot, balance_raw=1_000.0, now_ms=now)["equity"] == 1_030.0
    assert len(calls) == 1  # Passive balance valuation did not request any more prices.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pside", "old_size", "new_size", "expected_action"),
    [
        ("long", 0.1, 0.3, "added"),
        ("long", 0.3, 0.1, "reduced"),
        ("short", -0.1, -0.3, "added"),
        ("short", -0.3, -0.1, "reduced"),
    ],
)
async def test_log_position_changes_classifies_signed_exposure_changes(
    monkeypatch, caplog, pside, old_size, new_size, expected_action
):
    bot = _unit_bot()
    bot.inverse = False
    bot.c_mults = {"XMR/USDT:USDT": 1.0}
    bot.get_raw_balance = lambda: 1_000.0
    bot.bp = lambda pside, key, symbol: 1.0 if key == "wallet_exposure_limit_ratio" else 0.0
    bot.bot_value = lambda pside, key: 10.0
    sink = ListEventSink()
    bot.exchange = "binance"
    bot.user = "binance_01"
    bot.bot_id = "bot_1"
    bot._live_event_current_cycle_id = "cy_pos"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot._current_live_event_cycle_id = Passivbot._current_live_event_cycle_id.__get__(
        bot, Passivbot
    )
    bot._emit_live_event = Passivbot._emit_live_event.__get__(bot, Passivbot)
    bot._emit_position_changed_event = Passivbot._emit_position_changed_event.__get__(
        bot, Passivbot
    )

    async def _get_live_market_snapshots(symbols, **kwargs):
        return {symbol: SimpleNamespace(last=98.0, fetched_ms=passivbot_module.utc_ms()) for symbol in symbols}

    bot._get_live_market_snapshots = _get_live_market_snapshots
    monkeypatch.setattr(
        passivbot_module.pbr,
        "qty_to_cost",
        lambda qty, price, c_mult: abs(qty) * price * c_mult,
    )

    with caplog.at_level(logging.INFO):
        await bot.log_position_changes(
            [
                {
                    "symbol": "XMR/USDT:USDT",
                    "position_side": pside,
                    "size": old_size,
                    "price": 100.0,
                }
            ],
            [
                {
                    "symbol": "XMR/USDT:USDT",
                    "position_side": pside,
                    "size": new_size,
                    "price": 100.0,
                }
            ],
        )

    pos_logs = [
        record.getMessage()
        for record in caplog.records
        if "[pos]" in record.getMessage()
    ]
    assert len(pos_logs) == 1
    assert " ".join(pos_logs[0].split()).startswith(f"[pos] {expected_action} ")
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    event = sink.events[-1]
    assert event.event_type == EventTypes.POSITION_CHANGED
    assert event.cycle_id == "cy_pos"
    assert event.symbol == "XMR/USDT:USDT"
    assert event.pside == pside
    assert event.reason_code == expected_action
    assert event.data["old_size"] == pytest.approx(old_size)
    assert event.data["new_size"] == pytest.approx(new_size)
    assert event.data["size_delta"] == pytest.approx(new_size - old_size)
    expected = -0.02 if pside == "long" else 0.02
    assert event.data["signed_entry_distance_fraction"] == pytest.approx(expected)
    assert f"{expected * 100:+.2f}%" in pos_logs[0]
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_log_position_changes_suppresses_legacy_table_when_event_console_active(
    monkeypatch, caplog
):
    bot = _unit_bot()
    bot.inverse = False
    bot.c_mults = {"XMR/USDT:USDT": 1.0}
    bot.get_raw_balance = lambda: 1_000.0
    bot.bp = lambda pside, key, symbol: 1.0 if key == "wallet_exposure_limit_ratio" else 0.0
    bot.bot_value = lambda pside, key: 10.0
    bot.live_event_console_enabled = True
    sink = ListEventSink()
    bot.exchange = "binance"
    bot.user = "binance_01"
    bot.bot_id = "bot_1"
    bot._live_event_current_cycle_id = "cy_pos"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot._current_live_event_cycle_id = Passivbot._current_live_event_cycle_id.__get__(
        bot, Passivbot
    )
    bot._emit_live_event = Passivbot._emit_live_event.__get__(bot, Passivbot)
    bot._emit_position_changed_event = Passivbot._emit_position_changed_event.__get__(
        bot, Passivbot
    )

    async def _get_live_market_snapshots(symbols, **kwargs):
        return {symbol: SimpleNamespace(last=0.0, fetched_ms=passivbot_module.utc_ms()) for symbol in symbols}

    bot._get_live_market_snapshots = _get_live_market_snapshots
    monkeypatch.setattr(
        passivbot_module.pbr,
        "qty_to_cost",
        lambda qty, price, c_mult: abs(qty) * price * c_mult,
    )

    with caplog.at_level(logging.INFO):
        await bot.log_position_changes(
            [
                {
                    "symbol": "XMR/USDT:USDT",
                    "position_side": "long",
                    "size": 0.1,
                    "price": 100.0,
                }
            ],
            [
                {
                    "symbol": "XMR/USDT:USDT",
                    "position_side": "long",
                    "size": 0.3,
                    "price": 100.0,
                }
            ],
        )

    assert not any("[pos]" in record.getMessage() for record in caplog.records)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    event = sink.events[-1]
    assert event.event_type == EventTypes.POSITION_CHANGED
    assert event.reason_code == "added"
    assert event.data["old_size"] == pytest.approx(0.1)
    assert event.data["new_size"] == pytest.approx(0.3)
    assert "signed_entry_distance_fraction" not in event.data
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_shutdown_gracefully_awaits_cancelled_maintainers():
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None

    seen = {"maintainer_cancelled": False, "ccp_closed": False, "cca_closed": False}

    async def _maintainer():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            seen["maintainer_cancelled"] = True
            raise

    class _Closer:
        def __init__(self, key):
            self.key = key

        async def close(self):
            seen[self.key] = True

    maintainer_task = asyncio.create_task(_maintainer())
    bot.maintainers = {"watch_orders": maintainer_task}
    bot.WS_ohlcvs_1m_tasks = {}
    bot.ccp = _Closer("ccp_closed")
    bot.cca = _Closer("cca_closed")

    await asyncio.sleep(0)
    await bot.shutdown_gracefully()

    assert seen == {
        "maintainer_cancelled": True,
        "ccp_closed": True,
        "cca_closed": True,
    }
    assert maintainer_task.done() is True


@pytest.mark.asyncio
async def test_shutdown_gracefully_awaits_cancelled_maintainers():
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None

    seen = {"maintainer_cancelled": False, "ccp_closed": False, "cca_closed": False}

    async def _maintainer():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            seen["maintainer_cancelled"] = True
            raise

    class _Closer:
        def __init__(self, key):
            self.key = key

        async def close(self):
            seen[self.key] = True

    maintainer_task = asyncio.create_task(_maintainer())
    bot.maintainers = {"watch_orders": maintainer_task}
    bot.WS_ohlcvs_1m_tasks = {}
    bot.ccp = _Closer("ccp_closed")
    bot.cca = _Closer("cca_closed")

    await asyncio.sleep(0)
    await bot.shutdown_gracefully()

    assert seen == {
        "maintainer_cancelled": True,
        "ccp_closed": True,
        "cca_closed": True,
    }
    assert maintainer_task.done() is True


@pytest.mark.asyncio
async def test_shutdown_gracefully_emits_stage_events():
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    events = []

    def emit_event(event_type, *args, **kwargs):
        events.append((event_type, kwargs))
        return object()

    bot._emit_live_event = emit_event
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None
    bot.maintainers = {}
    bot.WS_ohlcvs_1m_tasks = {}
    bot._execution_loop_task = None
    bot._execution_loop_stopped = None
    bot.ccp = None
    bot.cca = None
    bot._live_event_pipeline = None

    await bot.shutdown_gracefully()

    stages = [
        kwargs["reason_code"]
        for event_type, kwargs in events
        if event_type == EventTypes.BOT_SHUTDOWN_STAGE
    ]
    assert stages == [
        "requested",
        "monitor_snapshot_flushed",
        "event_pipeline_closing",
    ]
    assert events[0][0] == EventTypes.BOT_STOPPING
    assert any(event_type == EventTypes.BOT_STOPPED for event_type, _ in events)
    assert all(
        "elapsed_s" in kwargs["data"]
        for event_type, kwargs in events
        if event_type == EventTypes.BOT_SHUTDOWN_STAGE
    )


def test_emit_shutdown_stage_redacts_event_delivery_exception_text(caplog):
    bot = _unit_bot()
    bot._shutdown_started_monotonic = None

    def fail_event(*args, **kwargs):
        raise RuntimeError("token=shutdown-secret https://private.invalid/request")

    bot._emit_live_event = fail_event

    with caplog.at_level(logging.DEBUG):
        bot._emit_shutdown_stage(
            "event_delivery_failed", status="failed", level="error"
        )

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "failed emitting shutdown stage event_delivery_failed (RuntimeError)" in message
        for message in messages
    )
    assert all("shutdown-secret" not in message for message in messages)
    assert all("private.invalid" not in message for message in messages)


@pytest.mark.asyncio
async def test_shutdown_gracefully_redacts_maintainer_and_session_failure_text(caplog):
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    events = []

    def emit_event(event_type, *args, **kwargs):
        events.append((event_type, kwargs))
        return object()

    def fail_maintainer_stop(*args, **kwargs):
        raise RuntimeError("token=maintainer-secret https://private.invalid/stop")

    class _FailingCloser:
        def __init__(self, label):
            self.label = label

        async def close(self):
            raise RuntimeError(
                f"authorization={self.label}-secret https://private.invalid/close"
            )

    bot._emit_live_event = emit_event
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None
    bot.stop_data_maintainers = fail_maintainer_stop
    bot.maintainers = {}
    bot.WS_ohlcvs_1m_tasks = {}
    bot._execution_loop_task = None
    bot._execution_loop_stopped = None
    bot.ccp = _FailingCloser("private")
    bot.cca = _FailingCloser("public")
    bot._live_event_pipeline = None

    with caplog.at_level(logging.DEBUG):
        await bot.shutdown_gracefully()

    failed_stages = {
        kwargs["reason_code"]: kwargs["data"]
        for event_type, kwargs in events
        if event_type == EventTypes.BOT_SHUTDOWN_STAGE and kwargs["status"] == "failed"
    }
    assert failed_stages == {
        "maintainers_stop_failed": {
            "error_type": "RuntimeError",
            "stage": "maintainers_stop_failed",
            "elapsed_s": failed_stages["maintainers_stop_failed"]["elapsed_s"],
        },
        "private_session_close_failed": {
            "error_type": "RuntimeError",
            "stage": "private_session_close_failed",
            "elapsed_s": failed_stages["private_session_close_failed"]["elapsed_s"],
        },
        "public_session_close_failed": {
            "error_type": "RuntimeError",
            "stage": "public_session_close_failed",
            "elapsed_s": failed_stages["public_session_close_failed"]["elapsed_s"],
        },
    }
    retained = (
        repr(events)
        + "\n"
        + "\n".join(record.getMessage() for record in caplog.records)
    )
    assert "maintainer-secret" not in retained
    assert "private-secret" not in retained
    assert "public-secret" not in retained
    assert "private.invalid" not in retained


@pytest.mark.asyncio
async def test_shutdown_gracefully_redacts_await_failure_text(caplog):
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    events = []

    def emit_event(event_type, *args, **kwargs):
        events.append((event_type, kwargs))
        return object()

    class _InvalidMaintainer:
        def __repr__(self):
            return "<password=maintainer-await-secret>"

    class _FailingStopEvent:
        def __init__(self):
            self.was_set = False

        async def wait(self):
            raise RuntimeError("signature=execution-wait-secret")

        def set(self):
            self.was_set = True

    async def active_execution_loop():
        await asyncio.sleep(3600)

    execution_task = asyncio.create_task(active_execution_loop())
    execution_stopped = _FailingStopEvent()

    bot._emit_live_event = emit_event
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None
    bot.stop_data_maintainers = lambda *args, **kwargs: None
    bot.maintainers = {"invalid": _InvalidMaintainer()}
    bot.WS_ohlcvs_1m_tasks = {}
    bot._execution_loop_task = execution_task
    bot._execution_loop_stopped = execution_stopped
    bot.ccp = None
    bot.cca = None
    bot._live_event_pipeline = None

    with caplog.at_level(logging.DEBUG):
        await bot.shutdown_gracefully()

    failed_stages = {
        kwargs["reason_code"]: kwargs["data"]
        for event_type, kwargs in events
        if event_type == EventTypes.BOT_SHUTDOWN_STAGE and kwargs["status"] == "failed"
    }
    assert failed_stages["maintainers_await_failed"]["error_type"] == "TypeError"
    assert failed_stages["maintainers_await_failed"]["task_count"] == 1
    assert failed_stages["execution_loop_wait_failed"]["error_type"] == "RuntimeError"
    assert execution_stopped.was_set is True
    retained = (
        repr(events)
        + "\n"
        + "\n".join(record.getMessage() for record in caplog.records)
    )
    assert "maintainer-await-secret" not in retained
    assert "execution-wait-secret" not in retained

    execution_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await execution_task


@pytest.mark.asyncio
async def test_shutdown_gracefully_emits_slow_stage_after_threshold():
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._shutdown_degraded_after_seconds = 0.0
    events = []

    def emit_event(event_type, *args, **kwargs):
        events.append((event_type, kwargs))
        return object()

    bot._emit_live_event = emit_event
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None
    bot.maintainers = {}
    bot.WS_ohlcvs_1m_tasks = {}
    bot._execution_loop_task = None
    bot._execution_loop_stopped = None
    bot.ccp = None
    bot.cca = None
    bot._live_event_pipeline = None

    await bot.shutdown_gracefully()

    slow_events = [
        kwargs
        for event_type, kwargs in events
        if event_type == EventTypes.BOT_SHUTDOWN_STAGE
        and kwargs["reason_code"] == "shutdown_slow"
    ]
    assert len(slow_events) == 1
    assert slow_events[0]["status"] == "degraded"
    assert slow_events[0]["data"]["threshold_s"] == 0.0


@pytest.mark.asyncio
async def test_shutdown_gracefully_times_out_stuck_maintainer_before_closing_sessions(
    caplog,
):
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._shutdown_maintainer_grace_seconds = 0.01
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None

    seen = []
    keep_running = asyncio.Event()
    cancel_count = 0

    async def _stuck_maintainer():
        nonlocal cancel_count
        while True:
            try:
                await keep_running.wait()
            except asyncio.CancelledError:
                cancel_count += 1
                seen.append("maintainer_cancel_requested")
                if cancel_count >= 2:
                    raise
                task = asyncio.current_task()
                if task is not None and hasattr(task, "uncancel"):
                    task.uncancel()

    class _Closer:
        def __init__(self, key):
            self.key = key

        async def close(self):
            seen.append(self.key)

    maintainer_task = asyncio.create_task(_stuck_maintainer())
    bot.maintainers = {"watch_orders": maintainer_task}
    bot.WS_ohlcvs_1m_tasks = {}
    bot.ccp = _Closer("ccp_closed")
    bot.cca = _Closer("cca_closed")

    await asyncio.sleep(0)
    with caplog.at_level(logging.WARNING):
        await bot.shutdown_gracefully()

    assert "ccp_closed" in seen
    assert "cca_closed" in seen
    assert any("timed out" in record.message for record in caplog.records)

    maintainer_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.wait_for(maintainer_task, timeout=0.1)


@pytest.mark.asyncio
async def test_shutdown_gracefully_waits_for_execution_loop_before_closing_sessions():
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None

    seen = []
    execution_loop_stopped = asyncio.Event()

    async def _active_execution_loop():
        await asyncio.sleep(0.01)
        seen.append("execution_loop_stopped")
        execution_loop_stopped.set()

    class _Closer:
        def __init__(self, key):
            self.key = key

        async def close(self):
            seen.append(self.key)

    execution_task = asyncio.create_task(_active_execution_loop())
    bot._execution_loop_task = execution_task
    bot._execution_loop_task_is_inline = False
    bot._execution_loop_stopped = execution_loop_stopped
    bot.maintainers = {}
    bot.WS_ohlcvs_1m_tasks = {}
    bot.ccp = _Closer("ccp_closed")
    bot.cca = _Closer("cca_closed")

    await bot.shutdown_gracefully()
    await execution_task

    assert seen == ["execution_loop_stopped", "ccp_closed", "cca_closed"]


@pytest.mark.asyncio
async def test_shutdown_gracefully_cancels_stuck_execution_loop_before_closing_sessions():
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._shutdown_execution_grace_seconds = 0.01
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None

    seen = []
    execution_loop_stopped = asyncio.Event()

    async def _stuck_execution_loop():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            seen.append("execution_loop_cancelled")
            raise

    class _Closer:
        def __init__(self, key):
            self.key = key

        async def close(self):
            seen.append(self.key)

    execution_task = asyncio.create_task(_stuck_execution_loop())
    bot._execution_loop_task = execution_task
    bot._execution_loop_task_is_inline = False
    bot._execution_loop_stopped = execution_loop_stopped
    bot.maintainers = {}
    bot.WS_ohlcvs_1m_tasks = {}
    bot.ccp = _Closer("ccp_closed")
    bot.cca = _Closer("cca_closed")

    await bot.shutdown_gracefully()

    assert execution_task.cancelled() is True
    assert execution_loop_stopped.is_set() is True
    assert seen == ["execution_loop_cancelled", "ccp_closed", "cca_closed"]


@pytest.mark.asyncio
async def test_shutdown_gracefully_bounds_execution_loop_cancel_grace_before_closing_sessions():
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._shutdown_execution_grace_seconds = 0.0
    bot._shutdown_execution_cancel_grace_seconds = 0.01
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None

    seen = []
    events = []
    execution_loop_stopped = asyncio.Event()

    def emit_event(event_type, *args, **kwargs):
        events.append((event_type, kwargs))
        return object()

    async def _stubborn_execution_loop():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            seen.append("execution_loop_cancelled")
            await asyncio.sleep(3600)

    class _Closer:
        def __init__(self, key):
            self.key = key

        async def close(self):
            seen.append(self.key)

    execution_task = asyncio.create_task(_stubborn_execution_loop())
    bot._emit_live_event = emit_event
    bot._execution_loop_task = execution_task
    bot._execution_loop_task_is_inline = False
    bot._execution_loop_stopped = execution_loop_stopped
    bot.maintainers = {}
    bot.WS_ohlcvs_1m_tasks = {}
    bot.ccp = _Closer("ccp_closed")
    bot.cca = _Closer("cca_closed")

    await bot.shutdown_gracefully()

    timeout_events = [
        kwargs
        for event_type, kwargs in events
        if event_type == EventTypes.BOT_SHUTDOWN_STAGE
        and kwargs["reason_code"] == "execution_loop_cancel_timeout"
    ]
    assert len(timeout_events) == 1
    assert timeout_events[0]["status"] == "degraded"
    assert timeout_events[0]["data"]["cancel_timeout_s"] == 0.01
    assert execution_loop_stopped.is_set() is True
    assert seen[-2:] == ["ccp_closed", "cca_closed"]
    assert execution_task.done() is True


@pytest.mark.asyncio
async def test_shutdown_gracefully_does_not_cancel_inline_execution_task_on_timeout():
    bot = _unit_bot()
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._shutdown_execution_grace_seconds = 0.01
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot.monitor_publisher = None

    seen = []
    execution_loop_stopped = asyncio.Event()

    async def _inline_like_execution_loop():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            seen.append("unexpected_cancel")
            raise

    class _Closer:
        def __init__(self, key):
            self.key = key

        async def close(self):
            seen.append(self.key)

    execution_task = asyncio.create_task(_inline_like_execution_loop())
    bot._execution_loop_task = execution_task
    bot._execution_loop_task_is_inline = True
    bot._execution_loop_stopped = execution_loop_stopped
    bot.maintainers = {}
    bot.WS_ohlcvs_1m_tasks = {}
    bot.ccp = _Closer("ccp_closed")
    bot.cca = _Closer("cca_closed")

    await bot.shutdown_gracefully()

    assert execution_task.cancelled() is False
    assert execution_loop_stopped.is_set() is True
    assert seen == ["ccp_closed", "cca_closed"]
    execution_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await execution_task


def test_asyncio_runtime_exception_handler_suppresses_ping_timeout_callback(caplog):
    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._asyncio_ws_callback_last_log_ms = 0

    with caplog.at_level(logging.WARNING):
        handled = bot._handle_asyncio_runtime_exception(
            {
                "message": "Exception in callback Client.receive_loop",
                "exception": Exception("kucoinfutures ping timeout"),
            }
        )

    assert handled is True
    assert any(
        "websocket callback ping timeout" in record.message for record in caplog.records
    )
    assert (
        bot._handle_asyncio_runtime_exception(
            {
                "message": "Exception in callback unrelated",
                "exception": Exception("unexpected transport failure"),
            }
        )
        is False
    )


def test_asyncio_runtime_exception_handler_suppresses_ccxt_transport_callback(caplog):
    class ClientConnectionResetError(Exception):
        pass

    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._asyncio_ws_callback_last_log_ms = 0

    with caplog.at_level(logging.WARNING):
        handled = bot._handle_asyncio_runtime_exception(
            {
                "message": "Exception in callback Client.receive_loop",
                "exception": ClientConnectionResetError("connection reset by peer"),
            }
        )

    assert handled is True
    assert any(
        "websocket callback ClientConnectionResetError" in r.message
        for r in caplog.records
    )


def test_asyncio_runtime_exception_handler_suppresses_kucoin_token_expiry_callback(
    caplog,
):
    class AuthenticationError(Exception):
        pass

    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._asyncio_ws_callback_last_log_ms = 0

    with caplog.at_level(logging.WARNING):
        handled = bot._handle_asyncio_runtime_exception(
            {
                "message": "Exception in callback Client.receive_loop",
                "exception": AuthenticationError("kucoinfutures token is expired"),
            }
        )

    assert handled is True
    assert any("websocket callback token expired" in r.message for r in caplog.records)

    assert (
        bot._handle_asyncio_runtime_exception(
            {
                "message": "Exception in callback Client.receive_loop",
                "exception": AuthenticationError("invalid api key"),
            }
        )
        is False
    )


def test_asyncio_runtime_exception_handler_suppresses_unretrieved_transport_future(
    caplog,
):
    class RequestTimeout(Exception):
        pass

    bot = _unit_bot()
    bot.exchange = "binance"
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    bot._asyncio_ws_callback_last_log_ms = 0

    with caplog.at_level(logging.WARNING):
        handled = bot._handle_asyncio_runtime_exception(
            {
                "message": "Future exception was never retrieved",
                "exception": RequestTimeout("Connection timeout"),
            }
        )

    assert handled is True
    assert any("websocket callback RequestTimeout" in r.message for r in caplog.records)
    assert (
        bot._handle_asyncio_runtime_exception(
            {
                "message": "Future exception was never retrieved",
                "exception": RuntimeError("strategy failure"),
            }
        )
        is False
    )


def test_candle_fetch_concurrency_is_conservative_for_history_replay():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "hyperliquid"

    assert bot._candle_fetch_concurrency(context="history_replay") == 1

    bot.exchange = "kucoin"
    assert bot._candle_fetch_concurrency(context="history_replay") == 1

    bot.exchange = "gateio"
    assert bot._candle_fetch_concurrency(context="history_replay") == 1

    bot.config = _unit_config({"live": {"startup": {"warmup_concurrency": 7}}})
    assert bot._candle_fetch_concurrency(context="history_replay") == 7


@pytest.mark.asyncio
async def test_start_bot_treats_shutdown_cancelled_warmup_as_clean_stop(monkeypatch):
    bot = _unit_bot()
    bot.refresh_protective_authoritative_state = AsyncMock(return_value=False)
    bot.runtime_identity = TEST_RUNTIME_IDENTITY
    bot._runtime_manifest_written = True
    bot.exchange = "bybit"
    bot.user = "test_user"
    bot.quote = "USDT"
    bot.start_time_ms = 1_000_000
    bot.config = _unit_config({"live": {}})
    bot.debug_mode = False
    bot.stop_signal_received = False
    bot._shutdown_in_progress = False
    bot._bot_ready = False
    bot.user_info = {"exchange": "bybit"}
    bot._log_startup_banner = lambda: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("shutdown cancellation should not be recorded as startup error")
    )
    bot._monitor_flush_snapshot = AsyncMock()
    stop_events = []
    bot._monitor_emit_stop = lambda *args, **kwargs: stop_events.append((args, kwargs))
    bot.init_markets = AsyncMock()
    bot._equity_hard_stop_enabled = lambda *args, **kwargs: False

    async def _format(*args, **kwargs):
        return None

    async def _warmup():
        bot.stop_signal_received = True
        raise asyncio.CancelledError("shutdown during warmup")

    monkeypatch.setattr(passivbot_module, "format_approved_ignored_coins", _format)
    bot.warmup_trading_ready_candles = _warmup

    await bot.start_bot()

    assert bot.stop_signal_received is True
    assert bot._bot_ready is False
    assert stop_events
    assert stop_events[-1][0][0] == "startup_aborted"
    assert stop_events[-1][1]["payload"]["stage"] == "warmup_trading_ready_candles"


@pytest.mark.asyncio
async def test_start_bot_bounds_trading_ready_warmup_failure(monkeypatch, caplog):
    bot = _unit_bot()
    bot.refresh_protective_authoritative_state = AsyncMock(return_value=False)
    bot.balance = 100.0
    bot.refresh_authoritative_state = AsyncMock(return_value=True)
    bot.runtime_identity = TEST_RUNTIME_IDENTITY
    bot._runtime_manifest_written = True
    bot.exchange = "bybit"
    bot.user = "test_user"
    bot.quote = "USDT"
    bot.start_time_ms = 1_000_000
    bot.config = _unit_config({"live": {}})
    bot.debug_mode = False
    bot.stop_signal_received = False
    bot._shutdown_in_progress = False
    bot._bot_ready = False
    bot.user_info = {"exchange": "bybit"}
    bot._log_startup_banner = lambda: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot._monitor_flush_snapshot = AsyncMock()
    bot._monitor_emit_stop = lambda *args, **kwargs: None
    bot.init_markets = AsyncMock()
    bot._equity_hard_stop_enabled = lambda *args, **kwargs: False
    secret = "api_key=trading-ready-warmup-secret"

    async def _format(*args, **kwargs):
        return None

    async def _warmup():
        from ccxt.base.errors import NetworkError

        raise NetworkError(secret)

    async def _sleep(*args, **kwargs):
        bot.stop_signal_received = True

    monkeypatch.setattr(passivbot_module, "format_approved_ignored_coins", _format)
    bot.warmup_trading_ready_candles = _warmup
    bot._sleep_unless_shutdown = _sleep

    with caplog.at_level(logging.INFO):
        await bot.start_bot()

    assert bot.stop_signal_received is True
    assert "trading-ready candle warmup skipped" in caplog.text
    assert "error_type=NetworkError" in caplog.text
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.asyncio
async def test_start_bot_reports_and_propagates_programmer_error(monkeypatch, caplog):
    bot = _unit_bot()
    bot.refresh_protective_authoritative_state = AsyncMock(return_value=False)
    bot.balance = 100.0
    bot.refresh_authoritative_state = AsyncMock(return_value=True)
    bot.runtime_identity = TEST_RUNTIME_IDENTITY
    bot._runtime_manifest_written = True
    bot.exchange = "gateio"
    bot.user = "test_user"
    bot.quote = "USDT"
    bot.start_time_ms = 1_000_000
    bot.config = _unit_config(
        {
            "live": {
                "execution": {"execution_delay_seconds": 5.0},
            }
        }
    )
    bot.debug_mode = False
    bot.stop_signal_received = False
    bot._shutdown_in_progress = False
    bot._bot_ready = False
    bot.user_info = {"exchange": "gateio"}
    bot._log_startup_banner = lambda: None
    monitor_events = []
    stop_events = []
    bot._monitor_record_event = lambda *args, **kwargs: monitor_events.append(
        (args, kwargs)
    )
    bot._monitor_record_error = MagicMock()
    bot._monitor_flush_snapshot = AsyncMock()
    bot._monitor_emit_stop = lambda *args, **kwargs: stop_events.append((args, kwargs))
    bot.init_markets = AsyncMock()
    bot.warmup_trading_ready_candles = AsyncMock()
    secret = "api_key=terminal-startup-secret"
    failure = ValueError(secret)
    failure.status = "422"
    failure.code = "10006"
    bot.warmup_trading_ready_candles = AsyncMock(side_effect=failure)

    async def _format(*args, **kwargs):
        return None

    monkeypatch.setattr(passivbot_module, "format_approved_ignored_coins", _format)

    with caplog.at_level(logging.CRITICAL):
        with pytest.raises(ValueError) as exc_info:
            await bot.start_bot()

    incident_events = [
        item
        for item in monitor_events
        if item[0][0] in {"error.bot", "error.bot.detail"}
    ]
    assert [item[0][0] for item in incident_events] == [
        "error.bot",
        "error.bot.detail",
    ]
    summary = incident_events[0][0][2]
    detail = incident_events[1][0][2]
    assert summary["stage"] == "warmup_trading_ready_candles"
    assert summary["incident_id"] == detail["incident_id"]
    assert summary["origin"] != "unknown"
    assert detail["traceback"]["frame_count"] >= 1
    assert detail["traceback"]["includes_exception_text"] is False
    bot._monitor_record_error.assert_not_called()
    assert stop_events[-1][0][0] == "startup_error"
    assert stop_events[-1][1]["payload"] == {
        "stage": "warmup_trading_ready_candles",
        "error_type": "ValueError",
    }
    assert exc_info.value is failure
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    # The outer lifecycle handler retains the failing phase even after cleanup
    # observers have returned to idle, and correlates the visible traceback.
    monkeypatch.setattr(passivbot_module, "bot", bot, raising=False)
    bot._log_silence_watchdog_stage = "idle"
    with caplog.at_level(logging.ERROR):
        passivbot_module._log_process_failure(
            "passivbot fatal error", exc_info.value, action="stop"
        )
    assert "stage=warmup_trading_ready_candles" in caplog.text
    assert f"incident_id={summary['incident_id']}" in caplog.text
    assert "Traceback" in caplog.text
    assert "ValueError" in caplog.text
    assert secret not in caplog.text


def test_startup_timing_marks_log_once(monkeypatch, caplog):
    bot = _unit_bot()
    now_ms = [1_000]

    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now_ms[0])

    Passivbot._startup_timing_begin(bot)
    now_ms[0] = 2_500
    with caplog.at_level(logging.INFO):
        Passivbot._startup_timing_mark(bot, "account")
        now_ms[0] = 4_000
        Passivbot._startup_timing_mark(bot, "account")
        now_ms[0] = 9_000
        Passivbot._startup_timing_mark(bot, "active-candle", details="symbols=2")

    messages = [
        record.message
        for record in caplog.records
        if "startup timing" in record.message
    ]
    assert messages == [
        "[boot] startup timing | account-ready=1.50s | since_previous=1.50s",
        "[boot] startup timing | active-candle-ready=8.00s | since_previous=6.50s | symbols=2",
    ]


def test_background_warmup_uses_low_priority_candle_concurrency():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "bitget"
    bot.max_n_concurrent_ohlcvs_1m_updates = 8

    assert bot._candle_fetch_concurrency(context="runtime") == 8
    assert bot._candle_fetch_concurrency(context="background warmup") == 1


def test_ws_reconnect_warning_logs_are_throttled(monkeypatch, caplog):
    bot = _unit_bot()
    bot.exchange = "kucoin"
    now_ms = [1_000]

    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now_ms[0])

    with caplog.at_level(logging.DEBUG):
        for reconnect_no in range(1, 6):
            Passivbot._log_ws_reconnect(
                bot,
                reconnect_no=reconnect_no,
                retry_delay_s=1.0,
                reason="connection_lost",
                exc=TimeoutError("ping timeout"),
            )

    reconnect_records = [
        record
        for record in caplog.records
        if "[ws] kucoin: connection lost" in record.message
    ]
    assert [record.levelno for record in reconnect_records] == [
        logging.WARNING,
        logging.WARNING,
        logging.WARNING,
        logging.DEBUG,
        logging.DEBUG,
    ]


def test_ws_reconnect_emits_bounded_structured_event(monkeypatch, caplog):
    sink = ListEventSink()
    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot._live_event_current_cycle_id = "cy_ws"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    now_ms = [1_000]
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now_ms[0])
    exception_value = "wss://ws.example.test/reconnect?api_key=SECRET_TOKEN"

    with caplog.at_level(logging.DEBUG):
        try:
            raise TimeoutError(exception_value)
        except TimeoutError as exc:
            Passivbot._log_ws_reconnect(
                bot,
                reconnect_no=1,
                retry_delay_s=1.25,
                reason="time_sync",
                exc=exc,
            )

    assert exception_value not in caplog.text
    assert "SECRET_TOKEN" not in caplog.text
    assert "wss://" not in caplog.text
    assert "error_type=TimeoutError" in caplog.text
    assert "reconnect #1" in caplog.text
    assert "stack_frames=" in caplog.text
    assert "Traceback" not in caplog.text

    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.WEBSOCKET_RECONNECT
    ]
    assert len(events) == 1
    event = events[0]
    assert event.level == "warning"
    assert event.component == "exchange.websocket"
    assert event.tags == (EventTags.EXCHANGE, EventTags.WEBSOCKET)
    assert event.cycle_id == "cy_ws"
    assert event.status == "degraded"
    assert event.reason_code == ReasonCodes.WEBSOCKET_RECONNECT
    assert event.data == {
        "reconnect_no": 1,
        "retry_delay_ms": 1_250,
        "reason": "time_sync",
        "rate_limited": False,
        "warning_visible": True,
        "traceback_emitted": True,
        "error_type": "TimeoutError",
    }
    assert "SECRET" not in json.dumps(event.to_dict())
    route = DEFAULT_ROUTES[EventTypes.WEBSOCKET_RECONNECT]
    assert route.structured is True
    assert route.monitor is True
    assert route.console is False
    assert route.text is False

    Passivbot._log_ws_reconnect(
        bot,
        reconnect_no=4,
        retry_delay_s=2.5,
        reason="rate_limited",
        rate_limited=True,
    )
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    rate_limit_event = sink.events[-1]
    assert rate_limit_event.event_type == EventTypes.WEBSOCKET_RECONNECT
    assert rate_limit_event.level == "debug"
    assert rate_limit_event.data == {
        "reconnect_no": 4,
        "retry_delay_ms": 2_500,
        "reason": "rate_limited",
        "rate_limited": True,
        "warning_visible": False,
        "traceback_emitted": False,
    }

    pathological_error = type("Error" + "X" * 512, (Exception,), {})
    with caplog.at_level(logging.DEBUG):
        Passivbot._log_ws_reconnect(
            bot,
            reconnect_no=5,
            retry_delay_s=3.0,
            reason="private reason wss://SECRET",
            exc=pathological_error("wss://SECRET?api_key=SECRET"),
        )
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    pathological_event = sink.events[-1]
    assert pathological_event.data["reason"] == "other"
    assert pathological_event.data["error_type"] == "unknown"
    assert pathological_event.data["traceback_emitted"] is False
    assert "error_type=unknown" in caplog.text
    assert "wss://SECRET" not in caplog.text
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_ws_reconnect_redacts_sensitive_traceback_frame_components(monkeypatch, caplog):
    sink = ListEventSink()
    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 1_000_000)

    def raise_timeout():
        raise TimeoutError("safe")

    sensitive_function = types.FunctionType(
        raise_timeout.__code__.replace(
            co_name="wss://ws.example/private?id=opaque123",
            co_filename="wss://ws.example/private?api_key=SECRET_TOKEN",
        ),
        globals(),
    )

    with caplog.at_level(logging.DEBUG):
        try:
            sensitive_function()
        except TimeoutError as exc:
            Passivbot._log_ws_reconnect(
                bot,
                reconnect_no=1,
                retry_delay_s=1.0,
                reason="connection_lost",
                exc=exc,
            )

    assert "opaque123" not in caplog.text
    assert "SECRET_TOKEN" not in caplog.text
    assert "api_key" not in caplog.text
    assert "wss://" not in caplog.text
    assert "stack_frames=" in caplog.text
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert sink.events[-1].data["traceback_emitted"] is True
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_ws_reconnect_bounds_stack_depth_without_extracting_traceback(
    monkeypatch, caplog
):
    sink = ListEventSink()
    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 1_000_000)
    monkeypatch.setattr(
        passivbot_module.traceback,
        "extract_tb",
        lambda *_args, **_kwargs: pytest.fail("traceback extraction must stay unused"),
    )

    def raise_deep(depth):
        if depth:
            return raise_deep(depth - 1)
        raise TimeoutError("safe")

    with caplog.at_level(logging.DEBUG):
        try:
            raise_deep(12)
        except TimeoutError as exc:
            Passivbot._log_ws_reconnect(
                bot,
                reconnect_no=1,
                retry_delay_s=1.0,
                reason="connection_lost",
                exc=exc,
            )

    assert "stack_frames=4" in caplog.text
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert sink.events[-1].data["traceback_emitted"] is True
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_ws_reconnect_does_not_consume_traceback_cadence_when_debug_disabled(
    monkeypatch, caplog
):
    sink = ListEventSink()
    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 1_000_000)

    try:
        raise TimeoutError("safe")
    except TimeoutError as exc:
        with caplog.at_level(logging.INFO):
            Passivbot._log_ws_reconnect(
                bot,
                reconnect_no=1,
                retry_delay_s=1.0,
                reason="connection_lost",
                exc=exc,
            )
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert sink.events[-1].data["traceback_emitted"] is False
        assert not hasattr(bot, "_ws_reconnect_traceback_last_ms")
        assert "stack_frames=" not in caplog.text

        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            Passivbot._log_ws_reconnect(
                bot,
                reconnect_no=2,
                retry_delay_s=1.0,
                reason="connection_lost",
                exc=exc,
            )

    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert sink.events[-1].data["traceback_emitted"] is True
    assert bot._ws_reconnect_traceback_last_ms == 1_000_000
    assert "stack_frames=" in caplog.text
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_background_candle_warmup_marks_full_warmup_ready(monkeypatch, caplog):
    bot = _unit_bot()
    now_ms = [10_000]
    calls = []

    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now_ms[0])

    async def warmup_candles_staggered(**kwargs):
        calls.append(kwargs)
        now_ms[0] = 14_250

    bot.warmup_candles_staggered = warmup_candles_staggered
    Passivbot._startup_timing_begin(bot)

    with caplog.at_level(logging.INFO):
        await Passivbot._background_candle_warmup_task(bot)

    assert calls == [{"context": "background warmup"}]
    assert any("full-warmup-ready=4.25s" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_background_candle_warmup_bounds_failure_diagnostic(caplog):
    bot = _unit_bot()
    secret = "wss://private.example.test/?token=BACKGROUND_SECRET"

    async def warmup_candles_staggered(**kwargs):
        raise RuntimeError(secret)

    bot.warmup_candles_staggered = warmup_candles_staggered

    with caplog.at_level(logging.ERROR):
        await Passivbot._background_candle_warmup_task(bot)

    assert "background warmup failed" in caplog.text
    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text


def test_handle_order_update_logs_summary_and_dedupes(caplog, monkeypatch):
    bot = _unit_bot()
    bot.execution_scheduled = False
    _set_authoritative_epoch_state(bot, epoch=0)
    now = [1000.0]

    monkeypatch.setattr(time, "time", lambda: now[0])

    batch = [
        {"symbol": "SOL/USDC:USDC", "status": "open"},
        {"symbol": "BTC/USDC:USDC", "status": "canceled"},
    ]

    with caplog.at_level(logging.DEBUG):
        bot.handle_order_update(batch)
        bot.handle_order_update(batch)
        now[0] += 5.1
        bot.handle_order_update(batch)

    ws_logs = [record.message for record in caplog.records if "[ws]" in record.message]
    assert all(record.levelno == logging.DEBUG for record in caplog.records if "[ws]" in record.message)
    assert ws_logs == [
        "[ws] account refresh requested cause=replace_hint events=2 symbols=BTC,SOL statuses=canceled,open",
        "[ws] account refresh requested cause=replace_hint events=2 symbols=BTC,SOL statuses=canceled,open",
    ]
    assert bot.execution_scheduled is True
    assert bot._authoritative_pending_confirmations == {
        "balance": 1,
        "positions": 1,
        "open_orders": 1,
        "fills": 1,
    }


def test_handle_order_update_ignores_empty_batches(caplog):
    bot = _unit_bot()
    bot.execution_scheduled = False

    with caplog.at_level(logging.INFO):
        bot.handle_order_update([])

    assert bot.execution_scheduled is False
    assert not [record.message for record in caplog.records if "[ws]" in record.message]


def test_handle_order_update_suppresses_recent_self_echoes(caplog, monkeypatch):
    bot = _unit_bot()
    bot.execution_scheduled = False
    bot._authoritative_pending_confirmations = {}
    now_ms = 1_000_000
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now_ms)
    bot.recent_order_executions = [
        {
            "symbol": "BTC/USDC:USDC",
            "side": "buy",
            "position_side": "long",
            "price": 70000.0,
            "qty": 0.001,
            "execution_timestamp": now_ms,
        }
    ]
    bot.recent_order_cancellations = [
        {
            "symbol": "ETH/USDC:USDC",
            "id": "cancel-target",
            "side": "sell",
            "position_side": "long",
            "price": 2500.0,
            "qty": 0.01,
            "execution_timestamp": now_ms,
        }
    ]
    batch = [
        {
            "symbol": "BTC/USDC:USDC",
            "side": "buy",
            "position_side": "long",
            "price": 70000.0,
            "qty": 0.001,
            "status": "open",
        },
        {
            "symbol": "ETH/USDC:USDC",
            "id": "cancel-target",
            "side": "sell",
            "position_side": "long",
            "price": 2500.0,
            "qty": 0.01,
            "status": "canceled",
            "filled": 0,
        },
    ]

    with caplog.at_level(logging.INFO):
        bot.handle_order_update(batch)

    assert bot.execution_scheduled is True
    assert bot._authoritative_pending_confirmations == {}
    assert not [record.message for record in caplog.records if "[ws]" in record.message]


def test_handle_order_update_cancel_hint_requests_full_confirmation(
    caplog, monkeypatch
):
    bot = _unit_bot()
    bot.execution_scheduled = False
    _set_authoritative_epoch_state(bot, epoch=7)
    bot.state_change_detected_by_symbol = set()
    bot.recent_order_cancellations = []

    monkeypatch.setattr(time, "time", lambda: 1000.0)
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 1_000_000)

    with caplog.at_level(logging.DEBUG):
        bot.handle_order_update(
            [
                {
                    "symbol": "BTC/USDT:USDT",
                    "status": "canceled",
                    "id": "manual-cancel",
                }
            ]
        )

    assert bot.execution_scheduled is True
    assert bot.state_change_detected_by_symbol == {"BTC/USDT:USDT"}
    assert bot._authoritative_pending_confirmations == {
        "balance": 8,
        "positions": 8,
        "open_orders": 8,
        "fills": 8,
    }
    assert any("cause=cancel_hint" in record.message for record in caplog.records)
    assert any(
        "account-critical refresh requested" in record.message
        and "reason=order_ws_cancel_hint" in record.message
        for record in caplog.records
    )


def test_handle_order_update_fill_hint_requests_full_confirmation(caplog, monkeypatch):
    bot = _unit_bot()
    bot.execution_scheduled = False
    bot._authoritative_pending_confirmations = {"open_orders": 1}
    _set_authoritative_epoch_state(bot, epoch=4)
    now = [1000.0]

    monkeypatch.setattr(time, "time", lambda: now[0])

    with caplog.at_level(logging.INFO):
        bot.handle_order_update(
            [{"symbol": "PARA-TOTAL2/USDC:USDC", "status": "closed"}]
        )

    assert bot.execution_scheduled is True
    assert bot._authoritative_pending_confirmations == {
        "open_orders": 5,
        "balance": 5,
        "positions": 5,
        "fills": 5,
    }
    assert any("cause=fill_hint" in record.message for record in caplog.records)


def test_log_staged_refresh_timings_logs_only_for_slow_refreshes(caplog):
    bot = _unit_bot()
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot)

    with caplog.at_level(logging.DEBUG):
        bot._log_staged_refresh_timings({"open_orders"}, {"open_orders": 250}, 250)
        bot._log_staged_refresh_timings(
            {"balance", "positions", "open_orders", "fills"},
            {"balance": 250, "positions": 300, "open_orders": 200, "fills": 400},
            650,
        )
        bot._log_staged_refresh_timings(
            {"balance", "positions", "open_orders"},
            {"balance": 500, "positions": 600, "open_orders": 700},
            1700,
        )
        bot._log_staged_refresh_timings(
            {"balance", "positions", "open_orders", "fills"},
            {"balance": 2500, "positions": 3000, "open_orders": 2000, "fills": 4000},
            8500,
        )
        _set_authoritative_epoch_state(bot, changed={"positions"})
        bot._log_staged_refresh_timings(
            {"balance", "positions", "open_orders", "fills"},
            {"balance": 1200, "positions": 1700, "open_orders": 900, "fills": 1300},
            4100,
        )
        _set_authoritative_epoch_state(bot)
        bot._log_staged_refresh_timings(
            {"balance", "positions", "open_orders", "fills"},
            {"balance": 2500, "positions": 3000, "open_orders": 2000, "fills": 4000},
            10500,
        )

    state_logs = [
        (record.levelname, record.message)
        for record in caplog.records
        if "[state]" in record.message
    ]
    assert state_logs == [
        (
            "DEBUG",
            "[state] staged refresh timings | plan=balance,fills,open_orders,positions | wall=650ms | surface_sum=1150ms | surface_max=400ms | parallel=yes | balance=250ms fills=400ms open_orders=200ms positions=300ms",
        ),
        (
            "DEBUG",
            "[state] staged refresh timings | plan=balance,open_orders,positions | wall=1700ms | surface_sum=1800ms | surface_max=700ms | parallel=yes | balance=500ms open_orders=700ms positions=600ms residual=1000ms residual_hint=scheduler_or_lock_wait",
        ),
        (
            "DEBUG",
            "[state] staged refresh timings | plan=balance,fills,open_orders,positions | wall=8500ms | surface_sum=11500ms | surface_max=4000ms | parallel=yes | balance=2500ms fills=4000ms open_orders=2000ms positions=3000ms residual=4500ms residual_hint=scheduler_or_lock_wait",
        ),
        (
            "DEBUG",
            "[state] staged refresh timings | plan=balance,fills,open_orders,positions | wall=4100ms | surface_sum=5100ms | surface_max=1700ms | parallel=yes | balance=1200ms fills=1300ms open_orders=900ms positions=1700ms residual=2400ms residual_hint=scheduler_or_lock_wait",
        ),
        (
            "INFO",
            "[state] staged refresh timings | plan=balance,fills,open_orders,positions | wall=10500ms | surface_sum=11500ms | surface_max=4000ms | parallel=yes | balance=2500ms fills=4000ms open_orders=2000ms positions=3000ms residual=6500ms residual_hint=scheduler_or_lock_wait",
        ),
    ]


def test_log_staged_refresh_timings_keeps_meaningful_change_structured_at_info(caplog):
    sink = ListEventSink()
    bot = _unit_bot()
    bot._live_event_current_cycle_id = "cy_refresh"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink], monitor_sinks=[]
    )
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot, changed={"positions"})

    with caplog.at_level(logging.DEBUG):
        bot._log_staged_refresh_timings(
            {"balance", "positions", "open_orders", "fills"},
            {"balance": 1200, "positions": 1700, "open_orders": 900, "fills": 1300},
            4100,
        )

    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    timing_logs = [
        record
        for record in caplog.records
        if "[state] staged refresh timings" in record.message
    ]
    assert len(timing_logs) == 1
    assert timing_logs[0].levelno == logging.DEBUG
    event = sink.events[0]
    assert event.event_type == EventTypes.STATE_REFRESH_TIMING
    assert event.level == "info"
    assert event.component == "state.refresh"
    assert event.tags == ("state", "refresh", "account")
    assert event.cycle_id == "cy_refresh"
    assert event.status == "succeeded"
    assert event.reason_code == ReasonCodes.STAGED_REFRESH_TIMING
    assert event.data["plan"] == ["balance", "fills", "open_orders", "positions"]
    assert event.data["timings_ms"] == {
        "balance": 1200,
        "fills": 1300,
        "open_orders": 900,
        "positions": 1700,
    }
    assert event.data["wall_ms"] == 4100
    assert event.data["surface_sum_ms"] == 5100
    assert event.data["surface_max_ms"] == 1700
    assert event.data["residual_ms"] == 2400
    assert event.data["meaningful_change"] is True
    assert event.data["epoch_changed"] == ["positions"]
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_log_staged_refresh_timings_skips_structured_debug_sample():
    sink = ListEventSink()
    bot = _unit_bot()
    bot._live_event_current_cycle_id = "cy_refresh_debug"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink], monitor_sinks=[]
    )
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot)

    bot._log_staged_refresh_timings(
        {"balance", "positions", "open_orders", "fills"},
        {"balance": 250, "positions": 300, "open_orders": 200, "fills": 400},
        650,
    )

    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert sink.events == []
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_order_wave_summary_logs_elapsed_lifecycle(monkeypatch, caplog):
    bot = _unit_bot()
    bot._order_wave_seq = 0
    bot._order_wave_last_summary_key = None
    clock = iter([1_000_000, 1_002_500])
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: next(clock))

    wave = bot._begin_order_wave(
        [{"symbol": "BTC/USDT:USDT"}],
        [{"symbol": "ETH/USDT:USDT"}],
    )
    wave["cancel_posted"] = 1
    wave["create_posted"] = 1
    wave["cancel_ms"] = 400
    wave["create_ms"] = 600

    with caplog.at_level(logging.INFO):
        bot._log_order_wave_summary(wave)

    assert any(
        "[order] wave complete | id=1 | elapsed_ms=2500 | cancel 1->1 | create 1->1"
        in record.message
        and "symbols=BTC,ETH" in record.message
        for record in caplog.records
    )


def test_order_wave_summary_uses_event_console_when_available(monkeypatch, caplog):
    bot = _unit_bot()
    bot._order_wave_seq = 0
    bot._order_wave_last_summary_key = None
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = object()
    emitted = []
    bot._emit_order_wave_completed_event = lambda wave, **kwargs: emitted.append(
        (wave, kwargs)
    )
    clock = iter([1_000_000, 1_002_500])
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: next(clock))

    wave = bot._begin_order_wave(
        [{"symbol": "BTC/USDT:USDT"}],
        [{"symbol": "ETH/USDT:USDT"}],
    )
    wave["cancel_posted"] = 1
    wave["create_posted"] = 1

    with caplog.at_level(logging.INFO):
        bot._log_order_wave_summary(wave)

    assert emitted
    assert emitted[0][1]["elapsed_ms"] == 2500
    assert emitted[0][1]["level"] == "info"
    assert not any(
        "[order] wave complete" in record.message for record in caplog.records
    )


def test_order_wave_settlement_logs_authoritative_confirmation(monkeypatch, caplog):
    bot = _unit_bot()
    bot._order_wave_seq = 0
    bot._pending_order_waves = []
    times = iter([1_000_000, 1_000_500, 1_003_000, 1_003_000])
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: next(times))

    wave = bot._begin_order_wave(
        [{"symbol": "BTC/USDT:USDT"}],
        [{"symbol": "ETH/USDT:USDT"}],
    )
    _set_authoritative_epoch_state(bot, epoch=4)
    bot._authoritative_pending_confirmations = {}
    bot._order_wave_in_progress = wave
    bot._request_authoritative_confirmation({"open_orders"})
    bot._order_wave_in_progress = None
    wave["cancel_posted"] = 1
    wave["create_posted"] = 1
    bot._track_order_wave_confirmation(wave)

    _set_authoritative_epoch_state(
        bot,
        epoch=5,
        fresh={"open_orders"},
        changed={"open_orders", "positions"},
    )

    with caplog.at_level(logging.INFO):
        blocked, details = bot._authoritative_execution_barrier_state()

    assert blocked is False
    assert details["missing"] == []
    assert bot._pending_order_waves == []
    assert bot._authoritative_pending_confirmations == {}
    assert any(
        "[order] wave settled | id=1 | elapsed_ms=3000 | confirm_ms=2500"
        in record.message
        and "confirmed=open_orders" in record.message
        and "changed=open_orders,positions" in record.message
        and "symbols=BTC,ETH" in record.message
        for record in caplog.records
    )


def test_order_wave_settlement_uses_event_console_when_available(monkeypatch, caplog):
    bot = _unit_bot()
    bot._order_wave_seq = 0
    bot._pending_order_waves = []
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = object()
    emitted = []
    bot._emit_execution_confirmation_satisfied_event = lambda **kwargs: emitted.append(
        kwargs
    )
    times = iter([1_000_000, 1_000_500, 1_003_000, 1_003_000])
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: next(times))

    wave = bot._begin_order_wave(
        [{"symbol": "BTC/USDT:USDT"}],
        [{"symbol": "ETH/USDT:USDT"}],
    )
    _set_authoritative_epoch_state(bot, epoch=4)
    bot._authoritative_pending_confirmations = {}
    bot._order_wave_in_progress = wave
    bot._request_authoritative_confirmation({"open_orders"})
    bot._order_wave_in_progress = None
    wave["cancel_posted"] = 1
    wave["create_posted"] = 1
    bot._track_order_wave_confirmation(wave)

    with caplog.at_level(logging.INFO):
        bot._log_settled_order_waves(
            current_epoch=5,
            fresh_surfaces={"open_orders"},
            changed_surfaces=["open_orders", "positions"],
        )

    assert emitted
    assert emitted[0]["elapsed_ms"] == 3000
    assert emitted[0]["confirm_ms"] == 2500
    assert emitted[0]["level"] == "info"
    assert bot._pending_order_waves == []
    assert not any(
        "[order] wave settled" in record.message for record in caplog.records
    )


def test_order_wave_settlement_demotes_quick_open_orders_confirmation(
    monkeypatch, caplog
):
    bot = _unit_bot()
    bot._pending_order_waves = [
        {
            "id": 7,
            "started_ms": 1_000_000,
            "posted_ms": 1_000_500,
            "cancel_posted": 1,
            "create_posted": 1,
            "symbols": ["BTC/USDT:USDT"],
            "confirmations": {"open_orders": 5},
        }
    ]
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 1_003_000)

    with caplog.at_level(logging.DEBUG):
        bot._log_settled_order_waves(
            current_epoch=5,
            fresh_surfaces={"open_orders"},
            changed_surfaces=["open_orders"],
        )

    settled_records = [
        record for record in caplog.records if "[order] wave settled" in record.message
    ]
    assert len(settled_records) == 1
    assert settled_records[0].levelno == logging.DEBUG
    assert bot._pending_order_waves == []


@pytest.mark.asyncio
async def test_update_pnls_routine_empty_refresh_timing_demoted_to_debug(
    monkeypatch, caplog
):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    cached_events = [
        SimpleNamespace(timestamp=1_700_000_000_000, id="fill-1", source_ids=["fill-1"])
    ]

    class _Manager:
        def __init__(self, events):
            self._events = list(events)
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()
            self.history_scope = "all"

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    times = iter([1_000_000, 1_030_000])
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: next(times, 1_030_000))
    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = _with_fill_coverage_api(_Manager(cached_events))
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0

    with caplog.at_level(logging.DEBUG):
        result = await bot.update_pnls(source="routine_prefetch:minute_boundary")

    assert result is True
    fill_timing_records = [
        record
        for record in caplog.records
        if "[fills] refresh timing" in record.message
    ]
    assert len(fill_timing_records) == 1
    assert fill_timing_records[0].levelno == logging.DEBUG
    assert "elapsed=30000ms" in fill_timing_records[0].message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "add_new_fill"),
    [
        ("staged_blocking", False),
        ("routine_prefetch:minute_boundary", True),
    ],
    ids=["staged_source", "new_fill"],
)
async def test_update_pnls_completed_refresh_timing_trigger_cases_stay_debug(
    monkeypatch, caplog, source, add_new_fill
):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    cached_event = SimpleNamespace(
        timestamp=1_700_000_000_000,
        id="fill-1",
        source_ids=["fill-1"],
    )
    refreshed_events = [cached_event]
    if add_new_fill:
        refreshed_events.append(
            SimpleNamespace(
                timestamp=1_700_000_060_000,
                id="fill-2",
                source_ids=["fill-2"],
            )
        )

    class _Manager:
        def __init__(self):
            self._events = [cached_event]
            self.history_scope = "all"

        async def refresh_latest(self, **kwargs):
            self._events = list(refreshed_events)

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    times = iter([1_000_000, 1_001_000])
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: next(times, 1_001_000))
    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = _with_fill_coverage_api(_Manager())
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._request_authoritative_confirmation = MagicMock()
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    refresh_summaries = []
    bot._emit_fills_refresh_summary_event = lambda **kwargs: refresh_summaries.append(
        kwargs
    )
    bot.logging_level = 0
    bot._health_rate_limits = 0

    with caplog.at_level(logging.DEBUG):
        result = await bot.update_pnls(source=source)

    assert result is True
    fill_timing_records = [
        record
        for record in caplog.records
        if "[fills] refresh timing" in record.message
    ]
    assert len(fill_timing_records) == 1
    assert fill_timing_records[0].levelno == logging.DEBUG
    assert f"source={source}" in fill_timing_records[0].message
    assert f"new={int(add_new_fill)}" in fill_timing_records[0].message
    assert len(refresh_summaries) == 1
    assert refresh_summaries[0]["level"] == "info"
    if add_new_fill:
        bot._request_authoritative_confirmation.assert_called_once_with(
            ACCOUNT_SURFACES
        )
    else:
        bot._request_authoritative_confirmation.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "current_source_ids",
        "current_id",
        "current_qty",
        "current_fee_paid",
        "expect_confirmation",
    ),
    [
        (["fill-a", "fill-b"], "fill-a+fill-b", -2.0, -0.01, True),
        (["fill-a"], "fill-a", -2.0, -0.01, True),
        (["fill-a"], "fill-a", -1.0, -0.02, False),
    ],
    ids=["mixed_new_source", "same_source_structural_change", "fee_only_change"],
)
@pytest.mark.parametrize("previous_status", ["pending", "complete", "two_phase"])
async def test_update_pnls_confirms_only_structural_enrichment(
    previous_status,
    current_source_ids,
    current_id,
    current_qty,
    current_fee_paid,
    expect_confirmation,
):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    class WeakFillEvent(fem.FillEvent):
        __slots__ = ("__weakref__",)

    previous = WeakFillEvent.from_dict(
        {
            "timestamp": 1_700_000_000_000,
            "id": "fill-a",
            "source_ids": ["fill-a"],
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "qty": -1.0,
            "price": 100.0,
            "fee_paid": -0.01,
            "pb_order_type": "close",
            "position_side": "long",
            "client_order_id": "pb-close",
            "pnl": 0.0,
            "pnl_status": "pending" if previous_status == "pending" else "complete",
            "pnl_source": {
                "pending": fem.PNL_SOURCE_PENDING,
                "complete": fem.PNL_SOURCE_AUTHORITATIVE,
                "two_phase": fem.PNL_SOURCE_SYNTHETIC_DEGRADED,
            }[previous_status],
        }
    )
    previous_ref = ref(previous)
    previous_payload = previous.to_dict()
    current = fem.FillEvent.from_dict(
        {
            **previous_payload,
            "id": current_id,
            "source_ids": current_source_ids,
            "qty": current_qty,
            "fee_paid": current_fee_paid,
            "pnl": 1.0,
            "pnl_status": "complete",
            "pnl_source": fem.PNL_SOURCE_AUTHORITATIVE,
        }
    )
    repaired = fem.FillEvent.from_dict(
        {**previous_payload, "pnl_source": fem.PNL_SOURCE_AUTHORITATIVE}
    )

    class _Manager:
        def __init__(self, original):
            self._events = [original]

        async def refresh_degraded_pnl_events(self, **_kwargs):
            self._events = [repaired]
            assert previous_ref() is not None

        async def refresh_latest(self, **_kwargs):
            self._events = [current]
            assert (previous_ref() is None) == (previous_status == "complete")

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return "all"

        def set_history_scope(self, _scope):
            pass

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = _with_fill_coverage_api(_Manager(previous))
    del previous
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = MagicMock()
    bot._log_enriched_fill_events = MagicMock()
    bot._request_authoritative_confirmation = MagicMock()
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot._emit_fills_refresh_summary_event = MagicMock()
    bot.logging_level = 0
    bot._health_rate_limits = 0

    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    ledger.stamp("positions", now_ms=bot.get_exchange_time())
    observation = (ledger.epoch, ledger.surfaces["positions"].revision)
    assert await bot.update_pnls(source="staged_blocking") is True
    assert bot._hsl_fill_tail_observation == (
        None if expect_confirmation else observation
    )

    if previous_status in {"pending", "two_phase"}:
        bot._log_enriched_fill_events.assert_called_once()
        (pair,) = bot._log_enriched_fill_events.call_args.args[0]
        assert pair[0] is previous_ref()
        assert pair[1] is (current if previous_status == "pending" else repaired)
    else:
        bot._log_enriched_fill_events.assert_not_called()
    # A mixed aggregate is already accounted by the enrichment path, so it
    # requests confirmation without counting the aggregate as a second fill.
    bot._log_new_fill_events.assert_not_called()
    if expect_confirmation:
        bot._request_authoritative_confirmation.assert_called_once_with(
            ACCOUNT_SURFACES
        )
    else:
        bot._request_authoritative_confirmation.assert_not_called()


def test_min_effective_cost_blocks_are_aggregated(caplog):
    bot = _unit_bot()
    bot._min_effective_cost_last_log_ms = {}
    bot._min_effective_cost_log_interval_ms = 60 * 60 * 1000
    bot._min_effective_cost_summary_last_log_ms = 0
    bot._min_effective_cost_summary_log_interval_ms = 60 * 60 * 1000
    bot.is_pside_enabled = lambda _pside: True
    idx_to_symbol = {idx: f"SYM{idx}/USDT:USDT" for idx in range(5)}
    out = {
        "diagnostics": {
            "min_effective_cost_blocks": [
                {
                    "symbol_idx": idx,
                    "pside": "long",
                    "balance": 1000.0,
                    "effective_limit": 0.1,
                    "entry_initial_qty_fraction": 0.01,
                    "projected_initial_cost": 1.0,
                    "effective_min_cost": 10.0,
                }
                for idx in range(5)
            ]
        }
    }

    with caplog.at_level(logging.INFO):
        bot._log_min_effective_cost_blocks(out, idx_to_symbol)

    infos = [
        record.message for record in caplog.records if record.levelno == logging.INFO
    ]
    warnings = [
        record.message for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert (
        sum("initial entry blocked by min effective cost | SYM" in msg for msg in infos)
        == 3
    )
    assert not warnings
    assert any("blocked=5 detailed=3 suppressed=0" in msg for msg in infos)


def test_forager_selection_summary_formatter_exact_format():
    message = Passivbot._format_forager_selection_summary(
        pside="long",
        slots_to_fill=1,
        selected_symbols=("DOGE", "SOL", "ETH"),
        incumbent_symbols=("DOGE",),
        score_hysteresis_margin=0.005,
        reason="selection_changed",
        top_scores=[("SOL", 1, 0.625), ("DOGE", 2, 0.623)],
        hysteresis_events=[("DOGE", "SOL", 0.002, True)],
    )

    assert message == (
        "[forager] long selection | slots=1 selected=DOGE,SOL,ETH incumbents=DOGE "
        "hyst=0.005 reason=selection_changed events=kept:DOGE<->SOL gap=0.002 "
        "top=1:SOL=0.625,2:DOGE=0.623"
    )


def test_forager_selection_summary_formatter_bounds_hostile_tokens_for_live_console():
    hostile = "bad, field;|\n\t" + ("x" * 300)
    message = Passivbot._format_forager_selection_summary(
        pside=hostile,
        slots_to_fill=10**20,
        selected_symbols=tuple(hostile for _ in range(10)),
        incumbent_symbols=tuple(hostile for _ in range(10)),
        score_hysteresis_margin=0.005,
        reason=hostile,
        top_scores=[(hostile, 10**20, 0.625) for _ in range(10)],
        hysteresis_events=[(hostile, hostile, 0.002, True) for _ in range(10)],
    )
    record = logging.LogRecord(
        "test", logging.INFO, __file__, 0, "%s", (message,), None
    )
    record.created = 0.0
    record.log_prefix = "hyperliquid"
    formatter = logging.Formatter(DEFAULT_FORMAT_WITH_PREFIX, datefmt=DEFAULT_DATEFMT)
    formatter.converter = time.gmtime
    rendered = formatter.format(record)

    assert "\n" not in message
    assert "\r" not in message
    assert "\t" not in message
    assert hostile not in message
    assert "selected=bad__...,bad__...,bad__...,+7" in message
    assert "incumbents=bad__...,bad__...,bad__...,+7" in message
    assert len(message) <= Passivbot.FORAGER_SELECTION_CONSOLE_MESSAGE_MAX_LEN
    assert Passivbot.FORAGER_SELECTION_CONSOLE_MESSAGE_MAX_LEN == 240 - (
        len(rendered) - len(message)
    )
    assert len(rendered) <= 240


def test_forager_selection_diagnostics_preserves_transition_and_cadence(
    monkeypatch, caplog
):
    bot = _unit_bot()
    bot._forager_selection_info_interval_ms = 1_000
    bot._forager_selection_debug_interval_ms = 1_000
    now = [1_000]
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now[0])
    base = {
        "diagnostics": {
            "forager_selections": [
                {
                    "pside": "long",
                    "slots_to_fill": 1,
                    "ranking_required": True,
                    "candidate_count": 2,
                    "eligible_count": 2,
                    "excluded_candidates": [],
                    "deferral_reason": None,
                    "score_hysteresis_margin": 0.005,
                    "selected_symbol_indices": [0],
                    "incumbent_symbol_indices": [0],
                    "top_scores": [
                        {"symbol_idx": 0, "rank": 1, "score": 0.625, "selected": True},
                        {"symbol_idx": 1, "rank": 2, "score": 0.623, "selected": False},
                    ],
                    "hysteresis_events": [
                        {
                            "incumbent_symbol_idx": 0,
                            "challenger_symbol_idx": 1,
                            "score_gap": 0.002,
                            "kept_incumbent": True,
                        }
                    ],
                }
            ]
        }
    }
    replacement = deepcopy(base)
    selection = replacement["diagnostics"]["forager_selections"][0]
    selection["selected_symbol_indices"] = [1]
    selection["incumbent_symbol_indices"] = [1]
    selection["hysteresis_events"][0]["kept_incumbent"] = False
    idx_to_symbol = {0: "SOL/USDT:USDT", 1: "DOGE/USDT:USDT"}

    with caplog.at_level(logging.DEBUG):
        Passivbot._log_forager_selection_diagnostics(bot, base, idx_to_symbol)
        now[0] = 1_001
        Passivbot._log_forager_selection_diagnostics(bot, replacement, idx_to_symbol)
        now[0] = 2_001
        Passivbot._log_forager_selection_diagnostics(bot, replacement, idx_to_symbol)

    info_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.INFO
        and "[forager] long selection" in record.message
    ]
    debug_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and "[forager] long score detail" in record.message
    ]
    assert [
        message.split("reason=", 1)[1].split(" ", 1)[0] for message in info_messages
    ] == [
        "selection_changed",
        "hysteresis_replacement",
        "periodic",
    ]
    assert "events=replaced:SOL<->DOGE gap=0.002" in info_messages[1]
    assert len(debug_messages) == 3


def test_forager_selection_compact_info_preserves_structured_and_debug_detail(caplog):
    bot = _unit_bot()
    sink = ListEventSink()
    bot.exchange = "binance"
    bot.user = "binance_01"
    bot.bot_id = "bot_1"
    bot._live_event_current_cycle_id = "cy_forager_compact"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink], monitor_sinks=[]
    )
    long_coin = "X" * 80
    challenger_coin = "Y" * 80
    symbol = f"{long_coin}/USDT:USDT"
    challenger = f"{challenger_coin}/USDT:USDT"
    out = {
        "diagnostics": {
            "forager_selections": [
                {
                    "pside": "long",
                    "slots_to_fill": 1,
                    "ranking_required": True,
                    "candidate_count": 2,
                    "eligible_count": 2,
                    "excluded_candidates": [],
                    "deferral_reason": None,
                    "score_hysteresis_margin": 0.005,
                    "selected_symbol_indices": [0],
                    "incumbent_symbol_indices": [0],
                    "top_scores": [
                        {
                            "symbol_idx": 0,
                            "rank": 1,
                            "score": 0.625,
                            "volume_component": 0.4,
                            "ema_readiness_component": 0.5,
                            "log_range_component": 1.0,
                            "selected": True,
                            "incumbent": True,
                        }
                    ],
                    "hysteresis_events": [
                        {
                            "incumbent_symbol_idx": 0,
                            "challenger_symbol_idx": 1,
                            "score_gap": 0.002,
                            "kept_incumbent": True,
                        }
                    ],
                }
            ]
        }
    }

    with caplog.at_level(logging.DEBUG):
        Passivbot._log_forager_selection_diagnostics(
            bot, out, {0: symbol, 1: challenger}
        )

    info_message = next(
        record.message
        for record in caplog.records
        if record.levelno == logging.INFO
        and "[forager] long selection" in record.message
    )
    debug_message = next(
        record.message
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and "[forager] long score detail" in record.message
    )
    assert long_coin not in info_message
    assert long_coin in debug_message
    assert "vol=0.400" in debug_message
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    event = next(
        event
        for event in sink.events
        if event.event_type == EventTypes.FORAGER_SELECTION
    )
    assert event.data["selected_symbols"] == [symbol]
    assert event.data["incumbent_symbols"] == [symbol]
    assert event.data["top_scores"] == [
        {
            "symbol": symbol,
            "rank": 1,
            "score": 0.625,
            "volume_component": 0.4,
            "ema_readiness_component": 0.5,
            "log_range_component": 1.0,
            "selected": True,
            "incumbent": True,
        }
    ]
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_forager_selection_diagnostics_log_scores_and_hysteresis(caplog):
    bot = _unit_bot()
    sink = ListEventSink()
    bot.exchange = "binance"
    bot.user = "binance_01"
    bot.bot_id = "bot_1"
    bot._live_event_current_cycle_id = "cy_forager"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    out = {
        "diagnostics": {
            "forager_selections": [
                {
                    "pside": "long",
                    "slots_to_fill": 1,
                    "ranking_required": True,
                    "candidate_count": 2,
                    "eligible_count": 2,
                    "excluded_candidates": [],
                    "deferral_reason": None,
                    "score_hysteresis_margin": 0.005,
                    "selected_symbol_indices": [1],
                    "incumbent_symbol_indices": [1],
                    "top_scores": [
                        {
                            "symbol_idx": 0,
                            "rank": 1,
                            "score": 0.625,
                            "volume_component": 0.4,
                            "ema_readiness_component": 0.5,
                            "log_range_component": 1.0,
                            "selected": False,
                            "incumbent": False,
                        },
                        {
                            "symbol_idx": 1,
                            "rank": 2,
                            "score": 0.623,
                            "volume_component": 0.3,
                            "ema_readiness_component": 0.6,
                            "log_range_component": 0.9,
                            "selected": True,
                            "incumbent": True,
                        },
                    ],
                    "hysteresis_events": [
                        {
                            "incumbent_symbol_idx": 1,
                            "incumbent_score": 0.623,
                            "challenger_symbol_idx": 0,
                            "challenger_score": 0.625,
                            "score_gap": 0.002,
                            "kept_incumbent": True,
                        }
                    ],
                }
            ]
        }
    }
    idx_to_symbol = {0: "SOL/USDT:USDT", 1: "DOGE/USDT:USDT"}

    with caplog.at_level(logging.DEBUG):
        Passivbot._log_forager_selection_diagnostics(bot, out, idx_to_symbol)
        Passivbot._log_forager_selection_diagnostics(bot, out, idx_to_symbol)

    messages = [record.message for record in caplog.records]
    info_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.INFO
        and "[forager] long selection" in record.message
    ]
    assert len(info_messages) == 1
    assert any("selected=DOGE" in msg for msg in messages)
    assert any("kept:DOGE<->SOL" in msg for msg in messages)
    assert not any("DOGE/USDT:USDT" in msg for msg in messages)
    assert any("[forager] long score detail" in msg for msg in messages)
    assert any("vol=0.400" in msg for msg in messages)
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.FORAGER_SELECTION
    ]
    assert len(events) == 2
    assert events[0].cycle_id == "cy_forager"
    assert events[0].level == "info"
    assert events[0].data["source"] == "rust_orchestrator"
    assert events[0].data["selected_symbols"] == ["DOGE/USDT:USDT"]
    assert events[0].data["incumbent_symbols"] == ["DOGE/USDT:USDT"]
    assert events[0].data["hysteresis_event_count"] == 1
    assert events[0].data["top_scores"][0]["symbol"] == "SOL/USDT:USDT"
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_forager_selection_diagnostics_demotes_rank_only_changes(caplog):
    bot = _unit_bot()
    base = {
        "diagnostics": {
            "forager_selections": [
                {
                    "pside": "long",
                    "slots_to_fill": 2,
                    "ranking_required": True,
                    "candidate_count": 2,
                    "eligible_count": 2,
                    "excluded_candidates": [],
                    "deferral_reason": None,
                    "score_hysteresis_margin": 0.005,
                    "selected_symbol_indices": [0, 1],
                    "incumbent_symbol_indices": [0, 1],
                    "top_scores": [
                        {"symbol_idx": 0, "rank": 1, "score": 0.625, "selected": True},
                        {"symbol_idx": 1, "rank": 2, "score": 0.623, "selected": True},
                    ],
                    "hysteresis_events": [],
                }
            ]
        }
    }
    rank_changed = deepcopy(base)
    rank_changed["diagnostics"]["forager_selections"][0]["selected_symbol_indices"] = [
        1,
        0,
    ]
    rank_changed["diagnostics"]["forager_selections"][0]["top_scores"] = [
        {"symbol_idx": 1, "rank": 1, "score": 0.626, "selected": True},
        {"symbol_idx": 0, "rank": 2, "score": 0.624, "selected": True},
    ]
    idx_to_symbol = {0: "SOL/USDT:USDT", 1: "DOGE/USDT:USDT"}

    with caplog.at_level(logging.DEBUG):
        Passivbot._log_forager_selection_diagnostics(bot, base, idx_to_symbol)
        Passivbot._log_forager_selection_diagnostics(bot, rank_changed, idx_to_symbol)

    info_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.INFO
        and "[forager] long selection" in record.message
    ]
    debug_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.DEBUG
        and "[forager] long score detail" in record.message
    ]
    assert len(info_messages) == 1
    assert len(debug_messages) == 2


def test_forager_selection_diagnostics_demotes_no_incumbent_selection_churn(caplog):
    bot = _unit_bot()
    base = {
        "diagnostics": {
            "forager_selections": [
                {
                    "pside": "long",
                    "slots_to_fill": 1,
                    "ranking_required": True,
                    "candidate_count": 2,
                    "eligible_count": 2,
                    "excluded_candidates": [],
                    "deferral_reason": None,
                    "score_hysteresis_margin": 0.02,
                    "selected_symbol_indices": [0],
                    "incumbent_symbol_indices": [],
                    "top_scores": [
                        {"symbol_idx": 0, "rank": 1, "score": 0.625, "selected": True},
                        {"symbol_idx": 1, "rank": 2, "score": 0.623, "selected": False},
                    ],
                    "hysteresis_events": [],
                }
            ]
        }
    }
    changed = deepcopy(base)
    changed["diagnostics"]["forager_selections"][0]["selected_symbol_indices"] = [1]
    changed["diagnostics"]["forager_selections"][0]["top_scores"] = [
        {"symbol_idx": 1, "rank": 1, "score": 0.626, "selected": True},
        {"symbol_idx": 0, "rank": 2, "score": 0.624, "selected": False},
    ]
    idx_to_symbol = {0: "SOL/USDT:USDT", 1: "DOGE/USDT:USDT"}

    with caplog.at_level(logging.DEBUG):
        Passivbot._log_forager_selection_diagnostics(bot, base, idx_to_symbol)
        Passivbot._log_forager_selection_diagnostics(bot, changed, idx_to_symbol)

    info_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.INFO
        and "[forager] long selection" in record.message
    ]
    assert len(info_messages) == 1
    assert any(
        "selection changed without incumbents/events" in record.message
        for record in caplog.records
        if record.levelno == logging.DEBUG
    )


def test_active_candle_incomplete_publish_lag_is_info_throttled(monkeypatch, caplog):
    bot = _unit_bot()
    bot._active_candle_incomplete_last_log_ms = {}
    times = iter([1_000_000, 1_060_000, 1_400_001])
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: next(times))
    ordered = ["BTC/USDT:USDT", "ETH/USDT:USDT"]
    missing = [
        {
            "symbol": "BTC/USDT:USDT",
            "reason": "missing_latest_completed_1m",
            "missing_candles": 1,
        }
    ]

    with caplog.at_level(logging.DEBUG):
        bot._log_active_candle_refresh_incomplete(ordered, missing)
        bot._log_active_candle_refresh_incomplete(ordered, missing)
        bot._log_active_candle_refresh_incomplete(ordered, missing)

    levels = [
        record.levelname
        for record in caplog.records
        if "active completed-candle refresh incomplete" in record.message
    ]
    assert levels == ["INFO", "DEBUG", "DEBUG"]
    assert any("likely_publish_lag=yes" in record.message for record in caplog.records)


def test_active_candle_incomplete_actionable_gap_still_warns(monkeypatch, caplog):
    bot = _unit_bot()
    bot._active_candle_incomplete_last_log_ms = {}
    times = iter([1_000_000, 1_060_000, 1_400_001])
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: next(times))
    ordered = ["BTC/USDT:USDT", "ETH/USDT:USDT"]
    missing = [
        {
            "symbol": "BTC/USDT:USDT",
            "reason": "missing_latest_completed_1m",
            "missing_candles": 2,
        }
    ]

    with caplog.at_level(logging.DEBUG):
        bot._log_active_candle_refresh_incomplete(ordered, missing)
        bot._log_active_candle_refresh_incomplete(ordered, missing)
        bot._log_active_candle_refresh_incomplete(ordered, missing)

    levels = [
        record.levelname
        for record in caplog.records
        if "active completed-candle refresh incomplete" in record.message
    ]
    assert levels == ["WARNING", "DEBUG", "WARNING"]


def test_candle_health_missing_trailing_1m_gap_is_not_actionable_during_grace():
    bot = _unit_bot()
    bot.config = _unit_config({})

    assert (
        bot._candle_health_missing_is_actionable(
            "1m",
            True,
            1,
            {"last_cached_age_ms": 60_000, "refresh_age_ms": 30_000},
        )
        is False
    )
    assert (
        bot._candle_health_missing_is_actionable(
            "1m",
            True,
            1,
            {"last_cached_age_ms": 60_000, "refresh_age_ms": 61_000},
        )
        is True
    )
    assert (
        bot._candle_health_missing_is_actionable(
            "1m",
            True,
            2,
            {"last_cached_age_ms": 120_000, "refresh_age_ms": 30_000},
        )
        is True
    )
    assert (
        bot._candle_health_missing_is_actionable(
            "1h",
            True,
            1,
            {"last_cached_age_ms": 3_600_000, "refresh_age_ms": 30_000},
        )
        is True
    )


def test_candle_health_summary_formatter_exact_format():
    message = Passivbot._format_candle_health_summary(
        symbol_count=3,
        unhealthy_surface_count=3,
        stale_count=2,
        synthetic_count=4,
        worst_missing=6,
        unhealthy_samples=[
            ("BTC", "1m", 2, 3),
            ("ETH", "1h", 1, None),
            ("SOL", "15m", 6, None),
        ],
    )

    assert message == (
        "[candle] health: scope=warmup_cache symbols=3 unhealthy_surfaces=3 stale=2 synthetic=4 "
        "worst_missing=6 unhealthy_tf=15m:1,1h:1,+1tf | BTC 1m missing=2 tail=3; +2 more"
    )


def test_candle_health_summary_formatter_bounds_hostile_labels_for_live_console():
    hostile = "bad label;|\n\t" + ("x" * 100)
    message = Passivbot._format_candle_health_summary(
        symbol_count=10**20,
        unhealthy_surface_count=10,
        stale_count=10**20,
        synthetic_count=10**20,
        worst_missing=10**20,
        unhealthy_samples=[(hostile, hostile, 10**20, 10**20) for _ in range(10)],
    )
    record = logging.LogRecord(
        "test", logging.INFO, __file__, 0, "%s", (message,), None
    )
    record.created = 0.0
    record.log_prefix = "hyperliquid"
    formatter = logging.Formatter(DEFAULT_FORMAT_WITH_PREFIX, datefmt=DEFAULT_DATEFMT)
    formatter.converter = time.gmtime
    rendered = formatter.format(record)

    assert "\n" not in message
    assert "\r" not in message
    assert "\t" not in message
    assert "+10 more" in message
    assert len(message) <= Passivbot.CANDLE_HEALTH_CONSOLE_MESSAGE_MAX_LEN
    record.log_prefix = "x" * 32
    assert len(formatter.format(record)) <= 240
    assert len(rendered) <= 240


def test_candle_health_summary_projection_preserves_debug_payload_and_transition(
    monkeypatch, caplog
):
    bot = _unit_bot()
    bot.active_symbols = ["BTC/USDT:USDT"]
    bot.open_orders = {}
    bot.positions = {}
    bot.config = _unit_config({"live": {}})
    report = {
        "symbols": {
            "BTC/USDT:USDT": {
                "timeframes": {
                    "1m": {
                        "coverage_ok": False,
                        "required": True,
                        "missing_candles": 2,
                        "last_cached_ts": 0,
                        "end_ts": 60_000,
                        "runtime_synthetic_count": 3,
                        "open_tail_gap": True,
                        "tail_gap_candles": 2,
                    }
                }
            }
        }
    }
    calls = []

    def build_report(symbols):
        calls.append(set(symbols))
        return report

    monkeypatch.setattr(bot, "build_required_candle_health_report", build_report)

    with caplog.at_level(logging.DEBUG):
        bot._maybe_log_candle_health_summary()
        bot._maybe_log_candle_health_summary()

    info_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.INFO
        and record.message.startswith("[candle] health:")
    ]
    debug_records = [
        record
        for record in caplog.records
        if record.message.startswith("[candle] health diagnostics |")
    ]
    assert calls == [{"BTC/USDT:USDT"}, {"BTC/USDT:USDT"}]
    assert info_messages == [
        "[candle] health: scope=warmup_cache symbols=1 unhealthy_surfaces=1 stale=0 synthetic=3 "
        "worst_missing=2 unhealthy_tf=1m:1 | BTC 1m missing=2 tail=2"
    ]
    assert len(debug_records) == 2
    assert debug_records[0].args[1] == {
        "BTC/USDT:USDT": {
            "1m": {
                "ok": False,
                "required": True,
                "missing": 2,
                "last_cached_ts": 0,
                "synthetic": 3,
                "open_tail_gap": True,
                "tail_gap_candles": 2,
            }
        }
    }


def test_candle_health_summary_failure_is_bounded(monkeypatch, caplog):
    secret = "api_secret=health-summary-secret\nTraceback (most recent call last)"
    bot = _unit_bot()
    bot.active_symbols = ["BTC/USDT:USDT"]
    bot.open_orders = {}
    bot.positions = {}

    def fail_report(_symbols):
        raise RuntimeError(secret)

    monkeypatch.setattr(bot, "build_required_candle_health_report", fail_report)

    with caplog.at_level(logging.DEBUG):
        bot._maybe_log_candle_health_summary()

    records = [
        record
        for record in caplog.records
        if "[candle] health diagnostics failed" in record.message
    ]
    assert len(records) == 1
    assert records[0].getMessage().endswith("error_type=RuntimeError")
    assert secret not in records[0].getMessage()
    assert "Traceback" not in records[0].getMessage()


def test_memory_snapshot_is_interesting_only_initially_or_on_large_change():
    bot = _unit_bot()

    assert bot._memory_snapshot_is_interesting(prev=None, pct_change=None) is True
    assert (
        bot._memory_snapshot_is_interesting(prev={"rss": 100}, pct_change=10.0) is False
    )
    assert (
        bot._memory_snapshot_is_interesting(prev={"rss": 100}, pct_change=24.999)
        is False
    )
    assert (
        bot._memory_snapshot_is_interesting(prev={"rss": 100}, pct_change=25.0) is True
    )
    assert (
        bot._memory_snapshot_is_interesting(prev={"rss": 100}, pct_change=-25.0) is True
    )
    assert (
        bot._memory_snapshot_is_interesting(prev={"rss": 100}, pct_change=30.0) is True
    )


def _memory_snapshot_bot():
    bot = _unit_bot()
    bot.cm = SimpleNamespace(
        _cache={
            "BTC/USDT:USDT": np.zeros((3, 6), dtype=np.float64),
            "ETH/USDT:USDT": np.zeros((2, 6), dtype=np.float64),
        },
        _tf_range_cache={
            "BTC/USDT:USDT": {("1m", 1): (np.zeros((4, 6), dtype=np.float64),)},
        },
    )
    bot._mem_log_prev = None
    bot.live_event_console_enabled = False
    bot._live_event_pipeline = None
    return bot


def test_memory_snapshot_event_falls_back_to_compact_info_and_keeps_debug_detail(
    monkeypatch, caplog
):
    bot = _memory_snapshot_bot()
    emitted = []
    bot._emit_memory_snapshot_event = lambda **kwargs: emitted.append(kwargs)
    monkeypatch.setattr(
        passivbot_module, "_get_process_rss_bytes", lambda: 198 * 1024 * 1024
    )

    with caplog.at_level(logging.DEBUG):
        bot._log_memory_snapshot(now_ms=1_000)

    assert len(emitted) == 1
    assert emitted[0]["rss_bytes"] == 198 * 1024 * 1024
    assert len(emitted[0]["cache_samples"]) == 2
    assert len(emitted[0]["timeframe_cache_samples"]) == 1
    info_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.INFO and record.message.startswith("[memory]")
    ]
    assert info_messages == ["[memory] rss=198.0MiB cache=0.0MiB/2sym tf=0.0MiB/1rng"]
    assert all(len(message) <= 240 for message in info_messages)
    assert any("cm_top=BTC" in record.message for record in caplog.records)
    assert bot._mem_log_prev == {
        "timestamp": 1_000,
        "rss": 198 * 1024 * 1024,
        "cm_cache_bytes": 240,
    }


def test_memory_snapshot_structured_console_owns_info_and_routine_stays_debug(
    monkeypatch, caplog
):
    bot = _memory_snapshot_bot()
    emitted = []
    bot._emit_memory_snapshot_event = lambda **kwargs: emitted.append(kwargs)
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = SimpleNamespace(console_sink=object())
    monkeypatch.setattr(
        passivbot_module, "_get_process_rss_bytes", lambda: 198 * 1024 * 1024
    )

    with caplog.at_level(logging.DEBUG):
        bot._log_memory_snapshot(now_ms=1_000)

    assert len(emitted) == 1
    assert not any(
        record.levelno == logging.INFO and record.message.startswith("[memory]")
        for record in caplog.records
    )
    assert any(
        record.levelno == logging.DEBUG and record.message.startswith("[memory]")
        for record in caplog.records
    )

    caplog.clear()
    bot._mem_log_prev = {"timestamp": 1_000, "rss": 200 * 1024 * 1024}
    monkeypatch.setattr(
        passivbot_module, "_get_process_rss_bytes", lambda: 220 * 1024 * 1024
    )
    with caplog.at_level(logging.DEBUG):
        bot._log_memory_snapshot(now_ms=2_000)

    assert len(emitted) == 2
    assert emitted[0]["operator_visible"] is True
    assert emitted[1]["operator_visible"] is False
    assert emitted[1]["rss_delta_percent"] == pytest.approx(10.0)
    assert not any(
        record.levelno == logging.INFO and record.message.startswith("[memory]")
        for record in caplog.records
    )
    assert any(
        record.levelno == logging.DEBUG and record.message.startswith("[memory]")
        for record in caplog.records
    )


def test_memory_snapshot_optional_accounting_is_read_only(monkeypatch):
    from io import BytesIO

    bot = _memory_snapshot_bot()
    bot._pnls_manager = SimpleNamespace(_events=[object()] * 3)
    bot.cm.gap_memory_counts = lambda: {"gap_rows": 500, "packed_gap_rows": 400}
    sample = b"Pss: 100 kB\nPss_Anon: 91 kB\nSwapPss: 2 kB\nNotPss: 123 kB\n"
    monkeypatch.setattr(passivbot_module.sys, "platform", "linux")
    monkeypatch.setattr(passivbot_module, "open", lambda *args: BytesIO(sample), raising=False)
    monkeypatch.setattr(passivbot_module, "resource", None)
    assert passivbot_module._memory_footprint(bot) == {
        "pss_bytes": 102400, "anonymous_pss_bytes": 93184, "swap_pss_bytes": 2048,
        "fill_rows": 3, "gap_rows": 500, "packed_gap_rows": 400,
    }

    def denied(*args):
        raise PermissionError

    monkeypatch.setattr(passivbot_module, "open", denied)
    assert passivbot_module._memory_footprint(bot) == {
        "fill_rows": 3, "gap_rows": 500, "packed_gap_rows": 400,
    }
    emitted = []
    bot._emit_memory_snapshot_event = lambda **kwargs: emitted.append(kwargs)
    monkeypatch.setattr(passivbot_module, "_get_process_rss_bytes", lambda: 1024)
    bot.cm.gap_memory_counts = denied
    bot._log_memory_snapshot(now_ms=1_000)
    assert emitted[0]["footprint"] == {}
    assert emitted[0]["rss_bytes"] == 1024


def test_memory_snapshot_event_failure_isolated_from_snapshot_state(
    monkeypatch, caplog
):
    bot = _memory_snapshot_bot()

    def fail_emit(**kwargs):
        del kwargs
        raise OSError("event sink unavailable")

    bot._emit_memory_snapshot_event = fail_emit
    monkeypatch.setattr(
        passivbot_module, "_get_process_rss_bytes", lambda: 198 * 1024 * 1024
    )

    with caplog.at_level(logging.DEBUG):
        bot._log_memory_snapshot(now_ms=1_000)

    assert bot._mem_log_prev["timestamp"] == 1_000
    assert bot._mem_log_prev["rss"] == 198 * 1024 * 1024
    assert "event sink unavailable" not in caplog.text
    assert any(
        "failed to emit memory snapshot event" in record.message
        for record in caplog.records
    )


def test_unstuck_status_reports_coin_override_loss_allowance_pct():
    bot = _unit_bot()
    bot._pnls_manager = object()
    bot.coin_overrides = {
        "HYPE/USDT:USDT": {"bot": {"long": {"risk": {"unstuck": {"loss_allowance_fraction": 0.005}}}}},
        "BTC/USDT:USDT": {"bot": {"long": {}}},
    }
    bot.get_raw_balance = lambda: 2_000.0
    bot._get_realized_loss_memory = lambda: {"drawdown": 0.0}

    def bot_value(pside, key):
        if key == "total_wallet_exposure_limit_ratio":
            return 1.5 if pside == "long" else 0.0
        if key == "unstuck_loss_allowance_fraction":
            return 0.02 if pside == "long" else 0.0
        return 0.0

    def bp(pside, key, symbol=None):
        if (
            pside == "long"
            and key == "unstuck_loss_allowance_fraction"
            and symbol == "HYPE/USDT:USDT"
        ):
            return 0.005
        return bot_value(pside, key)

    bot.bot_value = bot_value
    bot.bp = bp

    info = bot._calc_unstuck_allowance_for_logging("long")

    assert info["allowance"] == pytest.approx(60.0)
    assert info["override_loss_allowance_fractions"] == {
        "HYPE/USDT:USDT": pytest.approx(0.005)
    }
    assert info["override_allowances"]["HYPE/USDT:USDT"] == pytest.approx(15.0)


def test_trailing_status_emits_on_change_then_hourly(monkeypatch):
    bot = _unit_bot()
    bot._trailing_last_status_check_ms = 0
    bot._trailing_status_check_interval_ms = 5 * 60 * 1000
    bot._trailing_unchanged_info_log_interval_ms = 60 * 60 * 1000
    bot._trailing_operator_visible_baseline_by_key = {}
    bot._trailing_operator_visible_ms_by_key = {}
    captured_events = []
    bot._emit_trailing_status_event = lambda **kwargs: captured_events.append(kwargs)
    now = [5 * 60 * 1000]
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now[0])

    item = {
        "symbol": "BTC/USDT:USDT",
        "pside": "long",
        "kind": "entry",
        "payload": {
            "kind": "entry",
            "status": "waiting_threshold",
            "threshold_met": False,
            "retracement_met": False,
            "threshold_fraction": 0.01,
            "retracement_fraction": 0.004,
            "threshold_price": 99_000.0,
            "retracement_price": 99_396.0,
        },
    }
    items = [deepcopy(item)]
    bot._build_trailing_status_items = lambda: deepcopy(items)

    bot._maybe_log_trailing_status()
    now[0] += 5 * 60 * 1000
    bot._maybe_log_trailing_status()
    items[0]["payload"]["status"] = "waiting_retracement"
    items[0]["payload"]["threshold_met"] = True
    now[0] += 5 * 60 * 1000
    bot._maybe_log_trailing_status()
    now[0] += 5 * 60 * 1000
    bot._maybe_log_trailing_status()
    now[0] += 60 * 60 * 1000
    bot._maybe_log_trailing_status()

    assert len(captured_events) == 5
    assert [event["changed"] for event in captured_events] == [
        True,
        False,
        True,
        False,
        False,
    ]
    assert [event["operator_visible"] for event in captured_events] == [
        True,
        False,
        True,
        False,
        True,
    ]
    assert captured_events[0]["symbol"] == "BTC/USDT:USDT"
    assert captured_events[0]["pside"] == "long"
    assert captured_events[0]["kind"] == "entry"
    assert captured_events[2]["payload"]["status"] == "waiting_retracement"


def test_trailing_status_materiality_boundaries_and_per_item_visibility(monkeypatch):
    assert not Passivbot._trailing_status_number_materially_changed(
        0.0, 0.0, relative=True
    )
    assert not Passivbot._trailing_status_number_materially_changed(
        0.01, 0.010499, relative=False
    )
    assert Passivbot._trailing_status_number_materially_changed(
        0.01, 0.0105, relative=False
    )
    assert not Passivbot._trailing_status_number_materially_changed(
        100.0, 100.499, relative=True
    )
    assert Passivbot._trailing_status_number_materially_changed(
        100.0, 100.5, relative=True
    )

    bot = _unit_bot()
    bot._trailing_last_status_check_ms = 0
    bot._trailing_status_check_interval_ms = 5 * 60 * 1000
    bot._trailing_unchanged_info_log_interval_ms = 60 * 60 * 1000
    bot._trailing_operator_visible_baseline_by_key = {}
    bot._trailing_operator_visible_ms_by_key = {}
    captured_events = []
    bot._emit_trailing_status_event = lambda **kwargs: captured_events.append(kwargs)
    now = [5 * 60 * 1000]
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now[0])
    items = [
        {
            "symbol": "BTC/USDT:USDT",
            "pside": "long",
            "kind": "entry",
            "payload": {"status": "waiting_threshold", "threshold_fraction": 0.01},
        },
        {
            "symbol": "ETH/USDT:USDT",
            "pside": "long",
            "kind": "entry",
            "payload": {"status": "waiting_threshold", "threshold_fraction": 0.01},
        },
    ]
    bot._build_trailing_status_items = lambda: deepcopy(items)

    bot._maybe_log_trailing_status()
    now[0] += 5 * 60 * 1000
    items[0]["payload"]["threshold_fraction"] = 0.0105
    bot._maybe_log_trailing_status()

    assert [event["operator_visible"] for event in captured_events] == [
        True,
        True,
        True,
        False,
    ]
    assert [event["changed"] for event in captured_events] == [True, True, True, False]


def test_trailing_status_reappearing_item_is_operator_visible(monkeypatch):
    bot = _unit_bot()
    bot._trailing_last_status_check_ms = 0
    bot._trailing_status_check_interval_ms = 5 * 60 * 1000
    bot._trailing_unchanged_info_log_interval_ms = 60 * 60 * 1000
    bot._trailing_operator_visible_baseline_by_key = {}
    bot._trailing_operator_visible_ms_by_key = {}
    captured_events = []
    bot._emit_trailing_status_event = lambda **kwargs: captured_events.append(kwargs)
    now = [5 * 60 * 1000]
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now[0])
    item = {
        "symbol": "BTC/USDT:USDT",
        "pside": "long",
        "kind": "entry",
        "payload": {"status": "waiting_threshold", "threshold_fraction": 0.01},
    }
    items = [deepcopy(item)]
    bot._build_trailing_status_items = lambda: deepcopy(items)

    bot._maybe_log_trailing_status()
    items.clear()
    now[0] += 5 * 60 * 1000
    bot._maybe_log_trailing_status()
    items.append(deepcopy(item))
    now[0] += 5 * 60 * 1000
    bot._maybe_log_trailing_status()

    assert [event["operator_visible"] for event in captured_events] == [True, True]
    assert [event["changed"] for event in captured_events] == [True, True]


@pytest.mark.asyncio
async def test_update_pnls_shared_memory_backfills_bounded_origin_when_coverage_is_unknown():
    bot = _unit_bot()
    bot.config = _gate_history_config({"live": {}})
    bot._live_risk_uses_authoritative_pnl = lambda: True
    cached_events = [
        SimpleNamespace(timestamp=1_700_000_000_000, id="fill-1", source_ids=["fill-1"])
    ]

    class _Cache:
        covered_start_ms = 0

        def get_known_gaps(self):
            return []

        def mark_covered_start(self, start_ms):
            self.covered_start_ms = start_ms

        def load_metadata(self):
            return {"covered_start_ms": self.covered_start_ms,
                    "oldest_event_ts": cached_events[0].timestamp,
                    "newest_event_ts": cached_events[0].timestamp,
                    "history_scope": "window", "known_gaps": []}

    class _Manager:
        def __init__(self, events, *, history_scope="unknown"):
            self._events = list(events)
            self.cache = _Cache()
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()
            self.history_scope = history_scope

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot._pnls_manager = _with_fill_coverage_api(
        _Manager(cached_events, history_scope="window")
    )
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0

    result = await bot.update_pnls()

    assert result is True
    bot._pnls_manager.refresh.assert_awaited_once_with(
        start_ms=1_700_000_060_000 - 129600 * 60_000, end_ms=None
    )
    bot._pnls_manager.refresh_latest.assert_not_awaited()
    assert bot._pnls_manager.history_scope == "window"
    assert bot._pnls_manager.cache.covered_start_ms == (
        1_700_000_060_000 - 129600 * 60_000
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("matches_unconfirmed_create", [False, True])
async def test_update_pnls_shared_memory_uses_incremental_refresh_when_cache_is_full_history(
    matches_unconfirmed_create,
):
    from ccxt.base.errors import RequestTimeout
    from live.create_failure_guard import CreateFailureGuard
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    symbol = "BTC/USDT:USDT"
    guard = bot._create_failure_guard = CreateFailureGuard()
    unconfirmed = {"symbol": symbol, "custom_id": "submitted-id"}
    guard.submitted(unconfirmed)
    guard.completed(bot, unconfirmed, error=RequestTimeout())
    cached_events = [
        SimpleNamespace(
            timestamp=1_700_000_000_000,
            id="fill-1",
            source_ids=["fill-1"],
            symbol=symbol,
            client_order_id="submitted-id" if matches_unconfirmed_create else "other-id",
        )
    ]

    class _Manager:
        def __init__(self, events, *, history_scope="unknown"):
            self._events = list(events)
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()
            self.history_scope = history_scope

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    bot._pnls_manager = _with_fill_coverage_api(
        _Manager(cached_events, history_scope="all")
    )
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0
    bot._trailing_fill_refresh_started_generation = 4
    bot._trailing_fill_fetch_generation = 4
    bot._trailing_fill_refresh_generation = 4

    result = await bot.update_pnls()

    assert result is True
    assert guard.failures == (0 if matches_unconfirmed_create else 1)
    bot._pnls_manager.refresh.assert_not_awaited()
    bot._pnls_manager.refresh_latest.assert_awaited_once_with(
        overlap=20,
        last_refresh_overlap_ms=10 * 60 * 1000,
    )
    assert bot._pnls_manager.history_scope == "all"
    assert bot._trailing_fill_fetch_generation == 5
    assert bot._trailing_fill_refresh_generation == 5
    assert bot._hsl_fill_tail_observation is None  # No preceding position observation.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "observation_change", ["unchanged", "epoch", "position", "concurrent"]
)
async def test_update_pnls_pending_enrichment_advances_only_trailing_fetch_generation(
    observation_change,
):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    cached_events = [
        SimpleNamespace(
            timestamp=1_700_000_000_000,
            id="unrelated-close-fill",
            source_ids=["unrelated-close-fill"],
            pnl_status="pending",
        )
    ]

    class _Manager:
        def __init__(self, events):
            self._events = list(events)
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return "all"

        def set_history_scope(self, scope):
            pass

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    bot._pnls_manager = _with_fill_coverage_api(_Manager(cached_events))
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0
    bot._trailing_fill_refresh_started_generation = 4
    bot._trailing_fill_fetch_generation = 4
    bot._trailing_fill_refresh_generation = 4
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    if observation_change != "concurrent":
        ledger.stamp("positions", now_ms=1_700_000_060_000)
    started_observation = (
        (ledger.epoch, ledger.surfaces["positions"].revision)
        if observation_change != "concurrent"
        else None
    )
    if observation_change == "epoch":
        bot._pnls_manager.refresh_latest.side_effect = (
            lambda **kwargs: ledger.begin_epoch()
        )
    elif observation_change in {"position", "concurrent"}:

        def observe_positions(**kwargs):
            ledger.stamp("positions", now_ms=1_700_000_060_000)
            # A completed refresh returns None, not stamp's unchanged=False.

        bot._pnls_manager.refresh_latest.side_effect = observe_positions

    result = await bot.update_pnls()

    assert result is False
    bot._pnls_manager.refresh_latest.assert_awaited_once_with(
        overlap=20,
        last_refresh_overlap_ms=10 * 60 * 1000,
    )
    assert bot._trailing_fill_fetch_generation == 5
    assert bot._trailing_fill_refresh_generation == 4
    assert bot._hsl_fill_tail_observation == started_observation
    assert (
        bot._hsl_fill_tail_observation
        == (ledger.epoch, ledger.surfaces["positions"].revision)
    ) is (observation_change == "unchanged")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pnl_required", "cooldown_minutes", "expected_lookback_minutes", "memory_minutes",
     "old_pnl_status", "old_pnl_source"),
    [
        (True, 0.0, 30 * 24 * 60, 30 * 24 * 60, "complete", "authoritative"),
        (False, 2.5, 4, 30 * 24 * 60, "complete", "authoritative"),
        (True, 720.0, 721, 15, "pending", "unknown"),
        (True, 720.0, 721, 15, "complete", fem.PNL_SOURCE_SYNTHETIC_DEGRADED),
        (True, 2.5, 15, 15, "complete", "authoritative"),
    ],
    ids=["pnl_risk", "entry_cooldown", "long_cooldown_pending_old_pnl",
         "long_cooldown_degraded_old_pnl", "pnl_horizon_longer"],
)
async def test_update_pnls_bootstraps_required_consumer_lookback(
    pnl_required, cooldown_minutes, expected_lookback_minutes, memory_minutes,
    old_pnl_status, old_pnl_source
):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: pnl_required
    bot._max_configured_entry_cooldown_minutes = lambda: cooldown_minutes
    now_ms = 1_800_000_000_000
    start_ms = now_ms - int(expected_lookback_minutes * 60_000)
    memory_start_ms = now_ms - int(memory_minutes * 60_000)
    cached_events = [
        SimpleNamespace(
            timestamp=(start_ms + 60_000 if start_ms < memory_start_ms else start_ms - 60_000),
            id="old-fill",
            source_ids=["old-fill"],
            symbol="BTC/USDT:USDT",
            position_side="long",
            side="sell",
            qty=-0.1,
            price=10.0,
            pnl=1.0,
            fee_paid=0.0,
            pnl_status=old_pnl_status,
            pnl_source=old_pnl_source,
        )
    ]
    increase = SimpleNamespace(
        timestamp=now_ms - int(cooldown_minutes * 60_000 / 2),
        id="still-relevant-increase", source_ids=["still-relevant-increase"],
        symbol="BTC/USDT:USDT", position_side="long", side="buy", qty=0.1,
        price=10.0, pnl=0.0, fee_paid=0.0, pnl_status="complete",
        pnl_source="authoritative",
    )

    class _Cache:
        def __init__(self):
            self.covered_start_ms = 0

        def load_metadata(self):
            return {
                "covered_start_ms": self.covered_start_ms,
                "oldest_event_ts": cached_events[0].timestamp,
                "history_scope": "window",
                "known_gaps": [],
            }

        def get_known_gaps(self):
            return []

        def get_covered_start_ms(self):
            return self.covered_start_ms

        def mark_covered_start(self, value):
            self.covered_start_ms = int(value)

    class _Manager:
        def __init__(self, events):
            self._events = list(events)
            self.cache = _Cache()
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()
            self.refresh_for_lookback = AsyncMock(
                side_effect=self._refresh_for_lookback
            )
            self.history_scope = "window"

        async def _refresh_for_lookback(self, *, start_ms):
            if cooldown_minutes > 0 and start_ms <= increase.timestamp:
                self._events.append(increase)
            self.cache.mark_covered_start(start_ms)
            return True

        def get_events(self, start_ms=None):
            if start_ms is None:
                return list(self._events)
            return [event for event in self._events if event.timestamp >= int(start_ms)]

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {
            "live": {
                "fills": {"fills_recent_overlap_minutes": 10.0},
                "startup": {"risk_bootstrap_max_lookback_minutes": memory_minutes},
            },
            "bot": {
                "long": {"entry_cooldown": {"base_duration_minutes": cooldown_minutes}}
            },
        },
        memory_span_minutes=memory_minutes / 5.0,
    )
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = _with_fill_coverage_api(_Manager(cached_events))
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: now_ms
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0

    result = await bot.update_pnls(source="staged_blocking")

    assert result is True
    bot._pnls_manager.refresh_for_lookback.assert_awaited_once_with(start_ms=start_ms)
    bot._pnls_manager.refresh.assert_not_awaited()
    bot._pnls_manager.refresh_latest.assert_not_awaited()
    assert bot._pnls_manager.cache.get_covered_start_ms() == start_ms
    assert bot._pnls_manager.history_scope == "window"
    if cooldown_minutes > 0:
        assert bot._get_last_increase_fill_timestamps(
            [increase.symbol], now_ms=now_ms
        )[increase.symbol]["long"] == increase.timestamp
    if pnl_required:
        assert bot._realized_memory_origin_ms == memory_start_ms
        assert bot._required_pnl_history_start_ms(now_ms, pnl_start_ms=start_ms) == (
            True, memory_start_ms
        )
        if start_ms < memory_start_ms:
            # Older structural facts do not become realized-PnL quality blockers.
            assert bot._required_pnl_events(
                bot._pnls_manager.get_events(), now_ms, pnl_start_ms=start_ms,
                required=True, required_start_ms=memory_start_ms,
            ) == []


@pytest.mark.asyncio
async def test_update_pnls_empty_cache_uses_bounded_recent_fetch_without_history_consumer():
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: False
    bot._max_configured_entry_cooldown_minutes = lambda: 0.0
    now_ms = 1_800_000_000_000

    class _Cache:
        def __init__(self):
            self.covered_start_ms = 0

        def mark_covered_start(self, value):
            self.covered_start_ms = int(value)

    class _Manager:
        def __init__(self):
            self._events = []
            self.cache = _Cache()
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()
            self.history_scope = "unknown"

        def get_events(self, start_ms=None):
            return list(self._events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = _with_fill_coverage_api(_Manager())
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: now_ms
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0

    result = await bot.update_pnls(source="staged_blocking")

    bounded_start_ms = now_ms - 10 * 60_000
    assert result is True
    bot._pnls_manager.refresh.assert_awaited_once_with(
        start_ms=bounded_start_ms,
        end_ms=None,
    )
    bot._pnls_manager.refresh_latest.assert_not_awaited()
    assert bot._pnls_manager.cache.covered_start_ms == bounded_start_ms
    assert bot._pnls_manager.history_scope == "window"


@pytest.mark.asyncio
async def test_update_pnls_rechecks_hsl_requirement_after_delayed_flat_fill():
    bot = _unit_bot()
    now_ms = 1_800_000_000_000
    full_start_ms = now_ms - 30 * 86_400_000
    bounded_start_ms = now_ms - 5 * 60_000
    delayed_fill = SimpleNamespace(
        timestamp=now_ms - 60_000,
        id="delayed-flat-fill",
        source_ids=["delayed-flat-fill"],
        symbol="BTC/USDT:USDT",
        position_side="long",
        side="sell",
        qty=0.1,
        price=10.0,
        pnl=1.0,
        fee_paid=0.0,
        pnl_status="complete",
    )

    class _Cache:
        def load_metadata(self):
            return {
                "covered_start_ms": bounded_start_ms,
                "oldest_event_ts": 0,
                "newest_event_ts": 0,
                "history_scope": "window",
                "known_gaps": [],
            }

        def get_known_gaps(self):
            return []

        def get_covered_start_ms(self):
            return bounded_start_ms

    class _Manager:
        def __init__(self):
            self._events = []
            self.cache = _Cache()
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock(side_effect=self._refresh_latest)
            self.history_scope = "window"

        async def _refresh_latest(self, **kwargs):
            self._events.append(delayed_fill)

        def get_events(self, start_ms=None):
            events = list(self._events)
            if start_ms is not None:
                events = [event for event in events if event.timestamp >= int(start_ms)]
            return events

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    manager = _with_fill_coverage_api(_Manager())
    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {
            "live": {
                "fills": {"fills_recent_overlap_minutes": 10.0},
                "startup": {"risk_bootstrap_max_lookback_minutes": 43200.0},
            }
        },
        memory_span_minutes=8640.0,
    )
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = manager
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: now_ms
    bot._live_risk_uses_authoritative_pnl = lambda: True
    bot._required_fill_history_start_ms = lambda _now_ms, *, pnl_start_ms: (
        (True, full_start_ms) if manager.get_events() else (True, bounded_start_ms)
    )
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0

    result = await bot.update_pnls(source="staged_blocking")

    assert result is False
    manager.refresh_latest.assert_awaited_once()
    assert bot._last_fill_refresh_block_reason == "fill_history_coverage"
    assert (
        manager.get_coverage_status(
            start_ms=full_start_ms,
            end_ms=now_ms,
        )["ready"]
        is False
    )


@pytest.mark.asyncio
async def test_update_pnls_window_lookback_stays_blocked_when_known_gap_persists(
    monkeypatch,
):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    now_ms = 1_800_000_000_000
    lookback_days = 30.0
    start_ms = now_ms - int(lookback_days * 86_400_000)
    cached_events = [
        SimpleNamespace(
            timestamp=start_ms + 180_000,
            id="recent-fill",
            source_ids=["recent-fill"],
            symbol="BTC/USDT:USDT",
            position_side="long",
            side="sell",
            qty=0.1,
            price=10.0,
            pnl=1.0,
            fee_paid=0.0,
            pnl_status="complete",
        )
    ]
    known_gap = {
        "start_ts": start_ms + 60_000,
        "end_ts": start_ms + 120_000,
        "retry_count": 0,
        "reason": "fetch_failed",
        "confidence": 0.0,
    }

    class _Cache:
        def __init__(self):
            self.covered_start_ms = start_ms

        def load_metadata(self):
            return {
                "covered_start_ms": self.covered_start_ms,
                "oldest_event_ts": cached_events[0].timestamp,
                "history_scope": "window",
                "known_gaps": [dict(known_gap)],
            }

        def get_known_gaps(self):
            return [dict(known_gap)]

        def get_covered_start_ms(self):
            return self.covered_start_ms

        def mark_covered_start(self, value):
            self.covered_start_ms = int(value)

    class _Manager:
        def __init__(self, events):
            self._events = list(events)
            self.cache = _Cache()
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()
            self.refresh_for_lookback = AsyncMock(
                side_effect=self._refresh_for_lookback
            )
            self.history_scope = "window"

        async def _refresh_for_lookback(self, *, start_ms):
            self.cache.mark_covered_start(start_ms)
            return False

        def get_events(self, start_ms=None):
            if start_ms is None:
                return list(self._events)
            return [event for event in self._events if event.timestamp >= int(start_ms)]

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {
            "live": {
                "fills": {"fills_recent_overlap_minutes": 10.0},
                "startup": {
                    "risk_bootstrap_max_lookback_minutes": lookback_days * 1440.0
                },
            }
        },
        memory_span_minutes=lookback_days * 1440.0 / 5.0,
    )
    bot._authoritative_pending_confirmations = {}
    bot._trailing_fill_fetch_generation = 7
    bot._pnls_manager = _with_fill_coverage_api(_Manager(cached_events))
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: now_ms
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0

    result = await bot.update_pnls(source="staged_blocking")

    assert result is False
    bot._pnls_manager.refresh_for_lookback.assert_awaited_once_with(start_ms=start_ms)
    bot._pnls_manager.refresh.assert_not_awaited()
    bot._pnls_manager.refresh_latest.assert_not_awaited()
    assert bot._hsl_fill_capture_interval is None
    assert bot._last_fill_refresh_block_reason == "fill_refresh_skipped"
    ledger = getattr(bot, "freshness_ledger", None)
    assert ledger is None or ledger.surface_signature("fills") is None
    assert bot._trailing_fill_fetch_generation == 7

    result = await bot.update_pnls(source="staged_blocking")

    assert result is False
    assert bot._pnls_manager.refresh_for_lookback.await_count == 2
    assert bot._trailing_fill_fetch_generation == 7
    assert getattr(bot, "_hsl_fill_tail_observation", None) is None
    assert bot._hsl_fill_capture_interval is None  # Cache-only repair did not fetch.


@pytest.mark.asyncio
async def test_update_pnls_window_lookback_records_fills_after_known_gap_repair():
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    now_ms = 1_800_000_000_000
    lookback_days = 30.0
    start_ms = now_ms - int(lookback_days * 86_400_000)
    cached_events = [
        SimpleNamespace(
            timestamp=start_ms + 180_000,
            id="recent-fill",
            source_ids=["recent-fill"],
            symbol="BTC/USDT:USDT",
            position_side="long",
            side="sell",
            qty=0.1,
            price=10.0,
            pnl=1.0,
            fee_paid=0.0,
            pnl_status="complete",
        )
    ]
    known_gap = {
        "start_ts": start_ms + 60_000,
        "end_ts": start_ms + 120_000,
        "retry_count": 0,
        "reason": "fetch_failed",
        "confidence": 0.0,
    }

    class _Cache:
        def __init__(self):
            self.covered_start_ms = start_ms
            self.known_gaps = [dict(known_gap)]

        def load_metadata(self):
            return {
                "covered_start_ms": self.covered_start_ms,
                "oldest_event_ts": cached_events[0].timestamp,
                "history_scope": "window",
                "known_gaps": [dict(gap) for gap in self.known_gaps],
            }

        def get_known_gaps(self):
            return [dict(gap) for gap in self.known_gaps]

        def get_covered_start_ms(self):
            return self.covered_start_ms

        def mark_covered_start(self, value):
            self.covered_start_ms = int(value)

    class _Manager:
        def __init__(self, events):
            self._events = list(events)
            self.cache = _Cache()
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()
            self.refresh_for_lookback = AsyncMock(
                side_effect=self._refresh_for_lookback
            )
            self.history_scope = "window"

        async def _refresh_for_lookback(self, *, start_ms):
            self.cache.known_gaps = []
            self.cache.mark_covered_start(start_ms)
            return True

        def get_events(self, start_ms=None):
            if start_ms is None:
                return list(self._events)
            return [event for event in self._events if event.timestamp >= int(start_ms)]

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {
            "live": {
                "fills": {"fills_recent_overlap_minutes": 10.0},
                "startup": {
                    "risk_bootstrap_max_lookback_minutes": lookback_days * 1440.0
                },
            }
        },
        memory_span_minutes=lookback_days * 1440.0 / 5.0,
    )
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = _with_fill_coverage_api(_Manager(cached_events))
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: now_ms
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0

    result = await bot.update_pnls(source="staged_blocking")

    assert result is True
    bot._pnls_manager.refresh_for_lookback.assert_awaited_once_with(start_ms=start_ms)
    bot._pnls_manager.refresh.assert_not_awaited()
    bot._pnls_manager.refresh_latest.assert_not_awaited()
    assert bot.freshness_ledger.surface_signature("fills") is not None
    assert bot._last_fill_refresh_block_reason is None


@pytest.mark.asyncio
async def test_update_pnls_window_lookback_uses_incremental_when_coverage_proven():
    from fill_events_manager import FillRefreshWork

    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    now_ms = 1_800_000_000_000
    lookback_days = 30.0
    start_ms = now_ms - int(lookback_days * 86_400_000)
    cached_events = [
        SimpleNamespace(
            timestamp=start_ms + 60_000,
            id="recent-fill",
            source_ids=["recent-fill"],
            symbol="BTC/USDT:USDT",
            position_side="long",
            side="sell",
            qty=0.1,
            price=10.0,
            pnl=1.0,
            fee_paid=0.0,
            pnl_status="complete",
        )
    ]

    class _Cache:
        def load_metadata(self):
            return {
                "covered_start_ms": start_ms,
                "oldest_event_ts": cached_events[0].timestamp,
                "history_scope": "window",
                "known_gaps": [],
            }

        def get_known_gaps(self):
            return []

        def get_covered_start_ms(self):
            return start_ms

    class _Manager:
        def __init__(self, events):
            self._events = list(events)
            self.cache = _Cache()
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()
            self.refresh_for_lookback = AsyncMock()
            self.history_scope = "window"

        def get_events(self, start_ms=None):
            if start_ms is None:
                return list(self._events)
            return [event for event in self._events if event.timestamp >= int(start_ms)]

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {
            "live": {
                "fills": {"fills_recent_overlap_minutes": 10.0},
                "startup": {
                    "risk_bootstrap_max_lookback_minutes": lookback_days * 1440.0
                },
            }
        },
        memory_span_minutes=lookback_days * 1440.0 / 5.0,
    )
    bot._authoritative_pending_confirmations = {}
    sink = ListEventSink()
    bot.exchange = "bybit"
    bot.user = "bybit_01"
    bot.bot_id = "bot_1"
    bot._live_event_current_cycle_id = "cy_fills"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot._pnls_manager = _with_fill_coverage_api(_Manager(cached_events))
    bot._pnls_manager.refresh_latest.return_value = FillRefreshWork(
        received_rows=1,
        duplicate_rows=1,
        changed_overlap_rows=0,
        ignored_overlap_rows=0,
        pnl_observations=0,
        duplicate_days_checked=1,
        day_replacements=0,
        replay_reused=True,
    )
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: now_ms
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0

    result = await bot.update_pnls()

    assert result is True
    bot._pnls_manager.refresh_for_lookback.assert_not_awaited()
    bot._pnls_manager.refresh.assert_not_awaited()
    bot._pnls_manager.refresh_latest.assert_awaited_once_with(
        overlap=20,
        last_refresh_overlap_ms=10 * 60 * 1000,
    )
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.FILLS_REFRESH_SUMMARY
    ]
    assert len(events) == 1
    event = events[0]
    assert event.cycle_id == "cy_fills"
    assert event.status == "succeeded"
    assert event.reason_code == "fills_refresh_succeeded"
    assert event.data["refresh_mode"] == "incremental_recent"
    assert event.data["event_count_before"] == 1
    assert event.data["event_count_after"] == 1
    assert event.data["coverage_ready_before"] is True
    assert event.data["coverage_ready_after"] is True
    assert event.data["coverage_reason_after"] == "window_covered"
    assert event.data["pending_pnl_count"] == 0
    assert event.data["refresh_work"] == {
        "received_rows": 1,
        "duplicate_rows": 1,
        "changed_overlap_rows": 0,
        "ignored_overlap_rows": 0,
        "pnl_observations": 0,
        "duplicate_days_checked": 1,
        "day_replacements": 0,
        "replay_reused": True,
    }
    assert bot.freshness_ledger.surface_signature("fills") is not None
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_stage", [None, "repair", "repair_structural", "routine"]
)
async def test_update_pnls_repairs_old_degraded_pnl_before_marking_fills_authoritative(
    failure_stage,
):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    now_ms = 1_800_000_000_000
    lookback_days = 30.0
    start_ms = now_ms - int(lookback_days * 86_400_000)
    degraded = SimpleNamespace(
        timestamp=start_ms + 60_000,
        id="degraded-close",
        source_ids=["degraded-close"],
        symbol="SOL/USDT:USDT",
        position_side="long",
        side="sell",
        qty=-4.0,
        price=103.0,
        pnl=5.0,
        fee_paid=-0.1,
        pnl_status="complete",
        pnl_source=fem.PNL_SOURCE_SYNTHETIC_DEGRADED,
    )
    authoritative = SimpleNamespace(
        **{
            **vars(degraded),
            "source_ids": (
                ["degraded-close", "new-close"]
                if failure_stage == "repair_structural"
                else ["degraded-close"]
            ),
            "qty": -5.0 if failure_stage == "repair_structural" else -4.0,
            "pnl": 3.0,
            "pnl_source": fem.PNL_SOURCE_AUTHORITATIVE,
        }
    )

    class _Cache:
        def load_metadata(self):
            return {
                "covered_start_ms": start_ms,
                "oldest_event_ts": degraded.timestamp,
                "history_scope": "window",
                "known_gaps": [],
            }

        def get_known_gaps(self):
            return []

        def get_covered_start_ms(self):
            return start_ms

    class _Manager:
        def __init__(self):
            self._events = [degraded]
            self.cache = _Cache()
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()
            self.refresh_for_lookback = AsyncMock()
            self.refresh_degraded_pnl_events = AsyncMock(
                side_effect=self._repair_degraded
            )

        async def _repair_degraded(self, **_kwargs):
            self._events = [authoritative]
            if failure_stage in {"repair", "repair_structural"}:
                raise RuntimeError("later repair range unavailable")
            return {
                "attempted": True,
                "before_count": 1,
                "repaired_count": 1,
                "remaining_count": 0,
                "range_count": 1,
            }

        def get_events(self, start_ms=None, end_ms=None):
            events = list(self._events)
            if start_ms is not None:
                events = [event for event in events if event.timestamp >= start_ms]
            if end_ms is not None:
                events = [event for event in events if event.timestamp <= end_ms]
            return events

        def get_history_scope(self):
            return "window"

        def set_history_scope(self, _scope):
            pass

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {
            "live": {
                "fills": {"fills_recent_overlap_minutes": 10.0},
                "startup": {
                    "risk_bootstrap_max_lookback_minutes": lookback_days * 1440.0
                },
            }
        },
        memory_span_minutes=lookback_days * 1440.0 / 5.0,
    )
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = _with_fill_coverage_api(_Manager())
    if failure_stage == "routine":
        bot._pnls_manager.refresh_latest.side_effect = RuntimeError(
            "routine refresh unavailable"
        )
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: now_ms
    bot._log_new_fill_events = MagicMock()
    bot._log_enriched_fill_events = MagicMock()
    bot._request_authoritative_confirmation = MagicMock()
    bot._record_authoritative_surface = MagicMock()
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot._emit_fills_refresh_summary_event = MagicMock()
    bot.logging_level = 0
    bot._health_rate_limits = 0
    bot._shutdown_requested = lambda: False
    bot._maybe_recover_exchange_time_sync = AsyncMock(return_value=False)

    if failure_stage is not None:
        with pytest.raises(RuntimeError, match="unavailable"):
            await bot.update_pnls(source="staged_blocking")
        result = None
    else:
        result = await bot.update_pnls(source="staged_blocking")

    if failure_stage is None:
        assert result is True
    bot._pnls_manager.refresh_degraded_pnl_events.assert_awaited_once_with(
        start_ms=start_ms,
        end_ms=now_ms,
    )
    if failure_stage in {"repair", "repair_structural"}:
        bot._pnls_manager.refresh_latest.assert_not_awaited()
    else:
        bot._pnls_manager.refresh_latest.assert_awaited_once_with(
            overlap=20,
            last_refresh_overlap_ms=10 * 60 * 1000,
        )
    bot._log_enriched_fill_events.assert_called_once()
    previous, current = bot._log_enriched_fill_events.call_args.args[0][0]
    assert previous is degraded
    assert current is authoritative
    if failure_stage == "repair_structural":
        bot._request_authoritative_confirmation.assert_called_once_with(
            ACCOUNT_SURFACES
        )
    else:
        bot._request_authoritative_confirmation.assert_not_called()
    if failure_stage is not None:
        return
    summary = bot._emit_fills_refresh_summary_event.call_args.kwargs
    assert summary["refresh_mode"] == "incremental_recent_with_degraded_pnl_repair"
    assert summary["enriched_count"] == 1
    assert summary["degraded_pnl_count"] == 0
    assert summary["reason_code"] == "fills_refresh_succeeded"
    assert bot._last_fill_refresh_degraded_pnl_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pnl_status,pnl_source",
    [
        ("pending", "unknown"),
        ("complete", fem.PNL_SOURCE_SYNTHETIC_DEGRADED),
    ],
)
@pytest.mark.parametrize(
    ("consumer_scope", "coverage_ready"),
    [("disabled", True), ("disabled", False), ("after_event", True)],
)
async def test_update_pnls_ignores_pnl_without_an_active_consumer(
    pnl_status, pnl_source, consumer_scope, coverage_ready
):
    bot = _unit_bot()
    now_ms = 1_800_000_000_000
    lookback_days = 30.0
    start_ms = now_ms - int(lookback_days * 86_400_000)
    event = SimpleNamespace(
        timestamp=start_ms + 60_000,
        id="degraded-close",
        source_ids=["degraded-close"],
        symbol="SOL/USDT:USDT",
        position_side="long",
        side="sell",
        qty=-4.0,
        price=103.0,
        pnl=5.0,
        fee_paid=-0.1,
        pnl_status=pnl_status,
        pnl_source=pnl_source,
    )

    class _Cache:
        def load_metadata(self):
            return {
                "covered_start_ms": start_ms if coverage_ready else start_ms + 1,
                "oldest_event_ts": event.timestamp,
                "history_scope": "window",
                "known_gaps": [],
            }

        def get_known_gaps(self):
            return []

        def get_covered_start_ms(self):
            return start_ms if coverage_ready else start_ms + 1

    class _Manager:
        def __init__(self):
            self.cache = _Cache()
            self.refresh_latest = AsyncMock()
            self.refresh_for_lookback = AsyncMock(return_value=False)
            self.refresh_degraded_pnl_events = AsyncMock()

        def get_events(self, start_ms=None, end_ms=None):
            events = [event]
            if start_ms is not None:
                events = [event for event in events if event.timestamp >= start_ms]
            if end_ms is not None:
                events = [event for event in events if event.timestamp <= end_ms]
            return events

        def get_history_scope(self):
            return "window"

        def set_history_scope(self, _scope):
            pass

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {
            "live": {
                "fills": {"fills_recent_overlap_minutes": 10.0},
                "startup": {
                    "risk_bootstrap_max_lookback_minutes": lookback_days * 1440.0
                },
            }
        },
        memory_span_minutes=lookback_days * 1440.0 / 5.0,
    )
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = _with_fill_coverage_api(_Manager())
    bot._live_risk_uses_authoritative_pnl = lambda: consumer_scope != "disabled"
    if consumer_scope == "after_event":
        required_start_ms = event.timestamp + 1
        bot._required_pnl_history_start_ms = lambda now_ms, *, pnl_start_ms: (
            True,
            required_start_ms,
        )
        bot._required_fill_history_start_ms = lambda now_ms, *, pnl_start_ms: (
            True,
            required_start_ms,
        )
    bot._max_configured_entry_cooldown_minutes = lambda: 0.0
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: now_ms
    bot._log_new_fill_events = MagicMock()
    bot._record_authoritative_surface = MagicMock()
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot._emit_fills_refresh_summary_event = MagicMock()
    bot.logging_level = 0
    bot._health_rate_limits = 0

    result = await bot.update_pnls(source="staged_blocking")

    assert result is True
    bot._pnls_manager.refresh_degraded_pnl_events.assert_not_awaited()
    bot._pnls_manager.refresh_for_lookback.assert_not_awaited()
    bot._pnls_manager.refresh_latest.assert_awaited_once()
    bot._record_authoritative_surface.assert_called_once()
    expected_pending = 1 if pnl_status == "pending" else 0
    expected_degraded = 1 if pnl_source == fem.PNL_SOURCE_SYNTHETIC_DEGRADED else 0
    assert bot._last_fill_refresh_pending_pnl_count == expected_pending
    assert bot._last_fill_refresh_degraded_pnl_count == expected_degraded
    summary = bot._emit_fills_refresh_summary_event.call_args.kwargs
    assert summary["status"] == "succeeded"
    assert summary["reason_code"] == "fills_refresh_succeeded"
    assert summary["pending_pnl_count"] == expected_pending
    assert summary["degraded_pnl_count"] == expected_degraded


@pytest.mark.asyncio
async def test_update_pnls_uses_confirmation_overlap_when_fills_pending():
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    cached_events = [
        SimpleNamespace(timestamp=1_700_000_000_000, id="fill-1", source_ids=["fill-1"])
    ]

    class _Manager:
        def __init__(self, events, *, history_scope="unknown"):
            self._events = list(events)
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock()
            self.history_scope = history_scope

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {
            "live": {
                "fills": {
                    "fills_confirmation_overlap_minutes": 60.0,
                    "fills_recent_overlap_minutes": 10.0,
                }
            }
        }
    )
    bot._authoritative_pending_confirmations = {"fills": 2}
    bot._pnls_manager = _with_fill_coverage_api(
        _Manager(cached_events, history_scope="all")
    )
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0

    result = await bot.update_pnls()

    assert result is True
    bot._pnls_manager.refresh.assert_not_awaited()
    bot._pnls_manager.refresh_latest.assert_awaited_once_with(
        overlap=20,
        last_refresh_overlap_ms=60 * 60 * 1000,
    )


def _overlap_unit_bot(*, recent=10.0, confirmation=60.0, refresh_latest=None):
    """Offline update_pnls bot with a real freshness ledger and spy fill manager."""
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    cached_events = [
        SimpleNamespace(timestamp=1_700_000_000_000, id="fill-1", source_ids=["fill-1"])
    ]

    class _Manager:
        def __init__(self):
            self.refresh = AsyncMock()
            self.refresh_latest = refresh_latest or AsyncMock()
            self.history_scope = "all"

        def get_events(self):
            return list(cached_events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {
            "live": {
                "fills": {
                    "fills_confirmation_overlap_minutes": confirmation,
                    "fills_recent_overlap_minutes": recent,
                }
            }
        }
    )
    bot._authoritative_pending_confirmations = {}
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._pnls_manager = _with_fill_coverage_api(_Manager())
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0
    return bot


def _overlap_ms(bot):
    calls = bot._pnls_manager.refresh_latest.await_args_list
    assert len(calls) == 1
    assert calls[0].kwargs["overlap"] == 20
    return calls[0].kwargs["last_refresh_overlap_ms"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pending_epoch", "fills_epoch", "expected_minutes", "expected_mode"),
    [
        # fresh: confirmation requested, fills surface never stamped
        (2, 0, 60.0, "incremental_confirm"),
        # unmet: fills surface still behind the requested epoch
        (2, 1, 60.0, "incremental_confirm"),
        # satisfied exactly at the requested epoch
        (2, 2, 10.0, "incremental_recent"),
        # satisfied by a later epoch
        (2, 4, 10.0, "incremental_recent"),
    ],
)
async def test_update_pnls_confirmation_overlap_follows_fills_surface_epoch(
    pending_epoch, fills_epoch, expected_minutes, expected_mode
):
    bot = _overlap_unit_bot()
    for _ in range(max(pending_epoch, fills_epoch)):
        bot.freshness_ledger.begin_epoch()
    if fills_epoch:
        bot.freshness_ledger.stamp("fills", ("sig",), now_ms=1, epoch=fills_epoch)
    bot._authoritative_pending_confirmations = {"fills": pending_epoch}
    summaries = []
    bot._emit_fills_refresh_summary_event = lambda **kw: summaries.append(kw)

    assert await bot.update_pnls() is True

    assert _overlap_ms(bot) == int(expected_minutes * 60_000)
    assert summaries[-1]["overlap_minutes"] == expected_minutes
    assert summaries[-1]["refresh_mode"] == expected_mode
    # Window selection preserves the recorded target.
    assert bot._authoritative_pending_confirmations == {"fills": pending_epoch}


@pytest.mark.asyncio
async def test_update_pnls_confirmation_overlap_honors_custom_values_by_state():
    unmet = _overlap_unit_bot(recent=3.5, confirmation=45.0)
    unmet._authoritative_pending_confirmations = {"fills": 3}
    await unmet.update_pnls()
    assert _overlap_ms(unmet) == 45 * 60_000

    met = _overlap_unit_bot(recent=3.5, confirmation=45.0)
    for _ in range(3):
        met.freshness_ledger.begin_epoch()
    met.freshness_ledger.stamp("fills", ("sig",), now_ms=1, epoch=3)
    met._authoritative_pending_confirmations = {"fills": 3}
    await met.update_pnls()
    assert _overlap_ms(met) == int(3.5 * 60_000)


@pytest.mark.asyncio
async def test_update_pnls_confirmation_overlap_ignores_other_pending_surfaces():
    # Only the fills surface target selects the wide window.
    bot = _overlap_unit_bot()
    for _ in range(3):
        bot.freshness_ledger.begin_epoch()
    bot._authoritative_pending_confirmations = {"open_orders": 3, "positions": 3}
    await bot.update_pnls()
    assert _overlap_ms(bot) == 10 * 60_000


@pytest.mark.asyncio
async def test_update_pnls_rerequested_confirmation_restores_confirmation_overlap():
    bot = _overlap_unit_bot()
    for _ in range(2):
        bot.freshness_ledger.begin_epoch()
    bot.freshness_ledger.stamp("fills", ("sig",), now_ms=1, epoch=2)
    bot._authoritative_pending_confirmations = {"fills": 2}
    await bot.update_pnls()
    assert _overlap_ms(bot) == 10 * 60_000

    bot._pnls_manager.refresh_latest.reset_mock()
    bot._request_authoritative_confirmation({"fills"}, min_epoch=5)
    assert bot._authoritative_pending_confirmations == {"fills": 5}
    await bot.update_pnls()
    assert _overlap_ms(bot) == 60 * 60_000


@pytest.mark.asyncio
async def test_update_pnls_failed_confirmation_refresh_keeps_confirmation_overlap():
    failing = AsyncMock(side_effect=RuntimeError("fixture refresh failure"))
    bot = _overlap_unit_bot(refresh_latest=failing)
    bot.freshness_ledger.begin_epoch()
    bot.freshness_ledger.begin_epoch()
    bot._authoritative_pending_confirmations = {"fills": 2}
    with pytest.raises(RuntimeError):
        await bot.update_pnls()
    assert failing.await_args.kwargs["last_refresh_overlap_ms"] == 60 * 60_000
    assert bot.freshness_ledger.surface_epoch("fills") == 0
    assert bot._authoritative_pending_confirmations == {"fills": 2}

    failing.side_effect = None
    failing.reset_mock()
    assert await bot.update_pnls() is True
    assert failing.await_args.kwargs["last_refresh_overlap_ms"] == 60 * 60_000
    assert bot.freshness_ledger.surface_epoch("fills") == 2


@pytest.mark.asyncio
async def test_explicit_range_and_failed_retry_cannot_consume_wide_overlap():
    bot = _overlap_unit_bot()
    bot._request_authoritative_confirmation({"fills"})
    bot.freshness_ledger.begin_epoch()
    assert await bot.update_pnls(since_ms=0) is True
    bot._pnls_manager.refresh.assert_awaited_once()
    assert bot.freshness_ledger.surface_epoch("fills") == 1

    latest = bot._pnls_manager.refresh_latest
    latest.side_effect = RuntimeError("fixture refresh failure")
    with pytest.raises(RuntimeError, match="fixture refresh failure"):
        await bot.update_pnls()
    latest.side_effect = None
    assert await bot.update_pnls() is True
    assert await bot.update_pnls() is True
    assert [call.kwargs["last_refresh_overlap_ms"] for call in latest.await_args_list] == [
        60 * 60_000,
        60 * 60_000,
        10 * 60_000,
    ]


@pytest.mark.asyncio
async def test_update_pnls_stamped_confirmation_overlap_narrows_after_satisfaction():
    # pending={"fills": 2} left in place across epochs 2, 3 and 4: only the
    # refresh that confirms the target uses the wide window.
    bot = _overlap_unit_bot()
    bot._authoritative_pending_confirmations = {"fills": 2}
    minutes = []
    for _ in range(4):
        bot.freshness_ledger.begin_epoch()
        if bot.freshness_ledger.epoch < 2:
            continue
        bot._pnls_manager.refresh_latest.reset_mock()
        assert await bot.update_pnls() is True
        minutes.append(_overlap_ms(bot) // 60_000)
        assert bot.freshness_ledger.surface_epoch("fills") == bot.freshness_ledger.epoch
    assert minutes == [60, 10, 10]


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown_requested", [False, True])
async def test_update_pnls_propagates_unexpected_refresh_errors_without_retaining_text(
    caplog, capsys, shutdown_requested
):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    secret = "api_key=fill-refresh-secret https://private.example.invalid/fills"

    class HostileKey:
        def __hash__(self):
            return hash("status")

        def __eq__(self, other):
            raise KeyboardInterrupt(secret)

    refresh_error = RuntimeError(secret)
    refresh_error.status = 10**10_000
    refresh_error.code = -(10**10_000)
    refresh_error.info = {HostileKey(): "429"}
    cached_events = [
        SimpleNamespace(timestamp=1_700_000_000_000, id="fill-1", source_ids=["fill-1"])
    ]

    class _Manager:
        def __init__(self, events, *, history_scope="unknown"):
            self._events = list(events)
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock(side_effect=refresh_error)
            self.history_scope = history_scope

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    sink = ListEventSink()
    bot.exchange = "bybit"
    bot.user = "bybit_01"
    bot.bot_id = "bot_1"
    bot._live_event_current_cycle_id = "cy_fills_error"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot._pnls_manager = _with_fill_coverage_api(
        _Manager(cached_events, history_scope="all")
    )
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot.logging_level = 2
    bot._health_rate_limits = 0
    bot._trailing_fill_fetch_generation = 7
    bot._shutdown_requested = lambda: shutdown_requested

    with caplog.at_level(logging.DEBUG):
        if shutdown_requested:
            assert await bot.update_pnls() is False
        else:
            with pytest.raises(RuntimeError) as exc_info:
                await bot.update_pnls()
            assert exc_info.value is refresh_error
    assert bot._trailing_fill_fetch_generation == 7
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.FILLS_REFRESH_SUMMARY
    ]
    if shutdown_requested:
        assert events == []
        assert "fill refresh stopped during in-flight request" in caplog.text
    else:
        assert len(events) == 1
        event = events[0]
        assert event.status == "failed"
        assert event.reason_code == "fill_refresh_failed"
        assert event.data["error_type"] == "RuntimeError"
        assert "error" not in event.data
        assert event.data["coverage_ready_before"] is True
    assert "error_type=RuntimeError" in caplog.text
    if not shutdown_requested:
        assert "status=- code=-" in caplog.text
    assert secret not in caplog.text
    assert secret not in capsys.readouterr().err
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown_requested", [False, True])
async def test_routine_fill_prefetch_failure_logs_only_exception_type(
    caplog, shutdown_requested
):
    from live import state_refresh

    secret = "token=routine-prefetch-secret https://private.example.invalid/fills"

    class SensitiveRuntimeError(RuntimeError):
        pass

    async def fail_update_pnls(*, source):
        assert source == "routine_prefetch:minute_boundary"
        raise SensitiveRuntimeError(secret)

    bot = SimpleNamespace(
        update_pnls=fail_update_pnls,
        _shutdown_requested=lambda: shutdown_requested,
    )
    with caplog.at_level(logging.DEBUG):
        await state_refresh.routine_fill_refresh_prefetch_task(
            bot, reason="minute_boundary"
        )

    assert "error_type=RuntimeError" in caplog.text
    assert secret not in caplog.text
    if shutdown_requested:
        assert "routine fills prefetch stopped" in caplog.text
    else:
        assert "blocking/confirmation refresh will retry" in caplog.text


@pytest.mark.asyncio
async def test_update_pnls_failure_logs_only_bounded_status_and_code(caplog):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    cached_events = [
        SimpleNamespace(timestamp=1_700_000_000_000, id="fill-1", source_ids=["fill-1"])
    ]

    class _Manager:
        history_scope = "all"

        def __init__(self):
            self.refresh = AsyncMock()
            error = RuntimeError("api_key=fill-status-secret")
            error.status = "503"
            error.code = "10006"
            error.info = {
                "status": "500?api_key=hidden",
                "code": "ApiKeyProdSecret",
            }
            self.refresh_latest = AsyncMock(side_effect=error)

        def get_events(self):
            return list(cached_events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    bot._pnls_manager = _with_fill_coverage_api(_Manager())
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot._emit_fills_refresh_summary_event = lambda *args, **kwargs: None
    bot._maybe_recover_exchange_time_sync = AsyncMock(return_value=False)
    bot._shutdown_requested = lambda: False
    bot._health_rate_limits = 0
    bot._trailing_fill_fetch_generation = 0

    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError, match="fill-status-secret"):
            await bot.update_pnls()

    assert "error_type=RuntimeError status=503 code=10006" in caplog.text
    assert "fill-status-secret" not in caplog.text
    assert "ApiKeyProdSecret" not in caplog.text


@pytest.mark.asyncio
async def test_update_pnls_rate_limit_does_not_advance_trailing_fetch_generation():
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    cached_events = [
        SimpleNamespace(timestamp=1_700_000_000_000, id="fill-1", source_ids=["fill-1"])
    ]

    class _Manager:
        def __init__(self, events):
            self._events = list(events)
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock(
                side_effect=passivbot_module.RateLimitExceeded("rate limited")
            )

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return "all"

        def set_history_scope(self, scope):
            pass

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    bot._pnls_manager = _with_fill_coverage_api(_Manager(cached_events))
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    monitor_events = []
    bot._monitor_record_event = lambda *args, **kwargs: monitor_events.append(
        (args, kwargs)
    )
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot._emit_fills_refresh_summary_event = lambda **kwargs: None
    bot.logging_level = 0
    bot._health_rate_limits = 0
    bot._trailing_fill_fetch_generation = 7

    result = await bot.update_pnls()

    assert result is False
    assert bot._health_rate_limits == 1
    assert len(monitor_events) == 1
    assert bot._trailing_fill_fetch_generation == 7


@pytest.mark.asyncio
async def test_update_pnls_emits_summary_when_exchange_time_resync_handles_error():
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    cached_events = [
        SimpleNamespace(timestamp=1_700_000_000_000, id="fill-1", source_ids=["fill-1"])
    ]

    class _Manager:
        def __init__(self, events, *, history_scope="unknown"):
            self._events = list(events)
            self.refresh = AsyncMock()
            self.refresh_latest = AsyncMock(
                side_effect=RuntimeError("timestamp outside recvWindow")
            )
            self.history_scope = history_scope

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    sink = ListEventSink()
    bot.exchange = "binance"
    bot.user = "binance_01"
    bot.bot_id = "bot_1"
    bot._live_event_current_cycle_id = "cy_fills_resync"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot._pnls_manager = _with_fill_coverage_api(
        _Manager(cached_events, history_scope="all")
    )
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot._maybe_recover_exchange_time_sync = AsyncMock(return_value=True)
    bot.logging_level = 0
    bot._health_rate_limits = 0
    bot._trailing_fill_fetch_generation = 7

    result = await bot.update_pnls()

    assert result is False
    assert bot._trailing_fill_fetch_generation == 7
    bot._maybe_recover_exchange_time_sync.assert_awaited_once()
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.FILLS_REFRESH_SUMMARY
    ]
    assert len(events) == 1
    event = events[0]
    assert event.status == "deferred"
    assert event.reason_code == "exchange_time_resync"
    assert event.data["refresh_mode"] == "incremental_recent"
    assert event.data["error_type"] == "RuntimeError"
    assert event.data["coverage_ready_before"] is True
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_update_pnls_suppresses_inflight_shutdown_refresh_error(caplog):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    cached_events = [
        SimpleNamespace(timestamp=1_700_000_000_000, id="fill-1", source_ids=["fill-1"])
    ]
    monitor_errors = []

    class _Manager:
        def __init__(self, events):
            self._events = list(events)
            self.refresh = AsyncMock()
            self.history_scope = "all"

        async def refresh_latest(self, overlap=20, last_refresh_overlap_ms=None):
            bot.stop_signal_received = True
            raise RuntimeError("connector is closed")

        def get_events(self):
            return list(self._events)

        def get_history_scope(self):
            return self.history_scope

        def set_history_scope(self, scope):
            self.history_scope = scope

    bot.stop_signal_received = False
    bot._shutdown_in_progress = False
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    bot._pnls_manager = _with_fill_coverage_api(_Manager(cached_events))
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._log_new_fill_events = lambda new_events: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: monitor_errors.append(
        (args, kwargs)
    )
    bot.logging_level = 2
    bot._health_rate_limits = 0
    bot._trailing_fill_fetch_generation = 7

    with caplog.at_level(logging.DEBUG):
        result = await bot.update_pnls()

    assert result is False
    assert bot._trailing_fill_fetch_generation == 7
    assert monitor_errors == []
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert any(
        "fill refresh stopped during in-flight request" in r.message
        for r in caplog.records
    )


def _disable_entry_cooldown_delta_guard_for_staged_refresh_test(bot) -> None:
    bot.coin_overrides = {}
    bot.config.setdefault("bot", {})
    for side in ("long", "short"):
        bot.config["bot"].setdefault(side, {}).update(
            risk_entry_cooldown_minutes=0.0,
            entry_cooldown_min_duration_minutes=0.0,
            entry_cooldown_max_duration_minutes=None,
            entry_cooldown_weights_minutes={
                "exposure_ratio": 0.0,
                "adverse_directionality": 0.0,
            },
        )
    bot.get_exchange_time = lambda: 1_700_000_000_000


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_applies_fake_snapshots():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    _disable_entry_cooldown_delta_guard_for_staged_refresh_test(bot)
    bot.exchange = "fake"
    bot.stop_signal_received = False
    bot.balance_override = None
    bot._balance_override_logged = False
    bot.previous_hysteresis_balance = None
    bot.balance_hysteresis_snap_fraction = 0.02
    bot.balance_raw = 0.0
    bot.balance = 0.0
    bot._exchange_reported_balance_raw = 0.0
    bot.fetched_positions = []
    bot.positions = {}
    bot.open_orders = {}
    bot.fetched_open_orders = []
    bot.active_symbols = []
    bot.state_change_detected_by_symbol = set()
    bot.execution_scheduled = False
    _set_authoritative_epoch_state(bot, epoch=0)
    bot.recent_order_cancellations = []
    bot.fetch_balance = AsyncMock(return_value=123.45)
    bot.fetch_positions = AsyncMock(
        return_value=[
            {
                "symbol": "BTC/USDT:USDT",
                "position_side": "long",
                "size": 0.01,
                "price": 100000.0,
            }
        ]
    )
    bot.fetch_open_orders = AsyncMock(
        return_value=[
            {
                "id": "1",
                "symbol": "BTC/USDT:USDT",
                "side": "buy",
                "position_side": "long",
                "qty": 0.01,
                "amount": 0.01,
                "price": 99000.0,
                "timestamp": 1,
                "reduce_only": False,
            }
        ]
    )
    bot.update_pnls = AsyncMock(return_value=True)
    seen = {}

    async def _log_position_changes(*args, **kwargs):
        del args, kwargs
        seen["balance_raw_when_logged"] = bot.balance_raw

    bot.log_position_changes = AsyncMock(side_effect=_log_position_changes)
    bot.handle_balance_update = AsyncMock()
    bot.order_matches_bot_cancellation = lambda order: False
    bot.order_was_recently_cancelled = lambda order: 0.0
    bot.log_order_action = lambda *args, **kwargs: None
    bot._reconcile_balance_after_positions_and_balance_refresh = lambda: False
    bot._reconcile_balance_after_open_orders_refresh = lambda: False

    result = await bot._refresh_authoritative_state_staged()

    assert result is True
    bot.fetch_balance.assert_awaited_once()
    bot.fetch_positions.assert_awaited_once()
    bot.fetch_open_orders.assert_awaited_once()
    bot.update_pnls.assert_awaited_once()
    assert bot.balance_raw == pytest.approx(123.45)
    assert seen["balance_raw_when_logged"] == pytest.approx(123.45)
    assert bot.positions["BTC/USDT:USDT"]["long"]["size"] == pytest.approx(0.01)
    assert bot.open_orders["BTC/USDT:USDT"][0]["id"] == "1"
    bot.handle_balance_update.assert_awaited_once_with(source="REST")


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_redacts_position_change_observer_failure(
    caplog,
):
    from live import state_refresh

    secret = "token=top-secret https://example.invalid/path"
    position_change_error = _hostile_runtime_error(secret)
    handled_sources = []
    bot = SimpleNamespace(
        _authoritative_staged_refresh_plan=lambda: {
            "balance",
            "positions",
            "open_orders",
        },
        _fetch_authoritative_state_staged_snapshot=AsyncMock(
            return_value={
                "balance": 100.0,
                "positions": [],
                "open_orders": [],
            }
        ),
        _prepare_balance_snapshot=lambda balance: {"balance": balance},
        _apply_open_orders_snapshot=AsyncMock(return_value=True),
        _apply_positions_snapshot=lambda positions: ([], {}),
        _commit_balance_snapshot=MagicMock(),
        _record_authoritative_surface=MagicMock(),
        _positions_signature=lambda positions: (),
        _update_entry_cooldown_position_delta_guard=MagicMock(),
        _reconcile_balance_after_staged_refresh=MagicMock(),
        _staged_balance_update_source=lambda: "REST",
        get_hysteresis_snapped_balance=lambda: 100.0,
        get_exchange_time=lambda: 1_700_000_000_000,
        positions={},
        _log_noncritical_market_snapshot_error=lambda *_args: False,
        _finalize_authoritative_refresh_consistency=MagicMock(),
    )

    async def fail_log_position_changes(*_args):
        raise position_change_error

    async def record_balance_update(*, source):
        handled_sources.append(source)

    bot.log_position_changes = fail_log_position_changes
    bot.handle_balance_update = record_balance_update

    with caplog.at_level(logging.ERROR):
        assert await state_refresh.refresh_authoritative_state_staged(bot) is True

    assert handled_sources == ["REST"]
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "error_type=RuntimeError" in messages
    assert "action=continue_balance_update" in messages
    assert secret not in messages
    assert type(position_change_error).__name__ not in messages


@pytest.mark.asyncio
async def test_staged_refresh_progress_logger_redacts_non_cancellation_failure(caplog):
    from live import state_refresh

    secret = "token=top-secret https://example.invalid/path"
    progress_error = _hostile_runtime_error(secret)

    class FakeBot:
        config = {"logging": {"staged_refresh_slow_surface_seconds": 0.01}}

        async def _sleep_unless_shutdown(self, *_args, **_kwargs):
            raise progress_error

        def _shutdown_requested(self):
            return False

    pending_task = asyncio.create_task(asyncio.sleep(60.0))
    try:
        with caplog.at_level(logging.DEBUG):
            await state_refresh.log_staged_refresh_progress_until(
                FakeBot(),
                {"balance"},
                {},
                {"balance": pending_task},
                0,
            )
    finally:
        pending_task.cancel()
        await asyncio.gather(pending_task, return_exceptions=True)
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "error_type=RuntimeError" in messages
    assert "action=stop_progress_logger" in messages
    assert secret not in messages
    assert type(progress_error).__name__ not in messages


@pytest.mark.asyncio
async def test_staged_refresh_progress_logger_propagates_cancellation():
    from live import state_refresh

    class FakeBot:
        config = {"logging": {"staged_refresh_slow_surface_seconds": 0.01}}

        async def _sleep_unless_shutdown(self, *_args, **_kwargs):
            raise asyncio.CancelledError("shutdown")

        def _shutdown_requested(self):
            return False

    pending_task = asyncio.create_task(asyncio.sleep(60.0))
    try:
        with pytest.raises(asyncio.CancelledError, match="shutdown"):
            await state_refresh.log_staged_refresh_progress_until(
                FakeBot(),
                {"balance"},
                {},
                {"balance": pending_task},
                0,
            )
    finally:
        pending_task.cancel()
        await asyncio.gather(pending_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_applies_bybit_snapshots():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    _disable_entry_cooldown_delta_guard_for_staged_refresh_test(bot)
    bot.exchange = "bybit"
    bot.stop_signal_received = False
    bot.balance_override = None
    bot._balance_override_logged = False
    bot.previous_hysteresis_balance = None
    bot.balance_hysteresis_snap_fraction = 0.02
    bot.balance_raw = 0.0
    bot.balance = 0.0
    bot._exchange_reported_balance_raw = 0.0
    bot.fetched_positions = []
    bot.positions = {}
    bot.open_orders = {}
    bot.fetched_open_orders = []
    bot.active_symbols = []
    bot.state_change_detected_by_symbol = set()
    bot.execution_scheduled = False
    _set_authoritative_epoch_state(bot, epoch=0)
    bot.recent_order_cancellations = []
    seen = {}

    async def fake_capture_balance_snapshot():
        return {"raw": "balance"}, 456.78

    async def fake_capture_positions_snapshot():
        return (
            {"raw": "positions"},
            [
                {
                    "symbol": "ETH/USDT:USDT",
                    "position_side": "long",
                    "size": 0.25,
                    "price": 2500.0,
                }
            ],
        )

    async def fake_fetch_open_orders():
        return [
            {
                "id": "2",
                "symbol": "ETH/USDT:USDT",
                "side": "buy",
                "position_side": "long",
                "qty": 0.25,
                "amount": 0.25,
                "price": 2400.0,
                "timestamp": 2,
                "reduce_only": False,
            }
        ]

    async def _log_position_changes(*args, **kwargs):
        del args, kwargs
        seen["balance_raw_when_logged"] = bot.balance_raw

    bot.capture_balance_snapshot = fake_capture_balance_snapshot
    bot.capture_positions_snapshot = fake_capture_positions_snapshot
    bot.fetch_open_orders = fake_fetch_open_orders
    bot.update_pnls = AsyncMock(return_value=True)
    bot.log_position_changes = AsyncMock(side_effect=_log_position_changes)
    bot.handle_balance_update = AsyncMock()
    bot.order_matches_bot_cancellation = lambda order: False
    bot.order_was_recently_cancelled = lambda order: 0.0
    bot.log_order_action = lambda *args, **kwargs: None
    bot._reconcile_balance_after_positions_and_balance_refresh = lambda: False
    bot._reconcile_balance_after_open_orders_refresh = lambda: False

    result = await bot._refresh_authoritative_state_staged()

    assert result is True
    assert bot.balance_raw == pytest.approx(456.78)
    assert seen["balance_raw_when_logged"] == pytest.approx(456.78)
    assert bot.positions["ETH/USDT:USDT"]["long"]["size"] == pytest.approx(0.25)
    assert bot.open_orders["ETH/USDT:USDT"][0]["id"] == "2"
    bot.handle_balance_update.assert_awaited_once_with(source="REST")


@pytest.mark.asyncio
async def test_fetch_authoritative_state_staged_snapshot_uses_exchange_cohort_hook():
    bot = _unit_bot()
    seen = {}

    async def fake_capture(plan, timings_ms):
        seen["plan"] = set(plan)
        timings_ms["positions_balance"] = 321
        return {"plan": set(plan), "balance": 12.34, "positions": [], "pnls_ok": True}

    bot.capture_authoritative_state_staged_snapshot = fake_capture

    snapshot = await bot._fetch_authoritative_state_staged_snapshot(
        {"balance", "positions", "open_orders", "fills"}
    )

    assert seen["plan"] == {"balance", "positions", "open_orders", "fills"}
    assert snapshot["balance"] == pytest.approx(12.34)
    assert snapshot["positions"] == []
    assert snapshot["pnls_ok"] is True


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_uses_generic_staged_fetch_for_any_exchange():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    _disable_entry_cooldown_delta_guard_for_staged_refresh_test(bot)
    bot.exchange = "binance"
    bot.stop_signal_received = False
    _set_authoritative_epoch_state(bot, epoch=0)
    bot.fetch_balance = AsyncMock(return_value=100.0)
    bot.fetch_positions = AsyncMock(return_value=[])
    bot.fetch_open_orders = AsyncMock(return_value=[])
    bot.positions = {}
    bot.update_pnls = AsyncMock(return_value=True)
    bot._apply_positions_snapshot = lambda positions: ({}, {})
    bot._apply_balance_snapshot = lambda balance: True
    bot._record_authoritative_surface = lambda surface, signature: None
    bot._staged_defer_balance_publication = lambda: False
    bot._reconcile_balance_after_positions_and_balance_refresh = lambda: True
    bot.get_hysteresis_snapped_balance = lambda: 100.0
    bot.log_position_changes = AsyncMock()
    bot.handle_balance_update = AsyncMock()
    bot._apply_open_orders_snapshot = AsyncMock(return_value=True)
    finalized = []
    bot._finalize_authoritative_refresh_consistency = lambda plan: finalized.append(
        set(plan)
    )

    result = await bot._refresh_authoritative_state_staged()

    assert result is True
    bot.fetch_balance.assert_awaited_once()
    bot.fetch_positions.assert_awaited_once()
    bot.fetch_open_orders.assert_awaited_once()
    bot.update_pnls.assert_awaited_once()
    assert finalized == [{"balance", "positions", "open_orders", "fills"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("require_balance", [True, False])
async def test_refresh_protective_authoritative_state_uses_account_critical_surfaces(
    require_balance,
):
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    _disable_entry_cooldown_delta_guard_for_staged_refresh_test(bot)
    bot.exchange = "binance"
    bot.stop_signal_received = False
    bot.positions = {}
    bot.open_orders = {}
    _set_authoritative_epoch_state(bot, epoch=0)
    bot.balance_override = None
    bot._balance_override_logged = False
    bot.previous_hysteresis_balance = None
    bot.balance_hysteresis_snap_fraction = 0.02
    bot.balance_raw = 0.0
    bot.balance = 0.0
    bot._exchange_reported_balance_raw = 0.0
    fetched_positions = [
        {
            "symbol": "BTC/USDT:USDT",
            "position_side": "long",
            "size": 0.1,
            "price": 100.0,
        }
    ]
    fetched_orders = [
        {
            "id": "1",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "position_side": "long",
            "qty": 0.1,
            "price": 101.0,
        }
    ]
    bot._fetch_authoritative_state_staged_snapshot = AsyncMock(
        return_value={
            "plan": {"balance", "positions", "open_orders"},
            "balance": 123.45,
            "positions": fetched_positions,
            "open_orders": fetched_orders,
        }
    )
    bot._apply_open_orders_snapshot = AsyncMock(return_value=True)

    def apply_positions(positions):
        bot.positions = {
            "BTC/USDT:USDT": {
                "long": {"size": 0.1, "price": 100.0},
                "short": {"size": 0.0, "price": 0.0},
            }
        }
        return [], positions

    bot._apply_positions_snapshot = apply_positions
    bot._positions_signature = lambda positions: tuple(
        (p["symbol"], p["position_side"], p["size"], p["price"]) for p in positions
    )
    recorded = []
    bot._record_authoritative_surface = lambda surface, signature: recorded.append(
        (surface, signature)
    )
    cooldown_updates = []
    bot._update_entry_cooldown_position_delta_guard = (
        lambda symbols, now_ms: cooldown_updates.append((tuple(symbols), now_ms))
    )
    finalized = []
    bot._finalize_authoritative_refresh_consistency = lambda plan: finalized.append(
        set(plan)
    )
    bot.update_pnls = AsyncMock(side_effect=AssertionError("fills not required"))

    if not require_balance:
        bot._prepare_balance_snapshot = lambda *_: pytest.fail(
            "exit must not consume balance"
        )
    ok = await bot.refresh_protective_authoritative_state(
        require_balance=require_balance
    )
    expected_plan = {"positions", "open_orders"} | (
        {"balance"} if require_balance else set()
    )

    assert ok is True
    bot._fetch_authoritative_state_staged_snapshot.assert_awaited_once_with(
        expected_plan
    )
    bot._apply_open_orders_snapshot.assert_awaited_once_with(
        fetched_orders,
        allow_followup_positions_refresh=False,
        reconcile_balance=False,
    )
    assert recorded == ([("balance", 123.45)] if require_balance else []) + [
        (
            "positions",
            (("BTC/USDT:USDT", "long", 0.1, 100.0),),
        )
    ]
    assert bot.balance_raw == pytest.approx(123.45 if require_balance else 0.0)
    from live.state_refresh import publish_protective_account_report

    bot.log_position_changes = AsyncMock()
    bot.handle_balance_update = AsyncMock()
    bot.log_position_changes.assert_not_awaited()
    bot.handle_balance_update.assert_not_awaited()
    await publish_protective_account_report(bot)
    bot.log_position_changes.assert_awaited_once_with([], fetched_positions)
    bot.handle_balance_update.assert_not_awaited()
    assert hasattr(bot, "_balance_observation_signature") is require_balance

    assert cooldown_updates == [(("BTC/USDT:USDT",), 1_700_000_000_000)]
    assert finalized == [expected_plan]


def test_protective_planning_snapshot_requires_positions_orders_and_prices_only():
    import passivbot as pb_mod

    symbol = "BTC/USDT:USDT"
    bot = _unit_bot()
    bot.exchange = "binance"
    bot.config_get = lambda keys: None
    _set_authoritative_epoch_state(bot, epoch=1)
    bot._authoritative_pending_confirmations = {
        "balance": 2,
        "positions": 2,
        "open_orders": 2,
        "fills": 2,
    }
    bot._staged_planner_surface_min_epochs = (
        pb_mod.Passivbot._staged_planner_surface_min_epochs.__get__(bot, Passivbot)
    )
    bot._ensure_freshness_ledger = pb_mod.Passivbot._ensure_freshness_ledger.__get__(
        bot, Passivbot
    )
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._market_snapshot_signature_invalid = lambda symbols: []
    now_ms = pb_mod.utc_ms()
    ledger = FreshnessLedger(now_ms=now_ms)
    ledger.begin_epoch(now_ms=now_ms)
    ledger.stamp("positions", (symbol, "long", 0.1), now_ms=now_ms)
    ledger.stamp("open_orders", (), now_ms=now_ms)
    ledger.stamp("market_snapshot", (symbol, 99.5, 100.5), now_ms=now_ms)
    bot.freshness_ledger = ledger
    snapshots = {
        symbol: MarketSnapshot(
            symbol=symbol,
            bid=99.5,
            ask=100.5,
            last=100.0,
            fetched_ms=now_ms,
            source="test",
        )
    }

    bot._account_invalidation_generation = 7
    snapshot = pb_mod.planning_gates.build_protective_planning_snapshot(
        bot, [symbol], snapshots
    )

    assert snapshot.account_invalidation_generation == 7
    assert set(snapshot.required_surfaces) == {
        "positions",
        "open_orders",
        "market_snapshot",
    }
    assert "fills" not in snapshot.required_surfaces
    assert "completed_candles" not in snapshot.required_surfaces
    assert {surface.name: surface.min_epoch for surface in snapshot.surfaces} == {
        "positions": 1,
        "open_orders": 1,
        "market_snapshot": 1,
    }


@pytest.mark.asyncio
async def test_fetch_authoritative_state_staged_snapshot_cleans_up_on_cancelled_surface():
    from live import state_refresh

    class FakeBot:
        def __init__(self):
            self.progress_cancelled = False
            self.positions_cancelled = False
            self.timing_logs = []

        async def capture_authoritative_state_staged_snapshot(self, plan, timings_ms):
            return None

        async def _timed_authoritative_fetch(self, surface, coro, timings_ms):
            return await state_refresh.timed_authoritative_fetch(
                self, surface, coro, timings_ms
            )

        async def _capture_balance_staged_snapshot(self):
            raise asyncio.CancelledError("balance fetch cancelled")

        async def _capture_positions_staged_snapshot(self):
            try:
                await asyncio.sleep(60.0)
            except asyncio.CancelledError:
                self.positions_cancelled = True
                raise

        async def _log_staged_refresh_progress_until(
            self, plan, timings_ms, tasks, wall_started_ms
        ):
            try:
                await asyncio.sleep(60.0)
            except asyncio.CancelledError:
                self.progress_cancelled = True
                raise

        def _log_staged_refresh_timings(self, plan, timings_ms, wall_ms):
            self.timing_logs.append((set(plan), dict(timings_ms), int(wall_ms)))

    bot = FakeBot()

    with pytest.raises(asyncio.CancelledError, match="balance fetch cancelled"):
        await state_refresh.fetch_authoritative_state_staged_snapshot(
            bot, {"balance", "positions"}
        )

    assert bot.positions_cancelled is True
    assert bot.progress_cancelled is True
    assert bot.timing_logs
    assert bot.timing_logs[-1][0] == {"balance", "positions"}


@pytest.mark.asyncio
@pytest.mark.parametrize("degraded", [0, 1])
async def test_refresh_authoritative_state_staged_does_not_publish_when_fills_fail(
    degraded,
):
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: True
    plan = {"balance", "positions", "open_orders", "fills"}
    bot._authoritative_staged_refresh_plan = lambda: set(plan)
    bot._fetch_authoritative_state_staged_snapshot = AsyncMock(
        return_value={
            "balance": 100.0,
            "positions": [{"symbol": "BTC/USDT:USDT"}],
            "open_orders": [],
            "pnls_ok": False,
            "pending_pnl_count": 0,
            "degraded_pnl_count": degraded,
        }
    )
    bot._apply_positions_snapshot = MagicMock()
    bot._apply_balance_snapshot = MagicMock()
    bot._apply_open_orders_snapshot = AsyncMock()
    bot.handle_balance_update = AsyncMock()
    bot._finalize_authoritative_refresh_consistency = MagicMock()

    result = await bot._refresh_authoritative_state_staged()

    assert result is False
    bot._apply_positions_snapshot.assert_not_called()
    bot._apply_balance_snapshot.assert_not_called()
    bot._apply_open_orders_snapshot.assert_not_awaited()
    bot.handle_balance_update.assert_not_awaited()
    bot._finalize_authoritative_refresh_consistency.assert_not_called()
    assert bot._last_authoritative_block_reason == (
        "degraded_pnl" if degraded else "fills_unavailable"
    )
    assert bot._last_authoritative_pending_pnl_count == 0
    assert bot._last_authoritative_degraded_pnl_count == degraded


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_does_not_blame_nonblocking_pnl():
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: False
    bot._authoritative_staged_refresh_plan = lambda: {
        "positions",
        "open_orders",
        "fills",
    }
    bot._fetch_authoritative_state_staged_snapshot = AsyncMock(
        return_value={
            "balance": 100.0,
            "positions": [{"symbol": "BTC/USDT:USDT"}],
            "open_orders": [],
            "pnls_ok": False,
            "pending_pnl_count": 1,
            "degraded_pnl_count": 1,
        }
    )

    result = await bot._refresh_authoritative_state_staged()

    assert result is False
    assert bot._last_authoritative_block_reason is None
    assert bot._last_authoritative_pending_pnl_count == 1
    assert bot._last_authoritative_degraded_pnl_count == 1


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_classifies_unproven_fill_coverage():
    bot = _unit_bot()
    bot._live_risk_uses_authoritative_pnl = lambda: False
    bot._last_fill_refresh_block_reason = "fill_history_coverage"
    bot._authoritative_staged_refresh_plan = lambda: {
        "positions",
        "open_orders",
        "fills",
    }
    bot._fetch_authoritative_state_staged_snapshot = AsyncMock(
        return_value={
            "balance": 100.0,
            "positions": [{"symbol": "BTC/USDT:USDT"}],
            "open_orders": [],
            "pnls_ok": False,
            "pending_pnl_count": 0,
            "degraded_pnl_count": 0,
        }
    )

    result = await bot._refresh_authoritative_state_staged()

    assert result is False
    assert bot._last_authoritative_block_reason == "fill_history_coverage"
    assert bot._last_authoritative_pending_pnl_count == 0
    assert bot._last_authoritative_degraded_pnl_count == 0


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_does_not_publish_when_open_orders_apply_fails():
    bot = _unit_bot()
    plan = {"balance", "positions", "open_orders", "fills"}
    bot._authoritative_staged_refresh_plan = lambda: set(plan)
    bot._fetch_authoritative_state_staged_snapshot = AsyncMock(
        return_value={
            "balance": 100.0,
            "positions": [{"symbol": "BTC/USDT:USDT"}],
            "open_orders": [],
            "pnls_ok": True,
        }
    )
    bot._apply_open_orders_snapshot = AsyncMock(return_value=False)
    bot._apply_positions_snapshot = MagicMock()
    bot._apply_balance_snapshot = MagicMock()
    bot.handle_balance_update = AsyncMock()
    bot._finalize_authoritative_refresh_consistency = MagicMock()

    result = await bot._refresh_authoritative_state_staged()

    assert result is False
    bot._apply_open_orders_snapshot.assert_awaited_once_with(
        [],
        allow_followup_positions_refresh=False,
        reconcile_balance=False,
    )
    bot._apply_positions_snapshot.assert_not_called()
    bot._apply_balance_snapshot.assert_not_called()
    bot.handle_balance_update.assert_not_awaited()
    bot._finalize_authoritative_refresh_consistency.assert_not_called()


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_invalid_exchange_balance_raises_without_commit():
    bot = _unit_bot()
    plan = {"balance", "positions", "open_orders", "fills"}
    bot._authoritative_staged_refresh_plan = lambda: set(plan)
    bot._fetch_authoritative_state_staged_snapshot = AsyncMock(
        return_value={
            "balance": float("nan"),
            "positions": [{"symbol": "BTC/USDT:USDT"}],
            "open_orders": [],
            "pnls_ok": True,
        }
    )
    bot.quote = "USDT"
    bot.balance = 50.0
    bot.balance_raw = 50.0
    bot.balance_override = None
    bot.previous_hysteresis_balance = 50.0
    bot.balance_hysteresis_snap_fraction = 0.02
    bot._exchange_reported_balance_raw = 50.0
    bot._apply_open_orders_snapshot = AsyncMock()
    bot._apply_positions_snapshot = MagicMock()
    bot.handle_balance_update = AsyncMock()
    bot._finalize_authoritative_refresh_consistency = MagicMock()

    with pytest.raises(RuntimeError, match="invalid exchange balance fetch result"):
        await bot._refresh_authoritative_state_staged()

    bot._apply_open_orders_snapshot.assert_not_awaited()
    bot._apply_positions_snapshot.assert_not_called()
    bot.handle_balance_update.assert_not_awaited()
    bot._finalize_authoritative_refresh_consistency.assert_not_called()
    assert bot.balance == pytest.approx(50.0)
    assert bot.balance_raw == pytest.approx(50.0)
    assert bot.previous_hysteresis_balance == pytest.approx(50.0)


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_does_not_partially_commit_on_invalid_balance():
    bot = _unit_bot()
    plan = {"balance", "positions", "open_orders", "fills"}
    bot._authoritative_staged_refresh_plan = lambda: set(plan)
    bot._fetch_authoritative_state_staged_snapshot = AsyncMock(
        return_value={
            "balance": 100.0,
            "positions": [
                {
                    "symbol": "BTC/USDT:USDT",
                    "position_side": "long",
                    "price": 1.0,
                    "size": 1.0,
                }
            ],
            "open_orders": [{"id": "new", "symbol": "BTC/USDT:USDT"}],
            "pnls_ok": True,
        }
    )
    bot.balance = 50.0
    bot.balance_raw = 50.0
    bot.previous_hysteresis_balance = 50.0
    bot.balance_hysteresis_snap_fraction = 0.02
    bot.balance_override = "invalid"
    bot._balance_override_logged = False
    bot._exchange_reported_balance_raw = 50.0
    bot.positions = {"OLD/USDT:USDT": {"long": {"size": 1.0, "price": 1.0}}}
    bot.fetched_positions = [{"symbol": "OLD/USDT:USDT"}]
    bot.open_orders = {"OLD/USDT:USDT": [{"id": "old", "symbol": "OLD/USDT:USDT"}]}
    bot.fetched_open_orders = [{"id": "old", "symbol": "OLD/USDT:USDT"}]
    bot._apply_open_orders_snapshot = AsyncMock(return_value=True)
    bot._apply_positions_snapshot = MagicMock()
    bot.handle_balance_update = AsyncMock()
    bot._finalize_authoritative_refresh_consistency = MagicMock()

    old_positions = deepcopy(bot.positions)
    old_fetched_positions = deepcopy(bot.fetched_positions)
    old_open_orders = deepcopy(bot.open_orders)
    old_fetched_open_orders = deepcopy(bot.fetched_open_orders)

    result = await bot._refresh_authoritative_state_staged()

    assert result is False
    bot._apply_open_orders_snapshot.assert_not_awaited()
    bot._apply_positions_snapshot.assert_not_called()
    bot.handle_balance_update.assert_not_awaited()
    bot._finalize_authoritative_refresh_consistency.assert_not_called()
    assert bot.balance == 50.0
    assert bot.balance_raw == 50.0
    assert bot.previous_hysteresis_balance == 50.0
    assert bot._exchange_reported_balance_raw == 50.0
    assert bot.positions == old_positions
    assert bot.fetched_positions == old_fetched_positions
    assert bot.open_orders == old_open_orders
    assert bot.fetched_open_orders == old_fetched_open_orders


def test_get_exchange_time_uses_direct_utc_ms(monkeypatch):
    import passivbot as pb_mod

    bot = _unit_bot()
    monkeypatch.setattr(pb_mod, "utc_ms", lambda: 123_456.0)

    assert bot.get_exchange_time() == pytest.approx(123_456.0)


@pytest.mark.asyncio
async def test_update_positions_only_updates_positions(monkeypatch):
    bot = _unit_bot()
    bot.positions = {}
    bot.active_symbols = []
    bot.fetched_positions = []
    bot.quote = "USDT"

    async def fake_fetch_positions():
        return [
            {
                "symbol": "BTC/USDT:USDT",
                "position_side": "long",
                "size": 1.0,
                "price": 100.0,
            }
        ]

    async def fake_log_position_changes(old, new):
        return

    async def fail_handle_balance_update(source="REST"):
        raise AssertionError(
            "handle_balance_update should not be called by update_positions"
        )

    bot.fetch_positions = fake_fetch_positions
    bot.log_position_changes = fake_log_position_changes
    bot.handle_balance_update = fail_handle_balance_update

    ok = await bot.update_positions()
    assert ok is True
    assert bot.fetched_positions[0]["symbol"] == "BTC/USDT:USDT"
    assert bot.positions["BTC/USDT:USDT"]["long"]["size"] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_handle_balance_update_redacts_equity_observer_failure_and_preserves_anchors(
    caplog,
):
    secret = "token=observer-secret https://example.invalid/equity"
    observer_error = _hostile_runtime_error(secret)
    bot = _unit_bot()
    bot.balance_raw = 120.0
    bot.balance = 120.0
    bot._previous_balance_raw = 100.0
    bot._previous_balance_snapped = 100.0
    bot.execution_scheduled = False
    bot._log_noncritical_market_snapshot_error = lambda *_args: False

    async def fail_calc_upnl_sum():
        raise observer_error

    bot.calc_upnl_sum = fail_calc_upnl_sum

    with caplog.at_level(logging.ERROR):
        await bot.handle_balance_update(source="REST")

    assert bot._previous_balance_raw == pytest.approx(120.0)
    assert bot._previous_balance_snapped == pytest.approx(120.0)
    assert bot.execution_scheduled is True
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "error_type=RuntimeError" in messages
    assert "action=preserve_balance_anchors_and_schedule" in messages
    assert secret not in messages
    assert type(observer_error).__name__ not in messages
    assert "Traceback" not in messages


@pytest.mark.asyncio
async def test_update_positions_redacts_observer_failure_and_returns_updated_positions(
    caplog,
):
    secret = "token=observer-secret https://example.invalid/positions"
    observer_error = _hostile_runtime_error(secret)
    bot = _unit_bot()
    bot._fetch_and_apply_positions = AsyncMock(return_value=(True, [], []))
    bot._log_noncritical_market_snapshot_error = lambda *_args: False

    async def fail_log_position_changes(*_args):
        raise observer_error

    bot.log_position_changes = fail_log_position_changes

    with caplog.at_level(logging.ERROR):
        assert await bot.update_positions() is True

    bot._fetch_and_apply_positions.assert_awaited_once()
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "error_type=RuntimeError" in messages
    assert "action=return_updated_positions" in messages
    assert secret not in messages
    assert type(observer_error).__name__ not in messages


@pytest.mark.asyncio
async def test_combined_refresh_redacts_observer_failure_and_continues_reconciliation(
    caplog,
):
    secret = "token=observer-secret https://example.invalid/combined-refresh"
    observer_error = _hostile_runtime_error(secret)
    bot = _unit_bot()
    bot.update_balance = AsyncMock(return_value=True)
    bot._fetch_and_apply_positions = AsyncMock(return_value=(True, [], []))
    bot._log_noncritical_market_snapshot_error = lambda *_args: False
    bot._record_authoritative_surface = MagicMock()
    bot._positions_signature = lambda _positions: ()
    bot._reconcile_balance_after_positions_and_balance_refresh = MagicMock(
        return_value=False
    )
    bot.get_hysteresis_snapped_balance = lambda: 120.0
    bot.handle_balance_update = AsyncMock()

    async def fail_log_position_changes(*_args):
        raise observer_error

    bot.log_position_changes = fail_log_position_changes

    with caplog.at_level(logging.ERROR):
        assert await bot.update_positions_and_balance() == (True, True)

    bot._reconcile_balance_after_positions_and_balance_refresh.assert_called_once()
    bot.handle_balance_update.assert_awaited_once_with(source="REST")
    assert [
        call.args[0] for call in bot._record_authoritative_surface.call_args_list
    ] == [
        "positions",
        "balance",
    ]
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "error_type=RuntimeError" in messages
    assert "action=continue_balance_reconciliation" in messages
    assert secret not in messages
    assert type(observer_error).__name__ not in messages


@pytest.mark.asyncio
async def test_update_balance_uses_fetch_balance_when_no_cache():
    bot = _unit_bot()
    bot.quote = "USDT"
    calls = {"balance": 0}

    async def fake_handle_balance_update(source="REST"):
        calls["balance"] += 1
        assert bot.balance == pytest.approx(123.0)

    async def fake_fetch_balance():
        return 123.0

    bot.fetch_balance = fake_fetch_balance

    ok = await bot.update_balance()
    assert ok is True
    # handle_balance_update should not be called automatically
    assert calls["balance"] == 0
    # manual invocation uses latest balance/positions
    bot.handle_balance_update = fake_handle_balance_update
    await bot.handle_balance_update()
    assert calls["balance"] == 1


@pytest.mark.asyncio
async def test_update_balance_failure_keeps_previous():
    """Test that when fetch_balance raises an exception, previous balance is preserved.

    Per CLAUDE.md: exchange fetch methods should raise exceptions on failure,
    not return False. The exception propagates to the caller who handles it.
    """
    bot = _unit_bot()
    bot.quote = "USDT"
    bot.balance = 50.0
    bot.previous_hysteresis_balance = 50.0

    async def fake_fetch_balance():
        raise Exception("network error")  # simulate failed fetch

    bot.fetch_balance = fake_fetch_balance

    with pytest.raises(Exception, match="network error"):
        await bot.update_balance()
    # Balance should remain unchanged because assignment was never reached
    assert bot.balance == pytest.approx(50.0)
    assert bot.previous_hysteresis_balance == pytest.approx(50.0)


@pytest.mark.asyncio
async def test_update_balance_defers_explicitly_unavailable_surface_without_mutation():
    bot = _unit_bot()
    bot.quote = "USDT"
    bot.balance = 50.0
    bot.balance_raw = 50.0
    bot.balance_override = None
    bot.previous_hysteresis_balance = 50.0

    async def fake_fetch_balance():
        raise AuthoritativeSurfaceUnavailable("balance", "balance_consistency_check")

    bot.fetch_balance = fake_fetch_balance

    assert await bot.update_balance() is False
    assert bot.balance == 50.0
    assert bot.balance_raw == 50.0
    assert bot._last_authoritative_block_reason == "balance_consistency_check"


@pytest.mark.asyncio
async def test_update_balance_override_does_not_reset_hysteresis_anchor():
    bot = _unit_bot()
    bot.quote = "USDT"
    bot.balance = 100.0
    bot.balance_raw = 100.0
    bot.balance_override = 250.0
    bot._balance_override_logged = False
    bot.previous_hysteresis_balance = 133.0
    bot.balance_hysteresis_snap_fraction = 0.02

    ok = await bot.update_balance()
    assert ok is True
    assert bot.balance == pytest.approx(250.0)
    assert bot.balance_raw == pytest.approx(250.0)
    # Keep hysteresis anchor unchanged while override is active.
    assert bot.previous_hysteresis_balance == pytest.approx(133.0)


def test_apply_balance_snapshot_honors_override_and_retains_exchange_raw(caplog):
    bot = _unit_bot()
    bot.quote = "USDT"
    bot.balance = 100.0
    bot.balance_raw = 100.0
    bot._exchange_reported_balance_raw = 100.0
    bot.balance_override = 250.0
    bot._balance_override_logged = False
    bot.previous_hysteresis_balance = 133.0
    bot.balance_hysteresis_snap_fraction = 0.02

    with caplog.at_level(logging.INFO):
        ok = bot._apply_balance_snapshot(123.45)

    assert ok is True
    assert bot.balance == pytest.approx(250.0)
    assert bot.balance_raw == pytest.approx(250.0)
    assert bot._exchange_reported_balance_raw == pytest.approx(123.45)
    assert bot.previous_hysteresis_balance == pytest.approx(133.0)
    assert "Using balance override: 250.000000" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fetched_balance", "reason"),
    [
        (None, "none"),
        ("not-a-number", "non-numeric"),
        (float("nan"), "non-finite"),
        (float("inf"), "non-finite"),
    ],
)
async def test_update_balance_invalid_exchange_payload_raises_without_mutating(
    fetched_balance, reason
):
    bot = _unit_bot()
    bot.quote = "USDT"
    bot.balance = 50.0
    bot.balance_raw = 50.0
    bot.previous_hysteresis_balance = 50.0

    async def fake_fetch_balance():
        return fetched_balance

    bot.fetch_balance = fake_fetch_balance

    with pytest.raises(
        RuntimeError, match=rf"invalid exchange balance fetch result \({reason}\)"
    ):
        await bot.update_balance()
    assert bot.balance == pytest.approx(50.0)
    assert bot.balance_raw == pytest.approx(50.0)
    assert bot.previous_hysteresis_balance == pytest.approx(50.0)


def test_accessor_fallback_when_balance_raw_absent():
    """get_raw_balance() falls back to snapped balance when balance_raw is absent."""
    bot = _unit_bot()
    bot.balance = 500.0
    # Intentionally do NOT set balance_raw
    if hasattr(bot, "balance_raw"):
        del bot.balance_raw
    assert bot.get_raw_balance() == pytest.approx(500.0)


def test_accessor_returns_raw_when_present():
    """get_raw_balance() returns balance_raw when it exists."""
    bot = _unit_bot()
    bot.balance = 1000.0
    bot.balance_raw = 1010.0
    assert bot.get_raw_balance() == pytest.approx(1010.0)
    assert bot.get_hysteresis_snapped_balance() == pytest.approx(1000.0)


def test_get_wallet_exposure_limit_ratio_uses_configured_n_positions_only():
    bot = _unit_bot()
    bot.coin_overrides = {}

    def bot_value(pside, key):
        if key == "total_wallet_exposure_limit_ratio":
            return 1.4
        if key == "n_positions":
            return 7
        raise KeyError(key)

    bot.bot_value = bot_value
    bot.get_max_n_positions = lambda pside: 1
    bot.get_current_n_positions = lambda pside: 99

    wel = bot.get_wallet_exposure_limit_ratio("long")
    assert wel == pytest.approx(0.2)


def test_unstuck_allowance_uses_raw_not_snapped_balance():
    """Hysteresis lag must not change the balance passed to v9 risk arithmetic."""
    bot = _unit_bot()
    bot.balance = 1000.0  # snapped (stale)
    bot.balance_raw = 1010.0  # raw (advanced after profit fill)
    drawdown = 10.0
    raw_allowance = passivbot_module.pbr.calc_auto_unstuck_allowance_v9(
        bot.get_raw_balance(), 0.125, 1.0, drawdown
    )
    snapped_allowance = passivbot_module.pbr.calc_auto_unstuck_allowance_v9(
        bot.get_hysteresis_snapped_balance(), 0.125, 1.0, drawdown
    )
    assert raw_allowance == 117.5
    assert snapped_allowance == 116.25
    assert raw_allowance > snapped_allowance


def test_effective_min_cost_filter_uses_snapped_balance():
    bot = _unit_bot()
    bot.config['bot']["portfolio"]['strategy_kind'] = "ema_anchor"
    bot._strategy_params_to_rust_dict = lambda pside, symbol=None: {"base_qty_fraction": 0.5}
    bot.balance = 100.0
    bot.balance_raw = 10.0
    bot.effective_min_cost = {"BTC/USDT:USDT": 40.0}
    bot.live_value = lambda key: key == "filter_by_min_effective_cost"
    bot.get_wallet_exposure_limit_ratio = lambda pside, symbol=None: 1.0
    bot.bot_value = lambda pside, key: (
        1.0 if key == "total_wallet_exposure_limit_ratio" else 0.0
    )
    bot.bp = lambda pside, key, symbol=None: (
        0.5 if key == "entry_initial_qty_fraction" else 0.0
    )

    # Passes only when snapped balance is used:
    # 100 * 1.0 * 0.5 = 50 >= 40; raw path would fail (10 * 1.0 * 0.5 = 5).
    assert bot.effective_min_cost_is_low_enough("long", "BTC/USDT:USDT") is True


def test_effective_min_cost_filter_uses_active_strategy_initial_sizing(monkeypatch):
    bot = _unit_bot()
    bot.balance = 100.0
    bot.effective_min_cost = {"BTC/USDT:USDT": 40.0}
    bot.config = _unit_config(
        {"live": {}, "bot": {"long": {}, "portfolio": {"strategy_kind": "ema_anchor"}}}
    )
    bot.live_value = lambda key: key == "filter_by_min_effective_cost"
    bot.get_wallet_exposure_limit_ratio = lambda pside, symbol=None: 1.0
    bot.bp = lambda pside, key, symbol=None: (
        0.0
        if key == "risk_we_excess_allowance_fraction"
        else (
            "bounded"
            if key == "risk_we_excess_allowance_mode"
            else (_ for _ in ()).throw(KeyError(key))
        )
    )
    bot.bot_value = lambda pside, key: (
        1.0 if key == "total_wallet_exposure_limit_ratio" else 0.0
    )
    bot._strategy_params_to_rust_dict = lambda pside, symbol=None: {"base_qty_fraction": 0.5}
    monkeypatch.setattr(
        passivbot_module, "normalize_strategy_kind", lambda value: "ema_anchor"
    )

    assert bot.effective_min_cost_is_low_enough("long", "BTC/USDT:USDT") is True


@pytest.mark.asyncio
async def test_update_effective_min_cost_uses_executable_min_qty():
    symbol = "SOL/USDT:USDT"
    bot = _unit_bot()
    bot.effective_min_cost = {}
    bot.min_qtys = {symbol: 0.0}
    bot.qty_steps = {symbol: 1.0}
    bot.min_costs = {symbol: 0.1}
    bot.c_mults = {symbol: 1.0}
    bot.get_symbols_approved_or_has_pos = lambda: [symbol]

    async def fake_get_live_last_prices(symbols, **kwargs):
        return {symbol: 88.165}

    bot._get_live_last_prices = fake_get_live_last_prices

    await bot.update_effective_min_cost()

    assert bot.effective_min_cost[symbol] == pytest.approx(88.165)


@pytest.mark.asyncio
async def test_failed_legacy_minimum_cost_refresh_drops_previous_value():
    symbol = "SOL/USDT:USDT"
    bot = _unit_bot()
    bot.effective_min_cost = {symbol: 1.0}

    async def no_prices(symbols, **kwargs):
        return {}

    bot._get_live_last_prices = no_prices
    await bot.update_effective_min_cost(symbol)

    assert symbol not in bot.effective_min_cost


def test_open_unstuck_order_does_not_gate_live_unstuck_configuration():
    # Rust owns auto-unstuck emission from continuous realized-loss memory. A
    # resting unstuck order must not add a Python-only suppression path; any
    # duplicate-order risk rides normal order reconciliation.
    bot = _unit_bot()
    bot._pnls_manager = object()
    bot._unstuck_uses_realized_pnl = lambda: True
    # An unstuck order is live on the exchange.
    bot.open_orders = {
        "BTC/USDT:USDT": [
            {"custom_id": _make_unstuck_custom_id()},
        ]
    }
    assert bot.has_open_unstuck_order() is True

    assert bot._auto_unstuck_configured_live() is True


def _make_unstuck_custom_id() -> str:
    import passivbot as pb_mod

    bot = _unit_bot()
    bot.broker_code = ""
    bot.custom_id_max_length = 36
    return bot.format_custom_id_single(
        pb_mod.pbr.get_order_id_type_from_string("close_unstuck_long")
    )


@pytest.mark.asyncio
async def test_protective_panic_orchestrator_payload_omits_ema_dependencies(
    monkeypatch,
):
    import passivbot as pb_mod

    symbol = "BTC/USDT:USDT"
    healthy_symbol = "ETH/USDT:USDT"

    class FakePlanningSnapshot:
        def last_prices(self):
            return {symbol: 100.0}

    class FakeBot:
        exchange = "binance"
        user = "tester"
        balance = float("nan")
        balance_raw = float("nan")
        positions = {
            symbol: {
                "long": {"size": 1.0, "price": 100.0},
                "short": {"size": -1.0, "price": 100.0},
            },
            healthy_symbol: {
                "long": {"size": 2.0, "price": 200.0},
                "short": {"size": 0.0, "price": 0.0},
            },
        }
        open_orders = {}
        active_symbols = []
        _config_hedge_mode = True
        hedge_mode = True
        config = _unit_config({"live": {}, "bot": {"portfolio": {"strategy_kind": "trailing_martingale"}}})
        coin_overrides = {}
        markets_dict = {symbol: {"active": True, "maker": 0.0002, "taker": 0.0004}}
        qty_steps = {symbol: 0.001}
        price_steps = {symbol: 0.1}
        min_qtys = {symbol: 0.001}
        min_costs = {symbol: 5.0}
        c_mults = {symbol: 1.0}
        effective_min_cost = {symbol: 5.0}
        _get_exchange_fee_fractions = pb_mod.Passivbot._get_exchange_fee_fractions

        def config_get(self, keys):
            return None

        def live_value(self, key):
            values = {
                "side_activation": {"long": True, "short": True},
                "filter_by_min_effective_cost": {"long": False, "short": False},
                "market_orders_allowed": True,
                "market_order_near_touch_fraction": 0.0,
            }
            return values.get(key, False)

        def get_exchange_time(self):
            return 1_700_000_000_000

        def get_forced_PB_mode(self, pside, sym=None):
            if sym == symbol and pside == "long":
                return "panic"
            return None

        def get_hysteresis_snapped_balance(self):
            return self.balance

        def get_raw_balance(self):
            return self.balance_raw

        async def _get_orchestrator_market_snapshots(self, symbols):
            return {
                sym: MarketSnapshot(
                    symbol=sym,
                    bid=99.5,
                    ask=100.5,
                    last=100.0,
                    fetched_ms=pb_mod.utc_ms(),
                    source="test",
                )
                for sym in symbols
            }

        async def _load_orchestrator_ema_bundle(self, symbols, modes):
            raise AssertionError("protective panic path must not load EMA bundles")

        def _bot_params_to_rust_dict(self, pside, sym):
            raise AssertionError("protective exit must not read strategy parameters")

        def _strategy_params_to_rust_dict(self, pside, sym):
            return {}

        def _calc_effective_min_cost_at_price(self, sym, price):
            return 5.0

        def _to_executable_orders(self, ideal_orders, last_prices):
            return ideal_orders, set()

        def _finalize_reduce_only_orders(self, ideal_orders_f, last_prices):
            return ideal_orders_f

    captured = {}

    def fake_build_snapshot(bot, symbols, market_snapshots):
        assert symbols == [symbol]
        return FakePlanningSnapshot()

    def fake_compute(json_str):
        captured["input"] = json.loads(json_str)
        output = []
        output.append(
            {
                "symbol_idx": 0,
                "pside": "long",
                "qty": -1.0,
                "price": 100.4,
                "order_type": "close_panic_long",
                "execution_type": "limit",
                "execution_priority": "risk_critical",
            }
        )
        return json.dumps(output)

    monkeypatch.setattr(
        pb_mod.planning_gates,
        "build_protective_planning_snapshot",
        fake_build_snapshot,
    )
    monkeypatch.setattr(
        pb_mod.Passivbot, "_monitor_record_price_ticks", lambda *a, **k: None
    )
    monkeypatch.setattr(
        pb_mod.Passivbot,
        "_build_orchestrator_runtime_hints",
        lambda self, symbol_to_idx: {},
    )
    monkeypatch.setattr(
        pb_mod.pbr, "compute_protective_closes_json", fake_compute, raising=False
    )

    out = await pb_mod.Passivbot.calc_protective_panic_ideal_orders_orchestrator(
        FakeBot(), execution_types={(symbol, "long"): "limit"}
    )

    assert set(out) == {symbol}
    assert len(out[symbol]) == 1
    assert out[symbol][0][:3] == (-1.0, 100.4, "close_panic_long")
    assert out[symbol][0][4:] == ("limit", "risk_critical")
    assert captured["input"] == [
        {
            "symbol_idx": 0,
            "pside": "long",
            "position_size": 1.0,
            "order_book": {"bid": 99.5, "ask": 100.5},
            "price_step": 0.1,
            "execution_type": "limit",
        }
    ]
    assert pb_mod.Passivbot._protective_panic_target_psides_by_symbol(FakeBot()) == {
        symbol: {"long"}
    }


def test_live_loss_gate_enablement_is_explicit_even_with_a_zero_cap():
    from config.risk_memory import require_loss_realization_policy

    bot = _unit_bot()
    gate = bot.config["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"]
    assert bot._loss_gate_enabled() is False
    gate["max_realized_drawdown_fraction"] = 0.0
    assert bot._loss_gate_enabled() is False
    gate["enabled"] = True
    assert bot._loss_gate_enabled() is True
    assert require_loss_realization_policy(bot.config)[1:] == (True, 0.0)
    del gate["max_realized_drawdown_fraction"]
    with pytest.raises(ValueError, match="max_realized_drawdown_fraction"):
        bot._loss_gate_enabled()


def test_orchestrator_exchange_params_require_live_fee_metadata():
    symbol = "BTC/USDT:USDT"
    bot = _unit_bot()
    bot.markets_dict = {symbol: {"maker": 0.0001}}
    bot.qty_steps = {symbol: 0.001}
    bot.price_steps = {symbol: 0.1}
    bot.min_qtys = {symbol: 0.001}
    bot.min_costs = {symbol: 5.0}
    bot.c_mults = {symbol: 1.0}

    with pytest.raises(ValueError, match="missing taker_fee_fraction"):
        Passivbot._orchestrator_exchange_params(bot, symbol)


def test_unstuck_logging_peak_stays_stable_when_profit_repays_realized_drawdown():
    """Profit changes actual balance and repays D without hysteresis peak drift."""
    bot = _unit_bot()
    bot.balance = 100.0  # stale snapped value to simulate hysteresis lag

    def bot_value(pside, key):
        if key == "total_wallet_exposure_limit_ratio":
            return 1.0
        if key == "unstuck_loss_allowance_fraction":
            return 0.1
        return 0.0

    bot.bot_value = bot_value

    # State A: remembered loss is 100, so actual B + D is 200.
    bot.balance_raw = 100.0
    bot._pnls_manager = object()
    memory = {"drawdown": 100.0}
    bot._get_realized_loss_memory = lambda: dict(memory)
    info_a = bot._calc_unstuck_allowance_for_logging("long")

    # State B: a +50 profit in the same minute repays half the remembered loss.
    # Snapped balance remains 100; the factual B + D is still 200.
    bot.balance_raw = 150.0
    memory["drawdown"] = 50.0
    info_b = bot._calc_unstuck_allowance_for_logging("long")

    assert info_a["status"] == "ok"
    assert info_b["status"] == "ok"
    assert info_a["peak"] == pytest.approx(200.0)
    assert info_b["peak"] == pytest.approx(200.0)


def test_unstuck_logging_uses_shared_realized_memory():
    from v9_risk_reference import allowance, f32, mul

    bot = _unit_bot()
    bot.balance = 1000.0
    bot.balance_raw = 1000.0

    def bot_value(pside, key):
        if key == "total_wallet_exposure_limit_ratio":
            return 1.0
        if key == "unstuck_loss_allowance_fraction":
            return 0.01
        return 0.0

    bot.bot_value = bot_value
    bot._pnls_manager = object()
    bot._get_realized_loss_memory = lambda: {"drawdown": 5.0}

    info = bot._calc_unstuck_allowance_for_logging("long")

    assert info["status"] == "ok"
    assert info["peak"] == 1005.0
    assert info["change_from_peak_percent"] == pytest.approx((1000.0 / 1005.0 - 1.0) * 100.0)
    assert info["allowance"] == allowance(1000.0, mul(f32(0.01), f32(1.0)), 5.0)


@pytest.mark.asyncio
async def test_update_balance_hysteresis_divergence():
    """Calls update_balance() twice with values within snap threshold, verifies balance_raw != balance."""
    bot = _unit_bot()
    bot.quote = "USDT"

    call_count = [0]

    async def fake_fetch_balance():
        call_count[0] += 1
        # First call: 100.0, second call: 100.5 (within 2% snap threshold)
        return 100.0 if call_count[0] == 1 else 100.5

    bot.fetch_balance = fake_fetch_balance

    ok1 = await bot.update_balance()
    assert ok1 is True
    # After first call, both should be the same
    assert bot.balance_raw == pytest.approx(100.0)
    assert bot.balance == pytest.approx(100.0)

    ok2 = await bot.update_balance()
    assert ok2 is True
    # Raw should update to 100.5, but snapped stays at 100.0 (within 2% threshold)
    assert bot.balance_raw == pytest.approx(100.5)
    assert bot.balance == pytest.approx(100.0)
    # Verify divergence
    assert bot.balance_raw != bot.balance


@pytest.mark.asyncio
async def test_update_balance_divergence_routes_to_orchestrator_input():
    """After creating divergence, builds orchestrator input dict and asserts both values pass through."""
    import passivbot as pb_mod

    bot = _unit_bot()
    bot.quote = "USDT"

    call_count = [0]

    async def fake_fetch_balance():
        call_count[0] += 1
        return 1000.0 if call_count[0] == 1 else 1005.0

    bot.fetch_balance = fake_fetch_balance

    await bot.update_balance()
    await bot.update_balance()

    # Verify divergence exists
    assert bot.balance_raw == pytest.approx(1005.0)
    assert bot.balance == pytest.approx(1000.0)

    # Now verify get_raw_balance / get_hysteresis_snapped_balance route correctly
    assert bot.get_raw_balance() == pytest.approx(1005.0)
    assert bot.get_hysteresis_snapped_balance() == pytest.approx(1000.0)


@pytest.mark.asyncio
async def test_ws_balance_update_sets_balance_raw_correctly():
    """Simulate a WS-triggered balance update and verify balance_raw is set."""
    bot = _unit_bot()
    bot.quote = "USDT"

    # First establish a baseline via REST update_balance
    call_count = [0]

    async def fake_fetch_balance():
        call_count[0] += 1
        return 1000.0

    bot.fetch_balance = fake_fetch_balance
    await bot.update_balance()

    assert bot.balance_raw == pytest.approx(1000.0)
    assert bot.balance == pytest.approx(1000.0)

    # Now simulate a WS balance update: exchange pushes a new raw balance
    # directly onto the bot attributes (as exchange-specific subclasses do).
    bot.balance_raw = 1002.0
    # Snapped balance stays at 1000.0 since WS doesn't re-run hysteresis

    # Verify handle_balance_update sees the divergence and schedules execution
    async def fake_calc_upnl_sum():
        return 50.0

    bot.calc_upnl_sum = fake_calc_upnl_sum
    bot.execution_scheduled = False

    await bot.handle_balance_update(source="WS")

    # After WS update, the raw accessor should return the new value
    assert bot.get_raw_balance() == pytest.approx(1002.0)
    # Snapped balance hasn't changed (no hysteresis re-snap via WS path)
    assert bot.get_hysteresis_snapped_balance() == pytest.approx(1000.0)
    # Execution should have been scheduled due to balance_raw change
    assert bot.execution_scheduled is True


def test_authoritative_barrier_allows_coherent_changed_cycle():
    bot = _unit_bot()

    bot._begin_authoritative_refresh_epoch()
    bot._record_authoritative_surface("balance", ("b", 1))
    bot._record_authoritative_surface("positions", ("p", 1))
    bot._record_authoritative_surface("open_orders", ("o", 1))
    bot._record_authoritative_surface("fills", ("f", 1))

    blocked, details = bot._authoritative_execution_barrier_state()
    assert blocked is False
    assert details["changed"] == ["fills", "open_orders", "positions"]

    bot._begin_authoritative_refresh_epoch()
    bot._record_authoritative_surface("balance", ("b", 1))
    bot._record_authoritative_surface("positions", ("p", 1))
    bot._record_authoritative_surface("open_orders", ("o", 1))
    bot._record_authoritative_surface("fills", ("f", 1))

    blocked, details = bot._authoritative_execution_barrier_state()
    assert blocked is False
    assert details["changed"] == []


def test_authoritative_barrier_waits_for_next_epoch_confirmation():
    bot = _unit_bot()
    bot.freshness_ledger = FreshnessLedger(now_ms=0)

    bot._begin_authoritative_refresh_epoch()
    for surface, sig in (
        ("balance", ("b", 1)),
        ("positions", ("p", 1)),
        ("open_orders", ("o", 1)),
        ("fills", ("f", 1)),
    ):
        bot._record_authoritative_surface(surface, sig)
    bot._authoritative_execution_barrier_state()

    bot._request_authoritative_confirmation({"open_orders"})
    blocked, details = bot._authoritative_execution_barrier_state()
    assert blocked is True
    assert details["missing"] == ["open_orders"]

    bot._begin_authoritative_refresh_epoch()
    bot._record_authoritative_surface("open_orders", ("o", 1))
    blocked, details = bot._authoritative_execution_barrier_state()
    assert blocked is False
    assert details["missing"] == []
    assert getattr(bot, "_authoritative_pending_confirmations", {}) == {}
    assert bot.freshness_ledger.surface_epoch("open_orders") == 2


@pytest.mark.parametrize(
    ("pnl_required", "cooldown_minutes", "pnl_start_ms", "span_minutes", "origin_ms", "expected"),
    [
        (True, 720.0, None, 43200.0, None, (True, 0)),
        (True, 720.0, 1_000_000, 3.0, None, (True, 0)),
        (True, 720.0, None, 3.0, 1_000_000, (True, 0)),
        (True, 2.5, None, 3.0, 1_000_000, (True, 1_000_000)),
        (True, 0.0, None, 3.0, None, (True, 9_100_000)),
        (False, 2.5, 1_000_000, 3.0, None, (True, 9_760_000)),
        (False, 0.0, 1_000_000, 3.0, None, (False, None)),
    ],
    ids=["shared_origin_zero", "cooldown_before_new_origin", "cooldown_before_retained_origin",
         "shared_origin_before_cooldown", "shared_origin_only", "cooldown_only", "routine_only"],
)
def test_required_fill_history_start_follows_enabled_consumer(
    pnl_required, cooldown_minutes, pnl_start_ms, span_minutes, origin_ms, expected
):
    bot = _unit_bot()
    bot.config = _gate_history_config({"live": {}}, memory_span_minutes=span_minutes)
    if origin_ms is not None:
        bot._realized_memory_origin_ms = origin_ms
    bot._orchestrator_uses_realized_pnl = lambda: pnl_required
    bot._equity_hard_stop_required_fill_history_start_ms = (
        lambda now_ms, *, pnl_start_ms: (False, None)
    )
    bot._max_configured_entry_cooldown_minutes = lambda: cooldown_minutes

    assert (
        bot._required_fill_history_start_ms(
            10_000_000,
            pnl_start_ms=pnl_start_ms,
        )
        == expected
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "cooldown_minutes,expected", [(0.0, (False, None)), (5.0, (True, 9_640_000))]
)
def test_hsl_estimation_does_not_add_a_strict_fill_history_requirement(
    enabled, cooldown_minutes, expected
):
    bot = _unit_bot()
    bot.config["bot"]["long"]["risk"]["hsl"].update(
        enabled=enabled, restart_after_red_policy="always"
    )
    bot._orchestrator_uses_realized_pnl = lambda: False
    bot._max_configured_entry_cooldown_minutes = lambda: cooldown_minutes
    assert (
        bot._required_fill_history_start_ms(10_000_000, pnl_start_ms=1_000_000)
        == expected
    )


def test_staged_refresh_plan_defers_fills_until_next_minute(monkeypatch):
    bot = _unit_bot()
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {}
    bot._fill_history_coverage_ready = lambda: True
    bot.freshness_ledger.stamp("fills", ("fills", "fresh"), now_ms=120_010, epoch=1)

    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 120_500)
    plan = bot._authoritative_staged_refresh_plan()

    assert plan == {"balance", "positions", "open_orders"}
    assert bot._authoritative_refresh_plan_surfaces == plan

    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 180_000)
    plan = bot._authoritative_staged_refresh_plan()

    assert plan == {"balance", "positions", "open_orders", "fills"}


def test_staged_refresh_plan_keeps_fills_when_risk_coverage_unproven(monkeypatch):
    bot = _unit_bot()
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {}
    bot._fill_history_coverage_ready = lambda: False
    bot.freshness_ledger.stamp("fills", ("fills", "fresh"), now_ms=120_010, epoch=1)

    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 120_500)

    assert bot._authoritative_staged_refresh_plan() == {
        "balance",
        "positions",
        "open_orders",
        "fills",
    }


def test_staged_refresh_plan_keeps_fills_when_known_gap_overlaps_lookback(monkeypatch):
    now_ms = 10 * 86_400_000
    start_ms = now_ms - 86_400_000

    class _Cache:
        def load_metadata(self):
            return {
                "known_gaps": [
                    {
                        "start_ts": start_ms + 60_000,
                        "end_ts": start_ms + 120_000,
                        "retry_count": 0,
                        "reason": "fetch_failed",
                        "confidence": 0.0,
                    }
                ],
                "covered_start_ms": start_ms,
                "history_scope": "window",
                "oldest_event_ts": start_ms,
            }

        def get_known_gaps(self):
            return list(self.load_metadata()["known_gaps"])

        def get_covered_start_ms(self):
            return start_ms

    cache = _Cache()
    bot = _unit_bot()
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = _with_fill_coverage_api(
        SimpleNamespace(
            cache=cache,
            get_events=lambda: [],
            get_history_scope=lambda: "window",
        )
    )
    bot.config = _gate_history_config(
        {"live": {"startup": {"risk_bootstrap_max_lookback_minutes": 1440.0}}},
        memory_span_minutes=288.0,
    )
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: now_ms
    bot.freshness_ledger.stamp("fills", ("fills", "fresh"), now_ms=120_010, epoch=1)

    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 120_500)

    assert bot._fill_history_coverage_ready() is False
    assert bot._authoritative_staged_refresh_plan() == {
        "balance",
        "positions",
        "open_orders",
        "fills",
    }


def test_staged_refresh_plan_keeps_pending_fills_even_with_recent_fills(monkeypatch):
    bot = _unit_bot()
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {"fills": 2}
    bot.freshness_ledger.stamp("fills", ("fills", "fresh"), now_ms=120_010, epoch=1)

    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 120_500)

    assert bot._authoritative_staged_refresh_plan() == {
        "balance",
        "positions",
        "open_orders",
        "fills",
    }


def test_authoritative_barrier_uses_current_staged_plan_when_no_pending():
    bot = _unit_bot()
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {}

    bot._begin_authoritative_refresh_epoch()
    bot._authoritative_refresh_plan_surfaces = {"balance", "positions", "open_orders"}
    for surface in ("balance", "positions", "open_orders"):
        bot._record_authoritative_surface(surface, (surface, "fresh"))

    blocked, details = bot._authoritative_execution_barrier_state()

    assert blocked is False
    assert details["required"] == ["balance", "open_orders", "positions"]


def test_positions_change_without_fills_requests_full_confirmation():
    bot = _unit_bot()
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {}
    bot.open_orders = {}

    bot._begin_authoritative_refresh_epoch()
    bot._record_authoritative_surface("balance", ("b", 1))
    bot._record_authoritative_surface("positions", ("p", 1))
    bot._record_authoritative_surface("open_orders", ("o", 1))

    bot._finalize_authoritative_refresh_consistency(
        {"balance", "positions", "open_orders"}
    )

    assert bot._authoritative_pending_confirmations == {
        "balance": 2,
        "positions": 2,
        "open_orders": 2,
        "fills": 2,
    }


def test_staged_planner_preconditions_require_current_epoch_surfaces():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "bybit"
    bot.freshness_ledger = FreshnessLedger(now_ms=0)

    bot._begin_authoritative_refresh_epoch()
    ok, details = bot._staged_planner_precondition_state(include_market_snapshot=False)
    assert ok is False
    assert details["missing"] == sorted(ACCOUNT_SURFACES - {"fills"})

    for surface in ACCOUNT_SURFACES - {"fills"}:
        bot._record_authoritative_surface(surface, (surface, "fresh"))
    bot._record_authoritative_surface("completed_candles", tuple())

    ok, details = bot._staged_planner_precondition_state(include_market_snapshot=False)
    assert ok is True
    assert details["missing"] == []

    ok, details = bot._staged_planner_precondition_state(include_market_snapshot=True)
    assert ok is False
    assert details["missing"] == ["market_snapshot"]

    bot._record_authoritative_surface("market_snapshot", ("market", "fresh"))
    ok, details = bot._staged_planner_precondition_state(include_market_snapshot=True)
    assert ok is True
    assert set(details["required"]) == (ACCOUNT_SURFACES - {"fills"}) | {"market_snapshot"}


def test_staged_planner_preconditions_allow_open_orders_only_confirmation_epoch():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "bybit"
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {}

    bot._begin_authoritative_refresh_epoch()
    for surface in ACCOUNT_SURFACES:
        bot._record_authoritative_surface(surface, (surface, "baseline"))
    bot._record_authoritative_surface("completed_candles", tuple())

    bot._request_authoritative_confirmation({"open_orders"})
    blocked, details = bot._authoritative_execution_barrier_state()
    assert blocked is True
    assert details["missing"] == ["open_orders"]

    bot._begin_authoritative_refresh_epoch()
    bot._record_authoritative_surface("open_orders", ("open_orders", "confirmed"))
    bot._record_authoritative_surface("completed_candles", tuple())

    blocked, details = bot._authoritative_execution_barrier_state()
    assert blocked is False
    assert details["missing"] == []

    ok, details = bot._staged_planner_precondition_state(include_market_snapshot=False)
    assert ok is True
    assert details["missing"] == []
    assert bot.freshness_ledger.surface_epoch("balance") == 1
    assert bot.freshness_ledger.surface_epoch("positions") == 1
    assert bot.freshness_ledger.surface_epoch("fills") == 1
    assert bot.freshness_ledger.surface_epoch("open_orders") == 2

    ok, details = bot._staged_planner_precondition_state(include_market_snapshot=True)
    assert ok is False
    assert details["missing"] == ["market_snapshot"]

    bot._record_authoritative_surface("market_snapshot", ("market_snapshot", "current"))
    ok, details = bot._staged_planner_precondition_state(include_market_snapshot=True)
    assert ok is True
    assert details["missing"] == []


def test_staged_planner_preconditions_raise_before_rust_planning():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "bybit"
    bot.freshness_ledger = FreshnessLedger(now_ms=0)

    bot._begin_authoritative_refresh_epoch()

    with pytest.raises(RuntimeError, match="staged planner precondition failed"):
        bot._assert_staged_planner_preconditions(
            include_market_snapshot=False, context="market snapshot refresh"
        )


def test_staged_planner_preconditions_ignore_completed_candle_surface():
    bot = _unit_bot()
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot.freshness_ledger.stamp(
        "completed_candles",
        (("BTC/USDT:USDT", 60_000),),
        now_ms=0,
        epoch=0,
    )
    bot._begin_authoritative_refresh_epoch()
    for surface in ACCOUNT_SURFACES:
        bot._record_authoritative_surface(surface, (surface, "fresh"))

    ok, details = bot._staged_planner_precondition_state(include_market_snapshot=False)

    assert ok is True
    assert details["missing"] == []
    assert "completed_candles" not in details["required"]
    assert details["invalid"] == {}


def test_build_staged_planning_snapshot_captures_exact_surface_contract():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {"account": {"user": "tester"}}})
    bot.exchange = "bybit"
    bot.coin_overrides = {}
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {}
    symbol = "BTC/USDT:USDT"
    bot.active_symbols = [symbol]
    bot.positions = {symbol: {"long": {"size": 1.0}, "short": {"size": 0.0}}}
    bot.open_orders = {}
    bot.PB_modes = {"long": {}, "short": {}}
    bot.cm = SimpleNamespace(
        get_completed_candle_health=lambda sym, windows=None, now_ms=None: {
            "ok": True,
            "timeframes": {
                "1m": {
                    "coverage_ok": True,
                    "latest_expected_ts": 120_000,
                    "last_cached_ts": 120_000,
                    "missing_candles": 0,
                    "runtime_synthetic_count": 0,
                }
            },
        }
    )
    snapshots = {
        symbol: MarketSnapshot(
            symbol=symbol,
            bid=100.0,
            ask=101.0,
            last=100.5,
            fetched_ms=passivbot_module.utc_ms(),
            source="test",
        )
    }

    bot._begin_authoritative_refresh_epoch()
    for surface in ACCOUNT_SURFACES:
        bot._record_authoritative_surface(surface, (surface, "fresh"))
    candle_signature = ((symbol, 120_000),)
    bot._record_authoritative_surface("completed_candles", candle_signature)
    bot._record_market_snapshot_surface([symbol], snapshots)

    bot._account_invalidation_generation = 7
    planning_snapshot = bot._build_staged_planning_snapshot([symbol], snapshots)
    bot._account_invalidation_generation = 8

    assert planning_snapshot.account_invalidation_generation == 7

    assert planning_snapshot is not None
    assert planning_snapshot.symbols == (symbol,)
    assert planning_snapshot.last_prices() == {symbol: 100.5}
    assert planning_snapshot.completed_candle_signature == candle_signature
    assert set(planning_snapshot.required_surfaces) == (ACCOUNT_SURFACES - {"fills"}) | {
        "market_snapshot"
    }
    assert planning_snapshot.invalid_details(now_ms=passivbot_module.utc_ms()) == []


def _planning_test_snapshot(
    *,
    now_ms: int,
    symbols: tuple[str, ...],
    surfaces: dict[str, tuple[int, int, object]],
    market_symbols: tuple[str, ...] | None = None,
    completed_candle_signature: tuple = tuple(),
) -> PlanningSnapshot:
    return PlanningSnapshot(
        ts_ms=now_ms,
        exchange="bybit",
        user="tester",
        epoch=7,
        symbols=symbols,
        required_surfaces=tuple(sorted(surfaces)),
        surfaces=tuple(
            PlanningSurfaceStamp(
                name=name,
                epoch=epoch,
                updated_ms=now_ms,
                signature=signature,
                min_epoch=min_epoch,
            )
            for name, (epoch, min_epoch, signature) in sorted(surfaces.items())
        ),
        market_snapshots=tuple(
            PlanningMarketSnapshot(
                symbol=symbol,
                bid=99.5,
                ask=100.5,
                last=100.0,
                fetched_ms=now_ms,
                source="test",
            )
            for symbol in (market_symbols if market_symbols is not None else symbols)
        ),
        market_snapshot_max_age_ms=10_000,
        completed_candle_signature=completed_candle_signature,
        snapshot_id="snapshot-7",
    )


def test_completed_candle_snapshot_summary_is_bounded_and_signature_only():
    bot = _unit_bot()
    bot.config = _unit_config(
        {"live": {"candles": {"max_active_candle_tail_gap_minutes": 2}}}
    )
    bot.cm = SimpleNamespace(
        get_completed_candle_health=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("snapshot summary must not read candles")
        )
    )
    ordinary = "BTC/USDT:USDT"
    fallback_symbols = [f"COIN{i:02d}/USDT:USDT" for i in range(10)]
    snapshot = _planning_test_snapshot(
        now_ms=300_000,
        symbols=(ordinary,),
        surfaces={"completed_candles": (7, 7, tuple())},
        completed_candle_signature=(
            (ordinary, 180_000),
            *(
                (symbol, 180_000, "tail_gap_fallback", 60_000, 120_000)
                for symbol in fallback_symbols
            ),
            (
                "api_key=must_not_escape",
                180_000,
                "tail_gap_fallback",
                60_000,
                120_000,
            ),
            (
                f"LONG{'X' * 160}/USDT:USDT",
                180_000,
                "tail_gap_fallback",
                60_000,
                120_000,
            ),
            ("malformed", 180_000, "wrong_fallback", 60_000, 120_000),
        ),
    )

    summary = bot._completed_candle_summary_from_snapshot(snapshot)

    assert summary == {
        "required": True,
        "timeframe": "1m",
        "source_row_count": 14,
        "valid_row_count": 11,
        "invalid_row_count": 3,
        "tail_gap_fallback_count": 10,
        "tail_gap_fallback_symbol_count": 10,
        "tail_gap_fallback_symbol_samples": fallback_symbols[:8],
        "tail_gap_fallback_symbols_truncated": True,
        "expected_close_age": {"min_ms": 60_000, "mean_ms": 60_000, "max_ms": 60_000},
        "last_real_close_age": {
            "min_ms": 60_000,
            "mean_ms": 169_091,
            "max_ms": 180_000,
        },
        "max_tail_gap_age_ms": 120_000,
        "configured_max_tail_gap_ms": 120_000,
    }
    assert "api_key" not in json.dumps(summary, sort_keys=True)
    serialized = LiveEvent(
        event_type="snapshot.built", data={"completed_candle_summary": summary}
    )
    assert serialized.data["completed_candle_summary"]["source_row_count"] == 14
    assert "[redacted]" not in json.dumps(serialized.data, sort_keys=True)


def test_completed_candle_snapshot_summary_is_omitted_when_not_required():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    snapshot = _planning_test_snapshot(
        now_ms=300_000,
        symbols=("BTC/USDT:USDT",),
        surfaces={"balance": (7, 7, ("balance", "fresh"))},
        completed_candle_signature=(("BTC/USDT:USDT", 180_000),),
    )

    assert bot._completed_candle_summary_from_snapshot(snapshot) is None


def test_snapshot_built_omits_completed_candle_summary_when_not_required():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot._current_live_event_cycle_id = lambda: "cy_protective"
    events = []
    bot._monitor_record_event = (
        lambda kind, tags, payload=None, **kwargs: events.append(
            {"kind": kind, "payload": dict(payload or {}), **kwargs}
        )
    )
    snapshot = _planning_test_snapshot(
        now_ms=300_000,
        symbols=("BTC/USDT:USDT",),
        surfaces={"balance": (7, 7, ("balance", "fresh"))},
        completed_candle_signature=(("BTC/USDT:USDT", 180_000),),
    )

    bot._emit_snapshot_built_diagnostic(snapshot, context="protective")

    assert "completed_candle_summary" not in events[-1]["payload"]


def test_completed_candle_snapshot_summary_rejects_coerced_timestamps():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    snapshot = _planning_test_snapshot(
        now_ms="300000",
        symbols=("BTC/USDT:USDT",),
        surfaces={"completed_candles": (7, 7, tuple())},
        completed_candle_signature=(
            ("BTC/USDT:USDT", "180000"),
            ("ETH/USDT:USDT", 180_000.0),
        ),
    )

    summary = bot._completed_candle_summary_from_snapshot(snapshot)

    assert summary["source_row_count"] == 2
    assert summary["valid_row_count"] == 0
    assert summary["invalid_row_count"] == 2
    assert "expected_close_age" not in summary
    assert "last_real_close_age" not in summary


@pytest.mark.asyncio
async def test_planning_snapshot_freezes_data_packet_revisions_through_cycle(
    monkeypatch,
):
    symbol = "BTC/USDT:USDT"
    positions = [
        {
            "symbol": symbol,
            "position_side": "long",
            "size": 0.1,
            "price": 100.0,
            "lastUpdateTimestamp": 120_000,
        }
    ]
    bot, _counts = _counted_staged_account_refresh_bot(
        balance=100.0,
        positions=positions,
        open_orders=[],
    )
    bot.config = _unit_config({"live": {"account": {"user": "tester"}}})
    bot.exchange = "fake"
    bot.coin_overrides = {}
    _disable_entry_cooldown_delta_guard_for_staged_refresh_test(bot)
    bot.is_trailing = lambda symbol, pside=None: False
    bot.active_symbols = [symbol]
    bot.PB_modes = {"long": {}, "short": {}}
    bot.cm = SimpleNamespace(
        get_completed_candle_health=lambda sym, windows=None, now_ms=None: {
            "ok": True,
            "timeframes": {
                "1m": {
                    "coverage_ok": True,
                    "latest_expected_ts": 120_000,
                    "last_cached_ts": 120_000,
                    "missing_candles": 0,
                    "runtime_synthetic_count": 0,
                }
            },
        }
    )
    events = []
    bot._monitor_record_event = (
        lambda kind, tags, payload=None, **kwargs: events.append(
            {
                "kind": kind,
                "tags": tuple(tags),
                "payload": dict(payload or {}),
                **kwargs,
            }
        )
    )

    assert await bot.refresh_authoritative_state() is True
    await bot.update_pnls()
    candle_signature = ((symbol, 120_000),)
    bot._record_authoritative_surface("completed_candles", candle_signature)
    snapshots = {
        symbol: MarketSnapshot(
            symbol=symbol,
            bid=99.5,
            ask=100.5,
            last=100.0,
            fetched_ms=passivbot_module.utc_ms(),
            source="test",
        )
    }
    bot._record_market_snapshot_surface([symbol], snapshots)
    bot._live_event_current_cycle_id = "cy_snapshot"
    bot._current_live_event_cycle_id = Passivbot._current_live_event_cycle_id.__get__(
        bot, Passivbot
    )
    diagnostic_build_calls = []
    original_diagnostic_build = passivbot_module.DiagnosticEvent.build

    def recording_diagnostic_build(kind, tags, payload=None, **kwargs):
        event = original_diagnostic_build(kind, tags, payload, **kwargs)
        if kind == "snapshot.built":
            diagnostic_build_calls.append((payload, kwargs, event))
        return event

    monkeypatch.setattr(
        passivbot_module.DiagnosticEvent,
        "build",
        staticmethod(recording_diagnostic_build),
    )

    planning_snapshot = bot._build_staged_planning_snapshot([symbol], snapshots)
    frozen_revisions = {
        packet.kind: packet.revision for packet in planning_snapshot.data_packets
    }

    assert frozen_revisions == {
        "balance": 1,
        "positions": 1,
        "open_orders": 1,
    }
    snapshot_events = [event for event in events if event["kind"] == "snapshot.built"]
    snapshot_payload = snapshot_events[-1]["payload"]
    assert snapshot_payload["snapshot_id"] == planning_snapshot.snapshot_id
    assert diagnostic_build_calls[-1][1]["cycle_id"] == "cy_snapshot"
    assert diagnostic_build_calls[-1][1]["snapshot_id"] == planning_snapshot.snapshot_id
    surface_age_names = {item["name"] for item in snapshot_payload["surface_ages"]}
    assert {
        "balance",
        "positions",
        "open_orders",
        "market_snapshot",
    } <= surface_age_names
    assert "completed_candles" not in surface_age_names
    market_summary = snapshot_payload["market_snapshot_summary"]
    assert market_summary["count"] == 1
    assert market_summary["symbol_count"] == 1
    assert market_summary["missing_count"] == 0
    assert market_summary["configured_max_age_ms"] == 10_000
    assert market_summary["sources"] == ["test"]
    rendered_snapshot = json.dumps(snapshot_payload, sort_keys=True)
    assert '"last"' not in rendered_snapshot
    assert '"bid"' not in rendered_snapshot
    assert '"ask"' not in rendered_snapshot
    assert "planning_availability" not in snapshot_payload

    positions[0]["size"] = 0.2
    assert await bot.refresh_authoritative_state() is True
    await bot.update_pnls()
    assert bot._live_data_packets["positions"].revision == 2
    assert {
        packet.kind: packet.revision for packet in planning_snapshot.data_packets
    } == frozen_revisions
    assert (
        planning_snapshot.snapshot_id == snapshot_events[-1]["payload"]["snapshot_id"]
    )


def test_build_staged_planning_snapshot_rejects_stale_market_snapshot():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {"account": {"user": "tester"}}})
    bot.exchange = "bybit"
    bot.coin_overrides = {}
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {}
    symbol = "BTC/USDT:USDT"
    snapshots = {
        symbol: MarketSnapshot(
            symbol=symbol,
            bid=100.0,
            ask=101.0,
            last=100.5,
            fetched_ms=passivbot_module.utc_ms() - 20_000,
            source="test",
        )
    }

    bot._begin_authoritative_refresh_epoch()
    for surface in ACCOUNT_SURFACES:
        bot._record_authoritative_surface(surface, (surface, "fresh"))
    bot._record_authoritative_surface("completed_candles", tuple())
    bot._record_market_snapshot_surface([symbol], snapshots)

    with pytest.raises(RuntimeError, match="planning snapshot invalid"):
        bot._build_staged_planning_snapshot([symbol], snapshots)


def test_build_staged_planning_snapshot_survives_diagnostic_failures():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {"account": {"user": "tester"}}})
    bot.exchange = "bybit"
    bot.coin_overrides = {}
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot._authoritative_pending_confirmations = {}
    symbol = "BTC/USDT:USDT"
    snapshots = {
        symbol: MarketSnapshot(
            symbol=symbol,
            bid=100.0,
            ask=101.0,
            last=100.5,
            fetched_ms=passivbot_module.utc_ms(),
            source="test",
        )
    }

    bot._begin_authoritative_refresh_epoch()
    for surface in ACCOUNT_SURFACES:
        bot._record_authoritative_surface(surface, (surface, "fresh"))
    bot._record_authoritative_surface("completed_candles", tuple())
    bot._record_market_snapshot_surface([symbol], snapshots)

    def failing_packets(_required):
        raise RuntimeError("packet metadata unavailable")

    def failing_emitter(*_args, **_kwargs):
        raise RuntimeError("monitor unavailable")

    bot._planning_data_packets = failing_packets
    bot._emit_snapshot_built_diagnostic = failing_emitter

    planning_snapshot = bot._build_staged_planning_snapshot([symbol], snapshots)

    assert planning_snapshot.symbols == (symbol,)
    assert planning_snapshot.data_packets == tuple()


def test_staged_execution_defer_emits_planning_unavailable_diagnostic():
    bot = _unit_bot()
    events = []
    bot._monitor_record_event = (
        lambda kind, tags, payload=None, **kwargs: events.append(
            {
                "kind": kind,
                "tags": tuple(tags),
                "payload": dict(payload or {}),
                **kwargs,
            }
        )
    )
    details = {
        "missing": ["positions"],
        "required": ["balance", "positions", "open_orders"],
        "epoch": 3,
        "min_epochs": {"positions": 3},
        "invalid": {},
        "context": "rust order calculation",
        "defer_reason": "staged_planner_inputs_not_fresh",
    }

    bot._log_staged_execution_defer(details)

    assert len(events) == 1
    assert events[0]["kind"] == "planning_unavailable"
    assert events[0]["tags"] == ("diagnostic", "planning", "unavailable")
    assert events[0]["payload"] == {
        "cycle_id": 3,
        "context": "rust order calculation",
        "missing": ["positions"],
        "required": ["balance", "positions", "open_orders"],
        "min_epochs": {"positions": 3},
        "invalid": {},
        "defer_reason": "staged_planner_inputs_not_fresh",
    }
    assert isinstance(events[0]["ts"], int)


def test_staged_execution_defer_survives_planning_unavailable_emit_failure():
    bot = _unit_bot()

    def failing_emitter(_details):
        raise RuntimeError("monitor unavailable")

    bot._emit_planning_unavailable_diagnostic = failing_emitter
    details = {
        "missing": ["positions"],
        "required": ["balance", "positions", "open_orders"],
        "epoch": 3,
        "min_epochs": {"positions": 3},
        "invalid": {},
        "context": "rust order calculation",
        "defer_reason": "staged_planner_inputs_not_fresh",
    }

    bot._log_staged_execution_defer(details)


@pytest.mark.asyncio
async def test_pre_create_snapshot_filter_blocks_stale_market_snapshots(caplog):
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "bybit"
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot.freshness_ledger.epoch = 1
    sink = ListEventSink()
    monitor_sink = ListEventSink()
    console_sink = ListEventSink()
    text_sink = ListEventSink()
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_stale_pre_create_market_snapshot"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[monitor_sink],
        console_sink=console_sink,
        text_sink=text_sink,
    )
    symbol = "BTC/USDT:USDT"

    async def fake_get_snapshots(symbols, max_age_ms=None):
        return {
            s: MarketSnapshot(
                symbol=s,
                bid=100.0,
                ask=100.0,
                last=100.0,
                fetched_ms=passivbot_module.utc_ms() - 20_000,
                source="test",
            )
            for s in symbols
        }

    bot.market_snapshot_provider = SimpleNamespace(get_snapshots=fake_get_snapshots)
    bot._current_planning_snapshot = PlanningSnapshot(
        ts_ms=passivbot_module.utc_ms(),
        exchange="bybit",
        user="tester",
        epoch=1,
        symbols=(symbol,),
        required_surfaces=tuple(),
        surfaces=tuple(),
        market_snapshots=(
            PlanningMarketSnapshot(
                symbol=symbol,
                bid=100.0,
                ask=100.0,
                last=100.0,
                fetched_ms=passivbot_module.utc_ms(),
                source="test",
            ),
        ),
        market_snapshot_max_age_ms=10_000,
        completed_candle_signature=tuple(),
    )

    orders = [
        {
            "symbol": symbol,
            "side": "buy",
            "position_side": "long",
            "qty": 1.0,
            "price": 99.0,
        }
    ]

    with caplog.at_level(logging.WARNING):
        assert await bot._filter_fresh_market_snapshot_creations(orders) == []
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.EXECUTION_CREATE_SKIPPED
    ]
    assert len(events) == 1
    event = events[0]
    assert event.reason_code == ReasonCodes.PRE_CREATE_MARKET_SNAPSHOT_UNAVAILABLE
    assert event.status == "skipped"
    assert event.level == "warning"
    assert event.cycle_id == "cy_stale_pre_create_market_snapshot"
    assert event.data["order_count"] == 1
    assert event.data["symbols"] == [symbol]
    assert event.data["stage"] == "market_snapshot_validation"
    assert event.data["details_count"] == 1
    assert event.data["details"][0]["symbol"] == symbol
    assert event.data["details"][0]["reason"] == "stale"
    assert event.data["details"][0]["age_ms"] >= 20_000
    assert event.data["details"][0]["max_age_ms"] == 10_000
    assert monitor_sink.events == [event]
    assert console_sink.events == [event]
    assert text_sink.events == [event]
    console_message = format_console_event(event)
    assert "reason=pre_create_market_snapshot_unavailable" in console_message
    assert "pre-create market snapshots are stale" in console_message
    assert len("2026-07-15T23:45:40Z WARNING  [hyperliquid] " + console_message) <= 240
    assert not any(
        "stale pre-create market snapshots" in record.getMessage()
        for record in caplog.records
    )
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_pre_create_snapshot_filter_emits_failed_refresh_skip_event(caplog):
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "bybit"
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot.freshness_ledger.epoch = 1
    sink = ListEventSink()
    monitor_sink = ListEventSink()
    console_sink = ListEventSink()
    text_sink = ListEventSink()
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_failed_pre_create_market_snapshot"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[monitor_sink],
        console_sink=console_sink,
        text_sink=text_sink,
    )
    symbol = "BTC/USDT:USDT"
    now_ms = passivbot_module.utc_ms()
    bot._current_planning_snapshot = PlanningSnapshot(
        ts_ms=now_ms,
        exchange="bybit",
        user="tester",
        epoch=1,
        symbols=(symbol,),
        required_surfaces=tuple(),
        surfaces=tuple(),
        market_snapshots=(
            PlanningMarketSnapshot(
                symbol=symbol,
                bid=100.0,
                ask=100.0,
                last=100.0,
                fetched_ms=now_ms,
                source="test",
            ),
        ),
        market_snapshot_max_age_ms=10_000,
        completed_candle_signature=tuple(),
    )

    async def fail_get_snapshots(symbols, max_age_ms=None):
        raise _hostile_runtime_error(
            "exchange unavailable token=secret-pre-create-refresh"
        )

    bot.market_snapshot_provider = SimpleNamespace(get_snapshots=fail_get_snapshots)
    orders = [
        {
            "symbol": symbol,
            "side": "buy",
            "position_side": "long",
            "qty": 1.0,
            "price": 99.0,
        }
    ]

    with caplog.at_level(logging.WARNING):
        assert await bot._filter_fresh_market_snapshot_creations(orders) == []
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.EXECUTION_CREATE_SKIPPED
    ]
    assert len(events) == 1
    event = events[0]
    assert event.reason_code == ReasonCodes.PRE_CREATE_MARKET_SNAPSHOT_UNAVAILABLE
    assert event.status == "skipped"
    assert event.level == "warning"
    assert event.cycle_id == "cy_failed_pre_create_market_snapshot"
    assert event.data["order_count"] == 1
    assert event.data["symbols"] == [symbol]
    assert event.data["stage"] == "market_snapshot_refresh"
    assert event.data["error_type"] == "RuntimeError"
    assert "exchange unavailable" not in json.dumps(event.data)
    assert "ApiKeySecretError" not in json.dumps(event.data)
    assert "secret-pre-create-refresh" not in json.dumps(event.data)
    assert monitor_sink.events == [event]
    assert console_sink.events == [event]
    assert text_sink.events == [event]
    console_message = format_console_event(event)
    assert "error_type=RuntimeError" in console_message
    assert "reason=pre_create_market_snapshot_unavailable" in console_message
    assert "exchange unavailable" not in console_message
    assert "ApiKeySecretError" not in console_message
    assert "secret-pre-create-refresh" not in console_message
    assert len("2026-07-15T23:45:40Z WARNING  [hyperliquid] " + console_message) <= 240
    assert not any(
        "failed pre-create market snapshot refresh" in record.getMessage()
        for record in caplog.records
    )
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_pre_create_snapshot_filter_refreshes_stale_planning_market_snapshot():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "bybit"
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot.freshness_ledger.epoch = 1
    symbol = "BTC/USDT:USDT"
    now_ms = passivbot_module.utc_ms()
    bot._current_planning_snapshot = PlanningSnapshot(
        ts_ms=now_ms - 20_000,
        exchange="bybit",
        user="tester",
        epoch=1,
        symbols=(symbol,),
        required_surfaces=tuple(),
        surfaces=tuple(),
        market_snapshots=(
            PlanningMarketSnapshot(
                symbol=symbol,
                bid=100.0,
                ask=100.0,
                last=100.0,
                fetched_ms=now_ms - 20_000,
                source="test",
            ),
        ),
        market_snapshot_max_age_ms=10_000,
        completed_candle_signature=tuple(),
    )

    async def fake_get_snapshots(symbols, max_age_ms=None):
        return {
            s: MarketSnapshot(
                symbol=s,
                bid=101.0,
                ask=101.0,
                last=101.0,
                fetched_ms=passivbot_module.utc_ms(),
                source="test",
            )
            for s in symbols
        }

    bot.market_snapshot_provider = SimpleNamespace(get_snapshots=fake_get_snapshots)
    orders = [
        {
            "symbol": symbol,
            "side": "buy",
            "position_side": "long",
            "qty": 1.0,
            "price": 99.0,
        }
    ]

    assert await bot._filter_fresh_market_snapshot_creations(orders) == orders


def _make_pre_create_distance_guard_bot(
    symbol: str,
    *,
    threshold: float = 0.8,
    market_price: float = 100.0,
):
    bot = _unit_bot()
    bot.config = _unit_config(
        {"live": {"execution": {"limit_order_create_max_market_distance_fraction": threshold}}}
    )
    bot.exchange = "bybit"
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot.freshness_ledger.epoch = 1
    now_ms = passivbot_module.utc_ms()
    bot._current_planning_snapshot = PlanningSnapshot(
        ts_ms=now_ms,
        exchange="bybit",
        user="tester",
        epoch=1,
        symbols=(symbol,),
        required_surfaces=tuple(),
        surfaces=tuple(),
        market_snapshots=(
            PlanningMarketSnapshot(
                symbol=symbol,
                bid=market_price,
                ask=market_price,
                last=market_price,
                fetched_ms=now_ms,
                source="test",
            ),
        ),
        market_snapshot_max_age_ms=10_000,
        completed_candle_signature=tuple(),
    )

    async def fake_get_snapshots(symbols, max_age_ms=None):
        return {
            s: MarketSnapshot(
                symbol=s,
                bid=market_price,
                ask=market_price,
                last=market_price,
                fetched_ms=passivbot_module.utc_ms(),
                source="test",
            )
            for s in symbols
        }

    bot.market_snapshot_provider = SimpleNamespace(get_snapshots=fake_get_snapshots)
    return bot


@pytest.mark.asyncio
async def test_pre_create_snapshot_filter_skips_far_limit_order_creations(
    monkeypatch, caplog
):
    def fake_order_market_diff(side, price, market_price):
        side = str(side).lower()
        if side == "buy":
            return 1.0 - float(price) / float(market_price)
        if side == "sell":
            return float(price) / float(market_price) - 1.0
        raise ValueError("invalid side")

    monkeypatch.setattr(passivbot_module, "order_market_diff", fake_order_market_diff)

    symbol = "POPCAT/USDT:USDT"
    bot = _make_pre_create_distance_guard_bot(symbol)
    sink = ListEventSink()
    bot._live_event_current_cycle_id = "cy_distance_guard"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink], monitor_sinks=[]
    )
    kept_buy = {
        "symbol": symbol,
        "side": "buy",
        "position_side": "long",
        "qty": 1.0,
        "price": 20.0,
        "pb_order_type": "entry_grid_normal_long",
    }
    skipped_buy = {
        "symbol": symbol,
        "side": "buy",
        "position_side": "long",
        "qty": 1.0,
        "price": 19.99,
        "pb_order_type": "entry_grid_cropped_long",
    }
    kept_sell = {
        "symbol": symbol,
        "side": "sell",
        "position_side": "short",
        "qty": 1.0,
        "price": 180.0,
        "pb_order_type": "entry_grid_normal_short",
    }
    skipped_sell = {
        "symbol": symbol,
        "side": "sell",
        "position_side": "short",
        "qty": 1.0,
        "price": 180.01,
        "pb_order_type": "entry_grid_cropped_short",
    }
    skipped_close = {
        "symbol": symbol,
        "side": "sell",
        "position_side": "long",
        "qty": 1.0,
        "price": 180.02,
        "reduce_only": True,
        "pb_order_type": "close_grid_long",
    }
    market_order = {
        "symbol": symbol,
        "side": "buy",
        "position_side": "long",
        "qty": 1.0,
        "price": 1.0,
        "type": "market",
        "pb_order_type": "close_panic_long",
    }

    with caplog.at_level(logging.INFO):
        filtered = await bot._filter_fresh_market_snapshot_creations(
            [
                kept_buy,
                skipped_buy,
                kept_sell,
                skipped_sell,
                skipped_close,
                market_order,
            ]
        )

    assert filtered == [kept_buy, kept_sell, market_order]
    assert any(
        "reason=limit_order_create_market_distance" in rec.message
        and "skipped=3" in rec.message
        for rec in caplog.records
    )
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.EXECUTION_CREATE_SKIPPED
    ]
    assert len(events) == 1
    event = events[0]
    assert event.reason_code == ReasonCodes.LIMIT_ORDER_CREATE_MARKET_DISTANCE
    assert event.status == "skipped"
    assert event.level == "info"
    assert event.cycle_id == "cy_distance_guard"
    assert event.data["order_count"] == 3
    assert event.data["symbols"] == [symbol]
    assert event.data["symbols_count"] == 1
    assert event.data["threshold"] == pytest.approx(0.8)
    assert event.data["min_multiplier"] == pytest.approx(0.2)
    assert event.data["max_multiplier"] == pytest.approx(1.8)
    assert event.data["suppressed_text_log"] is False
    assert event.data["groups"] == [
        {
            "symbol": symbol,
            "pside": "long",
            "side": "buy",
            "pb_order_type": "entry_grid_cropped_long",
            "count": 1,
        },
        {
            "symbol": symbol,
            "pside": "short",
            "side": "sell",
            "pb_order_type": "entry_grid_cropped_short",
            "count": 1,
        },
        {
            "symbol": symbol,
            "pside": "long",
            "side": "sell",
            "pb_order_type": "close_grid_long",
            "count": 1,
        },
    ]
    assert len(event.data["sample"]) == 3
    assert all(item["symbol"] == symbol for item in event.data["sample"])
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_pre_create_snapshot_filter_disables_limit_order_distance_guard(
    monkeypatch,
):
    monkeypatch.setattr(
        passivbot_module,
        "order_market_diff",
        lambda side, price, market_price: 999.0,
    )

    symbol = "POPCAT/USDT:USDT"
    bot = _make_pre_create_distance_guard_bot(symbol, threshold=0.0)
    orders = [
        {
            "symbol": symbol,
            "side": "buy",
            "position_side": "long",
            "qty": 1.0,
            "price": 1.0,
            "pb_order_type": "entry_grid_normal_long",
        }
    ]

    assert await bot._filter_fresh_market_snapshot_creations(orders) == orders


@pytest.mark.asyncio
async def test_pre_create_snapshot_filter_blocks_non_market_planning_invalidation(
    caplog,
):
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "bybit"
    sink = ListEventSink()
    monitor_sink = ListEventSink()
    console_sink = ListEventSink()
    text_sink = ListEventSink()
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_invalid_pre_create_planning_snapshot"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[monitor_sink],
        console_sink=console_sink,
        text_sink=text_sink,
    )
    symbol = "BTC/USDT:USDT"
    now_ms = passivbot_module.utc_ms()
    bot._current_planning_snapshot = PlanningSnapshot(
        ts_ms=now_ms,
        exchange="bybit",
        user="tester",
        epoch=1,
        symbols=(symbol,),
        required_surfaces=("positions",),
        surfaces=(
            PlanningSurfaceStamp(
                name="positions",
                epoch=1,
                updated_ms=now_ms,
                signature=("old",),
                min_epoch=2,
            ),
        ),
        market_snapshots=(
            PlanningMarketSnapshot(
                symbol=symbol,
                bid=100.0,
                ask=100.0,
                last=100.0,
                fetched_ms=now_ms,
                source="test",
            ),
        ),
        market_snapshot_max_age_ms=10_000,
        completed_candle_signature=tuple(),
    )

    async def fail_if_called(*args, **kwargs):
        raise AssertionError(
            "pre-create refresh must not rescue non-market invalid state"
        )

    bot.market_snapshot_provider = SimpleNamespace(get_snapshots=fail_if_called)
    orders = [
        {
            "symbol": symbol,
            "side": "buy",
            "position_side": "long",
            "qty": 1.0,
            "price": 99.0,
        }
    ]

    with caplog.at_level(logging.WARNING):
        assert await bot._filter_fresh_market_snapshot_creations(orders) == []
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    events = [
        event
        for event in sink.events
        if event.event_type == EventTypes.EXECUTION_CREATE_SKIPPED
    ]
    assert len(events) == 1
    event = events[0]
    assert event.reason_code == ReasonCodes.PRE_CREATE_PLANNING_SNAPSHOT_INVALID
    assert event.status == "skipped"
    assert event.level == "warning"
    assert event.cycle_id == "cy_invalid_pre_create_planning_snapshot"
    assert event.data["order_count"] == 1
    assert event.data["symbols"] == [symbol]
    assert event.data["stage"] == "planning_snapshot"
    assert event.data["details_count"] == 1
    assert event.data["details"][0]["surface"] == "positions"
    assert event.data["details"][0]["reason"] == "surface_epoch_too_old"
    assert monitor_sink.events == [event]
    assert console_sink.events == [event]
    assert text_sink.events == [event]
    console_message = format_console_event(event)
    assert "reason=pre_create_planning_snapshot_invalid" in console_message
    assert "planning snapshot invalid before create" in console_message
    assert len("2026-07-15T23:45:40Z WARNING  [hyperliquid] " + console_message) <= 240
    assert not any(
        "planning snapshot invalid before create" in record.getMessage()
        for record in caplog.records
    )
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("emitter_mode", ["missing", "raises", "returns_none"])
async def test_pre_create_snapshot_filter_keeps_legacy_warning_without_event_owner(
    caplog, emitter_mode
):
    def invalid_for_creations(_symbols):
        return [
            {
                "surface": "positions",
                "reason": "surface_epoch_too_old",
                "epoch": 1,
                "min_epoch": 2,
            }
        ]

    def raising_emitter(**_kwargs):
        raise _hostile_runtime_error("event pipeline token=secret-event")

    def swallowed_emitter(**_kwargs):
        return None

    emitters = {
        "missing": None,
        "raises": raising_emitter,
        "returns_none": swallowed_emitter,
    }
    bot = SimpleNamespace(
        _current_planning_snapshot_invalid_for_creations=invalid_for_creations,
        _emit_execution_create_filter_event=emitters[emitter_mode],
        _fresh_entry_eligibility_trace=None,
        _live_event_pipeline=(
            None
            if emitter_mode == "missing"
            else SimpleNamespace(emit=lambda _event: None, console_sink=object())
        ),
        live_event_console_enabled=emitter_mode != "missing",
        _log_symbols=lambda symbols, limit=12: ",".join(symbols[:limit]),
        _log_compact_symbol_payload=lambda _details: "positions:surface_epoch_too_old",
    )
    orders = [
        {
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "position_side": "long",
            "qty": 1.0,
            "price": 99.0,
        }
    ]

    with caplog.at_level(logging.WARNING):
        assert (
            await Passivbot._filter_fresh_market_snapshot_creations(bot, orders) == []
        )

    legacy_messages = [
        record.getMessage()
        for record in caplog.records
        if "planning snapshot invalid before create" in record.getMessage()
    ]
    assert legacy_messages == [
        "[market] skipping order creation; planning snapshot invalid before create | "
        "symbols=BTC/USDT:USDT details=positions:surface_epoch_too_old"
    ]


@pytest.mark.asyncio
async def test_pre_create_snapshot_refresh_legacy_fallback_excludes_raw_error(caplog):
    async def failing_snapshots(*_args, **_kwargs):
        raise _hostile_runtime_error("exchange unavailable token=secret-refresh")

    bot = SimpleNamespace(
        _current_planning_snapshot_invalid_for_creations=lambda _symbols: [],
        _emit_execution_create_filter_event=None,
        _fresh_entry_eligibility_trace=None,
        _get_live_market_snapshots=failing_snapshots,
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _log_symbols=lambda symbols, limit=12: ",".join(symbols[:limit]),
    )
    orders = [
        {
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "position_side": "long",
            "qty": 1.0,
            "price": 99.0,
        }
    ]

    with caplog.at_level(logging.WARNING):
        assert (
            await Passivbot._filter_fresh_market_snapshot_creations(bot, orders) == []
        )

    messages = [record.getMessage() for record in caplog.records]
    assert messages == [
        "[market] skipping order creation; failed pre-create market snapshot refresh | "
        "symbols=BTC/USDT:USDT error_type=RuntimeError action=skip_create"
    ]
    rendered = "\n".join(messages)
    assert "ApiKeySecretError" not in rendered
    assert "secret-refresh" not in rendered


@pytest.mark.asyncio
async def test_pre_create_snapshot_diagnostic_failures_are_redacted(caplog):
    def invalid_for_creations(_symbols):
        return [
            {
                "surface": "positions",
                "reason": "surface_epoch_too_old",
                "epoch": 1,
                "min_epoch": 2,
            }
        ]

    def raising_emitter(**_kwargs):
        raise _hostile_runtime_error("event token=secret-event")

    class FailingTrace:
        def record_blocked_orders(self, _orders, _reason):
            raise _hostile_runtime_error("trace token=secret-trace")

    bot = SimpleNamespace(
        _current_planning_snapshot_invalid_for_creations=invalid_for_creations,
        _emit_execution_create_filter_event=raising_emitter,
        _fresh_entry_eligibility_trace=FailingTrace(),
        _live_event_pipeline=SimpleNamespace(
            emit=lambda _event: None,
            console_sink=object(),
        ),
        live_event_console_enabled=True,
        _log_symbols=lambda symbols, limit=12: ",".join(symbols[:limit]),
        _log_compact_symbol_payload=lambda _details: (
            "positions:surface_epoch_too_old"
        ),
    )
    orders = [
        {
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "position_side": "long",
            "qty": 1.0,
            "price": 99.0,
        }
    ]

    with caplog.at_level(logging.DEBUG):
        assert (
            await Passivbot._filter_fresh_market_snapshot_creations(bot, orders) == []
        )

    assert bot._fresh_entry_eligibility_trace is None
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "error_type=RuntimeError action=use_legacy_warning" in messages
    assert "error_type=RuntimeError action=disable_trace" in messages
    assert "ApiKeySecretError" not in messages
    assert "secret-event" not in messages
    assert "secret-trace" not in messages


def _make_open_order_snapshot_bot(*, epoch: int = 3):
    bot = _unit_bot()
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot.freshness_ledger.epoch = epoch
    bot._authoritative_pending_confirmations = {}
    bot.execution_scheduled = False
    bot.state_change_detected_by_symbol = set()
    bot.recent_order_cancellations = []
    bot.recent_order_executions = []
    bot.orders_emitted_to_exchange = []
    bot.log_order_action = lambda *args, **kwargs: None
    bot._reconcile_balance_after_open_orders_refresh = lambda: False
    bot._detect_foreign_passivbot_orders = AsyncMock(return_value=None)
    return bot


def _snapshot_order(**overrides):
    order = {
        "id": "created-1",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "position_side": "long",
        "qty": 0.01,
        "amount": 0.01,
        "price": 99_000.0,
        "reduce_only": False,
    }
    order.update(overrides)
    return order


def _open_orders_snapshot_orders(prefix: str, count: int) -> list[dict]:
    return [_snapshot_order(id=f"{prefix}-{index}") for index in range(count)]


@pytest.mark.asyncio
async def test_large_added_open_orders_snapshot_delta_event_is_bounded_and_operator_visible(
    caplog,
):
    structured_sink = ListEventSink()
    monitor_sink = ListEventSink()
    console_sink = ListEventSink()
    text_sink = ListEventSink()
    bot = _make_open_order_snapshot_bot()
    bot.exchange = "bybit"
    bot.user = "user_01"
    bot.bot_id = "bot_01"
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_open_orders_added"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured_sink],
        monitor_sinks=[monitor_sink],
        console_sink=console_sink,
        text_sink=text_sink,
    )
    bot.open_orders = {}
    bot.order_matches_recent_execution = lambda _order, max_age_ms=None: True
    added_orders = _open_orders_snapshot_orders("added", 21)

    with caplog.at_level(logging.INFO):
        assert await Passivbot._apply_open_orders_snapshot(bot, added_orders) is True
    assert bot._live_event_pipeline.flush(timeout=2.0) is True

    events = [
        event
        for event in structured_sink.events
        if event.event_type == EventTypes.OPEN_ORDERS_SNAPSHOT_DELTA
    ]
    assert len(events) == 1
    event = events[0]
    assert event.event_type == EventTypes.OPEN_ORDERS_SNAPSHOT_DELTA
    assert event.level == "info"
    assert event.component == "orders.snapshot"
    assert event.tags == (EventTags.ORDER, EventTags.SNAPSHOT)
    assert event.cycle_id == "cy_open_orders_added"
    assert event.status is None
    assert event.reason_code == ReasonCodes.OPEN_ORDERS_SNAPSHOT_DELTA
    assert event.data == {"direction": "added", "order_count": 21}
    assert "id" not in event.data
    assert "symbol" not in event.data
    assert event in monitor_sink.events
    assert console_sink.events == [event]
    assert text_sink.events == [event]
    assert format_console_event(event) == (
        "[order] cycle=cy_open_orders_added direction=added order_count=21 "
        "reason=open_orders_snapshot_delta"
    )
    assert "[order] added 21 orders" not in [
        record.getMessage() for record in caplog.records
    ]
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_large_removed_open_orders_snapshot_delta_event_preserves_guardrails():
    structured_sink = ListEventSink()
    bot = _make_open_order_snapshot_bot(epoch=5)
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured_sink], monitor_sinks=[]
    )
    removed_orders = _open_orders_snapshot_orders("removed", 21)
    bot.open_orders = {"BTC/USDT:USDT": removed_orders}
    bot.fetched_open_orders = list(removed_orders)
    bot.order_matches_bot_cancellation = lambda _order: False
    bot.order_was_recently_cancelled = lambda _order: 0.0

    assert (
        await Passivbot._apply_open_orders_snapshot(
            bot, [], allow_followup_positions_refresh=False
        )
        is True
    )
    assert bot._live_event_pipeline.flush(timeout=2.0) is True

    event = next(
        event
        for event in structured_sink.events
        if event.event_type == EventTypes.OPEN_ORDERS_SNAPSHOT_DELTA
    )
    assert event.event_type == EventTypes.OPEN_ORDERS_SNAPSHOT_DELTA
    assert event.data == {"direction": "removed", "order_count": 21}
    assert bot.open_orders == {}
    assert bot.execution_scheduled is True
    assert bot.state_change_detected_by_symbol == {"BTC/USDT:USDT"}
    assert bot._authoritative_pending_confirmations == {
        surface: 6 for surface in ACCOUNT_SURFACES
    }
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["added", "removed"])
async def test_open_orders_snapshot_delta_uses_strictly_greater_than_twenty_threshold(
    direction,
):
    bot = _make_open_order_snapshot_bot()
    emitted = []
    logged_orders = []
    bot._emit_open_orders_snapshot_delta_event = lambda **kwargs: emitted.append(kwargs)
    bot.log_order_action = lambda *args, **kwargs: logged_orders.append((args, kwargs))
    orders = _open_orders_snapshot_orders(direction, 20)
    if direction == "added":
        bot.open_orders = {}
        bot.order_matches_recent_execution = lambda _order, max_age_ms=None: True
        snapshot = orders
    else:
        bot.open_orders = {"BTC/USDT:USDT": orders}
        bot.order_matches_bot_cancellation = lambda _order: True
        bot.order_was_recently_cancelled = lambda _order: 0.0
        snapshot = []

    assert await Passivbot._apply_open_orders_snapshot(bot, snapshot) is True

    assert emitted == []
    assert len(logged_orders) == 20


def test_open_orders_snapshot_delta_emitter_failure_is_bounded_and_keeps_fallback(
    caplog,
):
    bot = _make_open_order_snapshot_bot()

    def fail_emit_delta(**_kwargs):
        raise RuntimeError(
            "request=https://hostile.example.invalid/api?api_key=secret "
            "authorization=Bearer token-123"
        )

    bot._emit_open_orders_snapshot_delta_event = fail_emit_delta

    with caplog.at_level(logging.DEBUG):
        bot._log_open_orders_snapshot_delta(direction="added", order_count=21)

    messages = [record.getMessage() for record in caplog.records]
    assert "[event] failed to emit open-orders snapshot delta: RuntimeError" in messages
    assert "[order] added 21 orders" in messages
    output = "\n".join(messages)
    for unsafe_value in (
        "hostile.example.invalid",
        "api_key",
        "secret",
        "authorization",
        "token-123",
    ):
        assert unsafe_value not in output


@pytest.mark.asyncio
async def test_open_orders_snapshot_delta_console_sink_failure_does_not_change_reconciliation():
    class FailingConsoleSink:
        def write(self, _event):
            raise OSError("console unavailable")

    bot = _make_open_order_snapshot_bot(epoch=7)
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[],
        monitor_sinks=[],
        console_sink=FailingConsoleSink(),
    )
    removed_orders = _open_orders_snapshot_orders("removed", 21)
    bot.open_orders = {"BTC/USDT:USDT": removed_orders}
    bot.fetched_open_orders = list(removed_orders)
    bot.order_matches_bot_cancellation = lambda _order: False
    bot.order_was_recently_cancelled = lambda _order: 0.0

    assert (
        await Passivbot._apply_open_orders_snapshot(
            bot, [], allow_followup_positions_refresh=False
        )
        is True
    )

    assert bot.open_orders == {}
    assert bot.execution_scheduled is True
    assert bot.state_change_detected_by_symbol == {"BTC/USDT:USDT"}
    assert bot._authoritative_pending_confirmations == {
        surface: 8 for surface in ACCOUNT_SURFACES
    }
    assert bot._live_event_pipeline.sink_error_counters["console"] >= 1
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_large_open_orders_snapshot_delta_keeps_legacy_console_without_pipeline(
    caplog,
):
    bot = _make_open_order_snapshot_bot()
    bot.live_event_console_enabled = False
    bot._live_event_pipeline = None
    bot.open_orders = {}
    bot.order_matches_recent_execution = lambda _order, max_age_ms=None: True
    added_orders = _open_orders_snapshot_orders("added", 21)

    with caplog.at_level(logging.INFO):
        assert await Passivbot._apply_open_orders_snapshot(bot, added_orders) is True

    messages = [record.getMessage() for record in caplog.records]
    assert "[order] added 21 orders" in messages


@pytest.mark.asyncio
async def test_unexpected_order_disappearance_waits_for_full_confirmation():
    bot = _make_open_order_snapshot_bot(epoch=3)
    order = _snapshot_order()
    bot.open_orders = {"BTC/USDT:USDT": [order]}
    bot.fetched_open_orders = [order]
    bot.order_matches_recent_execution = lambda _order, max_age_ms=None: True
    bot.order_matches_bot_cancellation = lambda _order: False
    bot.order_was_recently_cancelled = lambda _order: 0.0

    ok = await Passivbot._apply_open_orders_snapshot(
        bot,
        [],
        allow_followup_positions_refresh=False,
    )

    assert ok is True
    assert bot.execution_scheduled is True
    assert bot.state_change_detected_by_symbol == {"BTC/USDT:USDT"}
    assert bot._authoritative_pending_confirmations == {
        surface: 4 for surface in ACCOUNT_SURFACES
    }

    blocked, details = bot._authoritative_execution_barrier_state()
    assert blocked is True
    assert set(details["missing"]) == set(ACCOUNT_SURFACES)

    bot._begin_authoritative_refresh_epoch()
    for surface in ACCOUNT_SURFACES:
        bot._record_authoritative_surface(surface, (surface, "fresh"))

    blocked, details = bot._authoritative_execution_barrier_state()
    assert blocked is False
    assert details["missing"] == []
    assert bot._authoritative_pending_confirmations == {}


@pytest.mark.asyncio
async def test_default_open_order_refresh_preserves_disappearance_confirmation(
    monkeypatch,
):
    bot = _make_open_order_snapshot_bot(epoch=3)
    order = _snapshot_order()
    bot.open_orders = {"BTC/USDT:USDT": [order]}
    bot.fetched_open_orders = [order]
    bot.order_matches_recent_execution = lambda _order, max_age_ms=None: True
    bot.order_matches_bot_cancellation = lambda _order: False
    bot.order_was_recently_cancelled = lambda _order: 0.0
    bot.stop_signal_received = False
    bot.fetch_open_orders = AsyncMock(return_value=[])
    bot.update_positions_and_balance = AsyncMock(return_value=(True, True))
    sleep = AsyncMock()
    monkeypatch.setattr(passivbot_module.asyncio, "sleep", sleep)

    ok = await Passivbot.update_open_orders(bot)

    assert ok is True
    bot.fetch_open_orders.assert_awaited_once_with()
    sleep.assert_awaited_once_with(1.5)
    bot.update_positions_and_balance.assert_awaited_once_with()
    assert bot.execution_scheduled is True
    assert bot.state_change_detected_by_symbol == {"BTC/USDT:USDT"}
    assert bot._authoritative_pending_confirmations == {
        surface: 4 for surface in ACCOUNT_SURFACES
    }
    blocked, details = bot._authoritative_execution_barrier_state()
    assert blocked is True
    assert set(details["missing"]) == set(ACCOUNT_SURFACES)


@pytest.mark.asyncio
async def test_bot_cancelled_order_disappearance_does_not_request_confirmation():
    bot = _make_open_order_snapshot_bot(epoch=5)
    order = _snapshot_order()
    bot.open_orders = {"BTC/USDT:USDT": [order]}
    bot.fetched_open_orders = [order]
    bot.order_matches_bot_cancellation = lambda _order: True
    bot.order_was_recently_cancelled = lambda _order: 0.0
    bot.order_matches_recent_execution = lambda _order, max_age_ms=None: True

    ok = await Passivbot._apply_open_orders_snapshot(
        bot,
        [],
        allow_followup_positions_refresh=False,
    )

    assert ok is True
    assert bot._authoritative_pending_confirmations == {}
    assert bot.state_change_detected_by_symbol == set()


@pytest.mark.asyncio
async def test_unknown_manual_or_exchange_cancel_requests_confirmation():
    bot = _make_open_order_snapshot_bot(epoch=5)
    order = _snapshot_order(id="manual-or-exchange-cancel")
    bot.open_orders = {"BTC/USDT:USDT": [order]}
    bot.fetched_open_orders = [order]
    bot.order_matches_bot_cancellation = lambda _order: False
    bot.order_was_recently_cancelled = lambda _order: 0.0
    bot.order_matches_recent_execution = lambda _order, max_age_ms=None: False

    ok = await Passivbot._apply_open_orders_snapshot(
        bot,
        [],
        allow_followup_positions_refresh=False,
    )

    assert ok is True
    assert bot.state_change_detected_by_symbol == {"BTC/USDT:USDT"}
    assert bot._authoritative_pending_confirmations == {
        surface: 6 for surface in ACCOUNT_SURFACES
    }


@pytest.mark.asyncio
async def test_restarted_inherited_order_disappearance_uses_confirmation():
    bot = _make_open_order_snapshot_bot(epoch=8)
    order = _snapshot_order(
        id="inherited-after-restart",
        custom_id="entry_grid_normal_long",
        info={"clientOrderId": "entry_grid_normal_long"},
    )
    bot.open_orders = {"BTC/USDT:USDT": [order]}
    bot.fetched_open_orders = [order]
    bot.order_matches_bot_cancellation = lambda _order: False
    bot.order_was_recently_cancelled = lambda _order: 0.0
    bot.order_matches_recent_execution = lambda _order, max_age_ms=None: False
    bot.orders_emitted_to_exchange = []

    ok = await Passivbot._apply_open_orders_snapshot(
        bot,
        [],
        allow_followup_positions_refresh=False,
    )

    assert ok is True
    assert bot.state_change_detected_by_symbol == {"BTC/USDT:USDT"}
    assert bot._authoritative_pending_confirmations == {
        surface: 9 for surface in ACCOUNT_SURFACES
    }


@pytest.mark.asyncio
async def test_malformed_actual_open_order_defers_only_its_symbol(caplog):
    from passivbot_monitor import clear_close_deferrals, observe_held_close_liveness

    bot = _make_open_order_snapshot_bot(epoch=11)
    bot._hsl_planning_wave = object()
    bot._hsl_live = SimpleNamespace(bind=lambda *args, **kwargs: None)
    bot._current_planning_snapshot = None
    bot._last_plan_detail = {}
    bot.PB_modes = {"long": {}, "short": {}}
    bot.active_symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT"]
    bot.positions = {"BTC/USDT:USDT": {"long": {"size": 1.0, "price": 98_000.0}}}
    structured = ListEventSink()
    console = ListEventSink()
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = pipeline = LiveEventPipeline(
        structured_sinks=[structured], console_sink=console,
    )

    class _CM:
        def get_current_close(self, symbol, max_age_ms=None):
            return 100.0

    bot.cm = _CM()

    async def fake_get_live_last_prices(symbols, **kwargs):
        return {symbol: 100.0 for symbol in symbols}

    bot._get_live_last_prices = fake_get_live_last_prices
    bot.live_value = lambda key: 0.0 if key == "order_match_tolerance_fraction" else 0.0

    secret = "open-order-secret https://example.invalid/open-order"
    unsafe_order_id = "token=order-id-secret https://example.invalid/order-id"
    hostile_error = type("ApiKeySecretError", (ValueError,), {})

    class HostilePrice:
        def __float__(self):
            raise hostile_error(secret)

    malformed_order = _snapshot_order(
        id=unsafe_order_id, side="sell", reduce_only=True, remaining=0.01,
    )
    malformed_order["price"] = HostilePrice()
    bot.open_orders = {
        "BTC/USDT:USDT": [malformed_order, _snapshot_order(id="btc-resting", remaining=0.01)],
        "ETH/USDT:USDT": [
            _snapshot_order(
                id="eth-resting", symbol="ETH/USDT:USDT", price=2_900.0, remaining=0.01,
            ),
        ],
    }
    bot.fetched_open_orders = [order for orders in bot.open_orders.values() for order in orders]
    ideal_orders = {
        "BTC/USDT:USDT": [
            {
                "symbol": "BTC/USDT:USDT",
                "side": "sell",
                "position_side": "long",
                "qty": 0.01,
                "price": 99_000.0,
                "reduce_only": True,
                "type": "limit",
                "pb_order_type": "close_grid_long",
            }
        ],
        "ETH/USDT:USDT": [
            {
                "symbol": "ETH/USDT:USDT",
                "side": "buy",
                "position_side": "long",
                "qty": 0.1,
                "price": 3_000.0,
                "reduce_only": False,
                "type": "limit",
                "pb_order_type": "entry_grid_normal_long",
            }
        ],
    }

    async def fake_calc_ideal_orders():
        return ideal_orders

    bot.calc_ideal_orders = fake_calc_ideal_orders

    held_side = ("BTC/USDT:USDT", "long")
    try:
        with caplog.at_level(logging.WARNING):
            to_cancel, to_create = await Passivbot.calc_orders_to_cancel_and_create(bot)
            clear_close_deferrals(bot, [held_side], before=float("inf"))
            observe_held_close_liveness(bot, now=0)
            observe_held_close_liveness(bot, now=601)
        assert pipeline.flush(timeout=2.0)
    finally:
        pipeline.close()

    assert [order["id"] for order in to_cancel] == ["eth-resting"]
    assert [order["symbol"] for order in to_create] == ["ETH/USDT:USDT"]
    assert bot._malformed_actual_order_symbols == {"BTC/USDT:USDT"}
    assert bot._malformed_actual_order_counts == {"BTC/USDT:USDT": 1}
    assert not bot.state_change_detected_by_symbol
    assert not bot.execution_scheduled
    assert not bot._authoritative_pending_confirmations
    assert bot._held_close_deferrals[held_side][1] == "malformed_open_order_snapshot"
    [stall] = [
        e for e in structured.events if e.event_type == EventTypes.HELD_POSITION_UNCOVERED_CLOSE_STALLED
    ]
    assert (stall.symbol, stall.pside) == held_side
    assert stall.data["blocking_reason"] == "malformed_open_order_snapshot"
    [warning] = [e for e in structured.events if e.event_type == EventTypes.MALFORMED_OPEN_ORDERS]
    assert warning.level == "warning"
    assert warning.data == {
        "symbol_count": 1,
        "order_count": 1,
        "account_wide": False,
        "symbols": [{"symbol": "BTC/USDT:USDT", "count": 1}],
        "error_types": ["ValueError"],
    }
    [console_warning] = [e for e in console.events if e.event_type == warning.event_type]
    rendered = format_console_event(console_warning)
    assert "malformed open order snapshot; deferring affected symbols" in rendered
    assert "BTC/USDT:USDT" in rendered
    assert "error_type=ValueError" in rendered
    for unsafe in (hostile_error.__name__, secret, unsafe_order_id, "order-id-secret", "example.invalid"):
        assert unsafe not in rendered
        assert unsafe not in caplog.text


@pytest.mark.asyncio
async def test_ambiguous_cancel_forces_full_authoritative_confirmation():
    bot = _unit_bot()
    bot.debug_mode = False
    bot.execution_scheduled = False
    bot.state_change_detected_by_symbol = set()
    bot._health_orders_cancelled = 0
    confirmations = []

    order = {
        "id": "abc123",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "position_side": "long",
        "qty": 0.001,
        "price": 100_000.0,
        "reduce_only": False,
    }

    async def fake_execute_cancellations(orders):
        assert orders == [order]
        return [
            {
                "status": "success",
                "_passivbot_cancel_requires_full_authoritative_confirmation": True,
            }
        ]

    bot.live_value = lambda key: 10 if key == "max_n_cancellations_per_batch" else None
    bot.add_to_recent_order_cancellations = lambda _order: None
    bot.log_order_action = lambda *args, **kwargs: None
    bot._log_order_action_summary = lambda *args, **kwargs: None
    bot.execute_cancellations = fake_execute_cancellations
    bot.did_cancel_order = lambda executed, _order: executed.get("status") == "success"
    bot.remove_order = lambda *args, **kwargs: None
    bot._monitor_order_payload = lambda *args, **kwargs: {}
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._request_authoritative_confirmation = lambda surfaces: confirmations.append(
        set(surfaces)
    )

    res = await Passivbot.execute_cancellations_parent(bot, [order])

    assert len(res) == 1
    assert confirmations == [{"balance", "positions", "open_orders", "fills"}]
    assert bot.state_change_detected_by_symbol == {"BTC/USDT:USDT"}


@pytest.mark.asyncio
@pytest.mark.parametrize("console_sink_fails", [False, True])
async def test_ambiguous_cancel_structured_console_owns_confirmation_message(
    caplog, console_sink_fails
):
    class FailingConsoleSink:
        def write(self, _event):
            raise OSError("console unavailable")

    bot = _unit_bot()
    bot.debug_mode = False
    bot.execution_scheduled = False
    bot.state_change_detected_by_symbol = set()
    bot._health_orders_cancelled = 0
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_ambiguous_cancel"
    structured_sink = ListEventSink()
    console_sink = FailingConsoleSink() if console_sink_fails else ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured_sink],
        monitor_sinks=[],
        console_sink=console_sink,
    )
    confirmations = []
    order = {
        "id": "abc123",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "position_side": "long",
        "qty": 0.001,
        "price": 100_000.0,
        "reduce_only": False,
    }

    async def fake_execute_cancellations(orders):
        assert orders == [order]
        return [
            {
                "status": "success",
                "_passivbot_cancel_requires_full_authoritative_confirmation": True,
            }
        ]

    bot.live_value = lambda key: 10 if key == "max_n_cancellations_per_batch" else None
    bot.add_to_recent_order_cancellations = lambda _order: None
    bot.log_order_action = lambda *args, **kwargs: None
    bot._log_order_action_summary = lambda *args, **kwargs: None
    bot.execute_cancellations = fake_execute_cancellations
    bot.did_cancel_order = lambda executed, _order: executed.get("status") == "success"
    bot.remove_order = lambda *args, **kwargs: None
    bot._monitor_order_payload = lambda *args, **kwargs: {}
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._request_authoritative_confirmation = lambda surfaces: confirmations.append(
        set(surfaces)
    )

    with caplog.at_level(logging.INFO):
        res = await Passivbot.execute_cancellations_parent(bot, [order])

    assert len(res) == 1
    assert confirmations == [{"balance", "positions", "open_orders", "fills"}]
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    terminal_events = [
        event
        for event in structured_sink.events
        if event.event_type == EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL
    ]
    assert len(terminal_events) == 1
    assert not [
        record
        for record in caplog.records
        if "ambiguous cancel terminal state; forcing full account confirmation"
        in record.message
    ]
    if console_sink_fails:
        assert bot._live_event_pipeline.sink_error_counters["console"] >= 1
    else:
        assert console_sink.events == terminal_events
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_ambiguous_cancel_uses_legacy_confirmation_message_without_structured_console(
    caplog,
):
    bot = _unit_bot()
    bot.debug_mode = False
    bot.execution_scheduled = False
    bot.state_change_detected_by_symbol = set()
    bot._health_orders_cancelled = 0
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_ambiguous_cancel"
    sink = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
        console_sink=None,
    )
    order = {
        "id": "abc123",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "position_side": "long",
        "qty": 0.001,
        "price": 100_000.0,
        "reduce_only": False,
    }

    async def fake_execute_cancellations(orders):
        assert orders == [order]
        return [
            {
                "status": "success",
                "_passivbot_cancel_requires_full_authoritative_confirmation": True,
            }
        ]

    bot.live_value = lambda key: 10 if key == "max_n_cancellations_per_batch" else None
    bot.add_to_recent_order_cancellations = lambda _order: None
    bot.log_order_action = lambda *args, **kwargs: None
    bot._log_order_action_summary = lambda *args, **kwargs: None
    bot.execute_cancellations = fake_execute_cancellations
    bot.did_cancel_order = lambda executed, _order: executed.get("status") == "success"
    bot.remove_order = lambda *args, **kwargs: None
    bot._monitor_order_payload = lambda *args, **kwargs: {}
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._request_authoritative_confirmation = lambda _surfaces: None

    with caplog.at_level(logging.INFO):
        res = await Passivbot.execute_cancellations_parent(bot, [order])

    assert len(res) == 1
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert [
        event.event_type
        for event in sink.events
        if event.event_type == EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL
    ] == [EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL]
    legacy_messages = [
        record.message
        for record in caplog.records
        if "ambiguous cancel terminal state; forcing full account confirmation"
        in record.message
    ]
    assert legacy_messages == [
        "[order] ambiguous cancel terminal state; forcing full account confirmation "
        "before next cycle | symbols=BTC"
    ]
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_positions_signature_ignores_margin_used_and_margin_mode_noise():
    bot = _unit_bot()
    positions_a = [
        {
            "symbol": "BTC/USDT:USDT",
            "position_side": "long",
            "size": 0.1,
            "price": 100000.0,
            "margin_mode": "cross",
            "margin_used": 50.0,
        }
    ]
    positions_b = [
        {
            "symbol": "BTC/USDT:USDT",
            "position_side": "long",
            "size": 0.1,
            "price": 100000.0,
            "margin_mode": "isolated",
            "margin_used": 55.0,
        }
    ]

    assert bot._positions_signature(positions_a) == bot._positions_signature(
        positions_b
    )


def test_authoritative_barrier_does_not_block_on_balance_only_change():
    bot = _unit_bot()

    bot._begin_authoritative_refresh_epoch()
    for surface, sig in (
        ("balance", ("b", 1)),
        ("positions", ("p", 1)),
        ("open_orders", ("o", 1)),
        ("fills", ("f", 1)),
    ):
        bot._record_authoritative_surface(surface, sig)
    bot._authoritative_execution_barrier_state()

    bot._begin_authoritative_refresh_epoch()
    bot._record_authoritative_surface("balance", ("b", 2))
    bot._record_authoritative_surface("positions", ("p", 1))
    bot._record_authoritative_surface("open_orders", ("o", 1))
    bot._record_authoritative_surface("fills", ("f", 1))
    blocked, details = bot._authoritative_execution_barrier_state()

    assert blocked is False
    assert details["changed"] == []


@pytest.mark.asyncio
async def test_refresh_market_state_updates_trailing_after_candles():
    bot = _unit_bot()
    bot.stop_signal_received = False
    events = []

    async def fake_update_ohlcvs_1m_for_actives():
        events.append("candles")
        return True

    async def fake_update_trailing_data():
        events.append("trailing")

    bot.update_ohlcvs_1m_for_actives = fake_update_ohlcvs_1m_for_actives
    bot.update_trailing_data = fake_update_trailing_data

    assert await bot.refresh_market_state_if_needed() is True
    assert events == ["candles", "trailing"]


@pytest.mark.asyncio
async def test_exchange_time_sync_recovery_refreshes_ccxt_clients(caplog):
    bot = _unit_bot()
    bot.exchange = "binance"
    bot.user = "binance_01"
    bot.bot_id = "bot_1"
    sink = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot.cca = SimpleNamespace(
        options={"timeDifference": 10},
        load_time_difference=AsyncMock(
            side_effect=lambda: bot.cca.options.__setitem__("timeDifference", 25)
        ),
    )
    bot.ccp = SimpleNamespace(
        options={"timeDifference": -5},
        load_time_difference=AsyncMock(
            side_effect=lambda: bot.ccp.options.__setitem__("timeDifference", 30)
        ),
    )

    raw_error = (
        'binanceusdm {"code":-1021,"msg":"Timestamp for this request is outside of '
        'the recvWindow.","apiKey":"supersecret"}'
    )
    exc = RuntimeError(raw_error)
    with caplog.at_level(logging.WARNING):
        recovered = await bot._maybe_recover_exchange_time_sync(exc, source="test")

    assert recovered is True
    bot.cca.load_time_difference.assert_awaited_once()
    bot.ccp.load_time_difference.assert_awaited_once()
    assert bot.cca.options["timeDifference"] == 25
    assert bot.ccp.options["timeDifference"] == 30
    warnings = [
        record.message for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert warnings == [
        "[time] clock offset | action=offset_refreshed source=test status=succeeded "
        "recovered=true synced=2[cca:10->25,+1] failed=0[-] error_type=RuntimeError"
    ]
    assert raw_error not in warnings[0]
    assert "supersecret" not in warnings[0]
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(sink.events) == 1
    event = sink.events[0]
    assert event.event_type == EventTypes.EXCHANGE_TIME_SYNC
    assert event.component == "exchange.time_sync"
    assert event.tags == (EventTags.EXCHANGE, EventTags.TIME_SYNC)
    assert event.status == "succeeded"
    assert event.reason_code == ReasonCodes.EXCHANGE_TIME_SYNC
    assert event.data["source"] == "test"
    assert event.data["error_type"] == "RuntimeError"
    assert event.data["hook_available"] is True
    assert event.data["recovered"] is True
    assert event.data["synced_clients"] == ["cca:10->25", "ccp:-5->30"]
    assert event.data["failed_clients"] == []
    assert "error" not in event.data
    assert raw_error not in str(event.data)
    assert "supersecret" not in str(event.data)
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_exchange_time_sync_detection_traverses_cause_without_rendering_wrapper():
    bot = _unit_bot()
    inner = RuntimeError("timestamp outside recvWindow code=-1021")
    try:
        raise RuntimeError("error_type=RuntimeError") from inner
    except RuntimeError as outer:
        assert bot._is_exchange_time_sync_error(outer) is True


def test_exchange_time_sync_detection_traverses_cause_and_context_branches():
    bot = _unit_bot()
    outer = RuntimeError("classification-only wrapper")
    outer.__cause__ = RuntimeError("unrelated explicit cause")
    outer.__context__ = RuntimeError("timestamp outside recvWindow code=-1021")

    assert bot._is_exchange_time_sync_error(outer) is True


def test_exchange_time_sync_detection_scans_late_marker():
    bot = _unit_bot()
    error = RuntimeError(("x" * 5000) + " timestamp outside recvWindow")

    assert bot._is_exchange_time_sync_error(error) is True


def test_exchange_time_sync_detection_preserves_class_name_marker():
    bot = _unit_bot()

    class WrappedInvalidNonceFailure(RuntimeError):
        pass

    assert bot._is_exchange_time_sync_error(WrappedInvalidNonceFailure("opaque"))


def test_exchange_time_sync_detection_rejects_forged_class_name_descriptor():
    bot = _unit_bot()

    class ForgedNameMeta(type):
        @property
        def __name__(cls):
            return "InvalidNonceForged"

    class UnrelatedFailure(RuntimeError, metaclass=ForgedNameMeta):
        pass

    assert not bot._is_exchange_time_sync_error(UnrelatedFailure("opaque"))


def test_exchange_time_sync_detection_normalizes_stored_name_subclass():
    bot = _unit_bot()

    class HostileName(str):
        def lower(self):
            raise KeyboardInterrupt("api_key=hostile-name-subclass")

    class WrappedFailure(RuntimeError):
        pass

    WrappedFailure.__name__ = HostileName("WrappedInvalidNonceFailure")

    assert bot._is_exchange_time_sync_error(WrappedFailure("opaque"))


def test_exchange_time_sync_detection_contains_hostile_exception_text():
    bot = _unit_bot()
    secret = "api_key=time-sync-hostile-string"

    class HostileError(RuntimeError):
        def __str__(self):
            raise KeyboardInterrupt(secret)

    error = HostileError()

    assert bot._is_exchange_time_sync_error(error) is False


@pytest.mark.asyncio
async def test_exchange_time_sync_no_hook_emits_unavailable_event(caplog):
    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot.user = "kucoin_01"
    bot.bot_id = "bot_1"
    sink = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot.cca = SimpleNamespace(options={})
    bot.ccp = None

    exc = RuntimeError("Invalid nonce apiKey=supersecret")
    with caplog.at_level(logging.WARNING):
        recovered = await bot._maybe_recover_exchange_time_sync(
            exc, source="fetch_balance"
        )

    assert recovered is False
    warnings = [
        record.message for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert warnings == [
        "[time] clock offset | action=no_hook source=fetch_balance status=skipped "
        "recovered=false synced=0[-] failed=0[-] error_type=RuntimeError"
    ]
    assert "supersecret" not in warnings[0]
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(sink.events) == 1
    event = sink.events[0]
    assert event.event_type == EventTypes.EXCHANGE_TIME_SYNC
    assert event.status == "skipped"
    assert event.reason_code == ReasonCodes.EXCHANGE_TIME_SYNC_UNAVAILABLE
    assert event.data["source"] == "fetch_balance"
    assert event.data["hook_available"] is False
    assert event.data["recovered"] is False
    assert event.data["synced_count"] == 0
    assert event.data["failed_count"] == 0
    assert event.data["error_type"] == "RuntimeError"
    assert "error" not in event.data
    assert "supersecret" not in str(event.data)
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_exchange_time_sync_redacts_forged_original_exception_type(caplog):
    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot.user = "kucoin_01"
    bot.bot_id = "bot_1"
    sink = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot.cca = SimpleNamespace(options={})
    bot.ccp = None
    secret = "sk_live_7E4v93kR2mN6pQ8t"
    forged_error = type(secret, (RuntimeError,), {"__module__": "ccxt"})

    with caplog.at_level(logging.WARNING):
        recovered = await bot._maybe_recover_exchange_time_sync(
            forged_error("timestamp outside recvWindow"), source="fetch_balance"
        )

    assert recovered is False
    assert secret not in caplog.text
    assert "error_type=RuntimeError" in caplog.text
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert sink.events[0].data["error_type"] == "RuntimeError"
    assert secret not in str(sink.events[0].data)
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_exchange_time_sync_contains_hostile_hook_type_metadata(caplog):
    secret = "api_key=hostile-hook-type"

    class HostileMeta(type):
        def __getattribute__(cls, name):
            if name == "__name__":
                raise KeyboardInterrupt(secret)
            return super().__getattribute__(name)

    class HostileHookError(RuntimeError, metaclass=HostileMeta):
        pass

    bot = _unit_bot()
    bot.exchange = "binance"
    bot.user = "binance_01"
    bot.bot_id = "bot_1"
    sink = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot.cca = SimpleNamespace(
        options={},
        load_time_difference=AsyncMock(side_effect=HostileHookError()),
    )
    bot.ccp = None

    with caplog.at_level(logging.WARNING):
        recovered = await bot._maybe_recover_exchange_time_sync(
            RuntimeError("timestamp outside recvWindow"), source="fetch_balance"
        )

    assert recovered is False
    assert secret not in caplog.text
    assert "failed=1[cca:Runti...]" in caplog.text
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert sink.events[0].data["failed_clients"] == ["cca:RuntimeError"]
    assert secret not in str(sink.events[0].data)
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_exchange_time_sync_warning_stays_within_full_console_line_budget():
    error_type = type("TimeSync" + ("Error" * 100), (RuntimeError,), {})
    raw_error = "timestamp failure apiKey=supersecret " + ("x" * 500)
    message = Passivbot._format_exchange_time_sync_warning(
        source="refresh_" + ("source" * 100),
        error=error_type(raw_error),
        synced_clients=["cca:" + ("1" * 100) + "->" + ("2" * 100)],
        failed_clients=["ccp:" + ("RequestTimeout" * 100)],
        hook_available=True,
    )
    record = logging.LogRecord(
        "test", logging.WARNING, __file__, 0, "%s", (message,), None
    )
    record.created = 0.0
    record.log_prefix = "hyperliquid"
    formatter = logging.Formatter(DEFAULT_FORMAT_WITH_PREFIX, datefmt=DEFAULT_DATEFMT)
    formatter.converter = time.gmtime
    rendered = formatter.format(record)

    assert raw_error not in message
    assert "supersecret" not in message
    assert "\n" not in message
    assert "\r" not in message
    assert "\t" not in message
    assert len(message) <= Passivbot.EXCHANGE_TIME_SYNC_CONSOLE_MESSAGE_MAX_LEN
    assert Passivbot.EXCHANGE_TIME_SYNC_CONSOLE_MESSAGE_MAX_LEN == 240 - (
        len(rendered) - len(message)
    )
    assert len(rendered) <= 240


@pytest.mark.asyncio
@pytest.mark.parametrize("exchange_failure", [False, True])
async def test_execution_loop_error_normal_info_persists_bounded_traceback_detail(
    caplog, monkeypatch, exchange_failure
):
    bot = _unit_bot()
    bot.stop_signal_received = False
    bot._health_errors = 0
    bot.error_counts = []
    bot._maybe_recover_exchange_time_sync = AsyncMock(return_value=False)
    monitor_events = []
    bot._monitor_record_event = lambda *args, **kwargs: monitor_events.append(
        (args, kwargs)
    )
    bot.restart_bot = AsyncMock()

    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    raw_error = "raw-message https://example.invalid/private?api_key=SECRET"

    if exchange_failure:
        from ccxt.base.errors import ExchangeError

        error = ExchangeError('exchange {"code":"40017","msg":"' + raw_error + '"}')
    else:
        error = RuntimeError(raw_error)
    try:
        raise error
    except Exception as exc:
        with caplog.at_level(logging.INFO):
            assert (
                await bot._handle_execution_loop_failure(
                    exc, allow_time_sync_recovery=False
                )
                is True
            )

    assert bot._health_errors == 1
    assert len(bot.error_counts) == 1
    bot.restart_bot.assert_not_awaited()
    assert [event[0][0] for event in monitor_events] == [
        "error.bot",
        "error.bot.detail",
    ]
    summary = monitor_events[0][0][2]
    detail = monitor_events[1][0][2]
    assert summary["incident_id"] == detail["incident_id"]
    assert summary["code"] == detail["code"] == ("40017" if exchange_failure else "-")
    assert "SECRET" not in str(summary)
    assert detail["traceback"]["frame_count"] >= 1
    assert detail["traceback"]["includes_exception_text"] is False
    assert detail["traceback"]["includes_locals"] is False
    assert raw_error not in str(detail)
    assert "SECRET" not in str(detail)
    normal_messages = [
        record.message for record in caplog.records if record.levelno >= logging.INFO
    ]
    assert (
        "[health] error_budget count=1 limit=10 window=1h action=continue"
        in normal_messages
    )
    assert all(raw_error not in message for message in normal_messages)
    assert all("SECRET" not in message for message in normal_messages)


def test_bounded_traceback_detail_retains_exception_chain_without_values_or_locals():
    secret = "api_key=TOP-SECRET"

    def raise_cause():
        raise ValueError(secret)

    def raise_outer():
        try:
            raise_cause()
        except ValueError as cause:
            raise RuntimeError(secret) from cause

    try:
        raise_outer()
    except RuntimeError as exc:
        detail = passivbot_module._bounded_traceback_detail(exc)

    assert [item["relation"] for item in detail["exceptions"]] == [
        "raised",
        "cause",
    ]
    assert [item["error_type"] for item in detail["exceptions"]] == [
        "RuntimeError",
        "ValueError",
    ]
    assert detail["frame_count"] >= 3
    assert detail["includes_exception_text"] is False
    assert detail["includes_locals"] is False
    assert secret not in str(detail)
    assert "raise_outer" in str(detail)
    assert "raise_cause" in str(detail)


@pytest.mark.asyncio
async def test_hostile_traceback_projection_does_not_replace_execution_failure(
    monkeypatch,
):
    class HostileError(RuntimeError):
        def __getattribute__(self, name):
            if name in {"__traceback__", "__cause__", "__context__"}:
                raise KeyboardInterrupt("projection trap")
            return super().__getattribute__(name)

    bot = _unit_bot()
    bot.stop_signal_received = False
    bot._health_errors = 0
    bot.error_counts = []
    bot._maybe_recover_exchange_time_sync = AsyncMock(return_value=False)
    monitor_events = []
    bot._monitor_record_event = lambda *args, **kwargs: monitor_events.append(
        (args, kwargs)
    )
    bot.restart_bot = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    assert (
        await bot._handle_execution_loop_failure(
            HostileError("token=SECRET"), allow_time_sync_recovery=False
        )
        is True
    )

    assert bot._health_errors == 1
    assert len(bot.error_counts) == 1
    assert [event[0][0] for event in monitor_events] == [
        "error.bot",
        "error.bot.detail",
    ]
    detail = monitor_events[1][0][2]["traceback"]
    assert detail["unavailable_reason"] == "projection_failed"
    assert detail["truncated"] is True
    assert "SECRET" not in str(monitor_events)


def test_incident_fields_preserve_only_numeric_ccxt_error_metadata(caplog):
    from ccxt.base.errors import ExchangeError

    bot = _unit_bot()
    state = {}
    for code in ("40017", "40018"):
        error = ExchangeError(
            'exchange {"status":422,"code":"' + code + '","msg":"private-detail"}'
        )
        fields = bot._execution_loop_error_fields(error)
        assert (fields["status"], fields["code"]) == ("422", code)
        assert "private-detail" not in str(fields)
        passivbot_module._log_process_failure("failure", error, failure_state=state)
        assert f"status=422 code={code}" in caplog.text
    assert "private-detail" not in caplog.text

    error.status = 503
    error.code = -123
    fields = bot._execution_loop_error_fields(error)
    assert (fields["status"], fields["code"]) == ("503", "-123")


def test_incident_fields_ignore_untrusted_or_invalid_payloads():
    from ccxt.base.errors import ExchangeError

    bot = _unit_bot()
    for error in (
        RuntimeError('exchange {"code":"40017"}'),
        ExchangeError('exchange {"code":"40017?secret","status":"1234"}'),
        ExchangeError('exchange {"code":"40017","message":"' + "x" * 8192 + '"}'),
        ExchangeError('exchange {"code":'),
    ):
        fields = bot._execution_loop_error_fields(error)
        assert (fields["status"], fields["code"]) == ("-", "-")


def test_incident_payload_failure_preserves_direct_fields(monkeypatch):
    from ccxt.base.errors import ExchangeError

    def fail_projection(exc):
        raise RecursionError("private-detail")

    monkeypatch.setattr(passivbot_module, "bounded_exchange_error_context", fail_projection)
    error = ExchangeError()
    error.status = 503
    fields = _unit_bot()._execution_loop_error_fields(error)
    assert (fields["status"], fields["code"]) == ("503", "-")
    assert "private-detail" not in str(fields)


def test_execution_loop_error_fields_are_bounded_and_classify_unknown_endpoint():
    bot = _unit_bot()

    class FakeExchangeError(RuntimeError):
        pass

    exc = FakeExchangeError(
        "GET https://example.invalid/" + "x" * 80 + "?api_key=SECRET"
    )
    exc.status = "500?api_key=SECRET"
    exc.code = "500000?signature=SIG"
    exc.info = {"status": "429", "retCode": "10006"}

    fields = bot._execution_loop_error_fields(exc)

    assert fields == {
        "error_type": "RuntimeError",
        "status": "429",
        "code": "10006",
        "endpoint": "unknown",
        "stage": "unknown",
        "origin": "unknown",
    }
    assert "SECRET" not in str(fields)
    assert "SIG" not in str(fields)
    assert "example.invalid" not in str(fields)


def test_execution_loop_error_fields_reject_credential_shaped_endpoint():
    bot = _unit_bot()
    secret = "sk_live_7E4v93kR2mN6pQ8t"

    fields = bot._execution_loop_error_fields(
        RuntimeError(f"GET https://example.invalid/{secret}")
    )

    assert fields["endpoint"] == "unknown"
    assert secret not in str(fields)


def test_execution_loop_error_fields_include_bounded_stage_and_origin():
    bot = _unit_bot()
    bot._log_silence_watchdog_stage = "refresh_authoritative_state"

    def fail_in_test():
        raise RuntimeError("api_key=must-not-be-projected")

    try:
        fail_in_test()
    except RuntimeError as exc:
        fields = bot._execution_loop_error_fields(exc)

    assert fields["stage"] == "refresh_authoritative_state"
    assert fields["origin"].startswith("test_passivbot_balance_split.py:fail_in_test:")
    assert "must-not-be-projected" not in str(fields)


def test_execution_loop_error_fields_contain_hostile_exception_metadata():
    bot = _unit_bot()
    secret = "api_key=hostile-execution-metadata"

    class HostileError(RuntimeError):
        @property
        def status(self):
            raise KeyboardInterrupt(secret)

        @property
        def code(self):
            raise SystemExit(secret)

        @property
        def info(self):
            raise GeneratorExit(secret)

        def __str__(self):
            raise KeyboardInterrupt(secret)

    error = HostileError()

    assert bot._execution_loop_error_fields(error) == {
        "error_type": "RuntimeError",
        "status": "-",
        "code": "-",
        "endpoint": "unknown",
        "stage": "unknown",
        "origin": "unknown",
    }


def test_process_failure_log_omits_exception_value_and_traceback(caplog):
    secret = "api_key=process-boundary-secret"
    opaque_error = type("sk_live_7E4v93kR2mN6pQ8t", (RuntimeError,), {})
    error = opaque_error(secret)
    error.status = "503"
    error.code = "sk_live_7E4v93kR2mN6pQ8t"

    with caplog.at_level(logging.ERROR):
        passivbot_module._log_process_failure("passivbot error", error)

    assert "passivbot error | error_type=RuntimeError status=503 code=-" in caplog.text
    assert secret not in caplog.text
    assert "sk_live_7E4v93kR2mN6pQ8t" not in caplog.text
    assert "Traceback" not in caplog.text


def test_execution_loop_error_burst_summarizes_repeated_endpoints(caplog, monkeypatch):
    bot = _unit_bot()
    now = {"value": 1_000_000}
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now["value"])

    fields = {
        "error_type": "RequestTimeout",
        "status": "-",
        "code": "-",
        "endpoint": "account-overview",
    }

    with caplog.at_level(logging.WARNING):
        bot._log_execution_loop_error_burst(fields)
        bot._log_execution_loop_error_burst(fields)
        bot._log_execution_loop_error_burst(fields)

    messages = [record.message for record in caplog.records]
    assert len(messages) == 1
    assert "[health] execution loop error burst" in messages[0]
    assert "count=3" in messages[0]
    assert "top=account-overview:3" in messages[0]
    assert "action=restart_backoff_continues" in messages[0]


def test_execution_loop_error_burst_structured_console_owns_warning(
    caplog, monkeypatch
):
    sink = ListEventSink()
    console_sink = ListEventSink()
    bot = _unit_bot()
    bot.exchange = "kucoin"
    bot.user = "kucoin_01"
    bot.bot_id = "bot_1"
    bot.live_event_console_enabled = True
    bot._live_event_current_cycle_id = "cy_error"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
        console_sink=console_sink,
    )
    now = {"value": 1_000_000}
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now["value"])

    fields = {
        "error_type": "RequestTimeout",
        "status": "-",
        "code": "-",
        "endpoint": "account-overview",
        "error": (
            "kucoinfutures GET https://api-futures.kucoin.com/api/v1/"
            "account-overview?api_key=SECRET&signature=SIG"
        ),
    }

    with caplog.at_level(logging.WARNING):
        bot._log_execution_loop_error_burst(fields)
        bot._log_execution_loop_error_burst(fields)
        bot._log_execution_loop_error_burst(fields)

    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert not [
        record
        for record in caplog.records
        if "[health] execution loop error burst" in record.message
    ]
    events = sink.events
    assert len(events) == 1
    event = events[0]
    assert event.event_type == EventTypes.HEALTH_SUMMARY
    assert event.level == "warning"
    assert event.component == "execution_loop"
    assert event.tags == (
        EventTags.HEALTH,
        EventTags.EXECUTION,
        EventTags.SUMMARY,
    )
    assert event.cycle_id == "cy_error"
    assert event.status == "degraded"
    assert event.reason_code == ReasonCodes.EXECUTION_LOOP_ERROR_BURST
    assert event.data["count"] == 3
    assert event.data["window_s"] == 1
    assert event.data["top_endpoints"] == [{"endpoint": "account-overview", "count": 3}]
    assert event.data["latest_error_type"] == "RequestTimeout"
    assert event.data["latest_status"] == "-"
    assert event.data["latest_code"] == "-"
    assert event.data["latest_endpoint"] == "account-overview"
    assert "latest_error" not in event.data
    assert "SECRET" not in str(event.data)
    assert "SIG" not in str(event.data)
    assert "api-futures.kucoin.com" not in str(event.data)
    assert console_sink.events == [event]
    assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.parametrize(
    ("console_enabled", "has_pipeline"),
    [
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_execution_loop_error_burst_uses_legacy_fallback_without_structured_console(
    caplog, monkeypatch, console_enabled, has_pipeline
):
    bot = _unit_bot()
    bot.live_event_console_enabled = console_enabled
    structured_sink = ListEventSink()
    if has_pipeline:
        bot._live_event_pipeline = LiveEventPipeline(
            structured_sinks=[structured_sink],
            monitor_sinks=[],
            console_sink=None,
        )
    now = {"value": 1_000_000}
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now["value"])
    fields = {
        "error_type": "RequestTimeout",
        "status": "-",
        "code": "-",
        "endpoint": "account-overview",
    }

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            bot._log_execution_loop_error_burst(fields)

    messages = [record.message for record in caplog.records]
    assert len(messages) == 1
    assert "[health] execution loop error burst" in messages[0]
    if has_pipeline:
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert [event.reason_code for event in structured_sink.events] == [
            ReasonCodes.EXECUTION_LOOP_ERROR_BURST
        ]
        assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.parametrize("emitter_state", ["missing", "noncallable"])
def test_execution_loop_error_burst_uses_legacy_fallback_when_emitter_unavailable(
    caplog, monkeypatch, emitter_state
):
    bot = _unit_bot()
    bot.live_event_console_enabled = True
    if emitter_state == "missing":
        monkeypatch.delattr(Passivbot, "_emit_execution_loop_error_burst_event")
    else:
        bot._emit_execution_loop_error_burst_event = object()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[],
        monitor_sinks=[],
        console_sink=ListEventSink(),
    )
    now = {"value": 1_000_000}
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now["value"])
    fields = {
        "error_type": "RequestTimeout",
        "status": "-",
        "code": "-",
        "endpoint": "account-overview",
    }

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            bot._log_execution_loop_error_burst(fields)

    messages = [record.message for record in caplog.records]
    assert len(messages) == 1
    assert "[health] execution loop error burst" in messages[0]
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_execution_loop_error_burst_keeps_structured_console_owner_when_queue_is_full(
    caplog, monkeypatch
):
    console_sink = ListEventSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[ListEventSink()],
        monitor_sinks=[],
        console_sink=console_sink,
        queue_maxsize=1,
        start=False,
    )
    pipeline.emit(LiveEvent(EventTypes.CYCLE_STARTED))
    bot = _unit_bot()
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = pipeline
    now = {"value": 1_000_000}
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now["value"])
    fields = {
        "error_type": "RequestTimeout",
        "status": "-",
        "code": "-",
        "endpoint": "account-overview",
    }

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            bot._log_execution_loop_error_burst(fields)

    assert not [
        record
        for record in caplog.records
        if "[health] execution loop error burst" in record.message
    ]
    assert [
        event.reason_code
        for event in console_sink.events
        if event.reason_code == ReasonCodes.EXECUTION_LOOP_ERROR_BURST
    ] == [ReasonCodes.EXECUTION_LOOP_ERROR_BURST]
    assert pipeline.health_snapshot()["event_dropped_total"] == 1
    pipeline._queue.get_nowait()
    pipeline._queue.task_done()
    assert pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
async def test_execution_loop_error_budget_keeps_count_and_restart_threshold(
    caplog, monkeypatch
):
    bot = _unit_bot()
    now = 1_000_000
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now)
    bot.error_counts = [now - 60 * 60 * 1000] + [now - 1] * 8
    bot.restart_bot = AsyncMock()

    with caplog.at_level(logging.INFO):
        await bot.restart_bot_on_too_many_errors()
        with pytest.raises(Exception, match="too many errors"):
            await bot.restart_bot_on_too_many_errors()

    assert len(bot.error_counts) == 10
    bot.restart_bot.assert_awaited_once()
    messages = [record.message for record in caplog.records]
    assert messages == [
        "[health] error_budget count=9 limit=10 window=1h action=continue",
        "[health] error_budget count=10 limit=10 window=1h action=restart_at_limit",
    ]


def test_staged_refresh_timing_summary_aggregates_routine_fast_refreshes(
    caplog, monkeypatch
):
    bot = _unit_bot()
    now = {"value": 1_000_000}
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now["value"])
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot)

    with caplog.at_level(logging.DEBUG):
        for i in range(60):
            bot._log_staged_refresh_timings(
                {"open_orders"},
                {"open_orders": 100 + i},
                100 + i,
            )

    messages = [
        record.message
        for record in caplog.records
        if "timing summary" in record.message
    ]
    assert len(messages) == 1
    assert "[state] staged refresh timing summary" in messages[0]
    assert "plan=open_orders" in messages[0]
    assert "count=60" in messages[0]
    assert "open_orders=100/130/159ms" in messages[0]


def test_staged_refresh_timing_summary_emits_structured_event(monkeypatch):
    sink = ListEventSink()
    bot = _unit_bot()
    now = {"value": 1_000_000}
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now["value"])
    bot._live_event_current_cycle_id = "cy_refresh_summary"
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink], monitor_sinks=[]
    )
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot)

    for i in range(60):
        bot._log_staged_refresh_timings(
            {"open_orders"},
            {"open_orders": 100 + i},
            100 + i,
        )

    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    event = sink.events[0]
    assert event.event_type == EventTypes.STATE_REFRESH_TIMING
    assert event.level == "info"
    assert event.component == "state.refresh"
    assert event.tags == ("state", "refresh", "account", "summary")
    assert event.cycle_id == "cy_refresh_summary"
    assert event.status == "succeeded"
    assert event.reason_code == ReasonCodes.STAGED_REFRESH_TIMING
    assert event.data["summary"] is True
    assert event.data["plan"] == ["open_orders"]
    assert event.data["count"] == 60
    assert event.data["wall_ms"] == {"count": 60, "min": 100, "mean": 130, "max": 159}
    assert event.data["surface_sum_ms"] == {
        "count": 60,
        "min": 100,
        "mean": 130,
        "max": 159,
    }
    assert event.data["surface_max_ms"] == {
        "count": 60,
        "min": 100,
        "mean": 130,
        "max": 159,
    }
    assert event.data["residual_ms"] == {"count": 60, "min": 0, "mean": 0, "max": 0}
    assert event.data["surfaces_ms"] == {
        "open_orders": {"count": 60, "min": 100, "mean": 130, "max": 159}
    }
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_staged_refresh_timing_threshold_uses_structured_console_owner(
    caplog, monkeypatch
):
    structured_sink = ListEventSink()
    console_sink = ListEventSink()
    text_sink = ListEventSink()
    bot = _unit_bot()
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured_sink],
        monitor_sinks=[],
        console_sink=console_sink,
        text_sink=text_sink,
    )
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot)
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 1_000_000)

    with caplog.at_level(logging.DEBUG):
        bot._log_staged_refresh_timings(
            {"balance", "fills", "open_orders", "positions"},
            {"balance": 2500, "fills": 4000, "open_orders": 2000, "positions": 3000},
            9999,
        )
        bot._log_staged_refresh_timings(
            {"balance", "fills", "open_orders", "positions"},
            {"balance": 2500, "fills": 4000, "open_orders": 2000, "positions": 3000},
            10_000,
        )

    legacy_records = [
        record
        for record in caplog.records
        if "[state] staged refresh timings" in record.message
    ]
    assert [(record.levelno, record.message) for record in legacy_records] == [
        (
            logging.DEBUG,
            "[state] staged refresh timings | plan=balance,fills,open_orders,positions | "
            "wall=9999ms | surface_sum=11500ms | surface_max=4000ms | parallel=yes | "
            "balance=2500ms fills=4000ms open_orders=2000ms positions=3000ms "
            "residual=5999ms residual_hint=scheduler_or_lock_wait",
        )
    ]
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(structured_sink.events) == 1
    event = structured_sink.events[0]
    assert event.data["wall_ms"] == 10_000
    assert event.data["timings_ms"] == {
        "balance": 2500,
        "fills": 4000,
        "open_orders": 2000,
        "positions": 3000,
    }
    assert console_sink.events == [event]
    assert text_sink.events == [event]
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_staged_refresh_timing_uses_exact_legacy_fallback_without_console(
    caplog, monkeypatch
):
    structured_sink = ListEventSink()
    bot = _unit_bot()
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured_sink],
        monitor_sinks=[],
        console_sink=None,
    )
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot)
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 1_000_000)

    with caplog.at_level(logging.INFO):
        bot._log_staged_refresh_timings(
            {"balance", "fills", "open_orders", "positions"},
            {"balance": 2500, "fills": 4000, "open_orders": 2000, "positions": 3000},
            10_000,
        )

    assert [record.message for record in caplog.records] == [
        "[state] staged refresh timings | plan=balance,fills,open_orders,positions | "
        "wall=10000ms | surface_sum=11500ms | surface_max=4000ms | parallel=yes | "
        "balance=2500ms fills=4000ms open_orders=2000ms positions=3000ms "
        "residual=6000ms residual_hint=scheduler_or_lock_wait"
    ]
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert structured_sink.events[0].data["wall_ms"] == 10_000
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_staged_refresh_timing_summary_uses_structured_console_owner(
    caplog, monkeypatch
):
    structured_sink = ListEventSink()
    console_sink = ListEventSink()
    bot = _unit_bot()
    bot.live_event_console_enabled = True
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[structured_sink],
        monitor_sinks=[],
        console_sink=console_sink,
    )
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot)
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 1_000_000)

    with caplog.at_level(logging.INFO):
        for i in range(60):
            bot._log_staged_refresh_timings(
                {"open_orders"},
                {"open_orders": 100 + i},
                100 + i,
            )

    assert not [
        record
        for record in caplog.records
        if "[state] staged refresh timing summary" in record.message
    ]
    assert bot._live_event_pipeline.flush(timeout=2.0) is True
    assert len(structured_sink.events) == 1
    event = structured_sink.events[0]
    assert event.data["summary"] is True
    assert console_sink.events == [event]
    assert bot._live_event_pipeline.close(timeout=2.0) is True


def test_staged_refresh_timing_summary_includes_debug_moderate_refreshes(
    caplog, monkeypatch
):
    bot = _unit_bot()
    now = {"value": 2_000_000}
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now["value"])
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot)

    with caplog.at_level(logging.DEBUG):
        for _ in range(60):
            bot._log_staged_refresh_timings(
                {"balance", "fills", "open_orders", "positions"},
                {
                    "balance": 300,
                    "fills": 400,
                    "open_orders": 500,
                    "positions": 600,
                },
                1_500,
            )

    messages = [
        record.message
        for record in caplog.records
        if "timing summary" in record.message
    ]
    assert len(messages) == 1
    assert "[state] staged refresh timing summary" in messages[0]
    assert "plan=balance,fills,open_orders,positions" in messages[0]
    assert "count=60" in messages[0]
    assert "wall=1500/1500/1500ms" in messages[0]


@pytest.mark.asyncio
async def test_refresh_authoritative_state_staged_uses_open_orders_only_confirmation_plan():
    bot = _unit_bot()
    bot.config = _unit_config({"live": {}})
    bot.exchange = "fake"
    bot.stop_signal_received = False
    bot.balance_override = None
    bot._balance_override_logged = False
    bot.previous_hysteresis_balance = None
    bot.balance_hysteresis_snap_fraction = 0.02
    bot.balance_raw = 0.0
    bot.balance = 0.0
    bot._exchange_reported_balance_raw = 0.0
    bot.fetched_positions = []
    bot.positions = {}
    bot.open_orders = {}
    bot.fetched_open_orders = []
    bot.active_symbols = []
    bot.state_change_detected_by_symbol = set()
    bot.execution_scheduled = False
    _set_authoritative_epoch_state(bot, epoch=1)
    bot._authoritative_pending_confirmations = {"open_orders": 2}
    bot.recent_order_cancellations = []
    bot.recent_order_executions = [
        {
            "id": "1",
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "position_side": "long",
            "qty": 0.01,
            "price": 99000.0,
            "execution_timestamp": 10**15,
        }
    ]
    bot.fetch_balance = AsyncMock(
        side_effect=AssertionError("balance fetch should not run")
    )
    bot.fetch_positions = AsyncMock(
        side_effect=AssertionError("positions fetch should not run")
    )
    bot.update_pnls = AsyncMock(
        side_effect=AssertionError("fills refresh should not run")
    )
    bot.fetch_open_orders = AsyncMock(
        return_value=[
            {
                "id": "1",
                "symbol": "BTC/USDT:USDT",
                "side": "buy",
                "position_side": "long",
                "qty": 0.01,
                "amount": 0.01,
                "filled": 0.0,
                "remaining": 0.01,
                "price": 99000.0,
                "timestamp": 1,
                "reduce_only": False,
            }
        ]
    )
    bot.handle_balance_update = AsyncMock()
    bot.order_was_recently_cancelled = lambda order: 0.0
    bot.log_order_action = lambda *args, **kwargs: None
    bot._reconcile_balance_after_open_orders_refresh = lambda: False

    # The public refresh owner starts the cohort epoch before the staged helper.
    bot._begin_authoritative_refresh_epoch()
    result = await bot._refresh_authoritative_state_staged()
    blocked, details = bot._authoritative_execution_barrier_state()

    assert result is True
    bot.fetch_open_orders.assert_awaited_once()
    assert bot.fetch_balance.await_count == 0
    assert bot.fetch_positions.await_count == 0
    assert bot.update_pnls.await_count == 0
    assert blocked is False, details
    assert details["missing"] == []


@pytest.mark.asyncio
async def test_staged_account_refresh_request_counts_steady_state_defers_recent_fills(
    monkeypatch,
):
    bot, counts = _counted_staged_account_refresh_bot()
    bot.freshness_ledger.stamp("fills", (), now_ms=120_010, epoch=0)
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 120_500)

    bot._begin_authoritative_refresh_epoch()
    result = await bot._refresh_authoritative_state_staged()

    assert result is True
    assert counts == {
        "fetch_balance": 1,
        "fetch_positions": 1,
        "fetch_open_orders": 1,
        "update_pnls": 0,
    }
    assert bot._authoritative_refresh_plan_surfaces == {
        "balance",
        "positions",
        "open_orders",
    }
    assert bot._authoritative_pending_confirmations == {}


@pytest.mark.asyncio
async def test_staged_account_refresh_prefetches_due_routine_fills_without_blocking(
    monkeypatch,
):
    bot, counts = _counted_staged_account_refresh_bot()
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_update_pnls(**_kwargs):
        counts["update_pnls"] += 1
        started.set()
        await release.wait()
        bot._record_authoritative_surface("fills", ())
        return True

    bot.update_pnls = slow_update_pnls
    bot.freshness_ledger.stamp("fills", (), now_ms=1_000, epoch=1)
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 61_500)

    result = await bot._refresh_authoritative_state_staged()
    await asyncio.wait_for(started.wait(), timeout=1.0)

    assert result is True
    assert bot._authoritative_refresh_plan_surfaces == {
        "balance",
        "positions",
        "open_orders",
    }
    assert counts["fetch_balance"] == 1
    assert counts["fetch_positions"] == 1
    assert counts["fetch_open_orders"] == 1
    assert counts["update_pnls"] == 1
    fill_task = bot.maintainers["routine_fill_refresh"]
    assert fill_task.done() is False

    release.set()
    await asyncio.wait_for(fill_task, timeout=1.0)


@pytest.mark.asyncio
async def test_staged_account_refresh_blocks_on_due_fills_when_prefetch_is_too_stale(
    monkeypatch,
):
    bot, counts = _counted_staged_account_refresh_bot()
    bot.freshness_ledger.stamp("fills", (), now_ms=1_000, epoch=1)
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 4 * 60_000 + 1_000)

    result = await bot._refresh_authoritative_state_staged()

    assert result is True
    assert bot._authoritative_refresh_plan_surfaces == ACCOUNT_SURFACES
    assert counts == {
        "fetch_balance": 1,
        "fetch_positions": 1,
        "fetch_open_orders": 1,
        "update_pnls": 1,
    }
    assert "routine_fill_refresh" not in getattr(bot, "maintainers", {})


@pytest.mark.asyncio
async def test_staged_account_refresh_request_counts_open_orders_only_confirmation():
    bot, counts = _counted_staged_account_refresh_bot(
        pending_confirmations={"open_orders": 1}
    )

    # The public refresh owner starts the cohort epoch before the staged helper.
    bot._begin_authoritative_refresh_epoch()
    result = await bot._refresh_authoritative_state_staged()
    blocked, details = bot._authoritative_execution_barrier_state()

    assert result is True
    assert counts == {
        "fetch_balance": 0,
        "fetch_positions": 0,
        "fetch_open_orders": 1,
        "update_pnls": 0,
    }
    assert bot._authoritative_refresh_plan_surfaces == {"open_orders"}
    assert blocked is False, details
    assert details["missing"] == []


@pytest.mark.asyncio
async def test_staged_account_refresh_request_counts_missing_self_order_escalates_next_cycle():
    stale_order = {
        "id": "stale-entry",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "position_side": "long",
        "qty": 0.01,
        "amount": 0.01,
        "price": 90_000.0,
        "timestamp": 1,
        "reduce_only": False,
    }
    bot, counts = _counted_staged_account_refresh_bot(
        open_orders=[],
        pending_confirmations={"open_orders": 1},
    )
    bot.open_orders = {"BTC/USDT:USDT": [dict(stale_order)]}
    bot.freshness_ledger.stamp(
        "open_orders",
        Passivbot._open_orders_signature(bot, [stale_order]),
        now_ms=2,
        epoch=0,
    )

    result = await bot._refresh_authoritative_state_staged()

    assert result is True
    assert counts == {
        "fetch_balance": 0,
        "fetch_positions": 0,
        "fetch_open_orders": 1,
        "update_pnls": 0,
    }
    assert set(bot._authoritative_pending_confirmations) == ACCOUNT_SURFACES

    result = await bot._refresh_authoritative_state_staged()

    assert result is True
    assert counts == {
        "fetch_balance": 1,
        "fetch_positions": 1,
        "fetch_open_orders": 2,
        "update_pnls": 1,
    }
    assert bot._authoritative_refresh_plan_surfaces == ACCOUNT_SURFACES


def _balance_composition_fixture(amount: str) -> dict:
    return normalize_okx_balance_composition(
        {"info": {"data": [{"details": [{"ccy": "USDT", "cashBal": amount}]}]}}
    )


@pytest.mark.asyncio
async def test_composition_only_balance_change_is_durable_but_does_not_schedule_execution():
    bot = _unit_bot()
    bot.balance_raw = 100.0
    bot.balance = 100.0
    bot._previous_balance_raw = 100.0
    bot._previous_balance_snapped = 100.0
    bot._balance_composition = _balance_composition_fixture("2")
    bot._balance_update_observation = (
        100.0, 100.0, balance_composition_signature(_balance_composition_fixture("1")),
    )
    bot.execution_scheduled = False
    bot.live_event_console_enabled = False
    bot._live_event_pipeline = None
    bot._monitor_record_event = MagicMock()
    bot._emit_balance_changed_event = MagicMock()
    bot._log_noncritical_market_snapshot_error = lambda *_args: False

    async def calc_upnl_sum():
        return 0.0

    bot.calc_upnl_sum = calc_upnl_sum

    await bot.handle_balance_update(source="REST")

    bot._emit_balance_changed_event.assert_called_once()
    assert bot._emit_balance_changed_event.call_args.kwargs["balance_composition"][
        "asset_balances"
    ][0]["amount"] == pytest.approx(2.0)
    assert bot.execution_scheduled is False

    await bot.handle_balance_update(source="REST")

    bot._emit_balance_changed_event.assert_called_once()


@pytest.mark.asyncio
async def test_legacy_balance_jitter_keeps_scheduling_without_publishing_or_valuing():
    bot = _unit_bot()
    bot._previous_balance_raw = bot._previous_balance_snapped = 100.0
    bot._monitor_record_event = MagicMock()
    bot._emit_balance_changed_event = MagicMock()
    bot.calc_upnl_sum = AsyncMock(return_value=4.0)
    for raw in (100.004, 100.008, 100.006):
        bot.execution_scheduled = False
        bot.balance_raw = bot.balance = raw
        await bot.handle_balance_update()
        assert bot.execution_scheduled is True
        assert bot._previous_balance_raw == raw
    bot._monitor_record_event.assert_not_called()
    bot._emit_balance_changed_event.assert_not_called()
    bot.calc_upnl_sum.assert_not_awaited()

    bot.balance_raw = bot.balance = 100.016
    await bot.handle_balance_update()
    bot.calc_upnl_sum.assert_awaited_once()
    bot._monitor_record_event.assert_called_once()
    bot._emit_balance_changed_event.assert_called_once()
    assert bot._emit_balance_changed_event.call_args.kwargs["previous_balance_raw"] == 100.0


def test_raw_only_balance_apply_replaces_stale_composition_with_unavailable():
    bot = _unit_bot()
    composition = _balance_composition_fixture("1")
    bot.quote = "USDT"
    bot.balance = 100.0
    bot.balance_raw = 100.0
    bot._exchange_reported_balance_raw = 100.0
    bot.balance_override = None
    bot._balance_override_logged = False
    bot.previous_hysteresis_balance = 100.0
    bot.balance_hysteresis_snap_fraction = 0.02
    bot._balance_composition = composition

    assert bot._apply_balance_snapshot(100.0) is True
    assert bot.balance == pytest.approx(100.0)
    assert bot.balance_raw == pytest.approx(100.0)
    assert bot._balance_composition["status"] == "unavailable"
    assert bot._balance_composition["reason"] == "raw_only_refresh"
    assert bot._balance_composition["asset_balances"] == []
    assert bot._balance_composition is not composition


@pytest.mark.parametrize(
    "progress",
    [
        {"filled": 0.25},
        {"filled": None, "remaining": 0.75},
        {"filled": 0.0, "remaining": 1.0},
    ],
)
@pytest.mark.parametrize(
    "venue, class_name",
    [
        ("ccxt_bot", "CCXTBot"),
        ("bybit", "BybitBot"),
        ("gateio", "GateIOBot"),
        ("okx", "OKXBot"),
        ("bitunix", "BitunixBot"),
        ("weex", "WeexBot"),
        ("binance", "BinanceBot"),
        ("kucoin", "KucoinBot"),
    ],
)
def test_shared_ccxt_partial_fill_self_echo_invalidates_account(
    monkeypatch, progress, venue, class_name
):
    from importlib import import_module

    bot_class = getattr(import_module(f"exchanges.{venue}"), class_name)
    bot = bot_class.__new__(bot_class)
    bot.execution_scheduled = False
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot, epoch=7)
    bot.state_change_detected_by_symbol = set()
    now_ms = 1_000_000
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now_ms)
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 1.0,
        "price": 100.0,
        "status": "open",
        "reduceOnly": False,
        "info": {
            "positionSide": "LONG",
            "posSide": "long",
            "positionIdx": 1,
            "reduceOnly": False,
        },
        **progress,
    }
    normalized = bot._normalize_order_update(order)
    bot.recent_order_executions = [{**normalized, "execution_timestamp": now_ms}]
    bot.handle_order_update([normalized])

    has_fill = progress.get("remaining") != 1.0
    assert getattr(bot, "_account_invalidation_generation", 0) == int(has_fill)
    assert bot.state_change_detected_by_symbol == (
        {order["symbol"]} if has_fill else set()
    )
    assert set(bot._authoritative_pending_confirmations) == (
        {"balance", "positions", "open_orders", "fills"} if has_fill else set()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "progress",
    [
        {"filled": 0.25},
        {"filled": 0.0, "remaining": 0.75},
        {"filled": 0.0, "remaining": 1.0},
    ],
)
async def test_hyperliquid_normal_partial_fill_self_echo_invalidates_account(
    monkeypatch, progress
):
    from types import SimpleNamespace
    from exchanges.hyperliquid import HyperliquidBot

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.execution_scheduled = False
    bot.stop_websocket = False
    bot._authoritative_pending_confirmations = {}
    _set_authoritative_epoch_state(bot, epoch=7)
    bot.state_change_detected_by_symbol = set()
    bot._hl_note_ws_symbols_for_dex_scope = lambda _orders: None
    now_ms = 1_000_000
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now_ms)
    order = {
        "symbol": "BTC/USDC:USDC",
        "side": "buy",
        "amount": 1.0,
        "price": 100.0,
        "status": "open",
        "reduceOnly": False,
        "info": {"reduceOnly": False},
        **progress,
    }
    bot.recent_order_executions = [
        {**order, "position_side": "long", "qty": 1.0, "execution_timestamp": now_ms}
    ]

    async def watch_orders():
        bot.stop_websocket = True
        return [order]

    bot.ccp = SimpleNamespace(watch_orders=watch_orders)
    await bot.watch_orders()

    assert order["position_side"] == "long"
    assert "_pb_order_semantics_source" not in order
    has_fill = progress.get("remaining") != 1.0
    assert getattr(bot, "_account_invalidation_generation", 0) == int(has_fill)
    assert set(bot._authoritative_pending_confirmations) == (
        {"balance", "positions", "open_orders", "fills"} if has_fill else set()
    )


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_missing_history_does_not_block_current_hsl_protection(mode):
    from test_hsl_runtime import bot as make_bot, run

    bot = make_bot(mode)
    bot._pnls_manager = None
    for _ in range(12):
        decisions, unavailable = run(bot)
        assert not unavailable
        assert decisions[0].action == "panic"
        assert "fill_capture_unknown" in decisions[0].reasons


@pytest.mark.parametrize(
    "failure", ["current_balance", "stale_balance", "stale_positions"]
)
def test_current_fact_outage_revokes_hsl_and_recovery_does_not_retain_panic(failure):
    from test_hsl_runtime import bot as make_bot, run, NOW, SYMBOL

    bot = make_bot()
    assert run(bot)[0][0].action == "panic"
    for _ in range(12):
        if failure == "current_balance":
            bot.get_raw_balance = lambda: float("nan")
        else:
            surface = failure.removeprefix("stale_")
            bot._ensure_freshness_ledger().surfaces[surface].updated_ms = NOW - 10001
        decisions, unavailable = run(bot)
        assert not decisions and unavailable
    bot.get_raw_balance = lambda: 1000.0
    for surface in ("balance", "positions"):
        bot._ensure_freshness_ledger().stamp(surface, now_ms=NOW)
    bot.positions[SYMBOL]["long"]["price"] = 80.0
    decisions, unavailable = run(bot)
    assert not unavailable
    assert decisions[0].action == "normal"


@pytest.mark.parametrize("balance", [0.0, -1.0])
def test_finite_nonpositive_balance_is_valid_direct_red_not_current_fact_outage(balance):
    from test_hsl_runtime import bot as make_bot, run

    bot = make_bot()
    bot.get_raw_balance = lambda: balance
    bot.config["bot"]["long"]["risk"]["hsl"].update(ema_span_minutes=1_000_000.0, drawdown_threshold_fraction=0.99)
    decisions, unavailable = run(bot)
    assert not unavailable
    assert decisions[0].action == "panic"
    payload = json.loads(decisions[0].payload)
    assert payload["decision"]["signal_raw_fraction"] == 1.0
    assert payload["decision"]["signal_ema_fraction"] == 1.0


@pytest.mark.asyncio
async def test_startup_waiting_for_ordinary_work_still_services_current_protection():
    from live.hsl_live import Owner

    release = asyncio.Event()
    bot = SimpleNamespace(stop_signal_received=False)
    instance = Owner(bot)
    instance.poll_inputs = MagicMock()
    instance.remember_position = MagicMock()
    instance.schedule_history = MagicMock()
    instance.schedule_sources = MagicMock()
    bot.refresh_protective_authoritative_state = AsyncMock(return_value=True)

    async def protect():
        assert not release.is_set()
        release.set()

    instance.protect = AsyncMock(side_effect=protect)

    async def preparation():
        await release.wait()
        return "prepared"

    assert (
        await asyncio.wait_for(instance.during_preparation(preparation()), timeout=2.0)
        == "prepared"
    )
    instance.protect.assert_awaited_once()
    bot.refresh_protective_authoritative_state.assert_awaited_once_with(
        require_balance=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["direct", "hsl_emergency"])
@pytest.mark.parametrize(
    "failure", ["fetched_value", "config_value", "runtime", "type", "overflow", "fatal"]
)
async def test_optional_fill_refresh_classifies_only_fetched_value_errors(
    source, failure
):
    from live.state_refresh import AuthoritativeSurfaceUnavailable
    from passivbot_exceptions import FatalBotException

    error = (
        FatalBotException("producer failure")
        if failure == "fatal"
        else (
            TypeError("programming error")
            if failure == "type"
            else (
                OverflowError("programming error")
                if failure == "overflow"
                else (
                    RuntimeError("unexpected failure")
                    if failure == "runtime"
                    else ValueError("malformed fetched fill")
                )
            )
        )
    )
    event = SimpleNamespace(
        timestamp=1_700_000_000_000, id="fill-1", source_ids=["fill-1"]
    )
    manager = SimpleNamespace(
        get_events=lambda: [event],
        get_history_scope=lambda: "all",
        refresh_latest=AsyncMock(side_effect=error),
    )
    bot = _unit_bot()
    bot.stop_signal_received = False
    bot._live_risk_uses_authoritative_pnl = lambda: True
    bot.config = _gate_history_config(
        {"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}}
    )
    if failure == "config_value":
        bot.config["bot"]["portfolio"]["risk"]["loss_realization"]["memory_ema_span_minutes"] = float("nan")
    bot._pnls_manager = _with_fill_coverage_api(manager)
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: 1_700_000_060_000
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_record_error = lambda *args, **kwargs: None
    bot._emit_fills_refresh_summary_event = lambda **kwargs: None
    bot._maybe_recover_exchange_time_sync = AsyncMock(return_value=False)
    bot._shutdown_requested = lambda: False
    bot.logging_level = 0
    bot._health_rate_limits = 0
    classified = failure == "fetched_value" and source == "hsl_emergency"
    with pytest.raises(
        AuthoritativeSurfaceUnavailable if classified else type(error)
    ) as caught:
        await bot.update_pnls(source=source)
    if classified:
        assert caught.value.__cause__ is error
    elif failure != "config_value":
        assert caught.value is error
    else:
        manager.refresh_latest.assert_not_awaited()
    assert bot._hsl_fill_tail_observation is None


@pytest.mark.asyncio
@pytest.mark.parametrize("result_kind", ["complete", "pending", "failed"])
async def test_fill_capture_interval_records_io_even_when_pnl_readiness_is_pending(
    monkeypatch, result_kind
):
    from test_hsl_inputs import event as make_event

    clock = [1_700_000_060_000]
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: clock[0])
    event = make_event(
        timestamp=clock[0] - 60_000,
        id="fill",
        source_ids=["fill"],
        pnl_status="pending" if result_kind == "pending" else "complete",
    )
    bot = _unit_bot()

    async def remote(**kwargs):
        assert bot._hsl_fill_capture_interval is None
        clock[0] += 75
        if result_kind == "failed":
            raise ValueError("synthetic invalid fill payload")

    manager = SimpleNamespace(
        get_events=lambda **kwargs: [event],
        get_history_scope=lambda: "all",
        refresh=AsyncMock(),
        refresh_latest=AsyncMock(side_effect=remote),
    )
    bot._pnls_manager = _with_fill_coverage_api(manager)
    bot.stop_signal_received = False
    bot.config = _gate_history_config(
        {
            "live": {
                "hsl_signal_mode": "coin",
                "fills": {"fills_recent_overlap_minutes": 10.0},
                "startup": {"risk_bootstrap_max_lookback_minutes": 129600.0},
            }
        },
        memory_span_minutes=288.0,
    )
    bot.config["bot"]["long"]["risk"]["hsl"].update(
        enabled=True, restart_after_red_policy="always"
    )
    bot.c_mults = {event.symbol: event.c_mult}
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: clock[0]
    bot._live_risk_uses_authoritative_pnl = lambda: True

    async def local_initialization():
        clock[0] += 50

    bot.init_pnls = AsyncMock(side_effect=local_initialization)
    bot._log_new_fill_events = lambda *a: None
    bot._monitor_record_event = lambda *a, **kw: None
    bot._monitor_record_error = lambda *a, **kw: None
    bot._maybe_recover_exchange_time_sync = AsyncMock(return_value=False)
    bot.logging_level = 0
    bot._health_rate_limits = 0
    bot._hsl_fill_capture_interval = (123, 456)
    if result_kind == "failed":
        with pytest.raises(ValueError, match="synthetic invalid"):
            await bot.update_pnls()
        assert bot._hsl_fill_capture_interval is None
    else:
        assert await bot.update_pnls() is (result_kind == "complete")
        assert bot._hsl_fill_capture_interval == (1_700_000_060_050, 1_700_000_060_125)
        observed = bot._hsl_fill_observation
        assert observed.manager is bot._pnls_manager
        assert observed.interval == bot._hsl_fill_capture_interval
        assert observed.tape.pairs[0].fills[0].delta == event.qty
        from dataclasses import replace

        event = replace(event, qty=999.0)
        assert observed.tape.pairs[0].fills[0].delta != event.qty


def test_empty_forager_selection_is_not_repeated_periodically(monkeypatch, caplog):
    bot = _unit_bot()
    bot._forager_selection_info_interval_ms = 1000
    bot._forager_selection_debug_interval_ms = 1000
    now = [1000]
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now[0])
    result = {
        "diagnostics": {
            "forager_selections": [
                {
                    "pside": "short",
                    "slots_to_fill": 1,
                    "ranking_required": True,
                    "candidate_count": 2,
                    "eligible_count": 2,
                    "excluded_candidates": [],
                    "deferral_reason": None,
                    "score_hysteresis_margin": 0.02,
                    "selected_symbol_indices": [],
                    "incumbent_symbol_indices": [],
                    "top_scores": [],
                    "hysteresis_events": [],
                }
            ]
        }
    }
    with caplog.at_level(logging.INFO):
        bot._log_forager_selection_diagnostics(result, {})
        now[0] += 1001
        bot._log_forager_selection_diagnostics(result, {})
    assert (
        len([r for r in caplog.records if "[forager] short selection" in r.message])
        == 1
    )


def test_self_echo_console_demotion_preserves_required_refresh(monkeypatch, caplog):
    bot = _unit_bot()
    bot.execution_scheduled = False
    _set_authoritative_epoch_state(bot, epoch=0)
    now_ms = 1_000_000
    import utils

    monkeypatch.setattr(utils, "utc_ms", lambda: now_ms)
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now_ms)
    order = dict(
        id="local",
        symbol="BTC/USDT:USDT",
        side="buy",
        position_side="long",
        price=100.0,
        qty=1.0,
        status="open",
        _pb_order_update_requires_authoritative_refresh=True,
    )
    recent = [{**order, "execution_timestamp": now_ms}]
    bot.recent_order_executions = recent
    with caplog.at_level(logging.DEBUG):
        bot.handle_order_update([order])
    lines = [r for r in caplog.records if "[ws]" in r.message]
    assert len(lines) == 1 and lines[0].levelno == logging.DEBUG
    assert set(bot._authoritative_pending_confirmations) == {
        "balance",
        "positions",
        "open_orders",
        "fills",
    }
    assert bot.execution_scheduled is True
    assert bot.recent_order_executions is recent


def test_forager_selection_becoming_empty_is_visible_once(monkeypatch, caplog):
    bot = _unit_bot()
    bot._forager_selection_info_interval_ms = 1000
    bot._forager_selection_debug_interval_ms = 1000
    now = [1000]
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now[0])
    selection = dict(
        pside="long",
        slots_to_fill=1,
        ranking_required=True,
        candidate_count=2,
        eligible_count=1,
        excluded_candidates=[],
        deferral_reason=None,
        selected_symbol_indices=[0],
        incumbent_symbol_indices=[],
        top_scores=[],
        hysteresis_events=[],
    )
    result = {"diagnostics": {"forager_selections": [selection]}}
    with caplog.at_level(logging.INFO):
        bot._log_forager_selection_diagnostics(result, {0: "BTC/USDT:USDT"})
        selection["selected_symbol_indices"] = []
        now[0] += 1
        bot._log_forager_selection_diagnostics(result, {})
        now[0] += 1001
        bot._log_forager_selection_diagnostics(result, {})
    lines = [
        r.message for r in caplog.records if "[forager] long selection" in r.message
    ]
    assert len(lines) == 2
    assert "selected=-" in lines[1] and "reason=selection_changed" in lines[1]


@pytest.mark.asyncio
async def test_asyncio_failure_diagnostics_count_without_restart_or_secret_text(monkeypatch, caplog):
    bot = _unit_bot()
    bot.error_counts = [123]
    bot._shutdown_in_progress = False
    bot.stop_signal_received = False
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    try:
        bot._install_asyncio_runtime_exception_handler()
        handler = loop.get_exception_handler()
        with caplog.at_level(logging.ERROR):
            handler(loop, {"message": "Task exception was never retrieved secret-url",
                           "exception": RuntimeError("apiKey=SECRET"),
                           "future": "RAW_PRIVATE_TASK"})
            handler(loop, {"message": "Unclosed client session", "client_session": "SECRET"})
        assert bot._health_asyncio_errors == 2
        assert bot.error_counts == [123]
        assert "RuntimeError" in caplog.text
        assert "SECRET" not in caplog.text
        assert "secret-url" not in caplog.text
        assert "RAW_PRIVATE_TASK" not in caplog.text
    finally:
        loop.set_exception_handler(previous)


def test_mode_outage_and_recovery_are_immediate_and_grouped(monkeypatch, caplog):
    bot = _unit_bot()
    bot.get_max_n_positions = lambda side: 1
    bot.get_current_n_positions = lambda side: 1
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 1_000_000)
    bot._hsl_mode_override_reasons = {
        ("long", symbol): "hsl_current_balance_unavailable"
        for symbol in ("BTC/USDT:USDT", "ETH/USDT:USDT")
    }
    with caplog.at_level(logging.INFO):
        bot._log_mode_changes({"changed": [
            "long.BTC/USDT:USDT: normal -> manual",
            "long.ETH/USDT:USDT: normal -> manual"]}, {})
        bot._log_mode_changes({"changed": [
            "long.BTC/USDT:USDT: manual -> normal",
            "long.ETH/USDT:USDT: manual -> normal"]}, {})
        bot._log_mode_changes({"changed": [
            "long.BTC/USDT:USDT: normal -> manual"]}, {})
    lines = [r.message for r in caplog.records if "[mode]" in r.message]
    assert len(lines) == 3
    assert "count=2" in lines[0] and "hsl_current_balance_unavailable" in lines[0]
    assert "manual -> normal" in lines[1]
    assert "normal -> manual" in lines[2]


def test_empty_forager_slot_changes_remain_quiet(monkeypatch, caplog):
    bot = _unit_bot()
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 1_000_000)
    selection = dict(
        pside="long", slots_to_fill=1, selected_symbol_indices=[],
        incumbent_symbol_indices=[], top_scores=[], hysteresis_events=[],
        ranking_required=False, candidate_count=0, eligible_count=0,
        excluded_candidates=[], deferral_reason=None,
    )
    result = {"diagnostics": {"forager_selections": [selection]}}
    with caplog.at_level(logging.INFO):
        for slots in (1, 0, 2, 0, 1):
            selection["slots_to_fill"] = slots
            bot._log_forager_selection_diagnostics(result, {})
    assert len([r for r in caplog.records if "[forager] long selection" in r.message]) == 1


def test_packet_envelope_records_emission_time_after_response(monkeypatch):
    bot = _unit_bot()
    _set_authoritative_epoch_state(bot, epoch=1)
    bot._stage_live_data_packet_metadata(passivbot_module.build_data_packet_metadata(
        kind="balance", value=100, raw_payload=None, cycle_hint=1,
        call_started_ts_ms=1000, response_received_ts_ms=1200, source="test",
    ))
    emitted = []
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: 2000)
    monkeypatch.setattr(passivbot_module, "emit_diagnostic_event", lambda bot, event: emitted.append(event))
    bot._finalize_live_data_packet_metadata_inner("balance", signature=100)
    assert emitted[0].ts_ms == 2000
    assert emitted[0].payload["response_received_ts_ms"] == 1200


@pytest.mark.parametrize("status,cause", [("pending", "open_hint"), ("canceling", "cancel_hint")])
def test_weex_provisional_self_echo_still_requests_refresh(status, cause, monkeypatch, caplog):
    import utils

    bot = _unit_bot()
    bot.exchange = "weex"
    _set_authoritative_epoch_state(bot, epoch=1)
    bot._account_invalidation_generation = 0
    bot.state_change_detected_by_symbol = set()
    now = 1_000_000
    monkeypatch.setattr(utils, "utc_ms", lambda: now)
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now)
    order = dict(id="local", symbol="BTC/USDT:USDT", side="buy", position_side="long",
                 qty=1.0, price=100.0, status=status)
    recent = [{**order, "execution_timestamp": now}]
    bot.recent_order_executions = recent
    bot.recent_order_cancellations = recent
    with caplog.at_level(logging.DEBUG):
        bot.handle_order_update([order])
    records = [row for row in caplog.records if "[ws] account refresh requested" in row.message]
    assert len(records) == 1 and records[0].levelno == logging.DEBUG
    assert f"cause={cause}" in records[0].message
    # The provisional state still needs fresh open orders, but a fill-free
    # local write is not an external account change.
    assert bot._authoritative_pending_confirmations == {"open_orders": 2}
    assert bot._account_invalidation_generation == 0
    assert bot.state_change_detected_by_symbol == set()
    assert bot.execution_scheduled is True


@pytest.mark.parametrize("status", ["pending", "canceling"])
def test_weex_provisional_fill_or_foreign_echo_requests_full_refresh(status, monkeypatch):
    bot = _unit_bot()
    bot.exchange = "weex"
    _set_authoritative_epoch_state(bot, epoch=1)
    bot._account_invalidation_generation = 0
    bot.state_change_detected_by_symbol = set()
    now = 1_000_000
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now)
    order = dict(id="local", symbol="BTC/USDT:USDT", side="buy", position_side="long",
                 qty=1.0, price=100.0, status=status)
    recent = [{**order, "execution_timestamp": now}]
    bot.recent_order_executions = recent
    bot.recent_order_cancellations = recent
    for update in ({**order, "filled": 0.25}, {**order, "id": "foreign"}):
        bot._authoritative_pending_confirmations = {}
        bot.handle_order_update([update])
        assert set(bot._authoritative_pending_confirmations) == {
            "balance", "positions", "open_orders", "fills"
        }
    assert bot._account_invalidation_generation == 2
    assert bot.state_change_detected_by_symbol == {"BTC/USDT:USDT"}


@pytest.mark.parametrize("recovered", [False, True], ids=["empty_pool", "ranked"])
def test_forager_ranking_outage_and_recovery_without_incumbents(caplog, recovered):
    bot = _unit_bot()
    sink = ListEventSink()
    bot.exchange, bot.user, bot.bot_id = "binance", "test", "bot"
    bot._live_event_pipeline = LiveEventPipeline(structured_sinks=[sink], monitor_sinks=[])
    symbols = {0: "BTC/USDT:USDT", 1: "ETH/USDT:USDT"}
    selection = dict(
        pside="long", slots_to_fill=1, selected_symbol_indices=[],
        incumbent_symbol_indices=[], top_scores=[], hysteresis_events=[],
        ranking_required=False, candidate_count=0, eligible_count=0,
        excluded_candidates=[], deferral_reason=None,
    )
    out = {"diagnostics": {"forager_selections": [selection]}}
    try:
        with caplog.at_level(logging.INFO):
            bot._log_forager_selection_diagnostics(out, symbols)
            selection.update(ranking_required=True, candidate_count=2, excluded_candidates=[
                dict(symbol_idx=i, feature="rms_directionality", reason="missing_rms")
                for i in symbols
            ])
            for _ in range(2):
                bot._log_forager_selection_diagnostics(out, symbols)
            if recovered:
                selection.update(eligible_count=2, selected_symbol_indices=[0], excluded_candidates=[])
            else:
                selection.update(ranking_required=False, candidate_count=0, excluded_candidates=[])
            bot._log_forager_selection_diagnostics(out, symbols)
        assert bot._live_event_pipeline.flush(timeout=2.0)
        events = [e for e in sink.events if e.event_type == EventTypes.FORAGER_SELECTION]
        assert [e.reason_code for e in events] == [
            "rust_orchestrator_selection", "selection_unavailable",
            "selection_unavailable", "rust_orchestrator_selection",
        ]
        assert events[1].data["selected_count"] == 0
        assert events[1].data["feature_unavailable_count"] == 2
        lines = [r.message for r in caplog.records if "[forager] long selection" in r.message]
        assert len(lines) == 3
        assert "reason=selection_unavailable" in lines[1]
        assert "reason=selection_changed" in lines[2]
        assert ("selected=BTC" if recovered else "selected=-") in lines[2]
        assert events[-1].data["selected_count"] == int(recovered)
    finally:
        bot._live_event_pipeline.close()


def test_cooldown_mode_reason_only_applies_to_current_restricted_pairs(monkeypatch, caplog):
    bot = _unit_bot()
    bot.get_max_n_positions = lambda side: 1
    bot.get_current_n_positions = lambda side: 1
    monkeypatch.setattr(Passivbot, "_entry_cooldown_horizon", lambda *_: 10.0)
    events = []
    bot._emit_live_event = lambda kind, **fields: events.append((kind, fields))
    bot._cooldown_history_unavailable_reason = lambda *_: "fills_unconfirmed"
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
    modes = {"long": {symbols[2]: "tp_only"}, "short": dict.fromkeys(symbols, "manual")}
    bot._restrict_uncovered_entry_cooldowns(symbols, modes, 60000)
    assert events[0][0] == "risk.input.status"
    assert events[0][1]["data"]["reason_counts"] == {"fills_unconfirmed": 2}
    assert set(modes["long"].values()) == {"tp_only"}
    with caplog.at_level(logging.INFO):
        bot._log_mode_changes({"changed": [f"long.{s}: normal -> tp_only" for s in symbols]}, {})
        bot._cooldown_history_unavailable_reason = lambda *_: None
        bot._restrict_uncovered_entry_cooldowns(symbols, {"long": {}, "short": {}}, 61000)
        bot._log_mode_changes({"changed": [f"long.{symbols[0]}: normal -> tp_only"]}, {})
    lines = [r.message for r in caplog.records if "[mode]" in r.message]
    assert len(lines) == 3
    assert "reason=fills_unconfirmed count=2" in lines[0]
    assert all("reason=" not in line for line in lines[1:])


@pytest.mark.asyncio
@pytest.mark.parametrize("credited", [True, False])
async def test_health_reconciles_complete_fill_corrections_only_once_per_run(credited, request):
    from live.event_bus import ListEventSink, LiveEventPipeline
    from dataclasses import replace
    initial = fem.FillEvent.from_dict({
        "timestamp": 1_700_000_000_000, "id": "test-fill-private", "source_ids": ["trade-1"],
        "symbol": "BTC/USDT:USDT", "side": "sell", "qty": -1.0, "price": 100.0,
        "fee_paid": -0.01, "pb_order_type": "close_grid_long", "position_side": "long",
        "client_order_id": "pb-close", "pnl": 0.0, "pnl_status": "complete",
        "pnl_source": fem.PNL_SOURCE_AUTHORITATIVE,
    })
    final = replace(initial, pnl=-1.25, fee_paid=-0.02)

    class Manager:
        event = initial

        async def refresh_latest(self, **kwargs):
            self.event = final

        def get_events(self):
            return [self.event]

        def get_history_scope(self):
            return "all"

        def set_history_scope(self, _scope):
            pass

    bot = _unit_bot()
    bot.stop_signal_received = False
    bot.config = _gate_history_config({"live": {"fills": {"fills_recent_overlap_minutes": 10.0}}})
    bot._authoritative_pending_confirmations = {}
    bot._pnls_manager = _with_fill_coverage_api(Manager())
    bot.init_pnls = AsyncMock()
    bot.live_value = lambda key: bot.config["live"][key]
    bot.get_exchange_time = lambda: initial.timestamp + 60_000
    bot._request_authoritative_confirmation = MagicMock()
    bot._monitor_record_event = MagicMock()
    bot._monitor_record_error = MagicMock()
    bot._monitor_record_fill_history = MagicMock()
    bot._emit_fills_refresh_summary_event = MagicMock()
    bot._live_event_console_available = lambda: True
    bot.logging_level = 0
    bot._health_rate_limits = bot._health_fills = 0
    bot._health_pnl = 0.0
    structured, monitor = ListEventSink(), ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(structured_sinks=[structured], monitor_sinks=[monitor])
    request.addfinalizer(bot._live_event_pipeline.close)
    if credited:
        bot._log_new_fill_events([initial])
    ledger = bot._ensure_freshness_ledger()
    for _ in range(2):
        ledger.begin_epoch()
        ledger.stamp("positions", now_ms=bot.get_exchange_time())
        assert await bot.update_pnls(source="staged_blocking")
    assert bot._health_fills == int(credited)
    assert bot._health_pnl == pytest.approx(-1.27 if credited else 0)
    assert bot._monitor_record_fill_history.call_count == int(credited)
    bot._request_authoritative_confirmation.assert_not_called()
    assert bot._live_event_pipeline.flush()
    for sink in (structured, monitor):
        corrections = [ev.data for ev in sink.events if ev.event_type == "fill.corrected"]
        assert len(corrections) == int(credited)
        if credited:
            original, = [ev.data for ev in sink.events if ev.event_type == "fill.ingested"]
            assert corrections[0]["fill_id_hash"] == original["fill_id_hash"]
            assert corrections[0]["health_pnl_delta"] == pytest.approx(-1.27 - initial.fee_paid)
            assert corrections[0]["fee"] == -0.02
            assert initial.id not in repr(corrections)
    if credited:
        final = replace(final, fee_paid=0.01)
        ledger.begin_epoch()
        ledger.stamp("positions", now_ms=bot.get_exchange_time())
        assert await bot.update_pnls(source="staged_blocking")
        assert bot._health_pnl == pytest.approx(-1.24)
        bot._request_authoritative_confirmation.assert_not_called()
        assert bot._health_fills == 1
        final = replace(final, source_ids=["trade-1", "trade-2"], pnl=2.0)
        for _ in range(2):
            ledger.begin_epoch()
            ledger.stamp("positions", now_ms=bot.get_exchange_time())
            assert await bot.update_pnls(source="staged_blocking")
        assert bot._health_pnl == pytest.approx(-1.24)
        assert bot._request_authoritative_confirmation.called
