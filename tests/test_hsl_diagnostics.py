"""Passive hsl-HSL observation and presentation, using the native evaluator."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from live import hsl_live, hsl_diagnostics as diagnostics
from live.hsl_runtime import Scope
from live.hsl_candles import Sources, Failure
from passivbot_monitor import _monitor_hsl_section
from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL


def capture_report(owner, quotes=None):
    wave = owner.capture(quotes)
    owner.report(wave)
    return wave


@pytest.fixture
def observed(monkeypatch):
    import utils

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)

    def build(mode="coin", *, flat=False):
        bot = make_bot(mode)
        if flat:
            bot.positions[SYMBOL]["long"].update(size=0.0, price=0.0)
        bot.get_exchange_time = lambda: NOW
        bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
        bot._live_market_snapshot_max_age_ms = lambda: 10_000
        bot.freshness_ledger = bot._ensure_freshness_ledger()
        bot.freshness_ledger.stamp("open_orders", now_ms=NOW - 200)
        events = []
        bot._emit_live_event = (
            lambda *args, **kwargs: events.append((args, kwargs)) or True
        )
        owner = hsl_live.owner(bot)
        wave = capture_report(owner, quotes())
        return bot, owner, wave, events

    return build


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_monitor_topology_is_native_scope_and_numeric_evidence(observed, mode):
    bot, owner, wave, events = observed(mode)
    payload = _monitor_hsl_section(bot, now_ms=NOW)
    assert payload["engine"] == "hsl" and payload["observation_status"] == "current"
    assert set(payload).isdisjoint({"long", "short"})
    assert payload["scope_count"] == 1
    (row,) = payload["scopes"]
    assert row["action"] == "panic" and row["tier"] == "red"
    assert row["symbol"] == (SYMBOL if mode == "coin" else None)
    assert row["pside"] == (None if mode == "portfolio" else "long")
    native = json.loads(wave.decisions[0].payload)["decision"]
    assert row["trigger_signal_fraction"] == min(native["signal_raw_fraction"], native["signal_ema_fraction"])
    assert row["drawdown_threshold_fraction"] == wave.decisions[0].drawdown_threshold_fraction
    assert row["estimated"] and row["estimates"]
    assert len(events) == 1


def test_same_state_refreshes_numbers_without_repeating_status(observed):
    bot, owner, wave, events = observed()
    original = diagnostics.snapshot(bot, now_ms=NOW)["scopes"][0]["trigger_signal_fraction"]
    capture_report(
        owner, {SYMBOL: replace(quotes()[SYMBOL], bid=80.0, ask=80.0, last=80.0)}
    )
    assert diagnostics.snapshot(bot, now_ms=NOW)["scopes"][0]["trigger_signal_fraction"] > original
    assert len(events) == 1
    # Readers cannot mutate the diagnostic store or Rust decisions.
    result = diagnostics.snapshot(bot, now_ms=NOW)
    result["scopes"][0]["action"] = "normal"
    assert diagnostics.snapshot(bot, now_ms=NOW)["scopes"][0]["action"] == "panic"


def test_source_failure_change_and_recovery_are_passive_status_transitions(observed):
    from live.event_bus import LiveEvent, EventTypes, format_console_event

    bot, owner, wave, events = observed()
    original_decisions = wave.decisions
    owner.sources[SYMBOL] = Sources((), (Failure("5m", "fetch", "TimeoutError"),), 0)
    diagnostics.record(bot, wave)
    data = diagnostics.snapshot(bot, now_ms=NOW)
    assert data["candle_sources"] == {
        "failure_count": 1,
        "failures": [
            {
                "symbol": SYMBOL,
                "timeframe": "5m",
                "stage": "fetch",
                "error_type": "TimeoutError",
            }
        ],
        "omitted_failures": 0,
    }
    assert len(events) == 2
    text = format_console_event(LiveEvent(EventTypes.HSL_STATUS, data=data))
    assert f"candle={SYMBOL}:5m/fetch/TimeoutError" in text
    assert len(text) <= 240
    diagnostics.record(bot, wave)
    assert len(events) == 2
    owner.sources[SYMBOL] = Sources((), (Failure("5m", "cache", "OSError"),), 0)
    diagnostics.record(bot, wave)
    assert len(events) == 3
    owner.sources[SYMBOL] = Sources((), (), 0)
    diagnostics.record(bot, wave)
    assert len(events) == 4
    assert diagnostics.snapshot(bot, now_ms=NOW)["candle_sources"]["failure_count"] == 0
    assert wave.decisions == original_decisions
    # Snapshot readers cannot mutate the source facts or reporting store.
    data["candle_sources"]["failures"][0]["error_type"] = "changed"
    assert diagnostics.snapshot(bot, now_ms=NOW)["candle_sources"]["failures"] == []


def test_source_failure_sample_is_bounded_and_omitted_change_is_visible(observed):
    bot, owner, wave, events = observed()
    for i in range(diagnostics.SOURCE_FAILURE_LIMIT + 1):
        owner.sources[f"COIN{i:03d}/USDT:USDT"] = Sources(
            (), (Failure("15m", "fetch", "TimeoutError"),), 0
        )
    diagnostics.record(bot, wave)
    data = diagnostics.snapshot(bot, now_ms=NOW)["candle_sources"]
    assert data["failure_count"] == diagnostics.SOURCE_FAILURE_LIMIT + 1
    assert len(data["failures"]) == diagnostics.SOURCE_FAILURE_LIMIT
    assert data["omitted_failures"] == 1
    owner.sources[f"COIN{diagnostics.SOURCE_FAILURE_LIMIT:03d}/USDT:USDT"] = Sources(
        (), (Failure("15m", "fetch", "OSError"),), 0
    )
    diagnostics.record(bot, wave)
    assert len(events) == 3


def test_source_failure_console_does_not_require_a_policy_scope(observed):
    from live.event_bus import LiveEvent, EventTypes, format_console_event

    bot, owner, wave, events = observed()
    owner.sources[SYMBOL] = Sources((), (Failure("5m", "fetch", "TimeoutError"),), 0)
    diagnostics.record(bot, replace(wave, decisions=(), unavailable=()))
    data = diagnostics.snapshot(bot, now_ms=NOW)
    assert data["scopes"] == []
    assert events[-1][1]["status"] == "degraded"
    text = format_console_event(LiveEvent(EventTypes.HSL_STATUS, data=data))
    assert f"candle={SYMBOL}:5m/fetch/TimeoutError" in text
    assert len(text) <= 240


@pytest.mark.parametrize("failure_path", ["no_pipeline", "console_sink_failure"])
def test_source_cause_survives_console_fallback(observed, monkeypatch, caplog, failure_path):
    import logging

    bot, owner, wave, _ = observed()
    owner.sources[SYMBOL] = Sources((), (Failure("5m", "fetch", "TimeoutError"),), 0)
    if failure_path == "no_pipeline":
        monkeypatch.setattr(diagnostics, "_safe_emit", lambda *args, **kwargs: None)
    else:
        counter = iter((0, 1))
        monkeypatch.setattr(
            diagnostics, "_console_sink_error_count", lambda bot: next(counter)
        )
    with caplog.at_level(logging.INFO):
        diagnostics.record(bot, wave)
    messages = [
        record.message for record in caplog.records if "[risk] HSL" in record.message
    ]
    assert len(messages) == 1
    assert f"candle={SYMBOL}:5m/fetch/TimeoutError" in messages[0]
    assert len(messages[0]) <= 240


@pytest.mark.parametrize("failure_path", ["no_pipeline", "console_sink_failure"])
def test_unavailable_scope_has_priority_on_both_console_paths(observed, monkeypatch, caplog, failure_path):
    import logging
    from types import SimpleNamespace
    from live.event_bus import LiveEvent, EventTypes, format_console_event

    bot, owner, wave, events = observed()
    owner.sources[SYMBOL] = Sources((), (Failure("5m", "fetch", "TimeoutError"),), 0)
    # Keep a RED row first in the diagnostic sample; unavailable scope evidence
    # still takes priority in the compact console without hiding the RED count.
    unavailable = SimpleNamespace(
        scope=replace(wave.decisions[0].scope, symbol="OTHER/USDT:USDT"),
        reason="required_input_missing",
    )
    updated = replace(wave, unavailable=(unavailable,))
    if failure_path == "no_pipeline":
        monkeypatch.setattr(diagnostics, "_safe_emit", lambda *args, **kwargs: None)
    else:
        counter = iter((0, 1))
        monkeypatch.setattr(
            diagnostics, "_console_sink_error_count", lambda bot: next(counter)
        )
    with caplog.at_level(logging.INFO):
        diagnostics.record(bot, updated)
    fallback = next(r.message for r in caplog.records if "[risk] HSL" in r.message)
    structured = format_console_event(
        LiveEvent(EventTypes.HSL_STATUS, data=diagnostics.snapshot(bot, now_ms=NOW))
    )
    for text in (fallback, structured):
        assert "unavailable_reason=required_input_missing" in text
        assert "candle=" not in text
        assert "red=1" in text
        assert len(text) <= 240
    assert "scope=OTHER/USDT:USDT/long" in structured


def test_cache_fallback_failure_is_visible_ahead_of_fetch_failure(observed):
    from live.event_bus import LiveEvent, EventTypes, format_console_event

    bot, owner, wave, events = observed()
    owner.sources[SYMBOL] = Sources((), (Failure("5m", "fetch", "TimeoutError"),), 0)
    diagnostics.record(bot, wave)
    before = format_console_event(
        LiveEvent(EventTypes.HSL_STATUS, data=diagnostics.snapshot(bot, now_ms=NOW))
    )
    owner.sources[SYMBOL] = Sources(
        (),
        (Failure("5m", "fetch", "TimeoutError"), Failure("5m", "cache", "OSError")),
        0,
    )
    diagnostics.record(bot, wave)
    after = format_console_event(
        LiveEvent(EventTypes.HSL_STATUS, data=diagnostics.snapshot(bot, now_ms=NOW))
    )
    assert "5m/fetch/TimeoutError" in before
    assert "5m/cache/OSError" in after
    assert before != after and len(events) == 3
    # Severity priority applies before the source payload cap as well.
    for i in range(diagnostics.SOURCE_FAILURE_LIMIT):
        owner.sources[f"AAA{i:03d}"] = Sources(
            (), (Failure("5m", "fetch", "TimeoutError"),), 0
        )
    diagnostics.record(bot, wave)
    data = diagnostics.snapshot(bot, now_ms=NOW)["candle_sources"]
    assert data["failures"][0]["stage"] == "cache"
    assert data["omitted_failures"] == 2


def test_unavailable_cause_survives_red_scope_sample_and_fallback(observed, monkeypatch, caplog):
    import logging
    from types import SimpleNamespace
    from live.event_bus import LiveEvent, EventTypes, format_console_event

    bot, owner, wave, events = observed()
    owner.sources[SYMBOL] = Sources((), (Failure("5m", "fetch", "TimeoutError"),), 0)
    decisions = tuple(replace(wave.decisions[0], scope=replace(wave.decisions[0].scope, symbol=f"RED{i}")) for i in range(diagnostics.SCOPE_LIMIT + 1))
    unavailable = SimpleNamespace(scope=replace(wave.decisions[0].scope, symbol="OTHER/USDT:USDT"), reason="required_input_missing")
    monkeypatch.setattr(diagnostics, "_safe_emit", lambda *args, **kwargs: events.append(kwargs) or None)
    with caplog.at_level(logging.INFO):
        diagnostics.record(bot, replace(wave, decisions=decisions, unavailable=(unavailable,)))
    data = events[-1]["data"]
    assert len(data["scopes"]) == diagnostics.SAMPLE_LIMIT
    assert all(row["tier"] == "red" for row in data["scopes"])
    assert data["unavailable_scope"]["symbol"] == "OTHER/USDT:USDT"
    text = format_console_event(LiveEvent(EventTypes.HSL_STATUS, data=data))
    fallback = next(r.message for r in caplog.records if "[risk] HSL" in r.message)
    for rendered in (text, fallback):
        assert "unavailable_reason=required_input_missing" in rendered
        assert "candle=" not in rendered
        assert len(rendered) <= 240


def test_combined_source_stale_account_console_is_bounded(observed):
    from live.event_bus import LiveEvent, EventTypes, format_console_event

    bot, _, _, _ = observed()
    data = diagnostics.snapshot(bot, now_ms=NOW)
    data.update(observation_status="diagnostic_unavailable", signal_mode="portfolio", account_unavailable=["balance", "positions", "open_orders"], stale_reasons=["account_generation_changed"], counts={key:999999 for key in data["counts"]}, candle_sources={"failures":[{"symbol":"X"*24, "timeframe":"15m", "stage":"cache", "error_type":"CandleReadBusyWithLongDiagnosticName"}]})
    data["scopes"][0]["symbol"] = "Y" * 24
    event = LiveEvent(EventTypes.HSL_STATUS, data=data)
    text = format_console_event(event)
    assert len(text) <= 240
    assert "candle=" in text and "cache/CandleReadBusy" in text
    assert event.data["account_unavailable"] == ["balance", "positions", "open_orders"]
    assert event.data["stale_reasons"] == ["account_generation_changed"]


@pytest.mark.parametrize("change", ["ttl", "confirmation", "generation"])
def test_last_decision_is_explicitly_stale_when_current_inputs_are_not_confirmed(
    observed, change
):
    bot, _, _, _ = observed()
    now = NOW
    if change == "ttl":
        now += 10_000
    elif change == "confirmation":
        bot._authoritative_pending_confirmations = {
            "positions": bot.freshness_ledger.epoch + 1
        }
    else:
        bot._account_invalidation_generation = 1
    result = diagnostics.snapshot(bot, now_ms=now)
    assert result["observation_status"] == "stale"
    assert (
        result["scopes"][0]["action"] == "panic"
    )  # Last observation, not current authority.


def test_never_evaluated_monitor_does_not_initialize_trading_owner():
    bot = make_bot("portfolio")
    result = _monitor_hsl_section(bot, now_ms=NOW)
    assert result["observation_status"] == "not_evaluated"
    assert result["scopes"] == []
    assert not hasattr(bot, "_hsl_live")


def test_sink_or_projection_failure_does_not_change_native_permission(
    observed, monkeypatch
):
    bot, owner, wave, _ = observed()

    def failure(*args, **kwargs):
        raise OSError("diagnostic sink failure")

    bot._emit_live_event = failure
    bot._hsl_diagnostic_event = None
    assert capture_report(owner, quotes()).permission(
        SYMBOL, "long"
    ) == wave.permission(SYMBOL, "long")
    monkeypatch.setattr(diagnostics, "_row", failure)
    assert capture_report(owner, quotes()).permission(
        SYMBOL, "long"
    ) == wave.permission(SYMBOL, "long")
    assert (
        diagnostics.snapshot(bot, now_ms=NOW)["observation_status"]
        == "diagnostic_unavailable"
    )


def test_large_scope_table_keeps_complete_counts_and_bounded_priority_sample(observed):
    from live.hsl_runtime import Unavailable

    bot, _, wave, events = observed()
    native = wave.decisions[0]
    decisions = tuple(
        replace(native, scope=Scope("coin", "long", f"COIN{i:04}/USDT:USDT"))
        for i in range(300)
    )
    wave = replace(
        wave,
        decisions=decisions,
        unavailable=(
            Unavailable(Scope("coin", "short", SYMBOL), "current_mark_unavailable"),
        ),
    )
    diagnostics.record(bot, wave)
    data = diagnostics.snapshot(bot, now_ms=NOW)
    assert data["scope_count"] == 301 and data["counts"]["red"] == 300
    assert data["counts"]["unavailable"] == 1
    assert len(data["scopes"]) == diagnostics.SCOPE_LIMIT
    assert data["omitted_scopes"] == 301 - diagnostics.SCOPE_LIMIT
    event = events[-1][1]["data"]
    assert len(event["scopes"]) == diagnostics.SAMPLE_LIMIT
    assert event["scope_count"] == 301


def test_current_input_absence_is_not_misreported_green(observed):
    bot, owner, _, _ = observed()
    bot.positions[SYMBOL]["long"]["price"] = float("nan")
    capture_report(owner)
    (row,) = diagnostics.snapshot(bot, now_ms=NOW)["scopes"]
    assert row["availability"] == "unavailable" and row["tier"] is None
    assert row["trigger_signal_fraction"] is None and row["unavailable_reason"]


def test_tui_shows_portfolio_scope_and_observation_status(observed):
    from monitor_tui import MonitorTuiState, render_screen

    bot, _, _, _ = observed("portfolio")
    state = MonitorTuiState(
        relay_url="http://127.0.0.1:8765", exchange="fake", user="example"
    )
    state.apply_message(
        dict(
            type="snapshot",
            exchange="fake",
            user="example",
            seq=1,
            ts=NOW,
            payload={"hsl": diagnostics.snapshot(bot, now_ms=NOW + 10_000)},
        )
    )
    screen = render_screen(state, width=180)
    assert "hsl portfolio" in screen and "stale" in screen
    assert "portfolio: panic" in screen
    assert "long=disabled" not in screen


def test_dashboard_hsl_summary_handles_missing_and_current_observations():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for the dashboard function smoke")
    source = (
        Path(__file__).resolve().parents[1]
        / "src/monitor_dashboard_static/dashboard.js"
    ).read_text()
    function = source[
        source.index("  function hslSummary(") : source.index(
            "  function renderBotOverview("
        )
    ]
    script = function + """
const assert = require('node:assert/strict');
assert.match(hslSummary({}), /^HSL -/);
const hsl = hslSummary({engine: 'hsl', signal_mode: 'portfolio', observation_status: 'stale', counts: {red: 1, estimated: 1}});
assert.match(hsl, /HSL portfolio.*stale.*RED 1.*estimated 1/);
assert.ok(!hsl.startsWith('L '));
assert.match(hslSummary({engine: 'hsl', counts: {inactive: 2}}), /inactive 2/);
assert.equal(hslScopeStatus({action: null, tier: 'inactive', availability: 'available'}), 'inactive');
assert.equal(hslScopeStatus({action: null, tier: null, availability: 'unavailable'}), 'unavailable');
"""
    subprocess.run([node, "-e", script], check=True, capture_output=True, text=True)


def test_structured_console_shows_hsl_counts_without_legacy_tiers(observed):
    from live.event_bus import LiveEvent, EventTypes, format_console_event

    bot, _, _, _ = observed("portfolio")
    event = LiveEvent(
        EventTypes.HSL_STATUS,
        status="degraded",
        data=diagnostics.snapshot(bot, now_ms=NOW),
    )
    text = format_console_event(event)
    assert "[risk] HSL observation=current mode=portfolio" in text
    assert "red=1" in text and "estimated=1" in text
    assert "tier=disabled" not in text


def test_clean_red_aggregate_survives_smoke_and_startup_preview_consumers(observed):
    from live.smoke_report import (
        _risk_event_group,
        _risk_attention_rank,
        _summarize_hsl_status,
    )
    from tools.hsl_startup_preview import _bounded_hsl_data, _status_record_preview

    bot, _, wave, events = observed("portfolio")
    # No approximation/degradation flag should be needed to get RED attention.
    clean = replace(
        wave, decisions=tuple(replace(d, reasons=()) for d in wave.decisions)
    )
    diagnostics.record(bot, clean)
    event = dict(
        event_type="hsl.status",
        **{key: events[-1][1][key] for key in ("level", "status", "data")},
    )
    assert event["status"] == "succeeded" and event["data"]["tier"] == "red"
    group = _risk_event_group(
        bot_key="fake/example",
        row={"ts": NOW, "seq": 1},
        live_event=event,
        path=Path("events.ndjson"),
        line_no=1,
    )
    assert _risk_attention_rank(group) == 35
    assert _summarize_hsl_status({"one": group})["tier_counts"] == {"red": 1}
    assert (
        _status_record_preview({"latest_data": _bounded_hsl_data(event)}, now_ms=NOW)[
            "status"
        ]
        == "red"
    )


def test_inactive_scopes_are_visible_in_tui_and_overview(observed):
    from monitor_tui import MonitorTuiState, render_screen

    bot, owner, _, _ = observed()
    bot.positions[SYMBOL]["long"].update(size=0.0, price=0.0)
    bot.config["bot"]["long"]["risk"]["max_positions"] = 0
    capture_report(owner)
    payload = diagnostics.snapshot(bot, now_ms=NOW)
    assert payload["tier"] == "inactive"
    state = MonitorTuiState(
        relay_url="http://127.0.0.1:8765", exchange="fake", user="example"
    )
    state.apply_message(
        dict(
            type="snapshot",
            exchange="fake",
            user="example",
            seq=1,
            ts=NOW,
            payload={"hsl": payload},
        )
    )
    screen = render_screen(state, width=200)
    assert "inactive=1" in screen and f"{SYMBOL} long: inactive" in screen
    assert f"{SYMBOL} long: available" not in screen


def test_expiry_uses_retained_position_observation_not_newer_ledger_stamp(
    observed, monkeypatch
):
    import utils

    bot, owner, original, _ = observed()
    later = NOW + 4000
    monkeypatch.setattr(utils, "utc_ms", lambda: later)
    bot.get_exchange_time = lambda: later
    for name in ("balance", "positions", "open_orders"):
        bot.freshness_ledger.stamp(name, now_ms=later)
    wave = capture_report(owner, {SYMBOL: replace(quotes()[SYMBOL], fetched_ms=later)})
    assert wave.position_observed_ms == original.position_observed_ms == NOW - 200
    data = diagnostics.snapshot(bot, now_ms=NOW + 10_000)
    assert data["account_unavailable"] == []
    assert data["input_expires_at_ms"] == NOW + 9800
    assert data["observation_status"] == "stale"


def test_unavailable_scope_fallback_remains_warning_without_event_sink(
    observed, caplog
):
    import logging

    bot, owner, _, _ = observed()
    bot._emit_live_event = None
    bot.positions[SYMBOL]["long"]["price"] = float("nan")
    with caplog.at_level(logging.WARNING):
        capture_report(owner)
    assert any(
        row.levelno == logging.WARNING
        and "HSL" in row.message
        and "unavailable_scopes=1" in row.message
        for row in caplog.records
    )


def test_initial_projection_failure_is_distinct_from_not_evaluated(
    observed, monkeypatch
):
    bot, owner, _, _ = observed()
    del bot._hsl_diagnostic_observation
    original = diagnostics._row

    def fail(*args, **kwargs):
        raise ValueError("broken diagnostics")

    monkeypatch.setattr(diagnostics, "_row", fail)
    wave = capture_report(owner)
    assert wave.permission(SYMBOL, "long")[0] == "panic"
    assert (
        diagnostics.snapshot(bot, now_ms=NOW)["observation_status"]
        == "diagnostic_unavailable"
    )
    monkeypatch.setattr(diagnostics, "_row", original)
    capture_report(owner)
    assert diagnostics.snapshot(bot, now_ms=NOW)["observation_status"] == "current"


def test_account_freshness_recovery_emits_once_without_numeric_churn(observed):
    bot, owner, _, events = observed()
    bot._authoritative_pending_confirmations = {"open_orders": 1}
    capture_report(owner)
    assert events[-1][1]["data"]["observation_status"] == "stale"
    assert events[-1][1]["data"]["account_unavailable"] == ["open_orders"]
    bot.freshness_ledger.begin_epoch()
    bot.freshness_ledger.stamp("open_orders", now_ms=NOW)
    capture_report(owner)
    assert events[-1][1]["data"]["observation_status"] == "current"
    assert events[-1][1]["data"]["account_unavailable"] == []
    assert len(events) == 3
    capture_report(owner)
    assert len(events) == 3


@pytest.mark.parametrize("mode", ["coin", "position_side"])
def test_unused_disabled_position_quote_does_not_expire_evaluated_scopes(
    observed, mode
):
    bot, owner, _, _ = observed(mode)
    other = "DISABLED/USDT:USDT"
    bot.positions[other] = {"short": {"size": -1.0, "price": 100.0}}
    owner.quotes[other] = replace(
        quotes()[SYMBOL], symbol=other, fetched_ms=NOW - 100_000
    )
    bot.c_mults[other] = 1.0
    wave = capture_report(owner)
    assert len(wave.decisions) == 1 and not wave.unavailable
    assert wave.mark_observed_ms == (NOW - 100,)
    payload = diagnostics.snapshot(bot, now_ms=NOW)
    assert payload["observation_status"] == "current"
    assert payload["input_expires_at_ms"] == NOW + 9800


def test_stale_green_cannot_survive_as_current_green_in_bounded_consumers(observed):
    from live.smoke_report import (
        _risk_event_group,
        _risk_attention_rank,
        _summarize_hsl_status,
    )
    from tools.hsl_startup_preview import _bounded_hsl_data, _status_record_preview

    bot, owner, _, events = observed("portfolio")
    wave = capture_report(
        owner, {SYMBOL: replace(quotes()[SYMBOL], bid=100.0, ask=100.0, last=100.0)}
    )
    clean = replace(
        wave, decisions=tuple(replace(d, reasons=()) for d in wave.decisions)
    )
    assert clean.decisions[0].action == "normal"
    bot._authoritative_pending_confirmations = {"open_orders": 1}
    diagnostics.record(bot, clean)
    event = dict(
        event_type="hsl.status",
        **{key: events[-1][1][key] for key in ("level", "status", "data")},
    )
    assert event["status"] == "degraded"
    assert event["data"]["tier"] == "stale"
    assert event["data"]["scopes"][0]["tier"] == "green"
    group = _risk_event_group(
        bot_key="fake/example",
        row={"ts": NOW, "seq": 1},
        live_event=event,
        path=Path("events.ndjson"),
        line_no=1,
    )
    assert _risk_attention_rank(group) == 20
    assert _summarize_hsl_status({"one": group})["tier_counts"] == {"stale": 1}
    assert (
        _status_record_preview({"latest_data": _bounded_hsl_data(event)}, now_ms=NOW)[
            "status"
        ]
        == "stale_or_unavailable"
    )
    bot.freshness_ledger.begin_epoch()
    bot.freshness_ledger.stamp("open_orders", now_ms=NOW)
    diagnostics.record(bot, clean)
    assert events[-1][1]["data"]["tier"] == "green"


@pytest.mark.parametrize("slow_stage", ["projection", "sink"])
def test_connector_admission_does_not_run_diagnostics_or_sinks(
    observed, monkeypatch, slow_stage
):
    import utils

    bot, owner, wave, events = observed()
    clock = [NOW]
    monkeypatch.setattr(utils, "utc_ms", lambda: clock[0])
    bot.get_exchange_time = lambda: clock[0]
    calls = []
    original = diagnostics._row if slow_stage == "projection" else bot._emit_live_event

    def slow(*args, **kwargs):
        calls.append(slow_stage)
        clock[0] += 20_000
        return original(*args, **kwargs)

    if slow_stage == "projection":
        monkeypatch.setattr(diagnostics, "_row", slow)
    else:
        bot._emit_live_event = slow
    bot._hsl_diagnostic_event = None
    order = dict(symbol=SYMBOL, position_side="long")
    owner.bind(wave, (), (order,))
    assert owner.admit(order)
    assert not calls and clock == [NOW]
    # Neither planning captures nor admission run diagnostic work.
    fresh = owner.capture()
    assert not calls and clock == [NOW]
    owner.report(fresh)
    assert calls == [slow_stage]
    if slow_stage == "projection":
        assert events[-1][1]["data"]["observation_status"] == "stale"
        assert events[-1][1]["status"] == "degraded"


def test_inactive_scope_is_visible_in_console_and_fallback(observed, caplog):
    import logging
    from live.event_bus import LiveEvent, EventTypes, format_console_event

    bot, owner, _, _ = observed()
    bot.positions[SYMBOL]["long"].update(size=0.0, price=0.0)
    bot.config["bot"]["long"]["risk"]["max_positions"] = 0
    bot._emit_live_event = None
    with caplog.at_level(logging.INFO):
        capture_report(owner)
    event = LiveEvent(EventTypes.HSL_STATUS, data=diagnostics.snapshot(bot, now_ms=NOW))
    assert "inactive=1" in format_console_event(event)
    assert any("inactive=1" in record.message for record in caplog.records)


def test_configured_console_sink_failure_keeps_unavailable_warning(observed, caplog):
    import logging
    from live.event_bus import LiveEventPipeline, LiveEvent, EventTypes, EventRoute

    bot, owner, _, _ = observed()

    class FailedConsole:
        def write(self, event):
            raise OSError("private-sink-detail")

    pipeline = LiveEventPipeline(
        console_sink=FailedConsole(),
        routes={
            EventTypes.HSL_STATUS: EventRoute(
                console=True, structured=False, monitor=False
            )
        },
    )
    bot._live_event_pipeline = pipeline
    emitted = []

    def emit(event_type, **kwargs):
        result = pipeline.emit(LiveEvent(event_type, **kwargs))
        emitted.append(result)
        return result

    bot._emit_live_event = emit
    bot.positions[SYMBOL]["long"]["price"] = float("nan")
    with caplog.at_level(logging.WARNING):
        capture_report(owner)
    assert emitted and emitted[0] is not None
    assert pipeline.sink_error_counters["console"] >= 1
    assert any(
        "HSL" in record.message
        and "unavailable_scopes=1" in record.message
        and record.levelno == logging.WARNING
        for record in caplog.records
    )
    assert "private-sink-detail" not in caplog.text


@pytest.mark.asyncio
async def test_protective_wave_reports_even_when_scope_has_no_exit_work(observed):
    bot, owner, _, events = observed()
    bot.positions[SYMBOL]["long"].update(size=0.0, price=0.0)
    assert not await owner.protect()
    result = diagnostics.snapshot(bot, now_ms=NOW)
    assert result["counts"]["red"] == 1
    assert events[-1][1]["data"]["counts"]["red"] == 1

    assert result["scopes"][0]["action"] == "halted"


@pytest.mark.asyncio
async def test_failed_refresh_then_recovery_reports_expired_prior_wave(
    observed, monkeypatch
):
    import asyncio
    import utils

    bot, owner, _, events = observed(flat=True)
    clock = [NOW]
    monkeypatch.setattr(utils, "utc_ms", lambda: clock[0])
    bot.get_exchange_time = lambda: clock[0]
    bot.positions[SYMBOL]["long"].update(size=0.0, price=0.0)
    events.clear()
    bot._hsl_diagnostic_event = None
    capture_report(owner)
    assert len(events) == 1
    calls = []

    async def refresh(**kwargs):
        calls.append(clock[0])
        if len(calls) == 1:
            clock[0] += 20_000
            return False
        for surface in ("balance", "positions", "open_orders"):
            bot.freshness_ledger.stamp(surface, now_ms=clock[0])
        owner.quotes = {SYMBOL: replace(quotes()[SYMBOL], fetched_ms=clock[0])}
        return True

    async def sleep(delay, *, stage):
        if stage == "hsl_current_inputs":
            # Exercise the real skipped-wave branch, without manually reporting it.
            assert len(events) == 1
        else:
            bot.stop_signal_received = True
        await asyncio.sleep(0)

    async def ordinary():
        await asyncio.Event().wait()

    bot.stop_signal_received = False
    bot._begin_live_event_cycle = lambda **kwargs: None
    bot.refresh_protective_authoritative_state = refresh
    bot._sleep_unless_shutdown = sleep
    bot._maybe_log_health_summary = lambda: None
    bot._maybe_log_trailing_status = lambda: None
    bot.live_value = lambda key: 0.05
    owner.schedule_history = owner.schedule_sources = lambda *_: None
    owner._ordinary_plan = ordinary
    await owner.run()
    assert len(calls) == 2
    assert [e[1]["data"]["observation_status"] for e in events] == [
        "current",
        "stale",
        "current",
    ]
    assert events[1][1]["level"] == "debug"
    assert events[1][1]["status"] == "succeeded"
    assert events[1][1]["data"]["console_replaced_observation"] is True
    assert "input_expired" in events[1][1]["data"]["stale_reasons"]
    assert all(e[1]["data"]["counts"]["green"] == 1 for e in events)
    capture_report(owner)
    assert len(events) == 3


@pytest.mark.parametrize(
    "replacement_case",
    ["same", "changed_scope", "unavailable", "red", "generation_change", "sink_delay"],
)
def test_obsolete_scope_observation_only_marked_for_equivalent_replacement(
    observed, monkeypatch, replacement_case
):
    import utils
    from live.hsl_runtime import Unavailable

    bot, _, wave, events = observed(flat=replacement_case != "red")
    clock = [NOW]
    monkeypatch.setattr(utils, "utc_ms", lambda: clock[0])
    unavailable = Unavailable(Scope("coin", "long", SYMBOL), "current_mark_unavailable")
    if replacement_case == "unavailable":
        wave = replace(wave, decisions=(), unavailable=(unavailable,))
        diagnostics.record(bot, wave)
    events.clear()

    clock[0] += 20_000
    generation = wave.generation + 1 if replacement_case == "generation_change" else wave.generation
    bot._account_invalidation_generation = generation
    for surface in ("balance", "positions", "open_orders"):
        bot.freshness_ledger.stamp(surface, now_ms=clock[0])
    replacement = replace(
        wave,
        captured_ms=clock[0],
        position_observed_ms=clock[0],
        mark_observed_ms=(clock[0],),
        generation=generation,
    )
    if replacement_case == "changed_scope":
        replacement = replace(
            replacement,
            decisions=(),
            unavailable=(replace(unavailable, scope=Scope("coin", "short", SYMBOL)),),
        )
    if replacement_case == "sink_delay":
        emit = bot._emit_live_event

        def delay(*args, **kwargs):
            result = emit(*args, **kwargs)
            if kwargs["data"].get("console_replaced_observation"):
                clock[0] += 20_000
                for surface in ("balance", "positions", "open_orders"):
                    bot.freshness_ledger.stamp(surface, now_ms=clock[0])
            return result

        bot._emit_live_event = delay

    diagnostics.record(bot, replacement)
    prior_event, latest_event = (item[1] for item in events)
    prior, latest = prior_event["data"], latest_event["data"]
    assert prior["observation_status"] == "stale"
    assert prior["stale_reasons"] == (
        ["input_expired", "account_generation_changed"]
        if replacement_case == "generation_change"
        else ["input_expired"]
    )
    superseded = replacement_case in {"same", "sink_delay"}
    assert bool(prior.get("console_replaced_observation")) == superseded
    assert (prior_event["level"], prior_event["status"]) == (
        ("debug", "succeeded") if superseded else ("warning", "degraded")
    )
    assert latest["observation_status"] == (
        "stale" if replacement_case == "sink_delay" else "current"
    )
    assert "console_replaced_observation" not in latest
    if replacement_case == "sink_delay":
        assert (latest_event["level"], latest_event["status"]) == (
            "warning",
            "degraded",
        )


@pytest.mark.parametrize("generation_changed", [False, True])
def test_hsl_replaced_observation_fallback_preserves_generation_warning(
    observed, monkeypatch, caplog, generation_changed
):
    import logging

    bot, _, _, events = observed(flat=True)
    data = diagnostics.snapshot(bot, now_ms=NOW)
    reasons = ["input_expired"]
    if generation_changed:
        reasons.append("account_generation_changed")
    data.update(
        observation_status="stale",
        stale_reasons=reasons,
        console_replaced_observation=True,
    )
    errors = iter((0, 1))
    monkeypatch.setattr(diagnostics, "_console_sink_error_count", lambda _: next(errors))

    with caplog.at_level(logging.DEBUG):
        diagnostics._emit_status(bot, data, "replacement")

    event = events[-1][1]
    assert event["level"] == ("warning" if generation_changed else "debug")
    assert event["status"] == ("degraded" if generation_changed else "succeeded")
    assert event["data"]["stale_reasons"] == reasons
    records = [record for record in caplog.records if "[risk] HSL" in record.message]
    assert records
    assert {record.levelno for record in records} == {
        logging.WARNING if generation_changed else logging.DEBUG
    }
    assert f"stale_reason={reasons[-1]}" in " ".join(record.message for record in records)


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_stage", ["projection", "sink"])
async def test_ready_ordinary_plan_is_admitted_before_slow_reporting(
    observed, monkeypatch, slow_stage
):
    import asyncio
    import utils

    bot, owner, _, _ = observed(flat=True)
    clock = [NOW]
    monkeypatch.setattr(utils, "utc_ms", lambda: clock[0])
    bot.get_exchange_time = lambda: clock[0]
    bot.positions[SYMBOL]["long"].update(size=0.0, price=0.0)
    planned, admitted, report_order = [], [], []

    async def refresh(**kwargs):
        for surface in ("balance", "positions", "open_orders"):
            bot.freshness_ledger.stamp(surface, now_ms=clock[0])
        owner.quotes = {SYMBOL: replace(quotes()[SYMBOL], fetched_ms=clock[0])}
        return True

    async def ordinary():
        await refresh()
        wave = owner.capture()
        order = dict(symbol=SYMBOL, position_side="long")
        owner.bind(wave, (), (order,))
        # Force status work for the completed plan; identical green reports
        # normally deduplicate before invoking the sink.
        bot._hsl_diagnostic_event = None
        planned.append(True)
        return (), (order,), None, wave

    async def execute(cancels, creates):
        admitted.append(owner.admit(creates[0]))
        bot.stop_signal_received = True

    async def sleep(*args, **kwargs):
        await asyncio.sleep(0)

    original = diagnostics._row if slow_stage == "projection" else bot._emit_live_event

    def slow(*args, **kwargs):
        report_order.append((bool(planned), bool(admitted)))
        clock[0] += 20_000
        return original(*args, **kwargs)

    if slow_stage == "projection":
        monkeypatch.setattr(diagnostics, "_row", slow)
    else:
        bot._emit_live_event = slow
    bot.stop_signal_received = False
    bot._begin_live_event_cycle = lambda **kwargs: None
    bot.refresh_protective_authoritative_state = refresh
    bot._sleep_unless_shutdown = sleep
    bot._maybe_log_health_summary = lambda: None
    bot._maybe_log_trailing_status = lambda: None
    bot.live_value = lambda key: 0.05
    bot.execute_order_plan_to_exchange = execute
    owner.schedule_history = owner.schedule_sources = lambda *_: None
    owner._ordinary_plan = ordinary
    await owner.run()
    assert admitted == [True]
    assert any(ready for ready, _ in report_order)
    assert all(written for ready, written in report_order if ready)


def test_console_identity_ignores_estimation_detail_but_retains_durable_changes(
    observed,
):
    bot, _, wave, events = observed()
    original = events[-1][1]["data"]["console_state"]
    decision = wave.decisions[0]
    diagnostics.record(
        bot, replace(wave, decisions=(replace(decision, reasons=("snapshot_skew",)),))
    )
    diagnostics.record(
        bot,
        replace(wave, decisions=(replace(decision, reasons=("prices_before_mark",)),)),
    )
    assert len(events) == 3
    assert all(item[1]["data"]["console_state"] == original for item in events)


def test_console_identity_covers_scopes_beyond_both_sample_limits(observed):
    bot, _, wave, events = observed()
    decision = wave.decisions[0]
    decisions = tuple(
        replace(decision, scope=Scope("coin", "long", f"COIN{i:04}/USDT:USDT"))
        for i in range(300)
    )
    diagnostics.record(bot, replace(wave, decisions=decisions))
    first = events[-1][1]["data"]
    changed = decisions[:-1] + (
        replace(decisions[-1], scope=Scope("coin", "short", "COIN0299/USDT:USDT")),
    )
    diagnostics.record(bot, replace(wave, decisions=changed))
    second = events[-1][1]["data"]
    assert first["counts"] == second["counts"]
    assert first["scopes"] == second["scopes"]
    assert first["console_state"] != second["console_state"]


def test_estimate_recovery_uses_a_valid_event_status_with_real_pipeline(observed):
    from live.event_bus import LiveEventPipeline, ListEventSink, LiveEvent

    bot, _, wave, _ = observed()
    durable = ListEventSink()
    pipeline = LiveEventPipeline(structured_sinks=[durable])
    bot._emit_live_event = lambda kind, **kwargs: pipeline.emit(
        LiveEvent(kind, **kwargs)
    )
    try:
        clean = replace(
            wave, decisions=tuple(replace(d, reasons=()) for d in wave.decisions)
        )
        diagnostics.record(bot, clean)
        assert pipeline.flush()
        assert len(durable.events) == 1
        assert durable.events[0].status == "succeeded"
        assert durable.events[0].data["counts"]["estimated"] == 0
    finally:
        pipeline.close()


def test_raw_pending_changes_emit_status_without_changing_green_permission(observed):
    bot, owner, wave, events = observed()
    native = json.loads(wave.decisions[0].payload)
    native["decision"].update(
        action="normal", red_at=None, flat_at=None, signal_raw_fraction=0.02, signal_ema_fraction=0.02
    )
    decision = replace(wave.decisions[0], action="normal", reasons=("snapshot_skew",), payload=json.dumps(native))
    owner.report(replace(wave, decisions=(decision,)))
    assert events[-1][1]["status"] == "succeeded"
    count = len(events)
    native["decision"].update(signal_raw_fraction=0.1, signal_ema_fraction=0.02)
    pending = replace(decision, payload=json.dumps(native))
    owner.report(replace(wave, decisions=(pending,)))
    assert len(events) == count + 1
    data = events[-1][1]["data"]
    assert data["action_counts"] == {"normal": 1}
    assert data["raw_pending_scope_count"] == 1
    assert data["scopes"][0]["action"] == "normal"
    native["decision"]["signal_raw_fraction"] = 0.11
    owner.report(
        replace(wave, decisions=(replace(pending, payload=json.dumps(native)),))
    )
    assert len(events) == count + 1
    owner.report(replace(wave, decisions=(decision,)))
    assert len(events) == count + 2
    assert events[-1][1]["data"]["raw_pending_scope_count"] == 0


def test_pending_scope_is_prioritized_before_estimated_green_samples(observed):
    bot, owner, wave, events = observed()
    native = json.loads(wave.decisions[0].payload)
    native["decision"].update(
        action="normal", red_at=None, flat_at=None, signal_raw_fraction=0.01, signal_ema_fraction=0.01
    )
    ordinary = replace(wave.decisions[0], action="normal", payload=json.dumps(native))
    decisions = [
        replace(ordinary, scope=Scope("coin", "long", f"A{i}/USDT:USDT"))
        for i in range(10)
    ]
    native["decision"].update(signal_raw_fraction=0.1, signal_ema_fraction=0.02)
    decisions.append(
        replace(
            ordinary,
            scope=Scope("coin", "long", "Z/USDT:USDT"),
            payload=json.dumps(native),
        )
    )
    owner.report(replace(wave, decisions=tuple(decisions)))
    data = events[-1][1]["data"]
    assert data["raw_pending_scope_count"] == 1
    assert data["action_counts"] == {"normal": 11}
    assert data["scopes"][0]["symbol"] == "Z/USDT:USDT"
    assert data["omitted_scopes"] == 8


def test_queued_expired_wave_superseded_by_current_equivalent(observed, monkeypatch):
    import utils

    bot, owner, wave, events = observed(flat=True)
    now = NOW + 20_000
    monkeypatch.setattr(utils, "utc_ms", lambda: now)
    for surface in ("balance", "positions", "open_orders"):
        bot.freshness_ledger.stamp(surface, now_ms=now)
    events.clear()
    bot._hsl_pending_diagnostic_samples = []
    owner.report(wave)
    owner.report(replace(wave, captured_ms=now, position_observed_ms=now, mark_observed_ms=(now,)))
    diagnostics.flush_pending_samples(bot)
    assert [row[1]["data"]["observation_status"] for row in events] == ["stale", "current"]
    assert events[0][1]["data"]["console_replaced_observation"]
    assert (events[0][1]["level"], events[0][1]["status"]) == ("debug", "succeeded")
    assert (events[1][1]["level"], events[1][1]["status"]) == ("info", "succeeded")


def test_superseded_pure_expiry_emits_debug_non_degraded_without_console_or_smoke_noise(
    observed, monkeypatch
):
    import logging
    import utils
    from live.console_admission import ConsoleAdmission
    from live.event_bus import (
        ConsoleSummarySink,
        ListEventSink,
        LiveEvent,
        LiveEventPipeline,
    )
    from live.hsl_runtime import Unavailable
    from live.problem_events import is_problem_event
    from live.smoke_report import _is_risk_attention_group, _risk_event_group

    class _Clock:
        now = 0.0

        def __call__(self):
            return self.now

    class _Logger:
        def __init__(self):
            self.lines = []

        def log(self, level, message):
            self.lines.append((level, message))

    bot, owner, wave, _ = observed(flat=True)
    clock_ms = [NOW]
    monkeypatch.setattr(utils, "utc_ms", lambda: clock_ms[0])
    bot.get_exchange_time = lambda: clock_ms[0]
    bot._hsl_diagnostic_event = None
    del bot._hsl_diagnostic_observation

    sink_clock = _Clock()
    logger = _Logger()
    durable = ListEventSink()
    pipeline = LiveEventPipeline(
        console_sink=ConsoleSummarySink(logger, admission=ConsoleAdmission(clock=sink_clock)),
        structured_sinks=[durable],
    )
    bot._live_event_pipeline = pipeline
    bot._emit_live_event = lambda kind, **kwargs: pipeline.emit(LiveEvent(kind, **kwargs))

    try:
        # 1. Initial healthy green observation.
        diagnostics.record(bot, wave)
        assert pipeline.flush()

        # 2. Pure expiry immediately superseded by an equivalent current wave.
        clock_ms[0] += 20_000
        sink_clock.now = 20.0
        for surface in ("balance", "positions", "open_orders"):
            bot.freshness_ledger.stamp(surface, now_ms=clock_ms[0])
        fresh_wave = replace(
            wave,
            captured_ms=clock_ms[0],
            position_observed_ms=clock_ms[0],
            mark_observed_ms=(clock_ms[0],),
        )
        diagnostics.record(bot, fresh_wave)
        assert pipeline.flush()

        assert len(durable.events) == 3
        initial, superseded, current = durable.events
        assert (initial.level, initial.status) == ("info", "succeeded")
        assert (superseded.level, superseded.status) == ("debug", "succeeded")
        assert superseded.data["observation_status"] == "stale"
        assert superseded.data["stale_reasons"] == ["input_expired"]
        assert superseded.data["console_replaced_observation"] is True
        assert (current.level, current.status) == ("info", "succeeded")
        assert not is_problem_event(superseded.to_dict())
        group = _risk_event_group(
            bot_key="fake/example",
            row={"ts": clock_ms[0], "seq": 2},
            live_event=superseded.to_dict(),
            path=Path("events.ndjson"),
            line_no=2,
        )
        assert not _is_risk_attention_group(group)

        # Console emitted initial INFO once, superseded stale at DEBUG only, and no spurious INFO churn.
        assert [level for level, _ in logger.lines] == [logging.INFO, logging.DEBUG]

        # 3. Unreplaced staleness (queued sample flushed with no replacement) stays WARNING/degraded.
        clock_ms[0] += 20_000
        sink_clock.now = 40.0
        for surface in ("balance", "positions", "open_orders"):
            bot.freshness_ledger.stamp(surface, now_ms=clock_ms[0])
        bot._hsl_pending_diagnostic_samples = []
        diagnostics.record(
            bot,
            replace(
                wave,
                captured_ms=clock_ms[0] - 20_000,
                position_observed_ms=clock_ms[0] - 20_000,
                mark_observed_ms=(clock_ms[0] - 20_000,),
            ),
        )
        diagnostics.flush_pending_samples(bot)
        assert pipeline.flush()
        unreplaced = durable.events[-1]
        assert unreplaced.data["observation_status"] == "stale"
        assert "console_replaced_observation" not in unreplaced.data
        assert (unreplaced.level, unreplaced.status) == ("warning", "degraded")
        assert is_problem_event(unreplaced.to_dict())

        # 4. State transition after expiry (green -> red) stays WARNING/degraded on the expired prior.
        clock_ms[0] += 20_000
        sink_clock.now = 60.0
        for surface in ("balance", "positions", "open_orders"):
            bot.freshness_ledger.stamp(surface, now_ms=clock_ms[0])
        green_wave = replace(
            wave,
            captured_ms=clock_ms[0],
            position_observed_ms=clock_ms[0],
            mark_observed_ms=(clock_ms[0],),
        )
        diagnostics.record(bot, green_wave)
        assert pipeline.flush()
        clock_ms[0] += 20_000
        sink_clock.now = 80.0
        for surface in ("balance", "positions", "open_orders"):
            bot.freshness_ledger.stamp(surface, now_ms=clock_ms[0])
        red_decision = replace(wave.decisions[0], action="panic")
        red_wave = replace(
            green_wave,
            captured_ms=clock_ms[0],
            position_observed_ms=clock_ms[0],
            mark_observed_ms=(clock_ms[0],),
            decisions=(red_decision,),
        )
        before_count = len(durable.events)
        diagnostics.record(bot, red_wave)
        assert pipeline.flush()
        expired_before_red, red_current = durable.events[before_count:]
        assert expired_before_red.data["observation_status"] == "stale"
        assert "console_replaced_observation" not in expired_before_red.data
        assert (expired_before_red.level, expired_before_red.status) == (
            "warning",
            "degraded",
        )
        assert is_problem_event(expired_before_red.to_dict())
        assert red_current.data["counts"]["red"] == 1

        # 5. Transition to unavailable scope stays WARNING/degraded.
        unavailable_wave = replace(
            red_wave,
            decisions=(),
            unavailable=(
                Unavailable(Scope("coin", "long", SYMBOL), "current_mark_unavailable"),
            ),
        )
        diagnostics.record(bot, unavailable_wave)
        assert pipeline.flush()
        unavail_event = durable.events[-1]
        assert (unavail_event.level, unavail_event.status) == ("warning", "degraded")
        assert is_problem_event(unavail_event.to_dict())
    finally:
        pipeline.close()


@pytest.mark.parametrize(
    "mutation",
    [
        {"account_unavailable": ["positions"], "stale_reasons": ["input_expired", "account_unavailable"]},
        {"stale_reasons": ["clock_before_capture"]},
        {"stale_reasons": ["input_expired", "account_generation_changed"]},
        {"candle_sources": {"failure_count": 1, "failures": [], "omitted_failures": 0}},
        {"counts": {"green": 0, "red": 1, "inactive": 0, "unavailable": 0, "estimated": 0}},
        {"counts": {"green": 0, "red": 0, "inactive": 0, "unavailable": 1, "estimated": 0}},
        {
            "counts": {"green": 1, "red": 0, "inactive": 0, "unavailable": 0, "estimated": 1},
            "raw_pending_scope_count": 1,
        },
        {
            "counts": {"green": 1, "red": 0, "inactive": 0, "unavailable": 0, "estimated": 0},
            "raw_pending_scope_count": 1,
        },
        {"raw_pending_scope_count": None},
        {"raw_pending_scope_count": True},
    ],
)
def test_superseded_marker_never_downgrades_non_pure_expiry(observed, mutation):
    from live.problem_events import is_problem_event

    bot, _, _, events = observed(flat=True)
    data = diagnostics.snapshot(bot, now_ms=NOW)
    data.update(
        observation_status="stale",
        stale_reasons=["input_expired"],
        console_replaced_observation=True,
    )
    data.update(mutation)
    diagnostics._emit_status(bot, data, "guard")
    emitted = events[-1][1]
    assert emitted["level"] == "warning"
    assert emitted["status"] == "degraded"
    assert is_problem_event(
        {"event_type": "hsl.status", "level": emitted["level"], "status": emitted["status"]}
    )


@pytest.mark.parametrize("path", ["immediate", "queued"])
@pytest.mark.parametrize(
    ("prior_raw", "next_raw", "expect_superseded"),
    [
        (0.02, 0.10, False),  # pending entry on estimated GREEN
        (0.10, 0.02, False),  # pending clearance on estimated GREEN
        (0.10, 0.10, False),  # unchanged estimated raw-RED-pending scope
        (0.02, 0.02, True),   # pure-expiry control (no raw-RED-pending)
    ],
)
def test_raw_pending_expiry_replacement_preserves_warning_and_problem_visibility(
    observed, monkeypatch, path, prior_raw, next_raw, expect_superseded
):
    import utils
    from live.problem_events import is_problem_event

    bot, owner, wave, events = observed()
    clock = [NOW]
    monkeypatch.setattr(utils, "utc_ms", lambda: clock[0])

    def estimated_green_wave(raw_fraction, *, ts):
        native = json.loads(wave.decisions[0].payload)
        native["decision"].update(
            action="normal",
            red_at=None,
            flat_at=None,
            signal_raw_fraction=raw_fraction,
            signal_ema_fraction=0.02,
        )
        decision = replace(
            wave.decisions[0],
            action="normal",
            reasons=("snapshot_skew",),
            payload=json.dumps(native),
        )
        return replace(
            wave,
            captured_ms=ts,
            position_observed_ms=ts,
            mark_observed_ms=(ts,),
            decisions=(decision,),
        )

    initial_wave = estimated_green_wave(prior_raw, ts=NOW)
    owner.report(initial_wave)
    events.clear()

    clock[0] = NOW + 20_000
    for surface in ("balance", "positions", "open_orders"):
        bot.freshness_ledger.stamp(surface, now_ms=clock[0])
    fresh_wave = estimated_green_wave(next_raw, ts=clock[0])

    if path == "queued":
        bot._hsl_pending_diagnostic_samples = []
        owner.report(initial_wave)
        owner.report(fresh_wave)
        diagnostics.flush_pending_samples(bot)
    else:
        owner.report(fresh_wave)

    stale_events = [
        item[1] for item in events if item[1]["data"]["observation_status"] == "stale"
    ]
    current_events = [
        item[1] for item in events if item[1]["data"]["observation_status"] == "current"
    ]
    assert len(stale_events) == 1
    assert len(current_events) == 1
    stale_event = stale_events[0]
    current_event = current_events[0]

    assert stale_event["data"]["stale_reasons"] == ["input_expired"]
    assert bool(stale_event["data"].get("console_replaced_observation")) is expect_superseded
    expected_pair = ("debug", "succeeded") if expect_superseded else ("warning", "degraded")
    assert (stale_event["level"], stale_event["status"]) == expected_pair
    assert is_problem_event(
        {
            "event_type": "hsl.status",
            "level": stale_event["level"],
            "status": stale_event["status"],
        }
    ) is (not expect_superseded)
    assert current_event["level"] == "info"
    assert current_event["status"] == ("degraded" if next_raw > 0.06 else "succeeded")


def test_raw_pending_expired_fallback_logging_stays_warning(observed, monkeypatch, caplog):
    import logging

    bot, _, _, events = observed(flat=True)
    data = diagnostics.snapshot(bot, now_ms=NOW)
    data.update(
        observation_status="stale",
        stale_reasons=["input_expired"],
        console_replaced_observation=True,
        raw_pending_scope_count=1,
        counts={"green": 1, "red": 0, "inactive": 0, "unavailable": 0, "estimated": 1},
    )
    errors = iter((0, 1))
    monkeypatch.setattr(diagnostics, "_console_sink_error_count", lambda _: next(errors))

    with caplog.at_level(logging.DEBUG):
        diagnostics._emit_status(bot, data, "raw-pending-fallback")

    emitted = events[-1][1]
    assert (emitted["level"], emitted["status"]) == ("warning", "degraded")
    records = [record for record in caplog.records if "[risk] HSL" in record.message]
    assert records
    assert {record.levelno for record in records} == {logging.WARNING}
