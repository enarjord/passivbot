"""Loss-gate telemetry uses the native plan, independent of console admission."""

import logging
from types import SimpleNamespace

import pytest

from live import loss_gate_diagnostics as gate
from live.event_bus import (
    EventTypes,
    ListEventSink,
    LiveEventPipeline,
    format_console_event,
)

STATUS = EventTypes.REALIZED_LOSS_GATE_STATUS
BLOCK = EventTypes.REALIZED_LOSS_GATE_BLOCKED


@pytest.fixture
def observed():
    stream, console, text = ListEventSink(), ListEventSink(), ListEventSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[stream],
        monitor_sinks=[],
        console_sink=console,
        text_sink=text,
    )
    bot = SimpleNamespace(
        _live_event_pipeline=pipeline, _live_event_current_cycle_id="cy_gate"
    )
    try:
        yield bot, stream.events, console.events, text.events
    finally:
        assert pipeline.close(timeout=2)


def plan(bot, *, count=1, reason=None, cap=0.125, drawdown=120.0, rows=()):
    effective = 0.0 if reason else cap
    inputs = {
        "balance_raw": 880.0,
        "global": {
            "loss_gate_max_drawdown_fraction": effective,
            "realized_pnl_drawdown": 0.0 if reason else drawdown,
        },
    }
    memory = {"drawdown": None if reason else drawdown, "unavailable_reason": reason}
    blocks = [
        dict(
            symbol_idx=i,
            pside="long",
            order_type="close_grid_long",
            qty=-1.5,
            price=80.0,
            projected_pnl=-20.0,
            balance_before=880.0,
            projected_balance_after=860.0,
            balance_peak=880.0 if reason else 1000.0,
            balance_floor=880.0,
            loss_gate_enabled=True,
            loss_gate_max_drawdown_fraction=effective,
        )
        for i in range(count)
    ]
    gate.observe(
        bot,
        {"loss_gate_blocks": blocks, "close_allocations": rows},
        {i: f"COIN{i}/USD:USD" for i in range(5)},
        inputs,
        cap,
        memory,
    )


def test_restricted_and_recovered_while_still_blocked(observed, caplog):
    bot, stream, console, text = observed
    for reason in (
        "fills_unconfirmed",
        "fills_unconfirmed",
        "missing_fill_manager",
        None,
    ):
        plan(bot, count=5, reason=reason, drawdown=140)
    assert bot._live_event_pipeline.flush(timeout=2)
    details = [event for event in stream if event.event_type == BLOCK]
    assert len(details) == 20
    first = details[0]
    assert (first.cycle_id, first.symbol, first.pside) == (
        "cy_gate",
        "COIN0/USD:USD",
        "long",
    )
    assert first.reason_code == "realized_loss_gate_blocked"
    assert first.data["balance_before"] == first.data["balance_peak"] == 880
    assert first.data["projected_balance_after"] == 860
    assert first.data["order_type"] == "close_grid_long"
    assert first.data["unavailable_reason"] == "fills_unconfirmed"
    statuses = [event for event in stream if event.event_type == STATUS]
    assert len(statuses) == 4
    assert statuses[0].reason_code == "fills_unconfirmed"
    data = statuses[0].data
    assert data["blocked_count"] == 5
    assert data["configured_cap_fraction"] == 0.125
    assert (
        data["effective_cap_fraction"]
        == data["allowance_before"]
        == data["remaining_after"]
        == 0
    )
    for key in ("remembered_drawdown", "budget", "balance_peak", "utilization_ratio"):
        assert data[key] is None
    assert statuses[-1].status == "recovered"
    assert statuses[-1].data["effective_cap_fraction"] == 0.125
    assert statuses[-1].data["utilization_ratio"] > 1
    assert console == text == [statuses[0], statuses[2], statuses[3]]
    line = format_console_event(console[0])
    assert "configured=12.5% effective=0% memory=fills_unconfirmed used=unknown" in line
    assert "COIN0,COIN1,COIN2 +2 more" in line
    assert "memory recovered" in format_console_event(console[-1])
    assert "[risk]" not in caplog.text


def test_native_allowance_and_rounding(observed):
    bot, stream, console, _ = observed
    plan(
        bot,
        count=0,
        rows=[
            dict(outcome="blocked", binding_cap="loss_gate", estimated_loss=0),
            dict(
                outcome="trimmed",
                binding_cap="unstuck",
                estimated_loss=1.0,
                headroom_after=0,
            ),
            dict(
                outcome="trimmed",
                binding_cap="loss_gate",
                estimated_loss=1.0,
                proposed_loss=1.1,
                headroom_before=4,
            ),
            dict(
                outcome="trimmed",
                binding_cap="loss_gate",
                symbol_idx=0,
                pside="long",
                order_type="close_grid_long",
                estimated_loss=3.002,
                proposed_loss=8,
                headroom_before=3,
            ),
        ],
    )
    assert bot._live_event_pipeline.flush(timeout=2)
    data = stream[0].data
    assert data["balance_peak"] == 1000
    assert data["budget"] == 125
    assert data["remembered_drawdown"] == 120
    assert data["utilization_ratio"] == pytest.approx(0.96)
    assert data["allowance_before"] == 5
    assert data["remaining_after"] == 0
    assert data["allocation_overshoot"] == pytest.approx(0.002)
    assert data["trimmed_count"] == 1
    assert "allowance=5->0 overshoot=0.002 blocked=0 trimmed=1" in format_console_event(
        console[0]
    )


def test_reminders_policy_change_clear_and_reentry(observed, monkeypatch):
    bot, stream, console, _ = observed
    clock = [1]
    monkeypatch.setattr(gate, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    plan(bot, count=0)
    plan(bot, cap=0)
    clock[0] += 1799
    plan(bot, cap=0, drawdown=121)
    clock[0] += 1
    plan(bot, cap=0)
    plan(bot, cap=0.01)
    plan(bot, count=0)
    plan(bot, count=0)
    plan(bot)
    assert bot._live_event_pipeline.flush(timeout=2)
    statuses = [e for e in stream if e.event_type == STATUS]
    assert len(statuses) == 8
    assert console == [statuses[i] for i in (1, 3, 4, 5, 7)]
    assert console[0].data["unavailable_reason"] is None
    assert console[0].data["utilization_ratio"] is None
    assert console[0].data["remembered_drawdown"] == 120
    assert console[3].data["affected_closes_cleared"]


def test_initializer_survives_unavailability_and_changes_with_basis(observed):
    bot, stream, console, _ = observed
    basis = dict(
        start=540000,
        span_minutes=60,
        initialization="unknown_prefix_zero",
        prefix_attenuation=0.5,
    )
    gate.observe_initializer(bot, basis)
    bot._realized_loss_memory_diagnostics = {"drawdown": None}
    gate.observe_initializer(bot, dict(basis, prefix_attenuation=0.4))
    gate.observe_initializer(bot, dict(basis, span_minutes=70))
    assert bot._live_event_pipeline.flush(timeout=2)
    assert len(stream) == 2
    assert stream == console
    assert stream[0].data["start_ms"] == 540000
    assert "1970-01-01 00:09:00 UTC" in format_console_event(console[0])


@pytest.mark.parametrize("sink", ["missing", "failed", "none"])
def test_console_fallback_and_sink_isolation(caplog, sink):
    class Failing:
        def write(self, event):
            raise OSError("console unavailable")

    bot = SimpleNamespace()
    structured = ListEventSink()
    if sink != "missing":
        bot._live_event_pipeline = LiveEventPipeline(
            structured_sinks=[structured],
            monitor_sinks=[],
            console_sink=Failing() if sink == "failed" else None,
        )
    with caplog.at_level(logging.WARNING):
        plan(bot, count=2)
        plan(bot, count=2)
    if sink != "missing":
        assert bot._live_event_pipeline.close(timeout=2)
        assert len([e for e in structured.events if e.event_type == BLOCK]) == 4
    assert caplog.text.count("[risk] loss gate") == (0 if sink == "failed" else 1)


def test_unaffected_confirmation_flap_stays_structured(observed):
    bot, stream, console, text = observed
    plan(bot, count=0, reason="fills_unconfirmed")
    plan(bot, count=0)
    assert bot._live_event_pipeline.flush(timeout=2)
    assert [event.status for event in stream] == ["degraded", "recovered"]
    assert stream[-1].data["memory_recovered"]
    assert not console and not text


def test_tiny_positive_room_survives_console_formatting(observed):
    bot, stream, console, _ = observed
    plan(
        bot,
        count=0,
        drawdown=125.71428,
        rows=[
            dict(
                symbol_idx=0,
                pside="long",
                order_type="close_grid_long",
                outcome="trimmed",
                binding_cap="loss_gate",
                headroom_before=2**-17,
                proposed_loss=1.0,
                estimated_loss=0.01,
            )
        ],
    )
    assert bot._live_event_pipeline.flush(timeout=2)
    room = stream[0].data["allowance_before"]
    assert 0 < room < 0.00001
    assert f"allowance={room:.6g}->" in format_console_event(console[0])
    assert "used=100%" not in format_console_event(console[0])
