"""Observations of the native close plan, before exchange reconciliation."""

import logging
import time

import numpy as np
import passivbot_rust as native

from live.event_bus import EventTags, EventTypes, ReasonCodes, format_loss_gate_summary
from live.event_emitters import current_live_event_cycle_id, emit_live_event

REMINDER_SECONDS = 30 * 60


def _publish(bot, kind, data, *, level, status, reason=None):
    event = emit_live_event(
        bot,
        kind,
        component="risk.realized_loss_gate",
        tags=(EventTags.RISK, EventTags.GATE),
        cycle_id=current_live_event_cycle_id(bot),
        level=level,
        status=status,
        reason_code=reason,
        data=data,
    )
    pipeline = getattr(bot, "_live_event_pipeline", None)
    if data["operator_visible"] and (
        event is None or getattr(pipeline, "console_sink", None) is None
    ):
        logging.log(
            logging.WARNING if level == "warning" else logging.INFO,
            format_loss_gate_summary(data),
        )


def observe_initializer(bot, memory):
    # A temporarily unavailable replay does not change the initialization basis.
    basis = memory["start"], memory["span_minutes"]
    if getattr(bot, "_reported_loss_memory_basis", None) == basis:
        return
    _publish(
        bot,
        EventTypes.REALIZED_LOSS_MEMORY_INITIALIZED,
        {
            "initialization": memory["initialization"],
            "start_ms": memory["start"],
            "span_minutes": memory["span_minutes"],
            "prefix_attenuation": memory["prefix_attenuation"],
            "operator_visible": True,
        },
        level="warning",
        status="degraded",
    )
    bot._reported_loss_memory_basis = basis


def _budget(inputs, memory, rows):
    policy = inputs["global"]
    balance = inputs["balance_raw"]
    cap = policy["loss_gate_max_drawdown_fraction"]
    drawdown = memory["drawdown"]
    peak = budget = utilization = None
    if drawdown is not None:
        # Display the native binary32 basis. Only Rust computes spendable allowance (FMA).
        peak = float(np.float32(balance) + np.float32(drawdown))
        budget = float(np.float32(cap)) * peak
        if budget:
            utilization = float(np.float32(drawdown)) / budget
    before = native.calc_loss_gate_headroom_v9(
        balance, True, cap, policy["realized_pnl_drawdown"]
    )
    remaining = before
    overshoot = 0.0
    for row in rows:
        if row["outcome"] == "blocked":
            continue
        # Unstuck can report its own tighter headroom. Charge every accepted loss
        # against the account in commit order, including a rounded-up minimum lot.
        loss = row["estimated_loss"]
        overshoot += max(0.0, loss - remaining)
        remaining = max(0.0, remaining - loss)
    return {
        "balance_peak": peak,
        "remembered_drawdown": drawdown,
        "budget": budget,
        "utilization_ratio": utilization,
        "allowance_before": before,
        "remaining_after": remaining,
        "allocation_overshoot": overshoot,
    }


def observe(bot, diagnostics, symbols, inputs, configured_cap, memory):
    blocks = diagnostics["loss_gate_blocks"]
    rows = diagnostics["close_allocations"]
    cap = inputs["global"]["loss_gate_max_drawdown_fraction"]
    reason = memory.get("unavailable_reason")
    context = {
        "configured_cap_fraction": configured_cap,
        "effective_cap_fraction": cap,
        "unavailable_reason": reason,
    }
    for block in blocks:
        emit_live_event(
            bot,
            EventTypes.REALIZED_LOSS_GATE_BLOCKED,
            level="warning",
            component="risk.realized_loss_gate",
            tags=(EventTags.RISK, EventTags.ORDER, EventTags.GATE),
            cycle_id=current_live_event_cycle_id(bot),
            symbol=symbols[block["symbol_idx"]],
            pside=block["pside"],
            status="deferred",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data={
                **context,
                **{
                    key: block[key]
                    for key in (
                        "order_type",
                        "qty",
                        "price",
                        "projected_pnl",
                        "balance_before",
                        "projected_balance_after",
                        "balance_peak",
                        "balance_floor",
                        "loss_gate_enabled",
                        "loss_gate_max_drawdown_fraction",
                    )
                },
            },
        )

    # A smaller final quantity alone can reflect step normalization or an
    # unstuck limit. Count only native trims whose proposal exceeds gate room.
    trims = [
        row
        for row in rows
        if row["outcome"] == "trimmed"
        and row["binding_cap"] == "loss_gate"
        and row["proposed_loss"] > row["headroom_before"]
    ]
    scopes = sorted(
        (symbols[row["symbol_idx"]], row["pside"], row["order_type"], outcome)
        for outcome, group in (("blocked", blocks), ("trimmed", trims))
        for row in group
    )
    affected = sorted({scope[0] for scope in scopes})
    signature = (configured_cap, cap, reason, scopes)
    previous = getattr(bot, "_loss_gate_signature", None)
    recovered = bool(previous and previous[2] and not reason)
    cleared = bool(previous and previous[3] and not scopes)
    now = time.monotonic()
    due = now - getattr(bot, "_loss_gate_last_notice", 0) >= REMINDER_SECONDS
    # Routine post-write reconfirmation with no affected closes stays structured.
    visible = cleared or (bool(scopes) and (signature != previous or due))
    data = {
        **context,
        **_budget(inputs, memory, rows),
        "memory_recovered": recovered,
        "affected_closes_cleared": cleared,
        "blocked_count": len(blocks),
        "trimmed_count": len(trims),
        "symbol_count": len(affected),
        "symbols": affected[:3],
        "operator_visible": visible,
    }
    _publish(
        bot,
        EventTypes.REALIZED_LOSS_GATE_STATUS,
        data,
        level="warning" if scopes and visible else "info",
        status="degraded" if reason else "recovered" if recovered else "succeeded",
        reason=reason,
    )
    bot._loss_gate_signature = signature
    if visible:
        bot._loss_gate_last_notice = now
