"""Report held entry deferrals from validated native branch outcomes."""

import time

from live import event_emitters

REMINDER_SECONDS = 15 * 60


def observe(bot, out, orchestrator_input, idx_to_symbol, *, now=None):
    """Record this plan's suppressed held entry branches and log transitions."""
    now = time.monotonic() if now is None else now
    held = {
        (idx_to_symbol[symbol["symbol_idx"]], side): symbol[side]
        for symbol in orchestrator_input["symbols"]
        for side in ("long", "short")
        if symbol[side]["position"]["size"]
    }
    # Manual and panic sides have no ordinary strategy row.
    rows = {
        (idx_to_symbol[row["symbol_idx"]], row["pside"]): row
        for row in out["diagnostics"].get("close_availability", [])
    }
    current = {}
    for pair, row in rows.items():
        if row["entry_status"] == "rms_unavailable":
            span = held[pair]["bot_params"]["rms_directionality_ema_span_minutes"]
            current[pair] = (float(span),)
        elif row["entry_status"] == "input_unavailable":
            current[pair] = ()
    previous = getattr(bot, "_held_entry_unavailable_state", {})
    state = {}
    for pair, spans in sorted(current.items()):
        prior = previous.get(pair)
        since = prior["since"] if prior is not None else now
        warned_at = prior["warned_at"] if prior is not None else None
        if prior is None or prior["spans"] != spans:
            transition = "entered" if prior is None else "changed"
        elif now - warned_at >= REMINDER_SECONDS:
            transition = "reminder"
        else:
            transition = None
        if transition is not None:
            warned_at = now
            event_emitters.emit_held_entry_availability(
                bot, *pair, status="suppressed", transition=transition,
                rms_spans=list(spans), suppressed_seconds=now - since,
            )
        state[pair] = {"spans": spans, "since": since, "warned_at": warned_at}
    for pair in sorted(previous.keys() - current.keys()):
        if pair not in held:
            status, transition = "cleared", "position_closed"
        elif pair not in rows or rows[pair]["entry_status"] == "not_requested":
            status, transition = "cleared", "entries_disabled"
        elif rows[pair]["entries_suppressed"]:
            status, transition = "cleared", "close_suppressed"
        else:
            status, transition = "resumed", "recovered"
        event_emitters.emit_held_entry_availability(
            bot, *pair,
            status=status,
            transition=transition,
            rms_spans=[], suppressed_seconds=now - previous[pair]["since"],
        )
    bot._held_entry_unavailable_state = state
    return frozenset(current)
