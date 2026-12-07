"""Surface held-position entry branches that Rust skipped for unavailable inputs.

Rust scopes an unavailable entry input (for example RMS directionality used by
an adverse entry cooldown) to the entry branch and reports it as a
``strategy_input_unavailable`` warning. For a held side this silently pauses
DCA re-entries, so each affected pair is reported on transition, with a
bounded reminder while it lasts. Observation never changes the plan.
"""

import time

from live import event_emitters

REMINDER_SECONDS = 15 * 60


def _unavailable_entry_pairs(out):
    pairs = set()
    for warning in out["diagnostics"].get("warnings", []):
        details = warning.get("strategy_input_unavailable")
        if isinstance(details, dict) and details.get("scope") == "strategy_orders":
            pairs.add((details["symbol_idx"], details["pside"]))
    return pairs


def observe(bot, out, orchestrator_input, idx_to_symbol, *, now=None):
    """Record this plan's suppressed held entry branches and log transitions."""
    now = time.monotonic() if now is None else now
    unavailable = _unavailable_entry_pairs(out)
    planned_entries = {
        (order["symbol_idx"], order["pside"])
        for order in out["orders"]
        if str(order.get("order_type", "")).startswith("entry_")
    }
    current = {}
    held = set()
    for symbol_input in orchestrator_input["symbols"]:
        idx = symbol_input["symbol_idx"]
        for pside in ("long", "short"):
            pair = (idx, pside)
            if not symbol_input[pside]["position"]["size"]:
                continue
            held.add((idx_to_symbol[idx], pside))
            if pair not in unavailable or pair in planned_entries:
                continue
            spans = (symbol_input.get("rms_directionality_unavailable") or {}).get(
                "current", []
            )
            current[(idx_to_symbol[idx], pside)] = tuple(sorted(spans))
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
        still_held = pair in held
        event_emitters.emit_held_entry_availability(
            bot, *pair,
            status="resumed" if still_held else "cleared",
            transition="recovered" if still_held else "position_closed",
            rms_spans=[], suppressed_seconds=now - previous[pair]["since"],
        )
    bot._held_entry_unavailable_state = state
    return frozenset(current)
