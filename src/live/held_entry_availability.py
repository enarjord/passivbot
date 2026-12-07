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
_NO_HELD_ENTRY_MODES = frozenset({"tp_only", "manual", "panic"})


def _warning_pairs(out):
    unavailable = set()
    disabled = set()
    for warning in out["diagnostics"].get("warnings", []):
        if not isinstance(warning, dict):
            continue
        details = warning.get("strategy_input_unavailable")
        if isinstance(details, dict) and details.get("scope") == "strategy_orders":
            unavailable.add((details["symbol_idx"], details["pside"]))
        disabled_details = warning.get("disabled_pside_has_position")
        if isinstance(disabled_details, dict):
            disabled.add((disabled_details["symbol_idx"], disabled_details["pside"]))
    return unavailable, disabled


def _close_availability_by_pair(out):
    rows = {}
    for row in out["diagnostics"].get("close_availability", []):
        if isinstance(row, dict) and "symbol_idx" in row and "pside" in row:
            rows[(row["symbol_idx"], row["pside"])] = row
    return rows


def _held_side_requests_entries(symbol_input, pside, orchestrator_input, disabled_pairs):
    idx = symbol_input["symbol_idx"]
    if (idx, pside) in disabled_pairs:
        return False
    side_input = symbol_input[pside]
    mode = side_input.get("mode")
    if isinstance(mode, str) and mode.lower() in _NO_HELD_ENTRY_MODES:
        return False
    global_cfg = orchestrator_input.get("global")
    if isinstance(global_cfg, dict):
        side_activation = global_cfg.get("side_activation")
        if isinstance(side_activation, dict) and side_activation.get(pside) is False:
            return False
        global_bp = (global_cfg.get("global_bot_params") or {}).get(pside)
        if isinstance(global_bp, dict):
            twel = global_bp.get("total_wallet_exposure_limit_ratio")
            if isinstance(twel, (int, float)) and twel <= 0.0:
                return False
            n_pos = global_bp.get("n_positions")
            if isinstance(n_pos, (int, float)) and n_pos <= 0:
                return False
    return True


def observe(bot, out, orchestrator_input, idx_to_symbol, *, now=None):
    """Record this plan's suppressed held entry branches and log transitions."""
    now = time.monotonic() if now is None else now
    unavailable, disabled_pairs = _warning_pairs(out)
    close_availability = _close_availability_by_pair(out)
    planned_entries = {
        (order["symbol_idx"], order["pside"])
        for order in out["orders"]
        if str(order.get("order_type", "")).startswith("entry_")
    }
    current = {}
    held = set()
    entry_eligible_held = set()
    for symbol_input in orchestrator_input["symbols"]:
        idx = symbol_input["symbol_idx"]
        for pside in ("long", "short"):
            pair = (idx, pside)
            if not symbol_input[pside]["position"]["size"]:
                continue
            named_pair = (idx_to_symbol[idx], pside)
            held.add(named_pair)
            if not _held_side_requests_entries(
                symbol_input, pside, orchestrator_input, disabled_pairs
            ):
                continue
            entry_eligible_held.add(named_pair)
            if pair not in unavailable or pair in planned_entries:
                continue
            spans = tuple(
                sorted(
                    (symbol_input.get("rms_directionality_unavailable") or {}).get(
                        "current", []
                    )
                )
            )
            close_row = close_availability.get(pair)
            if close_row is not None:
                close_status = close_row.get("status")
                # Rust emits close_unavailable with entries_suppressed=False only
                # when wants_entries was false. When the close branch itself
                # failed (close_unavailable or degraded_threshold_only), the
                # shared strategy_orders warning can come from the close branch
                # alone (already owned by strategy.close_availability), so do
                # not misattribute it to entry unavailability without explicit
                # entry-branch evidence.
                if close_status == "close_unavailable" and not close_row.get(
                    "entries_suppressed"
                ):
                    continue
                close_failed = (
                    close_status == "close_unavailable"
                    or bool(close_row.get("degraded_threshold_only"))
                )
                if close_failed and not spans:
                    continue
            current[named_pair] = spans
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
        if pair in entry_eligible_held:
            status, transition = "resumed", "recovered"
        elif pair in held:
            status, transition = "cleared", "entries_disabled"
        else:
            status, transition = "cleared", "position_closed"
        event_emitters.emit_held_entry_availability(
            bot, *pair,
            status=status,
            transition=transition,
            rms_spans=[], suppressed_seconds=now - previous[pair]["since"],
        )
    bot._held_entry_unavailable_state = state
    return frozenset(current)
