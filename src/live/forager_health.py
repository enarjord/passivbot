"""Observe sustained forager exclusions and free slots without a working entry."""

import math

from config.access import get_optional_config_value

EXCLUSION_WARNING_CYCLES = 10
DEFAULT_NO_ENTRIES_WARNING_MINUTES = 15.0
TWEL_SATURATION_EPS = 1e-12


def _finite_number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def twel_saturated_from_orchestrator_input(orchestrator_input: dict | None) -> dict[str, bool]:
    """Compute per-side TWEL headroom saturation from one orchestrator input cohort."""
    if not isinstance(orchestrator_input, dict):
        return {}
    balance = _finite_number(orchestrator_input.get("balance"))
    global_bp = (orchestrator_input.get("global") or {}).get("global_bot_params") or {}
    symbols = orchestrator_input.get("symbols") or ()
    result: dict[str, bool] = {}
    for pside in ("long", "short"):
        side_bp = global_bp.get(pside)
        if not isinstance(side_bp, dict):
            continue
        twel = _finite_number(side_bp.get("total_wallet_exposure_limit_ratio"))
        if twel is None:
            continue
        if twel <= 0.0:
            result[pside] = True
            continue
        if balance is None or balance <= 0.0:
            continue
        current_twe = 0.0
        for symbol_input in symbols:
            if not isinstance(symbol_input, dict):
                continue
            pos = (symbol_input.get(pside) or {}).get("position") or {}
            size = _finite_number(pos.get("size", 0.0))
            price = _finite_number(pos.get("price", 0.0))
            c_mult = _finite_number((symbol_input.get("exchange") or {}).get("c_mult"))
            if size is None or price is None or c_mult is None:
                continue
            if size == 0.0 or price <= 0.0 or c_mult <= 0.0:
                continue
            exposure = abs(size) * price * c_mult / balance
            if math.isfinite(exposure):
                current_twe += exposure
        result[pside] = current_twe >= twel - TWEL_SATURATION_EPS
    return result


def _twel_saturated(bot, pside: str, selection: dict) -> bool:
    explicit = selection.get("twel_saturated")
    if isinstance(explicit, bool):
        return explicit
    twel_ratio = _finite_number(selection.get("twel_ratio"))
    if twel_ratio is not None:
        return twel_ratio >= 1.0 - TWEL_SATURATION_EPS

    twel = None
    bot_value = getattr(bot, "bot_value", None)
    if callable(bot_value):
        try:
            twel = _finite_number(bot_value(pside, "total_wallet_exposure_limit_ratio"))
        except (KeyError, TypeError, ValueError):
            twel = None
    if twel is None:
        twel = _finite_number(
            get_optional_config_value(
                getattr(bot, "config", {}),
                f"bot.{pside}.risk.total_wallet_exposure_limit_ratio",
                None,
            )
        )
    if twel is None:
        return False
    if twel <= 0.0:
        return True

    get_balance = getattr(bot, "get_hysteresis_snapped_balance", None)
    balance = _finite_number(
        get_balance() if callable(get_balance) else getattr(bot, "balance", None)
    )
    if balance is None or balance <= 0.0:
        return False

    positions = getattr(bot, "positions", {})
    c_mults = getattr(bot, "c_mults", None)
    current_twe = 0.0
    for symbol, sides in positions.items():
        if not isinstance(sides, dict):
            continue
        pos = sides.get(pside, {})
        if not isinstance(pos, dict):
            continue
        size = _finite_number(pos.get("size", 0.0))
        price = _finite_number(pos.get("price", 0.0))
        if size is None or price is None or size == 0.0 or price <= 0.0:
            continue
        if isinstance(c_mults, dict):
            if symbol not in c_mults:
                continue
            c_mult = _finite_number(c_mults[symbol])
        else:
            c_mult = 1.0
        if c_mult is None or c_mult <= 0.0:
            continue
        exposure = abs(size) * price * c_mult / balance
        if math.isfinite(exposure):
            current_twe += exposure
    return current_twe >= twel - TWEL_SATURATION_EPS


def observe(
    bot,
    selections,
    *,
    now_ms: int,
    active_entry_cooldowns: set[tuple[int, str]] | None = None,
) -> dict[str, dict]:
    """Track consecutive completed planning cycles without affecting trading readiness."""
    active_entry_cooldowns = active_entry_cooldowns or set()
    previous = getattr(bot, "_forager_health_state", {})
    threshold_ms = (
        get_optional_config_value(
            getattr(bot, "config", {}),
            "logging.forager_no_entries_warning_minutes",
            DEFAULT_NO_ENTRIES_WARNING_MINUTES,
        )
        * 60_000
    )
    positions = getattr(bot, "positions", {})
    open_orders = getattr(bot, "open_orders", {})
    state = {}
    for pside, selection in selections.items():
        prior = previous.get(pside, {})
        prior_streaks = prior.get("exclusion_streaks", {})
        exclusions = selection["excluded_candidates"]
        streaks = {}
        persistent = []
        for row in exclusions:
            key = (row["symbol"], row["feature"], row["reason"])
            streak = prior_streaks.get(key, 0) + 1
            streaks[key] = streak
            if streak == EXCLUSION_WARNING_CYCLES:
                persistent.append(row)
        held = {
            symbol for symbol, sides in positions.items()
            if sides.get(pside, {}).get("size", 0.0) != 0.0
        }
        entry_side = "buy" if pside == "long" else "sell"
        working_entry = any(
            order.get("position_side") == pside
            and order.get("side") == entry_side
            and not order.get("reduce_only", order.get("reduceOnly", False))
            for symbol, orders in open_orders.items()
            if symbol not in held
            for order in orders
        )
        opened_position = bool(held - prior.get("held", held))
        selected = selection["selected_symbol_indices"]
        cooling_down = bool(selected) and all(
            (idx, pside) in active_entry_cooldowns for idx in selected
        )
        twel_saturated = _twel_saturated(bot, pside, selection)
        stalled = (
            threshold_ms > 0
            and selection["forager_mode"]
            and selection["slots_to_fill"] > 0
            and selection["candidate_count"] > 0
            and not selection["deferral_reason"]
            and not cooling_down
            and not twel_saturated
            and not working_entry
        )
        since_ms = prior.get("since_ms")
        last_warning_ms = prior.get("last_warning_ms")
        if not stalled or opened_position:
            since_ms = last_warning_ms = None
        if stalled and since_ms is None:
            since_ms = now_ms
        stall_ms = now_ms - since_ms if since_ms is not None else 0
        warning = stalled and stall_ms >= threshold_ms
        warning_due = warning and (
            last_warning_ms is None or now_ms - last_warning_ms >= threshold_ms
        )
        state[pside] = {
            "held": held,
            "exclusion_streaks": streaks,
            "persistent_exclusions": persistent,
            "since_ms": since_ms,
            "last_warning_ms": now_ms if warning_due else last_warning_ms,
            "stall_ms": stall_ms,
            "stall_warning": warning,
            "stall_warning_due": warning_due,
        }
    bot._forager_health_state = state
    return state
