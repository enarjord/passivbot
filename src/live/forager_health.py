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


def effective_twel_entry_cap(
    raw_twel: float,
    enforcer_threshold_ratio: float | None = None,
) -> float:
    """Match Rust's per-side effective TWEL entry cap in orchestrator.rs."""
    raw = max(float(raw_twel), 0.0)
    threshold = _finite_number(enforcer_threshold_ratio)
    if threshold is not None and threshold > 0.0:
        return min(raw, raw * threshold)
    return raw


def _bot_twel_enforcer_threshold(bot, pside: str) -> float | None:
    bot_value = getattr(bot, "bot_value", None)
    if callable(bot_value):
        try:
            threshold = _finite_number(
                bot_value(pside, "risk_twel_enforcer_threshold_ratio")
            )
            if threshold is not None:
                return threshold
        except (KeyError, TypeError, ValueError):
            pass
    return _finite_number(
        get_optional_config_value(
            getattr(bot, "config", {}),
            f"bot.{pside}.risk.total_exposure_enforcer.threshold_ratio",
            None,
        )
    )


def _symbol_min_entry_cost(symbol_input: dict) -> float | None:
    """Return the price-independent minimum quote notional for an entry on ``symbol_input``.

    Only ``exchange.min_cost`` is used here because passive entries can execute
    below the current bid (long) and exchange minimum-quantity floors depend on
    the candidate's actual execution price rather than a proxy touch price.
    """
    exchange = symbol_input.get("exchange")
    if isinstance(exchange, dict):
        min_cost = _finite_number(exchange.get("min_cost"))
        if min_cost is not None and min_cost > 0.0:
            return min_cost
    return None


def _min_candidate_entry_exposure(
    candidate_symbols: list[dict], balance: float
) -> float | None:
    """Return the smallest price-independent minimum entry exposure across candidates.

    Returns ``None`` if there are no candidates or any candidate lacks a known
    positive exchange ``min_cost``, so unknown or quantity-floored inputs never
    over-suppress genuine entry stalls.
    """
    if not candidate_symbols or balance <= 0.0:
        return None
    exposures: list[float] = []
    for symbol_input in candidate_symbols:
        min_cost = _symbol_min_entry_cost(symbol_input)
        if min_cost is None:
            return None
        exposure = min_cost / balance
        if not math.isfinite(exposure) or exposure <= 0.0:
            return None
        exposures.append(exposure)
    return min(exposures) if exposures else None


def twel_saturated_from_orchestrator_input(
    orchestrator_input: dict | None,
    *,
    selected_symbol_indices: dict[str, list[int]] | None = None,
    planned_orders: list[dict] | None = None,
) -> dict[str, bool]:
    """Compute per-side effective TWEL entry-cap saturation from one orchestrator input cohort.

    A side is saturated when remaining effective TWEL headroom (after held
    positions and any planned held-position entries from the same Rust pass) is
    exhausted or strictly below the smallest minimum executable entry exposure
    among the side's selected (or flat tradable) candidates.
    """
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
        raw_twel = _finite_number(side_bp.get("total_wallet_exposure_limit_ratio"))
        if raw_twel is None:
            continue
        entry_cap = effective_twel_entry_cap(
            raw_twel,
            side_bp.get("risk_twel_enforcer_threshold_ratio"),
        )
        if entry_cap <= 0.0:
            result[pside] = True
            continue
        if balance is None or balance <= 0.0:
            continue
        current_twe = 0.0
        symbols_by_idx: dict[int, dict] = {}
        held_indices: set[int] = set()
        flat_tradable_symbols: list[dict] = []
        for fallback_idx, symbol_input in enumerate(symbols):
            if not isinstance(symbol_input, dict):
                continue
            raw_idx = symbol_input.get("symbol_idx")
            sym_idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else fallback_idx
            symbols_by_idx[sym_idx] = symbol_input
            pos = (symbol_input.get(pside) or {}).get("position") or {}
            size = _finite_number(pos.get("size", 0.0))
            price = _finite_number(pos.get("price", 0.0))
            c_mult = _finite_number((symbol_input.get("exchange") or {}).get("c_mult"))
            if size is not None and size != 0.0:
                held_indices.add(sym_idx)
                if price is not None and price > 0.0 and c_mult is not None and c_mult > 0.0:
                    exposure = abs(size) * price * c_mult / balance
                    if math.isfinite(exposure):
                        current_twe += exposure
            elif symbol_input.get("tradable", True) is not False:
                flat_tradable_symbols.append(symbol_input)
        planned_held_entry_exposure = 0.0
        has_planned_flat_entry = False
        if isinstance(planned_orders, (list, tuple)):
            for order in planned_orders:
                if not isinstance(order, dict):
                    continue
                if order.get("pside") != pside:
                    continue
                if not str(order.get("order_type") or "").startswith("entry_"):
                    continue
                sym_idx = order.get("symbol_idx")
                qty = _finite_number(order.get("qty"))
                price = _finite_number(order.get("price"))
                if qty is None or price is None or qty == 0.0 or price <= 0.0:
                    continue
                if sym_idx not in held_indices:
                    has_planned_flat_entry = True
                    continue
                if sym_idx not in symbols_by_idx:
                    continue
                c_mult = _finite_number(
                    (symbols_by_idx[sym_idx].get("exchange") or {}).get("c_mult")
                )
                if c_mult is None or c_mult <= 0.0:
                    continue
                order_book = symbols_by_idx[sym_idx].get("order_book")
                touch = (
                    _finite_number(order_book.get("ask" if pside == "long" else "bid"))
                    if isinstance(order_book, dict)
                    else None
                )
                # Rust's TWEL gate values market entries at executable touch
                # (ask for long, bid for short) and limit entries at order price.
                execution_type = str(order.get("execution_type") or "").lower()
                if execution_type == "market":
                    valuation_price = touch if touch is not None and touch > 0.0 else price
                elif execution_type == "limit":
                    valuation_price = price
                else:
                    valuation_price = (
                        min(price, touch) if touch is not None and touch > 0.0 else price
                    )
                exposure = abs(qty) * valuation_price * c_mult / balance
                if math.isfinite(exposure):
                    planned_held_entry_exposure += exposure
        if has_planned_flat_entry:
            result[pside] = False
            continue
        remaining_headroom = entry_cap - (current_twe + planned_held_entry_exposure)
        if remaining_headroom <= TWEL_SATURATION_EPS:
            result[pside] = True
            continue
        selected = (
            selected_symbol_indices.get(pside)
            if isinstance(selected_symbol_indices, dict)
            else None
        )
        if selected:
            if all(idx in symbols_by_idx for idx in selected):
                candidate_symbols = [
                    symbols_by_idx[idx] for idx in selected if idx not in held_indices
                ]
            else:
                candidate_symbols = []
        else:
            candidate_symbols = flat_tradable_symbols
        min_entry_exposure = _min_candidate_entry_exposure(candidate_symbols, balance)
        result[pside] = (
            min_entry_exposure is not None
            and remaining_headroom < min_entry_exposure - TWEL_SATURATION_EPS
        )
    return result


def _twel_saturated(bot, pside: str, selection: dict) -> bool:
    explicit = selection.get("twel_saturated")
    if isinstance(explicit, bool):
        return explicit
    threshold = _bot_twel_enforcer_threshold(bot, pside)
    twel_ratio = _finite_number(selection.get("twel_ratio"))
    if twel_ratio is not None:
        cap_ratio = (
            min(1.0, threshold)
            if threshold is not None and threshold > 0.0
            else 1.0
        )
        return twel_ratio >= cap_ratio - TWEL_SATURATION_EPS

    raw_twel = None
    bot_value = getattr(bot, "bot_value", None)
    if callable(bot_value):
        try:
            raw_twel = _finite_number(bot_value(pside, "total_wallet_exposure_limit_ratio"))
        except (KeyError, TypeError, ValueError):
            raw_twel = None
    if raw_twel is None:
        raw_twel = _finite_number(
            get_optional_config_value(
                getattr(bot, "config", {}),
                f"bot.{pside}.risk.total_wallet_exposure_limit_ratio",
                None,
            )
        )
    if raw_twel is None:
        return False
    entry_cap = effective_twel_entry_cap(raw_twel, threshold)
    if entry_cap <= 0.0:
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
    held_symbols: set[str] = set()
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
        held_symbols.add(symbol)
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
    remaining_headroom = entry_cap - current_twe
    if remaining_headroom <= TWEL_SATURATION_EPS:
        return True
    min_costs = getattr(bot, "min_costs", None)
    if isinstance(min_costs, dict) and min_costs:
        raw_candidates = selection.get("selected_symbols")
        if not raw_candidates:
            approved = getattr(bot, "approved_coins_minus_ignored_coins", None)
            raw_candidates = approved.get(pside) if isinstance(approved, dict) else None
        candidate_symbols = [
            sym
            for sym in (raw_candidates or ())
            if isinstance(sym, str) and sym not in held_symbols
        ]
        if candidate_symbols:
            min_exposures: list[float] = []
            for sym in candidate_symbols:
                cost = _finite_number(min_costs.get(sym))
                if cost is None or cost <= 0.0:
                    min_exposures = []
                    break
                exposure = cost / balance
                if not math.isfinite(exposure) or exposure <= 0.0:
                    min_exposures = []
                    break
                min_exposures.append(exposure)
            if min_exposures and remaining_headroom < min(min_exposures) - TWEL_SATURATION_EPS:
                return True
    return False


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
