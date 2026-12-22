from __future__ import annotations

import json
import logging
import math
import sys
import time
from collections import Counter
from contextvars import ContextVar
from decimal import Decimal
from typing import Iterable, Optional

from live import event_emitters, order_quantities
from live.diagnostic_safety import bounded_exception_type
from live.event_bus import ReasonCodes
from live.events import run_diagnostic_step
from live.fresh_entry_eligibility import FreshEntryEligibilityTrace
from live.freshness import ACCOUNT_SURFACES
from live.order_churn_gate import (
    ChurnDecision,
    OrderChurnGateState,
    connector_supports_order_churn_gate,
    deterministic_one_to_one_matches,
    normalize_ideal_orders,
    order_cohort,
)
from passivbot_exceptions import FatalBotException
from pure_funcs import determine_side_from_order_tuple, filter_orders, shorten_custom_id
from utils import symbol_to_coin, ts_to_date, utc_ms as _utils_utc_ms


UNSCOPED_OPEN_ORDERS = "<unknown>"


def _passivbot_module():
    module = sys.modules.get("passivbot")
    if module is None:
        import passivbot as module  # type: ignore
    return module


def _pb_attr(name: str):
    return getattr(_passivbot_module(), name)


def _pb_const(name: str):
    return getattr(_passivbot_module(), name)


def _utc_ms() -> int:
    module = sys.modules.get("passivbot")
    if module is not None and hasattr(module, "utc_ms"):
        return int(module.utc_ms())
    return int(_utils_utc_ms())


def _order_churn_max_generation_gap_seconds(bot) -> float:
    """Return a cadence gap which includes the execution loop's quiet wait."""
    execution_delay = float(bot.live_value("execution_delay_seconds"))
    scheduled_wait = float(_pb_const("EXECUTION_SCHEDULED_WAIT_SECONDS"))
    return max(10.0, 3.0 * (execution_delay + scheduled_wait))


def _orders_removed_by_identity(before: list[dict], after: list[dict]) -> list[dict]:
    """Return objects removed by an existing filter without comparing mutable payloads."""
    remaining = Counter(id(order) for order in after)
    removed = []
    for order in before:
        order_id = id(order)
        if remaining[order_id] > 0:
            remaining[order_id] -= 1
        else:
            removed.append(order)
    return removed


def _trace_record(
    trace: FreshEntryEligibilityTrace | None,
    method: str,
    *args,
    **kwargs,
) -> FreshEntryEligibilityTrace | None:
    """Best-effort diagnostic recording which can never affect order reconciliation."""
    if trace is None:
        return None
    try:
        getattr(trace, method)(*args, **kwargs)
        return trace
    except Exception as exc:
        logging.debug(
            "[entry] fresh-entry eligibility trace disabled during reconciliation | "
            "method=%s error_type=%s",
            method,
            bounded_exception_type(exc),
        )
        return None


def _initialize_fresh_entry_trace(
    bot,
    ideal_orders: dict,
    actual_orders: dict[str, list[dict]],
) -> FreshEntryEligibilityTrace | None:
    """Build cycle-local diagnostic scope from already evaluated live symbols and orders."""
    trace: FreshEntryEligibilityTrace | None = FreshEntryEligibilityTrace()
    try:
        flat_ideal = [
            order
            for orders in ideal_orders.values()
            if isinstance(orders, list)
            for order in orders
            if isinstance(order, dict)
        ]
        flat_actual = [
            order
            for orders in actual_orders.values()
            if isinstance(orders, list)
            for order in orders
            if isinstance(order, dict)
        ]
        observed_pairs = {
            (str(order.get("symbol") or ""), str(order.get("position_side") or ""))
            for order in flat_ideal + flat_actual
            if order.get("symbol") and order.get("position_side") in {"long", "short"}
        }
        active_symbols = set(getattr(bot, "active_symbols", ()) or ())
        planning_snapshot = getattr(bot, "_current_planning_snapshot", None)
        active_symbols.update(getattr(planning_snapshot, "symbols", ()) or ())
        enabled = getattr(bot, "is_pside_enabled", None)
        if callable(enabled):
            for pside in ("long", "short"):
                try:
                    pside_enabled = bool(enabled(pside))
                except Exception:
                    pside_enabled = False
                if pside_enabled:
                    observed_pairs.update(
                        (str(symbol), pside) for symbol in active_symbols if symbol
                    )
        for symbol, pside in sorted(observed_pairs):
            trace.record_evaluated(symbol, pside)
        trace.record_ideal_orders(flat_ideal)
        trace.record_protective_orders(flat_ideal)
        for pair, count in dict(
            getattr(bot, "_fresh_entry_conversion_blocked_counts", {}) or {}
        ).items():
            if not isinstance(pair, tuple) or len(pair) != 2:
                continue
            trace.record_count(
                pair[0],
                pair[1],
                "blocked",
                count=int(count),
                reason="conversion_zero_or_duplicate",
            )
        return trace
    except Exception as exc:
        logging.debug(
            "[entry] fresh-entry eligibility trace initialization failed | error_type=%s",
            bounded_exception_type(exc),
        )
        return None


def add_to_recent_order_cancellations(bot, order):
    """Record a recently cancelled order to throttle repeated cancellations."""
    stamp = _utc_ms()
    bot.recent_order_cancellations.append(
        {**order, **{"execution_timestamp": stamp}}
    )
    from live.console_health import observe_order_write
    observe_order_write(bot, stamp)


def order_was_recently_cancelled(bot, order, max_age_ms=15_000) -> float:
    """Return remaining throttle delay if the order was cancelled within `max_age_ms`."""
    age_limit = _utc_ms() - max_age_ms
    bot.recent_order_cancellations = [
        x
        for x in bot.recent_order_cancellations
        if x["execution_timestamp"] > age_limit
    ]
    if matching := _pb_attr("order_has_match")(
        order,
        bot.recent_order_cancellations,
        tolerance_price=0.0,
        tolerance_qty=0.0,
    ):
        return max(0.0, (matching["execution_timestamp"] + max_age_ms) - _utc_ms())
    return 0.0


def order_matches_bot_cancellation(bot, order, max_age_ms=180_000) -> bool:
    """Return True when an exact recent bot cancellation strongly explains the disappearance."""
    age_limit = _utc_ms() - max_age_ms
    bot.recent_order_cancellations = [
        x
        for x in bot.recent_order_cancellations
        if x["execution_timestamp"] > age_limit
    ]
    return bool(
        _pb_attr("order_has_match")(
            order,
            bot.recent_order_cancellations,
            tolerance_price=0.0,
            tolerance_qty=0.0,
        )
    )


def add_to_recent_order_executions(bot, order):
    """Track newly created orders to limit duplicate submissions."""
    stamp = _utc_ms()
    bot.recent_order_executions.append({**order, **{"execution_timestamp": stamp}})
    from live.console_health import observe_order_write
    observe_order_write(bot, stamp)


def order_matches_recent_execution(bot, order, max_age_ms=180_000) -> bool:
    """Return True when an exact recent bot creation strongly explains a new open order."""
    age_limit = _utc_ms() - max_age_ms
    if not hasattr(bot, "recent_order_executions"):
        bot.recent_order_executions = []
    bot.recent_order_executions = [
        x for x in bot.recent_order_executions if x["execution_timestamp"] > age_limit
    ]
    return bool(
        _pb_attr("order_has_match")(
            order,
            bot.recent_order_executions,
            tolerance_price=0.0,
            tolerance_qty=0.0,
        )
    )


# A create stays in flight from transport admission until its reply is classified.
# An acknowledged create stays until its execution batch records it as a recent
# execution, which closes the gap while sibling creates are still awaited.
RECENT_CREATE_MAX_AGE_MS = 15_000
INFLIGHT_CREATE_MAX_AGE_MS = 60_000
INFLIGHT_CREATE_MAX_ENTRIES = 256


def _inflight_creates(bot) -> dict:
    registry = getattr(bot, "_inflight_order_creates", None)
    if not isinstance(registry, dict):
        registry = {}
        bot._inflight_order_creates = registry
    return registry


def register_inflight_create(bot, order: dict) -> None:
    """Track a create whose request entered transport and has no classified reply."""
    registry = _inflight_creates(bot)
    now_ms = _utc_ms()
    _prune_inflight_creates(registry, now_ms)
    while len(registry) >= INFLIGHT_CREATE_MAX_ENTRIES:
        registry.pop(next(iter(registry)))
    registry[id(order)] = {
        "order": order,
        "symbol": order.get("symbol"),
        "side": order.get("side"),
        "position_side": order.get("position_side"),
        "price": order.get("price"),
        "qty": order.get("qty"),
        "custom_id": extract_order_custom_id(order),
        "id": "",
        "admitted_ms": now_ms,
        "acknowledged": False,
    }


def inflight_create_registered(bot, order: dict) -> bool:
    registry = getattr(bot, "_inflight_order_creates", None)
    if not isinstance(registry, dict):
        return False
    entry = registry.get(id(order))
    return entry is not None and entry["order"] is order


def settle_inflight_create(bot, order: dict, *, acknowledged: bool, result=None) -> None:
    """Keep an acknowledged create until recorded; drop any other outcome at once."""
    if not inflight_create_registered(bot, order):
        return
    registry = bot._inflight_order_creates
    entry = registry[id(order)]
    if not acknowledged:
        registry.pop(id(order), None)
        return
    entry["acknowledged"] = True
    if isinstance(result, dict):
        entry["id"] = extract_order_exchange_id(result)
        result_custom_id = extract_order_custom_id(result)
        if (
            result_custom_id
            and entry["custom_id"]
            and canonical_passivbot_custom_id(result_custom_id)
            != canonical_passivbot_custom_id(entry["custom_id"])
        ):
            # A reply that names another client order cannot vouch for an echo.
            registry.pop(id(order), None)


def discard_inflight_create(bot, order: dict) -> None:
    if inflight_create_registered(bot, order):
        bot._inflight_order_creates.pop(id(order), None)


def discard_acknowledged_inflight_creates(bot) -> None:
    """Drop settled creates once their execution batch has finished recording them."""
    registry = getattr(bot, "_inflight_order_creates", None)
    if isinstance(registry, dict):
        for key in [key for key, entry in registry.items() if entry["acknowledged"]]:
            registry.pop(key, None)


def _prune_inflight_creates(registry: dict, now_ms: int) -> None:
    cutoff = now_ms - INFLIGHT_CREATE_MAX_AGE_MS
    for key in [key for key, entry in registry.items() if entry["admitted_ms"] <= cutoff]:
        registry.pop(key, None)


def _exact_number(value) -> Optional[float]:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def local_write_echo_matches(update: dict, local: dict, *, require_identity: bool) -> bool:
    """Return whether an order update exactly matches one local write.

    Symbol, side, position side (when both report one), price and quantity
    must be equal. Conflicting venue or canonical client IDs never match.
    ``require_identity`` additionally needs one shared venue or client ID.
    """
    if not isinstance(update, dict) or not isinstance(local, dict):
        return False
    for key in ("symbol", "side"):
        if not update.get(key) or str(update.get(key)) != str(local.get(key) or ""):
            return False
    update_pside, local_pside = update.get("position_side"), local.get("position_side")
    if update_pside and local_pside and str(update_pside) != str(local_pside):
        return False
    update_price, local_price = _exact_number(update.get("price")), _exact_number(
        local.get("price")
    )
    if update_price is None or update_price != local_price:
        return False
    update_qty = _exact_number(
        update.get("qty") if update.get("qty") not in (None, "") else update.get("amount")
    )
    local_qty = _exact_number(local.get("qty"))
    if update_qty is None or local_qty is None or abs(update_qty) != abs(local_qty):
        return False
    update_custom_id = canonical_passivbot_custom_id(extract_order_custom_id(update))
    local_custom_id = canonical_passivbot_custom_id(extract_order_custom_id(local))
    if update_custom_id and local_custom_id and update_custom_id != local_custom_id:
        return False
    update_id = extract_order_exchange_id(update)
    local_id = extract_order_exchange_id(local)
    if update_id and local_id and update_id != local_id:
        return False
    if require_identity:
        return bool(
            (update_custom_id and update_custom_id == local_custom_id)
            or (update_id and update_id == local_id)
        )
    return True


def order_matches_inflight_create(bot, order: dict, *, prune: bool = True) -> bool:
    """Return True when an update exactly echoes a create still awaiting its record."""
    registry = getattr(bot, "_inflight_order_creates", None)
    if not isinstance(registry, dict) or not registry:
        return False
    now_ms = _utc_ms()
    if prune:
        _prune_inflight_creates(registry, now_ms)
    cutoff = now_ms - INFLIGHT_CREATE_MAX_AGE_MS
    return any(
        entry["admitted_ms"] > cutoff
        and local_write_echo_matches(order, entry, require_identity=False)
        for entry in list(registry.values())
    )


def order_matches_local_write_identity(
    bot, order: dict, attribute: str, max_age_ms=180_000
) -> bool:
    """Return True when a recent local write shares this update's identity and shape."""
    from live import entry_confirmation

    cutoff = _utc_ms() - max_age_ms
    recent = getattr(bot, attribute, None) or ()
    cancel = attribute == "recent_order_cancellations"
    if cancel:
        ids, clients = order_identity_aliases(order)
        if len(ids) > 1 or len(clients) > 1:
            return False
    matched = False
    for row in list(recent)[-256:]:
        if (
            isinstance(row, dict)
            and int(row.get("execution_timestamp", 0) or 0) > cutoff
            and local_write_echo_matches(order, row, require_identity=True)
        ):
            if cancel and entry_confirmation.cancel_has_fill_evidence(bot, row):
                return False
            matched = True
    return matched


def local_order_open_orders_confirmed(bot, max_age_ms=15_000) -> bool:
    """Return True when recent local creates/cancels are reflected in the current open-orders view."""
    age_limit = _utc_ms() - max_age_ms
    if not hasattr(bot, "recent_order_cancellations"):
        bot.recent_order_cancellations = []
    if not hasattr(bot, "recent_order_executions"):
        bot.recent_order_executions = []
    bot.recent_order_cancellations = [
        x
        for x in bot.recent_order_cancellations
        if x["execution_timestamp"] > age_limit
    ]
    bot.recent_order_executions = [
        x for x in bot.recent_order_executions if x["execution_timestamp"] > age_limit
    ]
    order_has_match = _pb_attr("order_has_match")
    current_open_orders = [
        elm for sublist in bot.open_orders.values() for elm in sublist
    ]
    for cancelled in bot.recent_order_cancellations:
        if order_has_match(
            cancelled, current_open_orders, tolerance_price=0.0, tolerance_qty=0.0
        ):
            return False
    for created in bot.recent_order_executions:
        if order_has_match(
            created,
            bot.recent_order_cancellations,
            tolerance_price=0.0,
            tolerance_qty=0.0,
        ):
            continue
        if not order_has_match(
            created, current_open_orders, tolerance_price=0.0, tolerance_qty=0.0
        ):
            return False
    return True


def _write_identity(order: dict, result, action: str) -> tuple[str, str]:
    """Return the exact venue and canonical client identity of one write.

    A cancel is bound to the order it targeted. A create takes its venue id
    from the acknowledgment.
    """
    if isinstance(result, list) and len(result) == 1:
        result = result[0]
    reply = result if isinstance(result, dict) and action == "create" else {}
    exchange_id = extract_order_exchange_id(reply) or extract_order_exchange_id(order)
    client_id = extract_order_custom_id(order) or extract_order_custom_id(reply)
    return exchange_id, canonical_passivbot_custom_id(client_id) if client_id else ""


def write_reply_conflicts_with_target(
    order: dict, result, *, check_exchange_id: bool = True
) -> bool:
    """Return whether a reply names a different symbol, venue id, or client order than the target."""
    if not isinstance(result, dict):
        return False
    target_symbol = str(order.get("symbol") or "").strip() if isinstance(order, dict) else ""
    replied_symbol = result.get("symbol")
    if isinstance(replied_symbol, str):
        replied_symbol = replied_symbol.strip()
    elif replied_symbol is not None:
        return True
    if target_symbol and replied_symbol and replied_symbol != target_symbol:
        return True
    checks = (
        (
            (extract_order_exchange_id, str),
            (extract_order_custom_id, canonical_passivbot_custom_id),
        )
        if check_exchange_id
        else ((extract_order_custom_id, canonical_passivbot_custom_id),)
    )
    for extract, canonical in checks:
        target, replied = extract(order), extract(result)
        if target and replied and canonical(target) != canonical(replied):
            return True
    return False


def _row_identity_state(identity: tuple[str, str], row: dict) -> str:
    """Classify an open-order row against one write's (exchange_id, client_id).

    Returns ``"exact"`` when at least one identifier matches and neither conflicts,
    ``"conflict"`` when one matches while the other contradicts, and ``"none"``
    when neither matches.
    """
    exchange_id, client_id = identity
    row_id = extract_order_exchange_id(row)
    raw_row_client = extract_order_custom_id(row)
    row_client = canonical_passivbot_custom_id(raw_row_client) if raw_row_client else ""
    id_match = bool(exchange_id and row_id and exchange_id == row_id)
    id_conflict = bool(exchange_id and row_id and exchange_id != row_id)
    client_match = bool(client_id and row_client and client_id == row_client)
    client_conflict = bool(client_id and row_client and client_id != row_client)
    if (id_match and client_conflict) or (client_match and id_conflict):
        return "conflict"
    if id_match or client_match:
        return "exact"
    return "none"


def _row_has_identity(identity: tuple[str, str], row: dict) -> bool:
    return _row_identity_state(identity, row) == "exact"


def record_write_fill_proof(bot, order: dict, action: str, result) -> None:
    """Register a narrowly confirmed write that a later open-order snapshot must prove.

    Only an open-order surface refreshed after the write may inspect it, and
    the obligation stays until that snapshot proves it or requests fills.
    """
    obligations = getattr(bot, "_write_fill_proofs", None)
    if obligations is None:
        obligations = bot._write_fill_proofs = []
    obligations.append(
        dict(
            action=action,
            symbol=order.get("symbol"),
            identity=_write_identity(order, result, action),
            order=order,
            min_epoch=int(bot._ensure_freshness_ledger().epoch) + 1,
        )
    )


def order_zero_fill(row: dict) -> bool | None:
    """A connector override or executed status defeats even a numeric zero."""
    if row.get("_passivbot_cancel_requires_full_authoritative_confirmation"):
        return False
    if str(row.get("status")).strip().lower() in {"filled", "closed", "partially_filled"}:
        return False
    return order_quantities.zero_fill(row)


def cancel_target_has_fill_evidence(order: dict) -> bool:
    """Plans can retain a partial marker without the original exchange quantities."""
    return bool(order.get("_working_partial")) or order_zero_fill(order) is False


def local_writes_lack_fill_proof(bot) -> bool:
    """Discharge write proofs that this open-order snapshot can inspect.

    A cancelled order must be absent by exact identity. A created order's
    exact-identity row must report zero fill; a row without fill fields
    counts only for a post-only create. Returns True when any inspected
    write is unproven, so the caller requests balance, positions, open
    orders and fills.
    """
    obligations = getattr(bot, "_write_fill_proofs", None)
    if not obligations:
        return False
    snapshot_epoch = bot._ensure_freshness_ledger().surface_epoch("open_orders")
    kept, unproven = [], False
    for obligation in obligations:
        if snapshot_epoch < obligation["min_epoch"]:
            # This snapshot may predate the write and cannot prove it.
            kept.append(obligation)
            continue
        # Venue order ids are unique only within a symbol on some exchanges.
        rows = bot.open_orders.get(obligation["symbol"], []) if obligation["symbol"] else []
        matches = []
        identity_conflict = False
        for row in rows:
            state = _row_identity_state(obligation["identity"], row)
            if state == "conflict":
                identity_conflict = True
            elif state == "exact":
                matches.append(row)
        if identity_conflict:
            unproven = True
            continue
        if obligation["action"] == "cancel":
            unproven = (
                unproven
                or bool(matches)
                or not any(obligation["identity"])
                or not obligation["symbol"]
            )
            continue
        proofs = [order_zero_fill(row) for row in matches]
        proven = bool(proofs) and all(
            proof is True
            or (proof is None and bot._create_order_is_post_only(obligation["order"]))
            for proof in proofs
        )
        unproven = unproven or not proven
    bot._write_fill_proofs = kept
    return unproven


def ordinary_create_recovery_blocks(bot, order) -> bool:
    recovery = getattr(getattr(bot, "cca", None), "ordinary_create_recovery", None)
    blocks_order = getattr(recovery, "blocks_order", None)
    if callable(blocks_order):
        return blocks_order(order)
    pending = getattr(bot, "_ordinary_create_recovery_pending", None)
    return callable(pending) and pending()


def close_snapshot_blocker(bot, snapshot, *, require_fill_confirmation=True):
    """Share the account proof for close sequencing and uncovered-close priority."""
    def blocked(reason, *, surface=None):
        proof = {"reason": reason}
        if surface is not None:
            proof["surface"] = surface
        return proof

    if snapshot is None:
        return blocked("planning_snapshot_missing")
    generation = getattr(snapshot, "account_invalidation_generation", None)
    if generation is None:
        return blocked("account_generation_missing")
    if generation != getattr(bot, "_account_invalidation_generation", 0):
        return blocked("account_generation_changed")

    surfaces = ("positions", "open_orders")
    stamps = {stamp.name: stamp for stamp in getattr(snapshot, "surfaces", ())}
    if any(name not in stamps for name in surfaces):
        return blocked("missing_snapshot_surfaces")
    ledger = bot._ensure_freshness_ledger()
    if ledger.epoch != getattr(snapshot, "epoch", None):
        return blocked("account_epoch_changed")
    pending = getattr(bot, "_authoritative_pending_confirmations", {}) or {}
    for name, epoch in pending.items():
        if name == "fills" and not require_fill_confirmation:
            continue
        if ledger.surface_epoch(name) < epoch:
            return blocked(
                "authoritative_confirmation_pending",
                surface=name if name in ACCOUNT_SURFACES else "other",
            )
    for name in surfaces:
        stamp = stamps[name]
        if stamp.updated_ms <= 0 or stamp.epoch < max(1, stamp.min_epoch):
            return blocked("snapshot_surface_unconfirmed", surface=name)
        if ledger.surface_epoch(name) != stamp.epoch:
            return blocked("surface_epoch_changed", surface=name)
        if getattr(bot, "exchange", None) == "hyperliquid" and stamp.signature is None:
            return blocked("surface_signature_missing", surface=name)
        if ledger.surface_signature(name) != stamp.signature:
            return blocked("surface_signature_changed", surface=name)

    return None


def _confirmed_recent_close(bot, recent):
    """Only a unique, unfilled venue row can relax duplicate suppression."""
    identity = _write_identity(recent, None, "create")
    if not identity[0] or close_snapshot_blocker(
        bot, getattr(bot, "_current_planning_snapshot", None)
    ):
        return False
    matches = [
        row for row in getattr(bot, "fetched_open_orders", ()) or ()
        if isinstance(row, dict) and row.get("symbol") == recent["symbol"]
        and _row_identity_state(identity, row) != "none"
    ]
    return (
        len(matches) == 1
        and matches[0].get("position_side") == recent["position_side"]
        and local_write_echo_matches(matches[0], recent, require_identity=True)
        and order_zero_fill(matches[0]) is True
    )


def _distinct_close_level(bot, order, recent):
    from live.realized_close_admission import is_strategy_take_profit

    if not all(
        row.get("reduce_only") is True and row.get("type") == "limit"
        and row.get("execution_priority", "ordinary") == "ordinary"
        and "residual_order_ref" not in row and is_strategy_take_profit(row)
        for row in (order, recent)
    ):
        return False
    for field, steps in (("price", "price_steps"), ("qty", "qty_steps")):
        step = _exact_number(getattr(bot, steps, {}).get(order["symbol"]))
        if step and step > 0 and round(order[field] / step) != round(recent[field] / step):
            return _confirmed_recent_close(bot, recent)
    return False


def order_was_recently_updated(bot, order, max_age_ms=RECENT_CREATE_MAX_AGE_MS) -> float:
    """Keep the fuzzy retry guard unless a distinct strategy level is proven."""
    now = _utc_ms()
    bot.recent_order_executions = [
        x for x in bot.recent_order_executions if x["execution_timestamp"] > now - max_age_ms
    ]
    matches = _pb_attr("orders_matching")
    for recent in bot.recent_order_executions:
        if matches(order, recent) and not _distinct_close_level(bot, order, recent):
            return recent["execution_timestamp"] + max_age_ms - now
    return 0.0


_CLIENT_ID_FIELDS = (
    "custom_id",
    "customId",
    "client_order_id",
    "clientOrderId",
    "client_oid",
    "clientOid",
    "order_link_id",
    "orderLinkId",
    "clOrdId",
    "cloid",
    "text",
)
_EXCHANGE_ID_FIELDS = ("id", "order_id", "orderId", "orderID", "ordId")


def _identity_values(order, fields):
    if isinstance(order, dict):
        for source in (order, order.get("info")):
            if isinstance(source, dict):
                for key in fields:
                    value = source.get(key)
                    if value not in (None, ""):
                        yield str(value)


def extract_order_custom_id(order: dict) -> str:
    """Return the first normalized client/custom order id from unified or raw fields."""
    return next(_identity_values(order, _CLIENT_ID_FIELDS), "")


def extract_order_exchange_id(order: dict) -> str:
    """Return the exchange-assigned order id from unified or raw fields."""
    return next(_identity_values(order, _EXCHANGE_ID_FIELDS), "")


def order_identity_aliases(order):
    """Collect every reported identity, including aliases hidden by unified fields."""
    return set(_identity_values(order, _EXCHANGE_ID_FIELDS)), {
        canonical_passivbot_custom_id(value) for value in _identity_values(order, _CLIENT_ID_FIELDS)
    }


def ema_entry_cancellation_order_key(
    order: dict,
) -> Optional[tuple[str, str, str, str]]:
    """Return a strong identity for an already-proven resting entry.

    Degraded-mode cancellation is an exception to manual ownership, so price/qty
    similarity is deliberately insufficient: an exchange or client order id must
    prove that the cancellation still targets the same order.
    """
    if not isinstance(order, dict):
        return None
    symbol = str(order.get("symbol") or "")
    pside = str(order.get("position_side") or order.get("positionSide") or "")
    if not symbol or pside not in ("long", "short"):
        return None
    exchange_id = extract_order_exchange_id(order)
    if exchange_id:
        return (symbol, pside, "exchange_id", exchange_id)
    custom_id = canonical_passivbot_custom_id(extract_order_custom_id(order))
    if custom_id:
        return (symbol, pside, "client_id", custom_id)
    return None


def ema_entry_cancellation_order_keys(
    order: dict,
) -> set[tuple[str, str, str, str]]:
    """Return every strong identity alias for an already-proven resting entry."""
    if not isinstance(order, dict):
        return set()
    symbol = str(order.get("symbol") or "")
    pside = str(order.get("position_side") or order.get("positionSide") or "")
    if not symbol or pside not in ("long", "short"):
        return set()
    keys: set[tuple[str, str, str, str]] = set()
    exchange_id = extract_order_exchange_id(order)
    if exchange_id:
        keys.add((symbol, pside, "exchange_id", exchange_id))
    custom_id = canonical_passivbot_custom_id(extract_order_custom_id(order))
    if custom_id:
        keys.add((symbol, pside, "client_id", custom_id))
    return keys


def canonical_passivbot_custom_id(custom_id: str) -> str:
    """Normalize broker/exchange wrappers around Passivbot custom ids."""
    if not custom_id:
        return ""
    custom_id = str(custom_id)
    marker = _pb_attr("_TYPE_MARKER_RE").search(custom_id)
    if marker:
        return custom_id[marker.start() :]
    return custom_id


def extract_order_reduce_only(order: dict) -> Optional[bool]:
    if not isinstance(order, dict):
        return None
    for source in (order, order.get("info", {})):
        if not isinstance(source, dict):
            continue
        for key in ("reduce_only", "reduceOnly"):
            if key not in source:
                continue
            value = source[key]
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in {"true", "1", "yes", "y"}:
                    return True
                if normalized in {"false", "0", "no", "n"}:
                    return False
                return None
            if isinstance(value, (int, float)) and value in {0, 1}:
                return bool(value)
            return None
    return None


def extract_order_remaining_qty(order: dict) -> Optional[float]:
    """Return authoritative remaining open quantity, or None when unproven."""
    if not isinstance(order, dict):
        return None

    def get_number(key: str) -> Optional[float]:
        for source in (order, order.get("info", {})):
            if not isinstance(source, dict) or key not in source:
                continue
            value = source.get(key)
            if value in (None, ""):
                continue
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                return None
            return parsed if math.isfinite(parsed) and parsed >= 0.0 else None
        return None

    remaining = get_number("remaining")
    amount = get_number("amount")
    filled = get_number("filled")
    if remaining is not None:
        if amount is not None and filled is not None:
            if filled > amount or remaining > amount:
                return None
            derived = max(0.0, amount - filled)
            scale = max(1.0, remaining, amount, filled)
            if abs(remaining - derived) > scale * 1e-10:
                return None
        return remaining
    if amount is not None and filled is not None:
        return max(0.0, amount - filled) if filled <= amount else None
    # Locally normalized/fake order fixtures may expose only qty. Treat it as
    # authoritative only when no original-amount fields are present.
    if amount is None and filled is None:
        return get_number("qty")
    return None


def extract_order_float(order: dict, candidates: tuple[str, ...]) -> Optional[float]:
    if not isinstance(order, dict):
        return None
    for source in (order, order.get("info", {})):
        if not isinstance(source, dict):
            continue
        for key in candidates:
            value = source.get(key)
            if value in (None, ""):
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return None


def order_identity_fingerprint(order: dict, pb_type: str) -> Optional[dict]:
    if not isinstance(order, dict) or not pb_type or pb_type == "unknown":
        return None
    reduce_only = extract_order_reduce_only(order)
    qty = extract_order_float(order, ("qty", "amount", "size"))
    price = extract_order_float(order, ("price",))
    symbol = order.get("symbol")
    side = order.get("side")
    position_side = order.get("position_side") or order.get("positionSide")
    if any(
        x in (None, "") for x in (symbol, side, position_side, reduce_only, qty, price)
    ):
        return None
    return {
        "symbol": str(symbol),
        "side": str(side).lower(),
        "position_side": str(position_side).lower(),
        "reduce_only": bool(reduce_only),
        "pb_type": str(pb_type),
        "qty": round(abs(float(qty)), 12),
        "price": round(float(price), 12),
    }


def _record_status_rank(status: str) -> int:
    return {
        "submitted": 0,
        "legacy": 1,
        "create_error_ambiguous": 2,
        "open_snapshot_confirmed": 3,
        "acknowledged": 4,
    }.get(str(status or ""), 0)


def _records_refer_to_same_order(a: dict, b: dict) -> bool:
    a_exchange_id = str(a.get("exchange_id") or "")
    b_exchange_id = str(b.get("exchange_id") or "")
    if a_exchange_id and b_exchange_id and a_exchange_id == b_exchange_id:
        return True
    a_custom_id = str(a.get("canonical_custom_id") or "")
    b_custom_id = str(b.get("canonical_custom_id") or "")
    if a_custom_id and b_custom_id and a_custom_id == b_custom_id:
        return True
    if (a_exchange_id and b_exchange_id) or (a_custom_id and b_custom_id):
        return False
    a_fingerprint = a.get("fingerprint")
    b_fingerprint = b.get("fingerprint")
    return bool(a_fingerprint and b_fingerprint and a_fingerprint == b_fingerprint)


def _merge_emitted_order_record(existing: dict, incoming: dict) -> dict:
    merged = dict(existing)
    for key, value in incoming.items():
        if value not in (None, "", []):
            merged[key] = value
    if existing.get("timestamp") not in (None, ""):
        merged["timestamp"] = int(existing["timestamp"])
    if _record_status_rank(existing.get("status")) > _record_status_rank(
        incoming.get("status")
    ):
        merged["status"] = existing.get("status")
    return merged


def build_emitted_order_record(
    bot, order: dict, emitted_ts: int, *, status: str = "acknowledged"
) -> Optional[dict]:
    custom_id = extract_order_custom_id(order)
    custom_id_to_snake = _pb_attr("custom_id_to_snake")
    pb_type = (
        custom_id_to_snake(custom_id)
        if custom_id
        else bot._resolve_pb_order_type(order)
    )
    if not pb_type or pb_type == "unknown":
        pb_type = bot._resolve_pb_order_type(order)
    record = {
        "timestamp": int(emitted_ts),
        "exchange_id": extract_order_exchange_id(order),
        "custom_id": custom_id,
        "canonical_custom_id": canonical_passivbot_custom_id(custom_id),
        "pb_type": pb_type if pb_type and pb_type != "unknown" else "",
        "status": str(status or "acknowledged"),
    }
    record["fingerprint"] = order_identity_fingerprint(order, record["pb_type"])
    if record["fingerprint"]:
        record.update(record["fingerprint"])
    order_ts = order.get("timestamp") if isinstance(order, dict) else None
    if order_ts not in (None, ""):
        try:
            record["order_timestamp"] = int(float(order_ts))
        except (TypeError, ValueError):
            pass
    if not (
        record["exchange_id"] or record["canonical_custom_id"] or record["fingerprint"]
    ):
        return None
    return record


def emitted_order_records(bot) -> list[dict]:
    """Return recent emitted order records, upgrading legacy custom-id maps if needed."""
    records = getattr(bot, "orders_emitted_to_exchange", [])
    if isinstance(records, dict):
        upgraded = []
        for custom_id, timestamp in records.items():
            custom_id = str(custom_id)
            upgraded.append(
                {
                    "timestamp": int(timestamp),
                    "exchange_id": "",
                    "custom_id": custom_id,
                    "canonical_custom_id": canonical_passivbot_custom_id(custom_id),
                    "pb_type": _pb_attr("custom_id_to_snake")(custom_id),
                    "status": "legacy",
                    "fingerprint": None,
                }
            )
        bot.orders_emitted_to_exchange = upgraded
        return upgraded
    if not isinstance(records, list):
        bot.orders_emitted_to_exchange = []
        return []
    return records


def _emitted_record_matches_open_order(record: dict, order: dict) -> bool:
    """Return whether overlapping durable identities agree for an open order."""
    if not isinstance(record, dict) or not isinstance(order, dict):
        return False
    record_exchange_id = str(record.get("exchange_id") or "")
    record_custom_id = str(record.get("canonical_custom_id") or "")
    order_exchange_id = extract_order_exchange_id(order)
    order_custom_id = canonical_passivbot_custom_id(extract_order_custom_id(order))
    comparisons = []
    if record_exchange_id and order_exchange_id:
        comparisons.append(record_exchange_id == order_exchange_id)
    if record_custom_id and order_custom_id:
        comparisons.append(record_custom_id == order_custom_id)
    return bool(comparisons) and all(comparisons)


def prune_emitted_order_custom_ids(bot, now_ts: int) -> None:
    """Drop expired emitted records while retaining identities of open orders."""
    now_ts = int(now_ts)
    acknowledged_cutoff_ts = now_ts - _pb_const("FOREIGN_PASSIVBOT_LOOKBACK_MS")
    ambiguous_cutoff_ts = now_ts - _pb_const(
        "FOREIGN_PASSIVBOT_AMBIGUOUS_CREATE_LOOKBACK_MS"
    )
    short_lived_statuses = {"submitted", "create_error_ambiguous"}
    open_orders_by_symbol = getattr(bot, "open_orders", {}) or {}
    active_open_orders = []
    if isinstance(open_orders_by_symbol, dict):
        active_open_orders = [
            order
            for orders in open_orders_by_symbol.values()
            if isinstance(orders, list)
            for order in orders
            if isinstance(order, dict)
        ]
    kept = []
    for record in emitted_order_records(bot):
        status = str(record.get("status") or "")
        cutoff_ts = (
            ambiguous_cutoff_ts
            if status in short_lived_statuses
            else acknowledged_cutoff_ts
        )
        still_open = status not in short_lived_statuses and any(
            _emitted_record_matches_open_order(record, order)
            for order in active_open_orders
        )
        if int(record.get("timestamp", 0)) >= cutoff_ts or still_open:
            kept.append(record)
    bot.orders_emitted_to_exchange = kept


def prune_foreign_passivbot_seen(bot, now_ts: int) -> None:
    """Drop old foreign Passivbot detections outside the rolling stop window."""
    cutoff_ts = int(now_ts) - _pb_const("FOREIGN_PASSIVBOT_WINDOW_MS")
    bot.foreign_passivbot_seen = {
        cid: ts
        for cid, ts in getattr(bot, "foreign_passivbot_seen", {}).items()
        if int(ts) >= cutoff_ts
    }


def record_emitted_order_custom_id(
    bot,
    order: dict,
    emitted_ts: Optional[int] = None,
    *,
    status: str = "acknowledged",
) -> None:
    """Remember an acknowledged or ambiguous create so later refreshes can adopt it."""
    if emitted_ts is None:
        emitted_ts = (
            int(bot.get_exchange_time())
            if hasattr(bot, "get_exchange_time")
            else _utc_ms()
        )
    record = build_emitted_order_record(bot, order, emitted_ts, status=status)
    if record is None:
        return
    if not hasattr(bot, "orders_emitted_to_exchange"):
        bot.orders_emitted_to_exchange = []
    records = emitted_order_records(bot)
    for idx, existing in enumerate(records):
        if _records_refer_to_same_order(existing, record):
            records[idx] = _merge_emitted_order_record(existing, record)
            return
    records.append(record)


def foreign_passivbot_detection_key(
    bot, order: dict, custom_id: str, pb_type: str
) -> str:
    exchange_id = extract_order_exchange_id(order)
    if exchange_id:
        return f"id:{exchange_id}"
    canonical_custom_id = canonical_passivbot_custom_id(custom_id)
    if canonical_custom_id:
        return f"cid:{canonical_custom_id}"
    fingerprint = order_identity_fingerprint(order, pb_type)
    if fingerprint:
        return "fp:" + json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))
    return f"unknown:{custom_id}"


def order_matches_recent_emitted_record(
    bot,
    order: dict,
    custom_id: str,
    pb_type: str,
    order_ts: int,
    consumed_record_indices: set[int],
) -> bool:
    exchange_id = extract_order_exchange_id(order)
    canonical_custom_id = canonical_passivbot_custom_id(custom_id)
    fingerprint = order_identity_fingerprint(order, pb_type)
    for idx, record in enumerate(emitted_order_records(bot)):
        if idx in consumed_record_indices:
            continue
        record_exchange_id = record.get("exchange_id") or ""
        if exchange_id and record_exchange_id and exchange_id == record_exchange_id:
            consumed_record_indices.add(idx)
            adopt_open_order_as_emitted_record(bot, idx, order, order_ts)
            return True
        record_custom_id = record.get("canonical_custom_id") or ""
        if (
            canonical_custom_id
            and record_custom_id
            and canonical_custom_id == record_custom_id
        ):
            consumed_record_indices.add(idx)
            adopt_open_order_as_emitted_record(bot, idx, order, order_ts)
            return True
        if exchange_id and record_exchange_id:
            continue
        if canonical_custom_id and record_custom_id:
            continue
        record_fingerprint = record.get("fingerprint")
        record_ts = int(record.get("timestamp", 0))
        if (
            fingerprint
            and record_fingerprint
            and fingerprint == record_fingerprint
            and abs(int(order_ts) - record_ts)
            <= _pb_const("FOREIGN_PASSIVBOT_FINGERPRINT_MATCH_MS")
        ):
            consumed_record_indices.add(idx)
            adopt_open_order_as_emitted_record(bot, idx, order, order_ts)
            return True
    return False


def adopt_open_order_as_emitted_record(
    bot, record_idx: int, order: dict, order_ts: int
) -> None:
    """Upgrade a submitted/ambiguous record once an open-order snapshot confirms it."""
    records = emitted_order_records(bot)
    if record_idx < 0 or record_idx >= len(records):
        return
    incoming = build_emitted_order_record(
        bot, order, order_ts, status="open_snapshot_confirmed"
    )
    if incoming is None:
        return
    records[record_idx] = _merge_emitted_order_record(records[record_idx], incoming)


def emitted_order_match_diagnostics(
    bot, order: dict, custom_id: str, pb_type: str, order_ts: int
) -> str:
    """Return compact diagnostics for an unmatched Passivbot-marked open order."""
    exchange_id = extract_order_exchange_id(order)
    canonical_custom_id = canonical_passivbot_custom_id(custom_id)
    fingerprint = order_identity_fingerprint(order, pb_type)
    records = emitted_order_records(bot)
    status_counts: dict[str, int] = {}
    same_exchange_id = False
    same_custom_id = False
    same_fingerprint = False
    for record in records:
        status = str(record.get("status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
        record_exchange_id = str(record.get("exchange_id") or "")
        record_custom_id = str(record.get("canonical_custom_id") or "")
        if exchange_id and record_exchange_id and exchange_id == record_exchange_id:
            same_exchange_id = True
        if (
            canonical_custom_id
            and record_custom_id
            and canonical_custom_id == record_custom_id
        ):
            same_custom_id = True
        if fingerprint and record.get("fingerprint") == fingerprint:
            same_fingerprint = True
    status_summary = ",".join(
        f"{status}:{count}" for status, count in sorted(status_counts.items())
    )
    reduce_only = extract_order_reduce_only(order)
    qty = extract_order_float(order, ("qty", "amount", "size"))
    price = extract_order_float(order, ("price",))
    pside = order.get("position_side") or order.get("positionSide")
    return (
        f"reason=unmatched_passivbot_custom_id order_id={exchange_id or ''} "
        f"side={order.get('side') or ''} pside={pside or ''} qty={qty} price={price} "
        f"reduce_only={reduce_only} order_ts={ts_to_date(order_ts)} "
        f"emitted_records={len(records)} statuses={status_summary or 'none'} "
        f"match_id={same_exchange_id} match_custom_id={same_custom_id} "
        f"match_fingerprint={same_fingerprint}"
    )


async def stop_for_foreign_passivbot_orders(
    bot, detections: list[tuple[dict, str, str, int]], unique_count: int
) -> None:
    """Stop the bot after repeated evidence of a competing Passivbot writer."""
    if getattr(bot, "_foreign_passivbot_stop_requested", False):
        return
    bot._foreign_passivbot_stop_requested = True
    orders_summary = ", ".join(
        f"{symbol_to_coin(order.get('symbol'), verbose=False) or order.get('symbol')}"
        f":{pb_type}:{shorten_custom_id(custom_id)}"
        for order, pb_type, custom_id, _ in detections
    )
    logging.critical(
        "[safety] detected %s unique foreign Passivbot orders in the last %.1f minutes; "
        "stopping bot to avoid competing writers | latest=%s",
        unique_count,
        _pb_const("FOREIGN_PASSIVBOT_WINDOW_MS") / (60 * 1000),
        orders_summary,
    )
    bot.stop_signal_received = True
    if hasattr(bot, "stop_data_maintainers"):
        try:
            bot.stop_data_maintainers(verbose=False)
        except Exception as exc:
            logging.error(
                "[safety] failed to stop data maintainers | error_type=%s "
                "action=continue_foreign_writer_stop",
                bounded_exception_type(exc),
            )
    raise Exception("foreign Passivbot writer detected; stopping bot")


async def detect_foreign_passivbot_orders(bot, open_orders: list[dict]) -> None:
    """Detect newer Passivbot-managed open orders not emitted by this running bot instance."""
    if not hasattr(bot, "orders_emitted_to_exchange"):
        bot.orders_emitted_to_exchange = []
    if not hasattr(bot, "foreign_passivbot_seen"):
        bot.foreign_passivbot_seen = {}
    if not hasattr(bot, "_foreign_passivbot_stop_requested"):
        bot._foreign_passivbot_stop_requested = False
    now_ts = int(bot.get_exchange_time())
    bot_start_ts = int(getattr(bot, "bot_start_exchange_ts", now_ts))
    bot._prune_emitted_order_custom_ids(now_ts)
    bot._prune_foreign_passivbot_seen(now_ts)
    if not open_orders:
        return
    cutoff_ts = max(
        bot_start_ts + _pb_const("FOREIGN_PASSIVBOT_GRACE_MS"),
        now_ts - _pb_const("FOREIGN_PASSIVBOT_LOOKBACK_MS"),
    )
    custom_id_has_explicit_passivbot_marker = _pb_attr(
        "custom_id_has_explicit_passivbot_marker"
    )
    custom_id_to_snake = _pb_attr("custom_id_to_snake")
    new_detections: list[tuple[dict, str, str, int]] = []
    consumed_emitted_records: set[int] = set()
    for order in open_orders:
        ts_raw = order.get("timestamp")
        if ts_raw is None:
            continue
        try:
            order_ts = int(float(ts_raw))
        except Exception:
            continue
        if order_ts < cutoff_ts:
            continue
        custom_id = bot._extract_order_custom_id(order)
        if not custom_id:
            continue
        if not custom_id_has_explicit_passivbot_marker(custom_id):
            continue
        pb_type = custom_id_to_snake(custom_id)
        if not pb_type or pb_type == "unknown":
            continue
        if bot._order_matches_recent_emitted_record(
            order, custom_id, pb_type, order_ts, consumed_emitted_records
        ):
            continue
        detection_key = bot._foreign_passivbot_detection_key(order, custom_id, pb_type)
        if detection_key in bot.foreign_passivbot_seen:
            continue
        bot.foreign_passivbot_seen[detection_key] = order_ts
        new_detections.append((order, pb_type, custom_id, order_ts))
    if not new_detections:
        return
    passivbot_cls = _pb_attr("Passivbot")
    for order, pb_type, custom_id, order_ts in new_detections:
        diagnostics = emitted_order_match_diagnostics(
            bot, order, custom_id, pb_type, order_ts
        )
        logging.error(
            "[safety] detected foreign Passivbot order candidate | symbol=%s type=%s "
            "custom_id=%s ts=%s | %s",
            passivbot_cls._log_symbol(order.get("symbol")),
            pb_type,
            shorten_custom_id(custom_id),
            ts_to_date(order_ts),
            diagnostics,
        )
    if len(bot.foreign_passivbot_seen) >= _pb_const(
        "FOREIGN_PASSIVBOT_MAX_UNIQUE_PER_WINDOW"
    ):
        await bot._stop_for_foreign_passivbot_orders(
            new_detections, unique_count=len(bot.foreign_passivbot_seen)
        )


def mark_account_critical_state_dirty(
    bot,
    *,
    reason: str,
    symbols: Iterable[str] | None = None,
    source: str = "unknown",
    level: int = logging.DEBUG,
) -> None:
    """Force a coherent account-state refresh before the next execution cycle."""
    # Separate external account invalidations from intentional order-write confirmations.
    bot._account_invalidation_generation = (
        int(getattr(bot, "_account_invalidation_generation", 0) or 0) + 1
    )
    min_epoch = int(bot._ensure_freshness_ledger().epoch) + 1
    bot._request_authoritative_confirmation(ACCOUNT_SURFACES, min_epoch=min_epoch)
    bot.execution_scheduled = True
    normalized_symbols = sorted({str(symbol) for symbol in (symbols or []) if symbol})
    if normalized_symbols:
        if not hasattr(bot, "state_change_detected_by_symbol"):
            bot.state_change_detected_by_symbol = set()
        bot.state_change_detected_by_symbol.update(normalized_symbols)
    log_key = (
        str(source),
        str(reason),
        tuple(normalized_symbols[:8]),
        len(normalized_symbols),
        min_epoch,
    )
    now_ms = _utc_ms()
    last_key = getattr(bot, "_account_dirty_last_log_key", None)
    last_ms = int(getattr(bot, "_account_dirty_last_log_ms", 0) or 0)
    if log_key == last_key and now_ms - last_ms < 5_000:
        return
    bot._account_dirty_last_log_key = log_key
    bot._account_dirty_last_log_ms = now_ms
    passivbot_cls = _pb_attr("Passivbot")
    symbol_preview = (
        passivbot_cls._log_symbols(normalized_symbols, limit=6)
        if normalized_symbols
        else "unknown"
    )
    logging.log(
        level,
        "[state] account-critical refresh requested | source=%s | reason=%s | symbols=%s | required=%s | min_epoch=%s",
        source,
        reason,
        symbol_preview,
        ",".join(sorted(ACCOUNT_SURFACES)),
        min_epoch,
    )


def _begin_order_churn_generation(bot):
    state = getattr(bot, "_order_churn_gate_state", None)
    if not isinstance(state, OrderChurnGateState):
        state = OrderChurnGateState()
        bot._order_churn_gate_state = state
    return state, state.begin_generation()


def _deferral_preserves_churn_history(exc: BaseException) -> bool:
    """Benign pre-plan input retries are not exchange or order divergence."""
    return bool(getattr(exc, "preserves_churn_history", False))


def _record_ordinary_planning_failure(bot, state, generation):
    _emit_order_churn_evidence_summary(
        bot,
        state=state,
        generation=generation,
        reset=state.clear_history(),
        decisions=[ChurnDecision(False, "planning_failed")],
        symbols=getattr(bot, "active_symbols", []) or [],
        snapshot_status="skipped",
    )


def record_ordinary_planning_failure(bot, exc: BaseException | None = None):
    """End churn evidence continuity when planning fails before reconciliation.

    A benign pre-plan deferral keeps the existing history. Churn history resets
    on exchange or order divergence, a planning failure, or process restart.
    """
    if exc is not None and _deferral_preserves_churn_history(exc):
        return
    if connector_supports_order_churn_gate(bot):
        state, generation = _begin_order_churn_generation(bot)
        _record_ordinary_planning_failure(bot, state, generation)


# Planning may await exchange-specific finalization before reconciliation.
# Keep the diagnostic attached to the task performing this ordinary plan.
_plan_close_unavailable = ContextVar("plan_close_unavailable", default=None)
_plan_degraded_loss_gate_blocked_closes = ContextVar(
    "plan_degraded_loss_gate_blocked_closes", default=None
)
_plan_degraded_unstuck_psides = ContextVar(
    "plan_degraded_unstuck_psides", default=None
)


async def calc_orders_to_cancel_and_create(
    bot, *, calculate_ideal_orders=None, sort_prices=None
):
    """Determine which existing orders to cancel and which new ones to place."""
    bot._fresh_entry_eligibility_trace = None
    connector_enabled = connector_supports_order_churn_gate(bot)
    state, generation = _begin_order_churn_generation(bot)
    # The ordinary Rust plan records its close-unavailable pairs, degraded
    # loss-gate blocked closes, and degraded unstuck sides while it is
    # calculated; never let a prior plan's diagnostics leak into this
    # reconciliation.
    token = _plan_close_unavailable.set(frozenset())
    blocked_token = _plan_degraded_loss_gate_blocked_closes.set({})
    unstuck_token = _plan_degraded_unstuck_psides.set(frozenset())
    try:
        calculate = (
            bot.calc_ideal_orders
            if calculate_ideal_orders is None
            else calculate_ideal_orders
        )
        ideal_orders = await calculate()
        close_unavailable = _plan_close_unavailable.get()
        degraded_loss_gate_blocked_closes = _plan_degraded_loss_gate_blocked_closes.get()
        degraded_unstuck = _plan_degraded_unstuck_psides.get()
    except Exception as exc:
        if connector_enabled and not _deferral_preserves_churn_history(exc):
            _record_ordinary_planning_failure(bot, state, generation)
        raise
    finally:
        _plan_close_unavailable.reset(token)
        _plan_degraded_loss_gate_blocked_closes.reset(blocked_token)
        _plan_degraded_unstuck_psides.reset(unstuck_token)
    validate_rust_ideal_orders(ideal_orders)
    if connector_enabled:
        prepare_order_churn_evidence(bot, ideal_orders, generation=generation)
    else:
        state.clear_history()
    from live import hsl_live

    wave = bot._hsl_planning_wave
    snapshot = bot._current_planning_snapshot
    extra = {}
    if close_unavailable:
        extra["close_unavailable"] = close_unavailable
    if degraded_loss_gate_blocked_closes:
        extra["degraded_loss_gate_blocked_closes"] = degraded_loss_gate_blocked_closes
    if degraded_unstuck:
        extra["degraded_unstuck"] = degraded_unstuck
    if sort_prices is None:
        cancels, creates = await calc_orders_to_cancel_and_create_from_ideal(
            bot, ideal_orders, **extra
        )
    else:
        cancels, creates = await calc_orders_to_cancel_and_create_from_ideal(
            bot, ideal_orders, sort_prices=sort_prices, **extra
        )
    hsl_live.owner(bot).bind(wave, cancels, creates, ordinary=True)
    bot._current_planning_snapshot = snapshot
    return cancels, creates


def validate_rust_ideal_orders(ideal_orders: object) -> None:
    """Reject malformed Rust intent before reconciliation or exchange actions."""
    if not isinstance(ideal_orders, dict):
        raise FatalBotException("Rust ideal orders must be a symbol-to-orders mapping")
    for symbol, orders in ideal_orders.items():
        normalized_symbol = str(symbol)
        if not normalized_symbol:
            raise FatalBotException("Rust ideal orders contain an empty symbol")
        if not isinstance(orders, list):
            raise FatalBotException(
                f"Rust ideal orders for {normalized_symbol} must be a list"
            )
        try:
            normalize_ideal_orders(orders)
            if any(str(order["symbol"]) != normalized_symbol for order in orders):
                raise ValueError("ideal order symbol does not match its mapping key")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise FatalBotException(
                f"Rust emitted malformed ideal orders for {normalized_symbol}"
            ) from exc


def _validated_rust_finite_number(value: object, context: str) -> float:
    error = f"Rust orchestrator {context}"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FatalBotException(error)
    try:
        value_f = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise FatalBotException(error) from exc
    if not math.isfinite(value_f):
        raise FatalBotException(error)
    return value_f


def strategy_retracement_mode(strategy, leg, *, context) -> str:
    """Return 'trailing', 'grid', or 'dynamic' for a TM leg's retracement branch.

    Because effective_retracement = base + max(0, adj):
    - base > 0 is strictly positive at runtime -> always 'trailing'
    - base <= 0 with no positive active slope is <= 0 at runtime -> always 'grid'
    - base <= 0 with at least one positive active slope can evaluate to either
      0 (grid) or > 0 (trailing) depending on live exposure and log-range EMAs -> 'dynamic'
    """
    params = strategy.get(leg, {})
    if not isinstance(params, dict):
        raise FatalBotException(f"{context} has invalid {leg} parameters")

    def number(node, key):
        return _validated_rust_finite_number(node.get(key, 0.0), f"{context} has invalid {leg} {key}")

    if number(params, "retracement_base") > 0.0:
        return "trailing"
    has_positive_slope = False
    if leg == "entry":
        has_positive_slope |= number(params, "retracement_exposure_ratio_slope") > 0.0
    for horizon, span_key in (("1h", "log_range_ema_span_1h_candles"), ("1m", "log_range_ema_span_minutes")):
        span = number(strategy, span_key)
        slope = number(params, f"retracement_log_range_{horizon}_slope")
        has_positive_slope |= span > 0.0 and slope > 0.0
    return "dynamic" if has_positive_slope else "grid"


def strategy_retracement_enabled(strategy, leg, *, context):
    return strategy_retracement_mode(strategy, leg, context=context) != "grid"


def _validated_rust_u64(value: object, context: str) -> int:
    error = f"Rust orchestrator {context}"
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > (1 << 64) - 1
    ):
        raise FatalBotException(error)
    return value


def _rust_representation_tolerance(value: float, expected: float) -> float:
    """Return a small tolerance for arithmetic representation noise only."""
    return sys.float_info.epsilon * max(abs(value), abs(expected)) * 4.0


def _canonical_rust_order_book_value(value: float, price_step: float) -> float:
    """Snap only representation-noisy aligned books to Rust's submitted tick."""
    step_count = value / price_step
    if not math.isfinite(step_count):
        return value
    nearest = round(step_count) * price_step
    tolerance = _rust_representation_tolerance(value, nearest)
    return nearest if abs(value - nearest) <= tolerance else value


_PROTECTIVE_REDUCE_ONLY_FAMILIES = frozenset(
    {
        "close_panic",
        "close_auto_reduce_twel",
        "close_auto_reduce_wel",
        "close_unstuck",
    }
)

_SUBMITTED_GATED_REDUCER_FAMILIES = frozenset(
    {
        "close_auto_reduce_twel",
        "close_auto_reduce_wel",
        "close_unstuck",
    }
)

_LEGACY_UNEMITTABLE_RUST_ORDER_TYPES = frozenset(
    {
        "entry_grid_inflated_long",
        "entry_grid_inflated_short",
    }
)


def _rust_order_requires_risk_critical_priority(order_type: str) -> bool:
    return order_type.rsplit("_", 1)[0] in _PROTECTIVE_REDUCE_ONLY_FAMILIES


def _validate_rust_reducer_enablement(
    order_type: str,
    pair: tuple[int, str],
    submitted_reducer_family_enablement: dict[tuple[int, str], frozenset[str]],
    submitted_auto_unstuck_allowed: bool,
    context: str,
) -> None:
    protective_family = order_type.rsplit("_", 1)[0]
    if (
        protective_family in _SUBMITTED_GATED_REDUCER_FAMILIES
        and protective_family not in submitted_reducer_family_enablement[pair]
    ):
        raise FatalBotException(f"{context} contradicts submitted reducer enablement")
    if protective_family == "close_unstuck" and not submitted_auto_unstuck_allowed:
        raise FatalBotException(f"{context} contradicts submitted auto-unstuck gate")


def _expected_rust_execution_priority(order_type: str, input_mode: object) -> str:
    if _rust_order_requires_risk_critical_priority(order_type) or (
        input_mode == "graceful_stop" and order_type.startswith("close_")
    ):
        return "risk_critical"
    return "ordinary"


def _validate_intrinsic_rust_execution_priority(
    order_type: str, execution_priority: str, context: str
) -> None:
    if _rust_order_requires_risk_critical_priority(order_type):
        expected_priority = "risk_critical"
    elif order_type.startswith("entry_"):
        expected_priority = "ordinary"
    else:
        return
    if execution_priority != expected_priority:
        raise FatalBotException(
            f"{context} has execution_priority inconsistent with its order_type"
        )


def _validate_rust_order_family_for_submitted_mode(
    order_type: str,
    input_mode: object,
    submitted_position_size: float,
    submitted_flat_side_eligible: bool,
    context: str,
) -> None:
    """Reject order families Rust cannot emit for the submitted mode and eligibility."""
    mode = "normal" if input_mode is None else input_mode
    is_entry = order_type.startswith("entry_")
    is_close = order_type.startswith("close_")
    is_panic_close = order_type.rsplit("_", 1)[0] == "close_panic"
    if not (is_entry or is_close):
        raise FatalBotException(f"{context} has unsupported order family")
    invalid = (
        mode == "manual"
        or (mode == "panic" and not is_panic_close)
        or (mode != "panic" and is_panic_close)
        or (mode == "tp_only" and is_entry)
        or (
            is_entry
            and submitted_position_size == 0.0
            and not submitted_flat_side_eligible
        )
        or (mode == "graceful_stop" and submitted_position_size == 0.0)
    )
    if invalid:
        raise FatalBotException(
            f"{context} has order family inconsistent with its submitted mode or eligibility"
        )


def _validate_rust_order_family_for_submitted_strategy(
    order_type: str,
    strategy_kind: str,
    entry_retracement_mode: str | bool,
    close_retracement_mode: str | bool,
    context: str,
) -> None:
    """Reject ordinary strategy families the submitted Rust strategy cannot emit."""
    if _rust_order_requires_risk_critical_priority(order_type):
        return
    is_ema_anchor_order = order_type.rsplit("_", 1)[0] in {
        "entry_ema_anchor",
        "close_ema_anchor",
    }
    if (strategy_kind == "ema_anchor") != is_ema_anchor_order:
        raise FatalBotException(
            f"{context} has order family inconsistent with submitted strategy"
        )
    if strategy_kind != "trailing_martingale":
        return
    if isinstance(entry_retracement_mode, bool):
        entry_retracement_mode = "trailing" if entry_retracement_mode else "grid"
    if isinstance(close_retracement_mode, bool):
        close_retracement_mode = "trailing" if close_retracement_mode else "grid"
    order_family = order_type.rsplit("_", 1)[0]
    grid_reentry = order_family in {"entry_grid_normal", "entry_grid_cropped"}
    trailing_reentry = order_family in {
        "entry_trailing_normal",
        "entry_trailing_cropped",
    }
    if (grid_reentry and entry_retracement_mode == "trailing") or (
        trailing_reentry and entry_retracement_mode == "grid"
    ):
        raise FatalBotException(
            f"{context} has entry family inconsistent with submitted retracement mode"
        )
    grid_close = order_family == "close_grid"
    trailing_close = order_family == "close_trailing"
    if (grid_close and close_retracement_mode == "trailing") or (
        trailing_close and close_retracement_mode in {"grid", "degraded"}
    ):
        raise FatalBotException(
            f"{context} has close family inconsistent with submitted retracement mode"
        )


def _validate_rust_flat_entry_batch(
    order_types: list[str], strategy_kind: str, pside: str, context: str
) -> None:
    """Reject flat-side entry batches no submitted Rust strategy can emit."""
    if strategy_kind == "ema_anchor":
        valid = order_types == [f"entry_ema_anchor_{pside}"]
    else:
        initial_type = f"entry_initial_normal_{pside}"
        allowed_types = {
            initial_type,
            f"entry_grid_normal_{pside}",
            f"entry_grid_cropped_{pside}",
        }
        valid = order_types.count(initial_type) == 1 and all(
            order_type in allowed_types for order_type in order_types
        )
    if not valid:
        raise FatalBotException(
            f"{context} has entry families inconsistent with a flat submitted side"
        )


def _validate_rust_entry_exchange_constraints(
    qty: float,
    cost_price: float,
    exchange: tuple[float, float, float, float, float],
    context: str,
) -> None:
    """Reject entry quantities impossible under the submitted exchange constraints."""
    qty_step, _price_step, min_qty, min_cost, c_mult = exchange
    qty_abs = abs(qty)
    qty_steps = qty_abs / qty_step
    entry_cost = qty_abs * cost_price * c_mult
    if not math.isfinite(qty_steps) or not math.isfinite(entry_cost):
        raise FatalBotException(f"{context} has invalid exchange-constrained quantity")
    rounded_qty = round(qty_steps) * qty_step
    qty_tolerance = _rust_representation_tolerance(qty_abs, rounded_qty)
    if not math.isclose(qty_abs, rounded_qty, rel_tol=0.0, abs_tol=qty_tolerance):
        raise FatalBotException(
            f"{context} quantity is inconsistent with submitted qty_step"
        )
    minimum_qty_tolerance = _rust_representation_tolerance(qty_abs, min_qty)
    cost_tolerance = 8.0 * max(math.ulp(entry_cost), math.ulp(min_cost))
    if (
        qty_abs + minimum_qty_tolerance < min_qty
        or entry_cost + cost_tolerance < min_cost
    ):
        raise FatalBotException(
            f"{context} quantity is below submitted effective entry minimum"
        )


def _validate_rust_limit_price_exchange_constraints(
    price: float,
    exchange: tuple[float, float, float, float, float],
    context: str,
) -> None:
    """Reject limit prices impossible under the submitted exchange constraints."""
    _qty_step, price_step, _min_qty, _min_cost, _c_mult = exchange
    price_steps = price / price_step
    if not math.isfinite(price_steps):
        raise FatalBotException(f"{context} has invalid exchange-constrained price")
    rounded_price = round(price_steps) * price_step
    price_tolerance = _rust_representation_tolerance(price, rounded_price)
    if not math.isclose(price, rounded_price, rel_tol=0.0, abs_tol=price_tolerance):
        raise FatalBotException(
            f"{context} price is inconsistent with submitted price_step: "
            f"price={price!r} price_step={price_step!r} "
            f"nearest_price={rounded_price!r} "
            f"delta={abs(price - rounded_price)!r} tolerance={price_tolerance!r}"
        )


def _validate_rust_panic_limit_price(
    price: float,
    pside: str,
    order_book: tuple[float, float],
    exchange: tuple[float, float, float, float, float],
    context: str,
) -> None:
    """Reject panic-limit prices inconsistent with Rust's submitted-book formula."""
    _qty_step, price_step, _min_qty, _min_cost, _c_mult = exchange
    _validate_rust_panic_price(price, pside, order_book, price_step, context)


def _validate_rust_panic_price(price, pside, order_book, price_step, context):
    bid, ask = order_book
    expected_price = _pb_attr("pbr").panic_limit_price_py(pside, bid, ask, price_step)
    representation_tolerance = _rust_representation_tolerance(price, expected_price)
    if not math.isclose(
        price,
        expected_price,
        rel_tol=0.0,
        abs_tol=representation_tolerance,
    ):
        raise FatalBotException(
            f"{context} panic limit price is inconsistent with submitted order book"
        )


def _rust_effective_min_qty(
    price: float, exchange: tuple[float, float, float, float, float]
) -> float:
    qty_step, _price_step, min_qty, min_cost, c_mult = exchange
    return _pb_attr("pbr").calc_min_entry_qty_py(price, c_mult, qty_step, min_qty, min_cost)


def _validate_rust_close_exchange_constraints(
    qty: float,
    position_size: float,
    order_book: tuple[float, float],
    exchange: tuple[float, float, float, float, float],
    context: str,
    *,
    minimum_price: float | None = None,
) -> None:
    """Reject close quantities Rust trimming cannot emit under submitted constraints."""
    qty_step, _price_step, _min_qty, _min_cost, _c_mult = exchange
    qty_abs = abs(qty)
    position_abs = abs(position_size)
    if position_abs <= 1e-12:
        raise FatalBotException(
            f"{context} cannot close a submitted position at or below Rust's dust threshold"
        )
    market_price = order_book[1] if qty > 0.0 else order_book[0]
    closes_exact_remaining_position = math.isclose(
        qty_abs,
        position_abs,
        rel_tol=0.0,
        abs_tol=_rust_representation_tolerance(qty_abs, position_abs),
    )
    if closes_exact_remaining_position:
        return
    qty_steps = qty_abs / qty_step
    if not math.isfinite(qty_steps):
        raise FatalBotException(f"{context} has invalid exchange-constrained quantity")
    rounded_qty = round(qty_steps) * qty_step
    qty_tolerance = _rust_representation_tolerance(qty_abs, rounded_qty)
    if not math.isclose(qty_abs, rounded_qty, rel_tol=0.0, abs_tol=qty_tolerance):
        raise FatalBotException(
            f"{context} quantity is inconsistent with submitted qty_step"
        )
    effective_min_qty = _rust_effective_min_qty(
        market_price if minimum_price is None else minimum_price, exchange
    )
    minimum_qty_tolerance = _rust_representation_tolerance(qty_abs, effective_min_qty)
    if qty_abs + minimum_qty_tolerance < effective_min_qty:
        raise FatalBotException(
            f"{context} quantity is below submitted effective close minimum"
        )


def _expected_rust_effective_mode(
    input_mode: str | None, has_position: bool
) -> str:
    """Return Rust's deterministic generation mode for one submitted side."""
    if input_mode == "graceful_stop" and has_position:
        return "normal"
    return "normal" if input_mode is None else input_mode


def _expected_rust_panic_execution_type(
    global_input: dict,
    symbol_side_hsl_execution: tuple[bool, str],
    order_type: str,
) -> str | None:
    if order_type.rsplit("_", 1)[0] != "close_panic":
        return None
    # HSL panic execution is an explicit protective override. Rust evaluates
    # this before market_orders_allowed, so Python must preserve the same rule.
    if global_input.get("panic_close_market", False) is True:
        return "market"
    hsl_enabled, panic_close_order_type = symbol_side_hsl_execution
    return "market" if hsl_enabled and panic_close_order_type == "market" else "limit"


def _expected_rust_execution_type(
    global_input: dict,
    symbol_side_hsl_execution: tuple[bool, str],
    order_book: tuple[float, float],
    order_type: str,
    qty: float,
    price: float,
) -> str:
    panic_execution_type = _expected_rust_panic_execution_type(
        global_input, symbol_side_hsl_execution, order_type
    )
    if panic_execution_type is not None:
        return panic_execution_type
    if global_input.get("market_orders_allowed", False) is not True:
        return "limit"
    market_price = (order_book[0] + order_book[1]) * 0.5
    if not math.isfinite(market_price) or market_price <= 0.0:
        return "limit"
    if (qty > 0.0 and price >= market_price) or (qty < 0.0 and price <= market_price):
        return "market"
    threshold = _validated_rust_finite_number(
        global_input.get("market_order_near_touch_fraction", 0.001),
        "global input has invalid market_order_near_touch_fraction",
    )
    price_diff = abs(price / market_price - 1.0)
    return "market" if price_diff <= max(threshold, 0.0) else "limit"


def _submitted_rust_input_context(
    orchestrator_input: dict,
    expected_symbol_idxs: set[int],
    *,
    active_entry_cooldowns: set[tuple[int, str]] | None = None,
    cooldown_cutoffs: dict[tuple[int, str], int] | None = None,
    unavailable_cooldowns: set[tuple[int, str]] | None = None,
) -> tuple[
    dict[tuple[int, str], object],
    dict[int, tuple[float, float]],
    dict[tuple[int, str], float],
    dict[tuple[int, str], bool],
    dict[str, bool],
    dict[str, int],
    bool,
    str,
    dict[tuple[int, str], frozenset[str]],
    dict[int, tuple[float, float, float, float, float]],
    dict[tuple[int, str], bool],
    dict[tuple[int, str], bool],
    dict[tuple[int, str], bool],
    dict[tuple[int, str], bool],
    dict[tuple[int, str], tuple[bool, str]],
]:
    symbols = orchestrator_input.get("symbols")
    if not isinstance(symbols, list):
        raise FatalBotException(
            "Rust orchestrator validation missing corresponding symbol inputs"
        )
    try:
        adaptive = any(
            any(s[side]["bot_params"].get("entry_cooldown_weights_minutes", {}).values())
            or s[side]["bot_params"].get("entry_cooldown_min_duration_minutes", 0) != 0
            or s[side]["bot_params"].get("entry_cooldown_max_duration_minutes") is not None
            for s in symbols
            for side in ("long", "short")
        )
        cooldowns = None
        if adaptive:
            import passivbot_rust

            cooldowns = json.loads(
                passivbot_rust.entry_cooldown_durations_json(
                    json.dumps(orchestrator_input), include_invariant_actions=True
                )
            )
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise FatalBotException("Rust orchestrator has invalid submitted entry cooldown inputs") from exc
    valid_modes = {"normal", "panic", "graceful_stop", "tp_only", "manual"}
    modes: dict[tuple[int, str], object] = {}
    order_books: dict[int, tuple[float, float]] = {}
    position_sizes: dict[tuple[int, str], float] = {}
    symbol_side_eligibility: dict[tuple[int, str], bool] = {}
    exchange_constraints: dict[int, tuple[float, float, float, float, float]] = {}
    entry_cooldown_active: dict[tuple[int, str], bool] = {}
    entry_cooldown_single: dict[tuple[int, str], bool] = {}
    entry_sequential_staging: dict[tuple[int, str], bool] = {}
    close_retracement_enabled: dict[tuple[int, str], bool] = {}
    hsl_execution_policy: dict[tuple[int, str], tuple[bool, str]] = {}
    timestamp_ms = _validated_rust_u64(
        orchestrator_input.get("timestamp_ms", 0), "input has invalid timestamp_ms"
    )
    global_input = orchestrator_input.get("global")
    if not isinstance(global_input, dict):
        raise FatalBotException(
            "Rust orchestrator validation missing corresponding global input"
        )
    global_bot_params = global_input.get("global_bot_params")
    if not isinstance(global_bot_params, dict):
        raise FatalBotException("Rust orchestrator global input has invalid bot params")
    from config.activation import validate_side_activation
    try:
        activation = validate_side_activation(global_input["side_activation"])
    except (KeyError, TypeError) as exc:
        raise FatalBotException("Rust orchestrator global input has invalid side_activation") from exc
    global_side_enablement: dict[str, bool] = {}
    global_side_n_positions: dict[str, int] = {}
    global_twel_enforcer_enablement: dict[str, bool] = {}
    for pside in ("long", "short"):
        side_params = global_bot_params.get(pside)
        if not isinstance(side_params, dict):
            raise FatalBotException(
                f"Rust orchestrator global input has invalid {pside} bot params"
            )
        total_wallet_exposure_limit_ratio = _validated_rust_finite_number(
            side_params.get("total_wallet_exposure_limit_ratio"),
            f"global input has invalid {pside} total_wallet_exposure_limit_ratio",
        )
        n_positions = side_params.get("n_positions")
        if (
            isinstance(n_positions, bool)
            or not isinstance(n_positions, int)
            or n_positions < 0
        ):
            raise FatalBotException(f"global input has invalid {pside} n_positions")
        global_side_enablement[pside] = (
            activation[pside] and total_wallet_exposure_limit_ratio > 0.0 and n_positions > 0
        )
        global_side_n_positions[pside] = n_positions
        twel_enabled = side_params.get("risk_twel_enforcer_enabled", True)
        if not isinstance(twel_enabled, bool):
            raise FatalBotException(
                f"Rust orchestrator global input has invalid {pside} TWEL enforcer flag"
            )
        twel_threshold = _validated_rust_finite_number(
            side_params.get("risk_twel_enforcer_threshold_ratio", 0.0),
            f"global input has invalid {pside} TWEL enforcer threshold",
        )
        global_twel_enforcer_enablement[pside] = twel_enabled and twel_threshold > 0.0
    hedge_mode = global_input.get("hedge_mode", True)
    if not isinstance(hedge_mode, bool):
        raise FatalBotException("Rust orchestrator global input has invalid hedge_mode")
    strategy_kind = global_input.get("strategy_kind", "trailing_martingale")
    if not isinstance(strategy_kind, str) or strategy_kind not in {
        "trailing_martingale",
        "ema_anchor",
    }:
        raise FatalBotException(
            "Rust orchestrator global input has invalid strategy_kind"
        )
    seen_symbol_idxs: set[int] = set()
    reducer_family_enablement: dict[tuple[int, str], frozenset[str]] = {}
    for input_idx, row in enumerate(symbols):
        if not isinstance(row, dict):
            raise FatalBotException(
                f"Rust orchestrator symbol input {input_idx} must be a mapping"
            )
        symbol_idx = row.get("symbol_idx")
        if (
            isinstance(symbol_idx, bool)
            or not isinstance(symbol_idx, int)
            or symbol_idx not in expected_symbol_idxs
            or symbol_idx in seen_symbol_idxs
        ):
            raise FatalBotException(
                f"Rust orchestrator symbol input {input_idx} has invalid symbol_idx"
            )
        seen_symbol_idxs.add(symbol_idx)
        order_book = row.get("order_book")
        if not isinstance(order_book, dict):
            raise FatalBotException(
                f"Rust orchestrator symbol input {input_idx} has invalid order_book"
            )
        bid = _validated_rust_finite_number(
            order_book.get("bid"),
            f"symbol input {input_idx} has invalid order_book bid",
        )
        ask = _validated_rust_finite_number(
            order_book.get("ask"),
            f"symbol input {input_idx} has invalid order_book ask",
        )
        if bid <= 0.0 or ask <= 0.0:
            raise FatalBotException(
                f"Rust orchestrator symbol input {input_idx} has invalid order_book"
            )
        exchange = row.get("exchange")
        if not isinstance(exchange, dict):
            raise FatalBotException(
                f"Rust orchestrator symbol input {input_idx} has invalid exchange"
            )
        qty_step = _validated_rust_finite_number(
            exchange.get("qty_step"),
            f"symbol input {input_idx} has invalid exchange qty_step",
        )
        price_step = _validated_rust_finite_number(
            exchange.get("price_step"),
            f"symbol input {input_idx} has invalid exchange price_step",
        )
        min_qty = _validated_rust_finite_number(
            exchange.get("min_qty"),
            f"symbol input {input_idx} has invalid exchange min_qty",
        )
        min_cost = _validated_rust_finite_number(
            exchange.get("min_cost"),
            f"symbol input {input_idx} has invalid exchange min_cost",
        )
        c_mult = _validated_rust_finite_number(
            exchange.get("c_mult"),
            f"symbol input {input_idx} has invalid exchange c_mult",
        )
        if (
            qty_step <= 0.0
            or price_step <= 0.0
            or min_qty < 0.0
            or min_cost < 0.0
            or c_mult <= 0.0
        ):
            raise FatalBotException(
                f"Rust orchestrator symbol input {input_idx} has invalid exchange"
            )
        exchange_constraints[symbol_idx] = (
            qty_step,
            price_step,
            min_qty,
            min_cost,
            c_mult,
        )
        order_books[symbol_idx] = (
            _canonical_rust_order_book_value(bid, price_step),
            _canonical_rust_order_book_value(ask, price_step),
        )
        tradable = row.get("tradable")
        if not isinstance(tradable, bool):
            raise FatalBotException(
                f"Rust orchestrator symbol input {input_idx} has invalid tradable"
            )
        for pside in ("long", "short"):
            side_input = row.get(pside)
            if not isinstance(side_input, dict):
                raise FatalBotException(
                    f"Rust orchestrator symbol input {input_idx} has invalid {pside} input"
                )
            mode = side_input.get("mode") if "mode" in side_input else object()
            if mode is not None and (
                not isinstance(mode, str) or mode not in valid_modes
            ):
                raise FatalBotException(
                    f"Rust orchestrator symbol input {input_idx} has invalid {pside} mode"
                )
            modes[(symbol_idx, pside)] = mode
            position = side_input.get("position")
            if not isinstance(position, dict):
                raise FatalBotException(
                    f"Rust orchestrator symbol input {input_idx} has invalid {pside} position"
                )
            position_size = _validated_rust_finite_number(
                position.get("size"),
                f"symbol input {input_idx} has invalid {pside} position size",
            )
            position_sizes[(symbol_idx, pside)] = abs(position_size)
            bot_params = side_input.get("bot_params")
            if not isinstance(bot_params, dict):
                raise FatalBotException(
                    f"Rust orchestrator symbol input {input_idx} has invalid {pside} bot_params"
                )
            hsl_enabled = bot_params.get("hsl_enabled", False)
            panic_close_order_type = bot_params.get(
                "hsl_panic_close_order_type", "market"
            )
            if not isinstance(hsl_enabled, bool) or panic_close_order_type not in {
                "limit",
                "market",
            }:
                raise FatalBotException(
                    f"Rust orchestrator symbol input {input_idx} has invalid {pside} HSL execution policy"
                )
            hsl_execution_policy[(symbol_idx, pside)] = (
                hsl_enabled,
                panic_close_order_type,
            )
            base_minutes = _validated_rust_finite_number(
                bot_params.get("risk_entry_cooldown_minutes", 0.0),
                f"symbol input {input_idx} has invalid {pside} risk_entry_cooldown_minutes",
            )
            # An invariant action carries no duration or partial-fill cutoff.
            decision = (
                cooldowns[f"{symbol_idx}:{pside}"] if cooldowns is not None else base_minutes
            )
            cooldown_unavailable = decision is None
            if isinstance(decision, str):
                if decision not in ("blocked", "single", "ladder"):
                    raise FatalBotException("Invalid native entry cooldown action")
                cooldown_minutes = None
            else:
                cooldown_minutes = decision
            if cooldown_minutes is not None and cooldown_minutes < 0.0:
                raise FatalBotException(
                    f"Rust orchestrator symbol input {input_idx} has invalid {pside} risk_entry_cooldown_minutes"
                )
            entry_cooldown_single[(symbol_idx, pside)] = decision == "single" or (
                cooldown_minutes is not None and cooldown_minutes > 0.0
            )
            entry_sequential_staging[(symbol_idx, pside)] = "grid"
            close_retracement_enabled[(symbol_idx, pside)] = "grid"
            strategy_params = side_input.get("strategy_params")
            if strategy_kind == "trailing_martingale" and isinstance(
                strategy_params, dict
            ):
                context = f"symbol input {input_idx} {pside}"
                entry_sequential_staging[(symbol_idx, pside)] = strategy_retracement_mode(
                    strategy_params, "entry", context=context,
                )
                close_retracement_enabled[(symbol_idx, pside)] = strategy_retracement_mode(
                    strategy_params, "close", context=context,
                )
                trailing_available = side_input.get("trailing_available", True)
                if not isinstance(trailing_available, bool):
                    raise FatalBotException(
                        f"Rust orchestrator {context} has invalid trailing_available"
                    )
                if not trailing_available and close_retracement_enabled[(symbol_idx, pside)] != "grid":
                    # Without trailing extrema Rust can emit only the passive
                    # threshold-only (grid) close or no strategy close at all.
                    close_retracement_enabled[(symbol_idx, pside)] = "degraded"
            last_fill_timestamp_ms = side_input.get("last_increase_fill_timestamp_ms")
            if last_fill_timestamp_ms is not None:
                last_fill_timestamp_ms = _validated_rust_u64(
                    last_fill_timestamp_ms,
                    f"symbol input {input_idx} has invalid {pside} last_increase_fill_timestamp_ms",
                )
            if (
                cooldown_minutes is not None
                and cooldown_minutes > 0.0
                and last_fill_timestamp_ms is not None
            ):
                delay_float = cooldown_minutes * 60_000.0
                delay_ms = (
                    (1 << 64) - 1
                    if not math.isfinite(delay_float)
                    else min(math.ceil(delay_float), (1 << 64) - 1)
                )
                if cooldown_cutoffs is not None:
                    cooldown_cutoffs[(symbol_idx, pside)] = timestamp_ms - delay_ms
                cooldown_until_ms = min(
                    last_fill_timestamp_ms + delay_ms, (1 << 64) - 1
                )
                entry_cooldown_active[(symbol_idx, pside)] = (
                    timestamp_ms < cooldown_until_ms
                )
            else:
                entry_cooldown_active[(symbol_idx, pside)] = decision == "blocked"
            if cooldown_unavailable:
                if unavailable_cooldowns is not None:
                    unavailable_cooldowns.add((symbol_idx, pside))
                entry_cooldown_active[(symbol_idx, pside)] = True
            elif active_entry_cooldowns is not None and entry_cooldown_active[(symbol_idx, pside)]:
                active_entry_cooldowns.add((symbol_idx, pside))
            wallet_exposure_limit_ratio = _validated_rust_finite_number(
                bot_params.get("wallet_exposure_limit_ratio"),
                f"symbol input {input_idx} has invalid {pside} wallet_exposure_limit_ratio",
            )
            symbol_side_eligibility[(symbol_idx, pside)] = (
                tradable and wallet_exposure_limit_ratio != 0.0
            )
            wel_enabled = bot_params.get("risk_wel_enforcer_enabled", True)
            if not isinstance(wel_enabled, bool):
                raise FatalBotException(
                    f"Rust orchestrator symbol input {input_idx} has invalid {pside} WEL enforcer flag"
                )
            wel_threshold = _validated_rust_finite_number(
                bot_params.get("risk_wel_enforcer_threshold_ratio", 0.0),
                f"symbol input {input_idx} has invalid {pside} WEL enforcer threshold",
            )
            unstuck_enabled = bot_params.get("unstuck_enabled", True)
            if not isinstance(unstuck_enabled, bool):
                raise FatalBotException(
                    f"Rust orchestrator symbol input {input_idx} has invalid {pside} unstuck flag"
                )
            unstuck_values = {
                field: _validated_rust_finite_number(
                    bot_params.get(field, 0.0),
                    f"symbol input {input_idx} has invalid {pside} {field}",
                )
                for field in (
                    "unstuck_loss_allowance_fraction",
                    "unstuck_exposure_trigger_ratio",
                )
            }
            enabled_families: set[str] = set()
            if wel_enabled and wel_threshold > 0.0:
                enabled_families.add("close_auto_reduce_wel")
            if global_twel_enforcer_enablement[pside]:
                enabled_families.add("close_auto_reduce_twel")
            if unstuck_enabled and all(
                value > 0.0 for value in unstuck_values.values()
            ):
                enabled_families.add("close_unstuck")
            reducer_family_enablement[(symbol_idx, pside)] = frozenset(enabled_families)
    if seen_symbol_idxs != expected_symbol_idxs:
        raise FatalBotException(
            "Rust orchestrator symbol inputs do not cover the requested symbols"
        )
    return (
        modes,
        order_books,
        position_sizes,
        symbol_side_eligibility,
        global_side_enablement,
        global_side_n_positions,
        hedge_mode,
        strategy_kind,
        reducer_family_enablement,
        exchange_constraints,
        entry_cooldown_active,
        entry_cooldown_single,
        entry_sequential_staging,
        close_retracement_enabled,
        hsl_execution_policy,
    )


def _submitted_auto_unstuck_allowed(global_input: dict) -> bool:
    explicit = global_input.get("auto_unstuck_allowed")
    if explicit is not None:
        if not isinstance(explicit, bool):
            raise FatalBotException(
                "Rust orchestrator global input has invalid auto_unstuck_allowed"
            )
        return explicit
    allowances = []
    for pside in ("long", "short"):
        field = f"unstuck_allowance_{pside}"
        allowance = _validated_rust_finite_number(
            global_input.get(field, 0.0),
            f"global input has invalid {field}",
        )
        if allowance < 0.0:
            raise FatalBotException(
                f"Rust orchestrator global input has invalid {field}"
            )
        allowances.append(allowance)
    return any(allowance > 0.0 for allowance in allowances)


def rust_order_conversion_identity(
    symbol_key: object, qty: object, price: object, order_type: object
) -> tuple[object, float, float, str]:
    """Return the identity for one order at the Rust-to-exchange conversion boundary."""
    qty_f = _validated_rust_finite_number(
        qty, "order conversion identity has invalid qty"
    )
    price_f = _validated_rust_finite_number(
        price, "order conversion identity has invalid price"
    )
    return (
        symbol_key,
        abs(qty_f),
        price_f,
        str(order_type),
    )


_CLOSE_AVAILABILITY_STATUSES = frozenset(
    {"evaluated_with_orders", "evaluated_none", "close_unavailable"}
)
_CLOSE_AVAILABILITY_FIELDS = frozenset(
    {"symbol_idx", "pside", "status", "entry_status", "degraded_threshold_only", "entries_suppressed"}
)


def _validate_rust_close_availability(
    rows: object,
    orders: list,
    orchestrator_input: dict,
    expected_symbol_idxs: set[int],
    submitted_position_sizes: dict[tuple[int, str], float],
    side_enabled: dict[str, bool],
    strategy_warnings: set[tuple[int, str]],
    unavailable_cooldowns: set[tuple[int, str]],
) -> None:
    """Validate held-side entry and close availability against the batch.

    ``close_unavailable`` is a fail-closed planning fact: the batch must carry no
    entry and no ordinary strategy close for that side; only independent risk
    reducers may remain. ``degraded_threshold_only`` requires that the submitted
    side declared its trailing extrema unavailable.
    """
    if not isinstance(rows, list):
        raise FatalBotException("Rust orchestrator close_availability must be a list")
    held = {
        (symbol["symbol_idx"], pside): symbol
        for symbol in orchestrator_input["symbols"]
        for pside in ("long", "short")
        if submitted_position_sizes[(symbol["symbol_idx"], pside)] != 0.0
        and symbol[pside]["mode"] not in {"manual", "panic"}
    }
    entry_unavailable = set()
    seen: set[tuple[int, str]] = set()
    unavailable: set[tuple[int, str]] = set()
    for row_idx, row in enumerate(rows):
        context = f"Rust orchestrator close_availability {row_idx}"
        if not isinstance(row, dict) or set(row) != _CLOSE_AVAILABILITY_FIELDS:
            raise FatalBotException(f"{context} has invalid fields")
        symbol_idx = row["symbol_idx"]
        if (
            isinstance(symbol_idx, bool)
            or not isinstance(symbol_idx, int)
            or symbol_idx not in expected_symbol_idxs
        ):
            raise FatalBotException(f"{context} has invalid symbol_idx")
        pside = row["pside"]
        if not isinstance(pside, str) or pside not in {"long", "short"}:
            raise FatalBotException(f"{context} has invalid pside")
        status = row["status"]
        if not isinstance(status, str) or status not in _CLOSE_AVAILABILITY_STATUSES:
            raise FatalBotException(f"{context} has invalid status")
        degraded = row["degraded_threshold_only"]
        suppressed = row["entries_suppressed"]
        if not isinstance(degraded, bool) or not isinstance(suppressed, bool):
            raise FatalBotException(f"{context} has invalid flags")
        pair = (symbol_idx, pside)
        if pair in seen:
            raise FatalBotException(f"{context} duplicates a position side")
        seen.add(pair)
        if pair not in held:
            raise FatalBotException(f"{context} reports an unrequested close branch")
        symbol = held[pair]
        side = symbol[pside]
        requested = side_enabled[pside] and side["mode"] != "tp_only"
        entry = row["entry_status"]
        if entry not in ("not_requested", "evaluated", "input_unavailable", "rms_unavailable"):
            raise FatalBotException(f"{context} has invalid entry_status")
        if (entry != "not_requested") != requested:
            raise FatalBotException(f"{context} contradicts submitted entry eligibility")
        if entry in ("input_unavailable", "rms_unavailable"):
            if pair not in strategy_warnings:
                raise FatalBotException(f"{context} missing strategy input warning")
            entry_unavailable.add(pair)
        if entry == "evaluated" and pair in unavailable_cooldowns:
            raise FatalBotException(f"{context} evaluated entry with unavailable cooldown")
        if entry == "rms_unavailable":
            span = side["bot_params"].get("rms_directionality_ema_span_minutes")
            if pair not in unavailable_cooldowns or span is None or (
                span not in symbol.get("rms_directionality_unavailable", {}).get("current", [])
                and span not in symbol.get("rms_directionality_warmup_spans", [])
            ):
                raise FatalBotException(f"{context} contradicts submitted RMS inputs")
        if degraded and (
            side.get("trailing_available", True)
            or status not in {"evaluated_with_orders", "evaluated_none"}
        ):
            raise FatalBotException(
                f"{context} reports a degraded close inconsistent with submitted trailing"
            )
        if suppressed != (status == "close_unavailable" and requested):
            raise FatalBotException(f"{context} has inconsistent entry suppression")
        if status == "close_unavailable":
            unavailable.add(pair)
    if held.keys() != seen:
        raise FatalBotException("Rust orchestrator missing held-side close_availability")
    for order_idx, order in enumerate(orders):
        pair = (order["symbol_idx"], order["pside"])
        if pair in entry_unavailable and order["order_type"].startswith("entry_"):
            raise FatalBotException(f"Rust orchestrator order {order_idx} has unavailable entry inputs")
        if pair not in unavailable:
            continue
        order_type = str(order["order_type"])
        family = order_type.rsplit("_", 1)[0]
        if order_type.startswith("entry_") or family in {
            "close_grid",
            "close_trailing",
            "close_ema_anchor",
        }:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} is inconsistent with an "
                "unavailable close branch"
            )


def close_unavailable_pairs_from_rust_output(
    out: dict, idx_to_symbol: dict[int, str]
) -> frozenset[tuple[str, str]]:
    """Return validated symbol/pside pairs whose Rust close branch is unavailable."""
    rows = out["diagnostics"].get("close_availability", [])
    return frozenset(
        (idx_to_symbol[row["symbol_idx"]], row["pside"])
        for row in rows
        if row["status"] == "close_unavailable"
    )


def observe_close_availability(
    bot, out: dict, idx_to_symbol: dict[int, str]
) -> frozenset[tuple[str, str]]:
    """Record this plan's close-unavailable pairs and log availability transitions."""
    rows = out["diagnostics"].get("close_availability", [])
    unavailable = close_unavailable_pairs_from_rust_output(out, idx_to_symbol)
    previous = getattr(bot, "_close_availability_log_state", {})
    current = {
        (idx_to_symbol[row["symbol_idx"]], row["pside"]): (
            row["status"], row["degraded_threshold_only"], row["entries_suppressed"]
        )
        for row in rows
    }
    affected = {pair: state for pair, state in current.items() if state[1] or pair in unavailable}
    for pair in sorted(affected.keys() | previous.keys()):
        state = current.get(pair, ("not_requested", False, False))
        if previous.get(pair) != state:
            event_emitters.emit_close_availability(bot, *pair, *state)
    bot._close_availability_log_state = affected
    remembered = getattr(bot, "_close_unavailable_preserved_log", {})
    bot._close_unavailable_preserved_log = {
        pair: value for pair, value in remembered.items() if pair in unavailable
    }
    if _plan_close_unavailable.get() is not None:
        _plan_close_unavailable.set(unavailable)
    return unavailable


def degraded_loss_gate_blocked_closes_from_rust_output(
    bot, out: dict, idx_to_symbol: dict[int, str]
) -> dict[str, tuple[dict, ...]]:
    """Return venue-priced blocked limit close candidates from Rust diagnostics."""
    rows = out.get("diagnostics", {}).get("close_allocations", [])
    admitted_reducer_pairs = {
        (order["symbol_idx"], order["pside"])
        for order in out.get("orders", ())
        if isinstance(order, dict)
        and isinstance(order.get("symbol_idx"), int)
        and order.get("pside") in ("long", "short")
        and _rust_order_requires_risk_critical_priority(str(order.get("order_type") or ""))
    }
    venue_price = getattr(bot, "_venue_executable_price", None)
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("outcome") != "blocked"
            or row.get("reason") != "loss_gate_exhausted"
            or row.get("execution_type") != "limit"
        ):
            continue
        order_type = str(row.get("order_type") or "")
        if not order_type.startswith("close_") or order_type.startswith(
            ("close_panic_", "close_unstuck_")
        ):
            continue
        pside = str(row.get("pside") or "")
        if pside not in ("long", "short"):
            continue
        symbol_idx = row["symbol_idx"]
        if (
            _rust_order_requires_risk_critical_priority(order_type)
            and (symbol_idx, pside) in admitted_reducer_pairs
        ):
            continue
        symbol = idx_to_symbol[symbol_idx]
        side = "sell" if pside == "long" else "buy"
        raw_price = float(row["price"])
        price = (
            float(venue_price(symbol, side, raw_price))
            if callable(venue_price)
            else raw_price
        )
        qty = abs(float(row["proposed_qty"]))
        if not (math.isfinite(price) and price > 0.0 and math.isfinite(qty) and qty > 0.0):
            continue
        grouped.setdefault(symbol, []).append(
            {
                "symbol": symbol,
                "side": side,
                "position_side": pside,
                "reduce_only": True,
                "type": "limit",
                "pb_order_type": order_type,
                "qty": qty,
                "price": price,
            }
        )
    return {symbol: tuple(items) for symbol, items in grouped.items()}


def observe_degraded_loss_gate_blocked_closes(
    bot,
    out: dict,
    idx_to_symbol: dict[int, str],
    *,
    realized_loss_budget_degraded: bool,
) -> dict[str, tuple[dict, ...]]:
    """Record Rust-blocked closes only while the realized-loss budget is degraded."""
    blocked = (
        degraded_loss_gate_blocked_closes_from_rust_output(bot, out, idx_to_symbol)
        if realized_loss_budget_degraded
        else {}
    )
    active_pairs = {
        (symbol, order["position_side"])
        for symbol, orders in blocked.items()
        for order in orders
    }
    remembered = getattr(bot, "_degraded_loss_gate_preserved_log", {})
    if isinstance(remembered, dict):
        bot._degraded_loss_gate_preserved_log = {
            pair: value for pair, value in remembered.items() if pair in active_pairs
        }
    if _plan_degraded_loss_gate_blocked_closes.get() is not None:
        _plan_degraded_loss_gate_blocked_closes.set(blocked)
    return blocked


def degraded_unstuck_psides_from_rust_output(
    out: dict, idx_to_symbol: dict[int, str]
) -> frozenset[tuple[str, str]]:
    """Return (symbol, pside) pairs where Rust deferred unstuck due to unavailable PnL."""
    rows = out.get("diagnostics", {}).get("unstuck", ())
    if not isinstance(rows, list):
        return frozenset()
    admitted_reducer_pairs = {
        (order["symbol_idx"], order["pside"])
        for order in out.get("orders", ())
        if isinstance(order, dict)
        and isinstance(order.get("symbol_idx"), int)
        and order.get("pside") in ("long", "short")
        and _rust_order_requires_risk_critical_priority(str(order.get("order_type") or ""))
    }
    blocked_reducer_pairs = {
        (row["symbol_idx"], row["pside"])
        for row in out.get("diagnostics", {}).get("close_allocations", ())
        if isinstance(row, dict)
        and row.get("outcome") == "blocked"
        and row.get("reason") == "loss_gate_exhausted"
        and isinstance(row.get("symbol_idx"), int)
        and row.get("pside") in ("long", "short")
        and _rust_order_requires_risk_critical_priority(str(row.get("order_type") or ""))
    }
    pairs: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("reason") != "planning_disabled":
            continue
        symbol_idx = row.get("symbol_idx")
        pside = str(row.get("pside") or "")
        if (
            not isinstance(symbol_idx, int)
            or pside not in ("long", "short")
            or symbol_idx not in idx_to_symbol
        ):
            continue
        if (symbol_idx, pside) in admitted_reducer_pairs or (
            symbol_idx, pside
        ) in blocked_reducer_pairs:
            continue
        pairs.add((idx_to_symbol[symbol_idx], pside))
    return frozenset(pairs)


def observe_degraded_unstuck_psides(
    bot,
    out: dict,
    idx_to_symbol: dict[int, str],
    *,
    auto_unstuck_degraded: bool,
) -> frozenset[tuple[str, str]]:
    """Record Rust-deferred unstuck sides only while realized PnL is unavailable."""
    pairs = (
        degraded_unstuck_psides_from_rust_output(out, idx_to_symbol)
        if auto_unstuck_degraded
        else frozenset()
    )
    remembered = getattr(bot, "_degraded_unstuck_preserved_log", {})
    if isinstance(remembered, dict):
        bot._degraded_unstuck_preserved_log = {
            pair: value for pair, value in remembered.items() if pair in pairs
        }
    if _plan_degraded_unstuck_psides.get() is not None:
        _plan_degraded_unstuck_psides.set(pairs)
    return pairs


def _record_conversion_identity(seen, identity, index, ref, context):
    """Only separate, non-creatable physical slices may share terms."""
    if identity not in seen:
        seen[identity] = (index, {ref} if ref else None)
        return
    previous, refs = seen[identity]
    if (
        ref is None or refs is None or ref in refs
        or not identity[3].startswith(
            ("entry_grid_", "close_grid_", "close_trailing_", "close_ema_anchor_")
        )
    ):
        raise FatalBotException(
            f"{context} {previous} and {index} collide under conversion identity"
        )
    refs.add(ref)


def _submitted_partial_orders(inputs: dict, expected_idxs: set[int]) -> dict:
    """Index the submitted working orders once. An exchange id can bind only once."""
    groups = inputs.get("partial_fills", [])
    if not isinstance(groups, list):
        raise FatalBotException("Rust orchestrator input has invalid partial_fills")
    indexed = {}
    seen_branches = set()
    for group in groups:
        if not isinstance(group, dict):
            raise FatalBotException("Rust orchestrator input has invalid partial fill group")
        idx, pside, orders = group.get("symbol_idx"), group.get("pside"), group.get("orders")
        if (
            type(idx) is not int or idx not in expected_idxs or pside not in ("long", "short")
            or not isinstance(orders, list) or not orders
        ):
            raise FatalBotException("Rust orchestrator input has invalid partial fill scope")
        branches = set()
        for member in orders:
            if not isinstance(member, dict):
                raise FatalBotException("Rust orchestrator input has invalid partial fill member")
            ref, role = member.get("order_ref"), member.get("order_type")
            if (
                not isinstance(ref, str) or not ref.strip() or ref != ref.strip()
                or (idx, pside, ref) in indexed
                or not isinstance(role, str) or not role.startswith(("entry_", "close_"))
                or not role.endswith("_" + pside)
            ):
                raise FatalBotException("Rust orchestrator input has invalid partial fill identity")
            branches.add((idx, pside, role.startswith("entry_")))
            indexed[idx, pside, ref] = (group, member)
        if len(branches) != 1 or branches & seen_branches:
            raise FatalBotException("Rust orchestrator input has ambiguous partial fill branch")
        seen_branches.update(branches)
    return indexed


def _validate_partial_reference(order, indexed, exchange, position_size, context):
    keep = "keep_order_ref" in order
    if keep and "residual_order_ref" in order:
        raise FatalBotException(f"{context} has conflicting partial references")
    field = "keep_order_ref" if keep else "residual_order_ref"
    ref = order[field]
    pair = order["symbol_idx"], order["pside"]
    if not isinstance(ref, str) or (*pair, ref) not in indexed:
        raise FatalBotException(f"{context} has unknown or duplicate {field}")
    group, member = indexed.pop((*pair, ref))
    role = order["order_type"]
    price = _validated_rust_finite_number(member.get("price"), "invalid working price")
    if (
        role != member["order_type"] or order.get("execution_type") != "limit"
        or _rust_order_requires_risk_critical_priority(role)
        or position_size == 0.0 or (keep and order["price"] != price)
        or (not keep and "_grid_" in role)
    ):
        raise FatalBotException(f"{context} disagrees with submitted partial limit order")
    # Venue minima apply to submissions, never to an already resting remainder.
    # Require exact conservation in integer lots, independently of live tolerance.
    qty_step = Decimal(str(exchange[0]))
    steps = []
    for field in ("original_qty", "filled_qty", "remaining_qty"):
        qty = _validated_rust_finite_number(member.get(field), f"invalid working {field}")
        count = Decimal(str(qty)) / qty_step
        if not 0 < count < 2**53 or count != count.to_integral_value():
            raise FatalBotException(f"{context} has invalid working {field} in lot steps")
        steps.append(int(count))
    if (
        steps[0] != steps[1] + steps[2]
        or abs(order["qty"]) != member["remaining_qty"]
    ):
        raise FatalBotException(f"{context} disagrees with submitted partial quantities")
    if role.startswith("entry_initial_normal_"):
        before = group.get("position_before")
        if not isinstance(before, dict) or _validated_rust_finite_number(
            before.get("size"), "invalid initial position before partial"
        ) != 0.0:
            raise FatalBotException(f"{context} requires a flat initial reference")
    return group


def _only_own_entry_cooldown(group, ref, cutoff_ms: int | None) -> bool:
    """Require evidence that removing this one order's fills clears cooldown."""
    if group is None or cutoff_ms is None or "last_increase_before_ms" not in group:
        return False
    before = group["last_increase_before_ms"]
    if before is not None and _validated_rust_u64(
        before, "invalid last_increase_before_ms"
    ) > cutoff_ms:
        return False
    # The group excludes every working partial, but only the bound order's
    # own fills may be ignored. All other fills must have aged out.
    for member in group["orders"]:
        last = member.get("last_fill_ms")
        if last is None or (
            len(group["orders"]) > 1 and not member["order_type"].startswith("entry_grid_")
        ):
            return False
        active = _validated_rust_u64(last, "invalid last_fill_ms") > cutoff_ms
        if active != (member["order_ref"] == ref):
            return False
    return True


def validate_rust_orchestrator_output(
    out: object,
    idx_to_symbol: dict[int, str],
    orchestrator_input: object,
    *,
    active_entry_cooldowns: set[tuple[int, str]] | None = None,
) -> list[dict]:
    """Validate the required Rust output envelope before any result is consumed."""
    if not isinstance(orchestrator_input, dict) or not isinstance(
        orchestrator_input.get("global"), dict
    ):
        raise FatalBotException(
            "Rust orchestrator validation missing corresponding global input"
        )
    global_input = orchestrator_input["global"]
    submitted_auto_unstuck_allowed = _submitted_auto_unstuck_allowed(global_input)
    if not isinstance(out, dict):
        raise FatalBotException("Rust orchestrator output must be a mapping")
    if "orders" not in out:
        raise FatalBotException(
            "Rust orchestrator output missing required orders field"
        )
    orders = out["orders"]
    if not isinstance(orders, list):
        raise FatalBotException("Rust orchestrator orders must be a list")
    expected_symbol_idxs = set(idx_to_symbol)
    partial_orders = _submitted_partial_orders(orchestrator_input, expected_symbol_idxs)
    cooldown_cutoffs = {}
    unavailable_cooldowns = set()
    (
        submitted_input_modes,
        submitted_order_books,
        submitted_position_sizes,
        submitted_symbol_side_eligibility,
        submitted_global_side_enablement,
        submitted_global_side_n_positions,
        submitted_hedge_mode,
        submitted_strategy_kind,
        submitted_reducer_family_enablement,
        submitted_exchange_constraints,
        submitted_entry_cooldown_active,
        submitted_entry_cooldown_single,
        submitted_entry_sequential_staging,
        submitted_close_retracement_enabled,
        submitted_hsl_execution_policy,
    ) = _submitted_rust_input_context(
        orchestrator_input, expected_symbol_idxs,
        active_entry_cooldowns=active_entry_cooldowns, cooldown_cutoffs=cooldown_cutoffs,
        unavailable_cooldowns=unavailable_cooldowns,
    )
    seen_conversion_identities = {}
    aggregate_close_qty: dict[tuple[int, str], float] = {}
    ema_anchor_entry_count: dict[tuple[int, str], int] = {}
    single_close_prices = {}
    initial_partial_entry_count: dict[tuple[int, str], int] = {}
    entry_order_count: dict[tuple[int, str], int] = {}
    panic_close_pairs: set[tuple[int, str]] = set()
    held_initial_normal_orders: list[tuple[int, str]] = []
    protective_reducer_order_indices: dict[tuple[int, str], int] = {}
    flat_entry_pairs: set[tuple[int, str]] = set()
    flat_entry_order_types: dict[tuple[int, str], list[str]] = {}
    for order_idx, order in enumerate(orders):
        if not isinstance(order, dict):
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} must be a mapping"
            )
        symbol_idx = order.get("symbol_idx")
        if isinstance(symbol_idx, bool) or not isinstance(symbol_idx, int):
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has invalid symbol_idx"
            )
        if symbol_idx not in idx_to_symbol:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has unknown symbol_idx {symbol_idx}"
            )
        pside = order.get("pside")
        if not isinstance(pside, str) or pside not in {"long", "short"}:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has invalid pside"
            )
        qty = _validated_rust_finite_number(
            order.get("qty"), f"order {order_idx} has invalid qty"
        )
        if qty == 0.0:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has invalid qty"
            )
        price = _validated_rust_finite_number(
            order.get("price"), f"order {order_idx} has invalid price"
        )
        if price <= 0.0:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has invalid price"
            )
        order_type = order.get("order_type")
        if not isinstance(order_type, str) or not order_type:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has invalid order_type"
            )
        try:
            order_type_id = _pb_attr("pbr").order_type_snake_to_id(order_type)
            if _pb_attr("pbr").order_type_id_to_snake(order_type_id) != order_type:
                raise ValueError("order type lookup did not round-trip")
            if order_type in _LEGACY_UNEMITTABLE_RUST_ORDER_TYPES:
                raise ValueError("legacy order type has no Rust producer")
            order_side = determine_side_from_order_tuple((qty, price, order_type))
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has invalid order_type"
            ) from exc
        if not order_type.endswith(f"_{pside}"):
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} order_type disagrees with pside"
            )
        if (order_side == "buy") != (qty > 0.0):
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} qty sign disagrees with order_type"
            )
        pair = (symbol_idx, pside)
        keep_group = None
        if "keep_order_ref" in order or "residual_order_ref" in order:
            group = _validate_partial_reference(
                order, partial_orders, submitted_exchange_constraints[symbol_idx],
                submitted_position_sizes[pair], f"Rust orchestrator order {order_idx}",
            )
            if "keep_order_ref" in order:
                keep_group = group
        if order_type.startswith("entry_") and not submitted_global_side_enablement[pside]:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} is inconsistent with globally disabled {pside}"
            )
        _validate_rust_order_family_for_submitted_mode(
            order_type,
            submitted_input_modes[pair],
            0.0 if keep_group and order_type.startswith("entry_initial_normal_")
            else submitted_position_sizes[pair],
            submitted_symbol_side_eligibility[pair]
            and submitted_global_side_enablement[pside],
            f"Rust orchestrator order {order_idx}",
        )
        _validate_rust_order_family_for_submitted_strategy(
            order_type,
            submitted_strategy_kind,
            submitted_entry_sequential_staging[pair],
            submitted_close_retracement_enabled[pair],
            f"Rust orchestrator order {order_idx}",
        )
        if order_type.startswith("entry_"):
            entry_order_count[pair] = entry_order_count.get(pair, 0) + 1
            if submitted_entry_cooldown_single[pair] and entry_order_count[pair] > 1:
                raise FatalBotException(
                    f"Rust orchestrator {pside} entry batch for symbol_idx {symbol_idx} "
                    "contains more than one entry with positive submitted cooldown "
                    "or a proven single-add limit"
                )
            if (
                order_type == f"entry_initial_normal_{pside}"
                and submitted_position_sizes[pair] != 0.0
                and keep_group is None
            ):
                held_initial_normal_orders.append((order_idx, pside))
            if order_type == f"entry_initial_partial_{pside}":
                initial_partial_entry_count[pair] = (
                    initial_partial_entry_count.get(pair, 0) + 1
                )
                if initial_partial_entry_count[pair] > 1:
                    raise FatalBotException(
                        f"Rust orchestrator {pside} initial-partial entry batch for "
                        f"symbol_idx {symbol_idx} contains more than one entry"
                    )
            if order_type == f"entry_ema_anchor_{pside}":
                ema_anchor_entry_count[pair] = ema_anchor_entry_count.get(pair, 0) + 1
                if ema_anchor_entry_count[pair] > 1:
                    raise FatalBotException(
                        f"Rust orchestrator {pside} EMA Anchor entry batch for symbol_idx "
                        f"{symbol_idx} contains more than one entry"
                    )
            if submitted_entry_cooldown_active[pair] and not _only_own_entry_cooldown(
                keep_group, order.get("keep_order_ref"), cooldown_cutoffs.get(pair)
            ):
                raise FatalBotException(
                    f"Rust orchestrator order {order_idx} is inconsistent with submitted entry cooldown"
                )
        if order_type.startswith("entry_") and submitted_position_sizes[pair] == 0.0:
            flat_entry_pairs.add(pair)
            flat_entry_order_types.setdefault(pair, []).append(order_type)
        if _rust_order_requires_risk_critical_priority(order_type):
            if pair in protective_reducer_order_indices:
                previous_idx = protective_reducer_order_indices[pair]
                raise FatalBotException(
                    "Rust orchestrator orders "
                    f"{previous_idx} and {order_idx} contain competing protective reducers"
                )
            protective_reducer_order_indices[pair] = order_idx
        if order_type.startswith("close_"):
            if order_type.startswith(("close_ema_anchor_", "close_trailing_")):
                # A single objective may be satisfied by distinct, independently
                # proven physical slices. Never admit a second create or price.
                key = (*pair, order_type)
                if key in single_close_prices and (
                    keep_group is None or single_close_prices[key] != price
                ):
                    family = ("EMA Anchor close" if order_type.startswith("close_ema_anchor_")
                              else "trailing-martingale close")
                    description = ("close" if order_type.startswith("close_ema_anchor_")
                                   else "trailing close")
                    raise FatalBotException(
                        f"Rust orchestrator {pside} {family} batch for symbol_idx "
                        f"{symbol_idx} contains more than one {description}"
                    )
                single_close_prices[key] = price if keep_group else None
            if order_type.startswith("close_panic_"):
                panic_close_pairs.add(pair)
            if order_type.startswith("close_panic_") and not math.isclose(
                abs(qty),
                abs(submitted_position_sizes[pair]),
                rel_tol=0.0,
                abs_tol=_rust_representation_tolerance(
                    qty, submitted_position_sizes[pair]
                ),
            ):
                raise FatalBotException(
                    f"Rust orchestrator order {order_idx} panic quantity does not equal submitted position"
                )
            aggregate_close_qty[pair] = aggregate_close_qty.get(pair, 0.0) + abs(qty)
            aggregate_tolerance = _rust_representation_tolerance(
                aggregate_close_qty[pair], submitted_position_sizes[pair]
            )
            if (
                aggregate_close_qty[pair]
                > submitted_position_sizes[pair] + aggregate_tolerance
            ):
                raise FatalBotException(
                    f"Rust orchestrator close quantity for symbol_idx {symbol_idx} "
                    f"{pside} exceeds submitted position"
                )
        execution_type = order.get("execution_type")
        if not isinstance(execution_type, str) or execution_type not in {
            "limit",
            "market",
        }:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has invalid execution_type"
            )
        if execution_type == "limit":
            _validate_rust_limit_price_exchange_constraints(
                price,
                submitted_exchange_constraints[symbol_idx],
                f"Rust orchestrator order {order_idx} symbol_idx={symbol_idx} "
                f"order_type={order_type}",
            )
        expected_execution_type = _expected_rust_execution_type(
            global_input,
            submitted_hsl_execution_policy[pair],
            submitted_order_books[symbol_idx],
            order_type,
            qty,
            price,
        )
        if order_type.startswith("close_grid_") and submitted_close_retracement_enabled[pair] == "degraded":
            expected_execution_type = "limit"
        if execution_type != expected_execution_type:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has execution_type "
                "inconsistent with its submitted input"
            )
        if keep_group is None and order_type.startswith("close_"):
            _validate_rust_close_exchange_constraints(
                qty,
                submitted_position_sizes[pair],
                submitted_order_books[symbol_idx],
                submitted_exchange_constraints[symbol_idx],
                f"Rust orchestrator order {order_idx}",
                minimum_price=price if execution_type == "limit" else None,
            )
        if keep_group is None and order_type.startswith("entry_"):
            bid, ask = submitted_order_books[symbol_idx]
            entry_cost_price = (
                (ask if qty > 0.0 else bid) if execution_type == "market" else price
            )
            _validate_rust_entry_exchange_constraints(
                qty,
                entry_cost_price,
                submitted_exchange_constraints[symbol_idx],
                f"Rust orchestrator order {order_idx}",
            )
        if order_type.startswith("close_panic_") and execution_type == "limit":
            _validate_rust_panic_limit_price(
                price,
                pside,
                submitted_order_books[symbol_idx],
                submitted_exchange_constraints[symbol_idx],
                f"Rust orchestrator order {order_idx}",
            )
        execution_priority = order.get("execution_priority")
        if not isinstance(execution_priority, str) or execution_priority not in {
            "ordinary",
            "risk_critical",
        }:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has invalid execution_priority"
            )
        _validate_intrinsic_rust_execution_priority(
            order_type,
            execution_priority,
            f"Rust orchestrator order {order_idx}",
        )
        _validate_rust_reducer_enablement(
            order_type,
            pair,
            submitted_reducer_family_enablement,
            submitted_auto_unstuck_allowed,
            f"Rust orchestrator order {order_idx}",
        )
        conversion_identity = rust_order_conversion_identity(
            idx_to_symbol[symbol_idx], qty, price, order_type
        )
        _record_conversion_identity(
            seen_conversion_identities, conversion_identity, order_idx,
            order.get("keep_order_ref"), "Rust orchestrator orders",
        )
        if (
            order_type.startswith("entry_")
            and submitted_entry_sequential_staging[pair] != "grid"
            and entry_order_count[pair] > 1
        ):
            raise FatalBotException(
                f"Rust orchestrator {pside} entry batch for symbol_idx {symbol_idx} "
                "contains more than one entry with positive submitted retracement"
            )

    if held_initial_normal_orders:
        order_idx, pside = held_initial_normal_orders[0]
        raise FatalBotException(
            f"Rust orchestrator order {order_idx} {pside} initial-normal entry "
            "requires a flat submitted side"
        )

    for (symbol_idx, pside), order_types in flat_entry_order_types.items():
        _validate_rust_flat_entry_batch(
            order_types,
            submitted_strategy_kind,
            pside,
            f"Rust orchestrator flat {pside} entry batch for symbol_idx {symbol_idx}",
        )

    diagnostics = out.get("diagnostics")
    if not isinstance(diagnostics, dict):
        raise FatalBotException("Rust orchestrator output missing valid diagnostics")
    if "warnings" not in diagnostics:
        raise FatalBotException(
            "Rust orchestrator diagnostics missing required warnings"
        )
    warnings = diagnostics["warnings"]
    if not isinstance(warnings, list):
        raise FatalBotException("Rust orchestrator warnings must be a list")
    warning_shapes = {
        "disabled_pside_has_position": {"symbol_idx", "pside"},
        "non_tradable_has_position": {"symbol_idx", "pside"},
        "strategy_input_unavailable": {"symbol_idx", "pside", "scope"},
        "partial_fill_unavailable": {"symbol_idx", "pside", "is_entry", "reason"},
        "twel_repair_blocked_by_loss_gate": {
            "pside",
            "current_twe",
            "twel_repair_target",
            "policy",
            "candidate_count",
            "blocked_order_count",
            "projected_twe_after_allowed_reductions",
        },
    }
    strategy_warnings = set()
    for warning_idx, warning in enumerate(warnings):
        context = f"warning {warning_idx}"
        if not isinstance(warning, dict) or len(warning) != 1:
            raise FatalBotException(
                f"Rust orchestrator {context} must contain exactly one warning variant"
            )
        variant, details = next(iter(warning.items()))
        if variant not in warning_shapes or not isinstance(details, dict):
            raise FatalBotException(
                f"Rust orchestrator {context} has invalid warning variant"
            )
        if set(details) != warning_shapes[variant]:
            raise FatalBotException(
                f"Rust orchestrator {context} has invalid warning fields"
            )
        pside = details.get("pside")
        if not isinstance(pside, str) or pside not in {"long", "short"}:
            raise FatalBotException(f"Rust orchestrator {context} has invalid pside")
        if variant in {
            "disabled_pside_has_position",
            "non_tradable_has_position",
            "strategy_input_unavailable",
            "partial_fill_unavailable",
        }:
            symbol_idx = details.get("symbol_idx")
            if (
                isinstance(symbol_idx, bool)
                or not isinstance(symbol_idx, int)
                or symbol_idx not in expected_symbol_idxs
            ):
                raise FatalBotException(
                    f"Rust orchestrator {context} has invalid symbol_idx"
                )
            if variant == "partial_fill_unavailable":
                if type(details["is_entry"]) is not bool or details["reason"] not in (
                    "independent_entry_cooldown", "reference_input_unavailable",
                    "ambiguous_objective", "ambiguous_allocation", "mixed_objectives",
                    "missing_execution_basis", "invalid_executable_price", "merged_wel_level",
                    "unproven_independent_cooldown", "unproven_own_cooldown",
                ):
                    raise FatalBotException(f"Rust orchestrator {context} has invalid partial fill warning")
            if variant == "strategy_input_unavailable":
                scope = details.get("scope")
                if scope == "strategy_orders":
                    strategy_warnings.add((symbol_idx, pside))
                if not isinstance(scope, str) or scope not in {
                    "forager_selection",
                    "one_way_arbitration",
                    "strategy_orders",
                    "unstuck",
                }:
                    raise FatalBotException(
                        f"Rust orchestrator {context} has invalid scope"
                    )
            continue
        for field in (
            "current_twe",
            "twel_repair_target",
            "projected_twe_after_allowed_reductions",
        ):
            _validated_rust_finite_number(
                details.get(field), f"{context} has invalid {field}"
            )
        policy = details.get("policy")
        if not isinstance(policy, str) or policy not in {
            "reduce_overweight",
            "reduce_portfolio",
        }:
            raise FatalBotException(f"Rust orchestrator {context} has invalid policy")
        for field in ("candidate_count", "blocked_order_count"):
            value = details.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise FatalBotException(
                    f"Rust orchestrator {context} has invalid {field}"
                )
    if "symbol_states" not in diagnostics:
        raise FatalBotException(
            "Rust orchestrator diagnostics missing required symbol_states"
        )
    symbol_states = diagnostics["symbol_states"]
    if not isinstance(symbol_states, list):
        raise FatalBotException("Rust orchestrator symbol_states must be a list")
    seen_symbol_idxs: set[int] = set()
    submitted_symbol_states: dict[tuple[int, str], dict] = {}
    valid_modes = {"normal", "panic", "graceful_stop", "tp_only", "manual"}
    for state_idx, row in enumerate(symbol_states):
        if not isinstance(row, dict):
            raise FatalBotException(
                f"Rust orchestrator symbol_state {state_idx} must be a mapping"
            )
        symbol_idx = row.get("symbol_idx")
        if (
            isinstance(symbol_idx, bool)
            or not isinstance(symbol_idx, int)
            or symbol_idx not in expected_symbol_idxs
            or symbol_idx in seen_symbol_idxs
        ):
            raise FatalBotException(
                f"Rust orchestrator symbol_state {state_idx} has invalid symbol_idx"
            )
        seen_symbol_idxs.add(symbol_idx)
        for pside in ("long", "short"):
            side_state = row.get(pside)
            if not isinstance(side_state, dict):
                raise FatalBotException(
                    f"Rust orchestrator symbol_state {state_idx} has invalid {pside} state"
                )
            input_mode = (
                side_state.get("input_mode") if "input_mode" in side_state else object()
            )
            if input_mode is not None and (
                not isinstance(input_mode, str) or input_mode not in valid_modes
            ):
                raise FatalBotException(
                    f"Rust orchestrator symbol_state {state_idx} has invalid {pside} input_mode"
                )
            if input_mode != submitted_input_modes[(symbol_idx, pside)]:
                raise FatalBotException(
                    f"Rust orchestrator symbol_state {state_idx} has {pside} input_mode "
                    "inconsistent with its submitted input"
                )
            effective_mode = side_state.get("effective_mode")
            if not isinstance(effective_mode, str) or effective_mode not in valid_modes:
                raise FatalBotException(
                    f"Rust orchestrator symbol_state {state_idx} has invalid {pside} effective_mode"
                )
            expected_effective_mode = _expected_rust_effective_mode(
                submitted_input_modes[(symbol_idx, pside)],
                submitted_position_sizes[(symbol_idx, pside)] != 0.0,
            )
            if effective_mode != expected_effective_mode:
                raise FatalBotException(
                    f"Rust orchestrator symbol_state {state_idx} has {pside} effective_mode "
                    "inconsistent with its submitted input"
                )
            for field in ("active", "allow_initial"):
                if not isinstance(side_state.get(field), bool):
                    raise FatalBotException(
                        f"Rust orchestrator symbol_state {state_idx} has invalid {pside} {field}"
                    )
            submitted_symbol_states[(symbol_idx, pside)] = side_state
            if side_state["allow_initial"] and not submitted_global_side_enablement[pside]:
                raise FatalBotException("Rust orchestrator disabled side reports initial-entry permission")
            if side_state["active"] and (
                not submitted_symbol_side_eligibility[(symbol_idx, pside)]
                or (
                    submitted_position_sizes[(symbol_idx, pside)] == 0.0
                    and not submitted_global_side_enablement[pside]
                )
            ):
                raise FatalBotException(
                    f"Rust orchestrator symbol_state {state_idx} has {pside} active "
                    "inconsistent with submitted eligibility"
                )
            if (
                not side_state["active"]
                and submitted_symbol_side_eligibility[(symbol_idx, pside)]
                and submitted_position_sizes[(symbol_idx, pside)] != 0.0
                and submitted_input_modes[(symbol_idx, pside)] != "manual"
            ):
                raise FatalBotException(
                    f"Rust orchestrator symbol_state {state_idx} has {pside} inactive "
                    "inconsistent with submitted managed position"
                )
    if seen_symbol_idxs != expected_symbol_idxs:
        raise FatalBotException(
            "Rust orchestrator symbol_states do not cover the requested symbols"
        )

    submitted_symbol_idx_order = [
        int(row["symbol_idx"]) for row in orchestrator_input["symbols"]
    ]
    for pside in ("long", "short"):
        eligible_count = sum(
            submitted_symbol_side_eligibility[(symbol_idx, pside)]
            for symbol_idx in expected_symbol_idxs
        )
        forced_normal_count = sum(
            submitted_symbol_side_eligibility[(symbol_idx, pside)]
            and submitted_input_modes[(symbol_idx, pside)] == "normal"
            for symbol_idx in expected_symbol_idxs
        )
        effective_n_positions = max(
            min(submitted_global_side_n_positions[pside], eligible_count),
            forced_normal_count,
        )
        held_workspace_count = sum(
            submitted_position_sizes[(symbol_idx, pside)] != 0.0
            and submitted_input_modes[(symbol_idx, pside)] != "manual"
            for symbol_idx in expected_symbol_idxs
        )
        workspace_active_idxs = {
            symbol_idx
            for symbol_idx in expected_symbol_idxs
            if submitted_position_sizes[(symbol_idx, pside)] != 0.0
            and submitted_input_modes[(symbol_idx, pside)] != "manual"
        }
        if submitted_global_side_enablement[pside]:
            opposite_pside = "short" if pside == "long" else "long"
            for symbol_idx in submitted_symbol_idx_order:
                if len(workspace_active_idxs) >= effective_n_positions:
                    break
                pair = (symbol_idx, pside)
                if (
                    symbol_idx in workspace_active_idxs
                    or not submitted_symbol_side_eligibility[pair]
                    or submitted_input_modes[pair] != "normal"
                    or (
                        not submitted_hedge_mode
                        and submitted_position_sizes[(symbol_idx, opposite_pside)]
                        != 0.0
                    )
                ):
                    continue
                workspace_active_idxs.add(symbol_idx)
                if not submitted_symbol_states[pair]["active"]:
                    raise FatalBotException(
                        f"Rust orchestrator symbol_state for symbol_idx {symbol_idx} "
                        f"has {pside} inactive inconsistent with submitted forced-normal capacity"
                    )
        max_flat_active = max(effective_n_positions - held_workspace_count, 0)
        flat_active_count = sum(
            submitted_position_sizes[(symbol_idx, pside)] == 0.0
            and submitted_symbol_states[(symbol_idx, pside)]["active"]
            for symbol_idx in expected_symbol_idxs
        )
        if flat_active_count > max_flat_active:
            raise FatalBotException(
                f"Rust orchestrator {pside} flat active set exceeds submitted position cap"
            )

    for pair in flat_entry_pairs:
        symbol_idx, pside = pair
        side_state = submitted_symbol_states[pair]
        if not side_state["active"] or not side_state["allow_initial"]:
            raise FatalBotException(
                f"Rust orchestrator flat {pside} entry for symbol_idx {symbol_idx} "
                "contradicts submitted symbol state"
            )

    if not submitted_hedge_mode:
        for symbol_idx in expected_symbol_idxs:
            long_allow_initial = submitted_symbol_states[(symbol_idx, "long")][
                "allow_initial"
            ]
            short_allow_initial = submitted_symbol_states[(symbol_idx, "short")][
                "allow_initial"
            ]
            if long_allow_initial and (
                submitted_position_sizes[(symbol_idx, "short")] != 0.0
                or short_allow_initial
            ):
                raise FatalBotException(
                    f"Rust orchestrator symbol_state for symbol_idx {symbol_idx} "
                    "violates submitted one-way position-side exclusion"
                )
            if (
                short_allow_initial
                and submitted_position_sizes[(symbol_idx, "long")] != 0.0
            ):
                raise FatalBotException(
                    f"Rust orchestrator symbol_state for symbol_idx {symbol_idx} "
                    "violates submitted one-way position-side exclusion"
                )

    for order_idx, order in enumerate(orders):
        order_type = str(order["order_type"])
        input_mode = submitted_input_modes[
            (int(order["symbol_idx"]), str(order["pside"]))
        ]
        expected_priority = _expected_rust_execution_priority(
            order_type,
            input_mode,
        )
        if order["execution_priority"] != expected_priority:
            raise FatalBotException(
                f"Rust orchestrator order {order_idx} has execution_priority "
                "inconsistent with its order_type and input mode"
            )

    if "loss_gate_blocks" not in diagnostics:
        raise FatalBotException(
            "Rust orchestrator diagnostics missing required loss_gate_blocks"
        )
    loss_gate_blocks = diagnostics["loss_gate_blocks"]
    if not isinstance(loss_gate_blocks, list):
        raise FatalBotException("Rust orchestrator loss_gate_blocks must be a list")
    gate_enabled = global_input.get("loss_gate_enabled")
    if type(gate_enabled) is not bool or "loss_gate_max_drawdown_fraction" not in global_input:
        raise FatalBotException("Rust orchestrator submitted malformed realized-loss gate policy")
    submitted_loss_gate_max_drawdown_fraction = global_input["loss_gate_max_drawdown_fraction"]
    if submitted_loss_gate_max_drawdown_fraction is None:
        if gate_enabled:
            raise FatalBotException("Rust orchestrator submitted enabled realized-loss gate without a cap")
    else:
        submitted_loss_gate_max_drawdown_fraction = _validated_rust_finite_number(
            submitted_loss_gate_max_drawdown_fraction,
            "submitted global input has invalid loss_gate_max_drawdown_fraction",
        )
        if not 0.0 <= submitted_loss_gate_max_drawdown_fraction < 1.0:
            raise FatalBotException("Rust orchestrator submitted invalid realized-loss gate cap")
    expected_floor = None
    if loss_gate_blocks:
        if not gate_enabled:
            raise FatalBotException("Rust orchestrator reported loss-gate blocks while the gate is disabled")
        raw_balance = _validated_rust_finite_number(
            orchestrator_input.get("balance_raw"), "submitted global input has invalid raw balance",
        )
        try:
            allowance = _pb_attr("pbr").calc_loss_gate_headroom_v9(
                raw_balance, gate_enabled, submitted_loss_gate_max_drawdown_fraction,
                global_input["realized_pnl_drawdown"],
            )
            expected_floor = raw_balance - allowance
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise FatalBotException("Rust loss-gate blocks require valid shared headroom") from exc
    finite_fields = (
        "qty",
        "price",
        "projected_pnl",
        "balance_before",
        "projected_balance_after",
        "balance_peak",
        "balance_floor",
        "loss_gate_max_drawdown_fraction",
    )
    for block_idx, block in enumerate(loss_gate_blocks):
        if not isinstance(block, dict):
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} must be a mapping"
            )
        symbol_idx = block.get("symbol_idx")
        if (
            isinstance(symbol_idx, bool)
            or not isinstance(symbol_idx, int)
            or symbol_idx not in expected_symbol_idxs
        ):
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} has invalid symbol_idx"
            )
        pside = block.get("pside")
        if not isinstance(pside, str) or pside not in {"long", "short"}:
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} has invalid pside"
            )
        order_type = block.get("order_type")
        if not isinstance(order_type, str) or not order_type.endswith(f"_{pside}"):
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} has invalid order_type"
            )
        try:
            _pb_attr("pbr").order_type_snake_to_id(order_type)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} has invalid order_type"
            ) from exc
        if not order_type.startswith("close_"):
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} order_type must be a close order"
            )
        if order_type.startswith("close_panic_"):
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} panic order_type "
                "bypasses the realized-loss gate"
            )
        pair = (symbol_idx, pside)
        if submitted_position_sizes[pair] == 0.0:
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} requires a submitted position"
            )
        _validate_rust_order_family_for_submitted_mode(
            order_type,
            submitted_input_modes[pair],
            submitted_position_sizes[pair],
            False,
            f"Rust orchestrator loss_gate_block {block_idx}",
        )
        _validate_rust_order_family_for_submitted_strategy(
            order_type,
            submitted_strategy_kind,
            submitted_entry_sequential_staging[pair],
            submitted_close_retracement_enabled[pair],
            f"Rust orchestrator loss_gate_block {block_idx}",
        )
        _validate_rust_reducer_enablement(
            order_type,
            pair,
            submitted_reducer_family_enablement,
            submitted_auto_unstuck_allowed,
            f"Rust orchestrator loss_gate_block {block_idx}",
        )
        finite_values: dict[str, float] = {}
        for field in finite_fields:
            value = _validated_rust_finite_number(
                block.get(field),
                f"loss_gate_block {block_idx} has invalid {field}",
            )
            finite_values[field] = value
            if field == "qty" and value == 0.0:
                raise FatalBotException(
                    f"Rust orchestrator loss_gate_block {block_idx} has invalid qty"
                )
            if field == "price" and value <= 0.0:
                raise FatalBotException(
                    f"Rust orchestrator loss_gate_block {block_idx} has invalid price"
                )
        if block.get("loss_gate_enabled") is not True:
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} reports disabled gate"
            )
        qty = finite_values["qty"]
        _validate_rust_limit_price_exchange_constraints(
            finite_values["price"],
            submitted_exchange_constraints[symbol_idx],
            f"Rust orchestrator loss_gate_block {block_idx}",
        )
        if (pside == "long" and qty >= 0.0) or (pside == "short" and qty <= 0.0):
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} qty sign disagrees with pside"
            )
        block_execution_type = _expected_rust_execution_type(
            global_input,
            submitted_hsl_execution_policy[pair],
            submitted_order_books[symbol_idx],
            order_type,
            qty,
            finite_values["price"],
        )
        if order_type.startswith("close_grid_") and submitted_close_retracement_enabled[pair] == "degraded":
            block_execution_type = "limit"
        _validate_rust_close_exchange_constraints(
            qty,
            submitted_position_sizes[pair],
            submitted_order_books[symbol_idx],
            submitted_exchange_constraints[symbol_idx],
            f"Rust orchestrator loss_gate_block {block_idx}",
            minimum_price=(
                finite_values["price"] if block_execution_type == "limit" else None
            ),
        )
        qty_tolerance = _rust_representation_tolerance(
            abs(qty), submitted_position_sizes[pair]
        )
        if abs(qty) > submitted_position_sizes[pair] + qty_tolerance:
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} qty exceeds submitted position"
            )
        projected_pnl = finite_values["projected_pnl"]
        balance_before = finite_values["balance_before"]
        projected_balance_after = finite_values["projected_balance_after"]
        balance_peak = finite_values["balance_peak"]
        balance_floor = finite_values["balance_floor"]
        loss_gate_max_drawdown_fraction = finite_values["loss_gate_max_drawdown_fraction"]
        if projected_pnl >= 0.0:
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} must have negative projected_pnl"
            )
        if balance_peak <= 0.0 or balance_before < balance_floor:
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} has invalid balance state"
            )
        if not 0.0 <= loss_gate_max_drawdown_fraction < 1.0:
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} has invalid loss_gate_max_drawdown_fraction"
            )
        if loss_gate_max_drawdown_fraction != submitted_loss_gate_max_drawdown_fraction:
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} loss_gate_max_drawdown_fraction "
                "is inconsistent with submitted policy"
            )
        if not math.isclose(
            projected_balance_after,
            balance_before + projected_pnl,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} has inconsistent projected balance"
            )
        if not math.isclose(
            balance_floor,
            expected_floor,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise FatalBotException(
                f"Rust orchestrator loss_gate_block {block_idx} has inconsistent balance floor"
            )

    from live.realized_close_admission import validate_allocations

    validate_allocations(diagnostics.get("close_allocations"), orders, orchestrator_input)

    def validate_diagnostic_symbol_idx(value: object, context: str) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in expected_symbol_idxs
        ):
            raise FatalBotException(
                f"Rust orchestrator {context} has invalid symbol_idx"
            )

    def validate_diagnostic_pside(value: object, context: str) -> None:
        if not isinstance(value, str) or value not in {"long", "short"}:
            raise FatalBotException(f"Rust orchestrator {context} has invalid pside")

    def validate_diagnostic_finite_fields(
        item: dict, fields: tuple[str, ...], context: str
    ) -> None:
        for field in fields:
            _validated_rust_finite_number(
                item.get(field), f"{context} has invalid {field}"
            )

    def validate_diagnostic_symbol_idx_list(value: object, context: str) -> None:
        if not isinstance(value, list):
            raise FatalBotException(f"Rust orchestrator {context} must be a list")
        for symbol_idx in value:
            validate_diagnostic_symbol_idx(symbol_idx, context)

    if "min_effective_cost_blocks" not in diagnostics:
        raise FatalBotException(
            "Rust orchestrator diagnostics missing required min_effective_cost_blocks"
        )
    min_effective_cost_blocks = diagnostics["min_effective_cost_blocks"]
    if not isinstance(min_effective_cost_blocks, list):
        raise FatalBotException(
            "Rust orchestrator min_effective_cost_blocks must be a list"
        )
    min_cost_finite_fields = (
        "balance",
        "effective_limit",
        "entry_initial_qty_fraction",
        "projected_initial_cost",
        "effective_min_cost",
    )
    for block_idx, block in enumerate(min_effective_cost_blocks):
        context = f"min_effective_cost_block {block_idx}"
        if not isinstance(block, dict):
            raise FatalBotException(f"Rust orchestrator {context} must be a mapping")
        validate_diagnostic_symbol_idx(block.get("symbol_idx"), context)
        validate_diagnostic_pside(block.get("pside"), context)
        validate_diagnostic_finite_fields(block, min_cost_finite_fields, context)

    if "forager_selections" not in diagnostics:
        raise FatalBotException(
            "Rust orchestrator diagnostics missing required forager_selections"
        )
    forager_selections = diagnostics["forager_selections"]
    if not isinstance(forager_selections, list):
        raise FatalBotException("Rust orchestrator forager_selections must be a list")
    score_finite_fields = (
        "score",
        "volume_component",
        "ema_readiness_component",
        "log_range_component",
        "rms_directionality_component",
    )
    event_finite_fields = (
        "incumbent_score",
        "challenger_score",
        "score_gap",
    )
    forager_selected_pairs: set[tuple[int, str]] = set()
    forager_selection_sides: set[str] = set()
    exclusion_features = {
        "missing_volume": "volume",
        "missing_log_range": "log_range",
        "missing_ema_bands": "ema_bands",
        "invalid_ema_bands": "ema_bands",
        "invalid_entry_offset": "ema_bands",
        "missing_rms": "rms_directionality",
        "rms_warmup": "rms_directionality",
    }
    for selection_idx, selection in enumerate(forager_selections):
        context = f"forager_selection {selection_idx}"
        if not isinstance(selection, dict):
            raise FatalBotException(f"Rust orchestrator {context} must be a mapping")
        selection_pside = selection.get("pside")
        validate_diagnostic_pside(selection_pside, context)
        if selection_pside in forager_selection_sides:
            raise FatalBotException(f"Rust orchestrator {context} repeats a selection side")
        forager_selection_sides.add(selection_pside)
        for field in ("slots_to_fill", "candidate_count", "eligible_count"):
            value = selection.get(field)
            if type(value) is not int or value < 0:
                raise FatalBotException(f"Rust orchestrator {context} has invalid {field}")
        if not isinstance(selection.get("ranking_required"), bool):
            raise FatalBotException(
                f"Rust orchestrator {context} has invalid ranking_required"
            )
        validate_diagnostic_finite_fields(selection, ("score_hysteresis_margin",), context)
        for field in ("selected_symbol_indices", "incumbent_symbol_indices"):
            validate_diagnostic_symbol_idx_list(
                selection.get(field), f"{context} {field}"
            )
        selected_symbol_indices = selection["selected_symbol_indices"]
        for symbol_idx in selected_symbol_indices:
            pair = (symbol_idx, selection_pside)
            side_state = submitted_symbol_states[pair]
            if submitted_position_sizes[pair] != 0.0 or not side_state["active"]:
                raise FatalBotException(
                    f"Rust orchestrator {context} selected_symbol_indices "
                    "disagree with submitted flat active symbol states"
                )
            forager_selected_pairs.add(pair)

        excluded = selection.get("excluded_candidates")
        if not isinstance(excluded, list):
            raise FatalBotException(f"Rust orchestrator {context} excluded_candidates must be a list")
        excluded_indices = set()
        for row in excluded:
            if not isinstance(row, dict):
                raise FatalBotException(f"Rust orchestrator {context} exclusion must be a mapping")
            idx = row.get("symbol_idx")
            validate_diagnostic_symbol_idx(idx, f"{context} exclusion")
            reason = row.get("reason")
            if (
                not isinstance(reason, str)
                or reason not in exclusion_features
                or row.get("feature") != exclusion_features[reason]
                or idx in excluded_indices
                or idx in selected_symbol_indices
            ):
                raise FatalBotException(f"Rust orchestrator {context} has invalid exclusion")
            excluded_indices.add(idx)
        deferral = selection.get("deferral_reason")
        if "deferral_reason" not in selection or deferral not in (None, "startup_refresh_pending"):
            raise FatalBotException(f"Rust orchestrator {context} has invalid deferral_reason")
        startup_ready = orchestrator_input.get("forager_ranking_ready", {}).get(
            selection_pside, True
        )
        expected_deferral = not startup_ready and selection["candidate_count"] > 0
        has_result = selected_symbol_indices or excluded or selection["eligible_count"]
        if bool(deferral) != expected_deferral or (deferral and has_result):
            raise FatalBotException(f"Rust orchestrator {context} has inconsistent startup deferral")
        if not deferral and (
            len(selected_symbol_indices) > selection["eligible_count"]
            or selection["eligible_count"] + len(excluded) != selection["candidate_count"]
        ):
            raise FatalBotException(f"Rust orchestrator {context} has inconsistent candidate counts")

        top_scores = selection.get("top_scores")
        if not isinstance(top_scores, list):
            raise FatalBotException(
                f"Rust orchestrator {context} top_scores must be a list"
            )
        for score_idx, score in enumerate(top_scores):
            score_context = f"{context} top_score {score_idx}"
            if not isinstance(score, dict):
                raise FatalBotException(
                    f"Rust orchestrator {score_context} must be a mapping"
                )
            validate_diagnostic_symbol_idx(score.get("symbol_idx"), score_context)
            rank = score.get("rank")
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
                raise FatalBotException(
                    f"Rust orchestrator {score_context} has invalid rank"
                )
            validate_diagnostic_finite_fields(score, score_finite_fields, score_context)
            for field in ("selected", "incumbent"):
                if not isinstance(score.get(field), bool):
                    raise FatalBotException(
                        f"Rust orchestrator {score_context} has invalid {field}"
                    )

        hysteresis_events = selection.get("hysteresis_events")
        if not isinstance(hysteresis_events, list):
            raise FatalBotException(
                f"Rust orchestrator {context} hysteresis_events must be a list"
            )
        for event_idx, event in enumerate(hysteresis_events):
            event_context = f"{context} hysteresis_event {event_idx}"
            if not isinstance(event, dict):
                raise FatalBotException(
                    f"Rust orchestrator {event_context} must be a mapping"
                )
            for field in ("incumbent_symbol_idx", "challenger_symbol_idx"):
                validate_diagnostic_symbol_idx(
                    event.get(field), f"{event_context} {field}"
                )
            validate_diagnostic_finite_fields(event, event_finite_fields, event_context)
            if not isinstance(event.get("kept_incumbent"), bool):
                raise FatalBotException(
                    f"Rust orchestrator {event_context} has invalid kept_incumbent"
                )
    for pair, side_state in submitted_symbol_states.items():
        if (
            submitted_position_sizes[pair] == 0.0
            and side_state["active"]
            and submitted_input_modes[pair] != "normal"
            and pair not in forager_selected_pairs
        ):
            symbol_idx, pside = pair
            raise FatalBotException(
                f"Rust orchestrator flat active {pside} symbol_idx {symbol_idx} "
                "is missing from submitted forager selections"
            )
    for pair, position_size in submitted_position_sizes.items():
        symbol_idx, pside = pair
        if (
            submitted_input_modes[pair] == "panic"
            and position_size > 1e-12
            and pair not in panic_close_pairs
        ):
            raise FatalBotException(
                f"Rust orchestrator panic {pside} batch for symbol_idx {symbol_idx} "
                "is missing required full-position panic close"
            )
    _validate_rust_close_availability(
        diagnostics.get("close_availability", []),
        orders,
        orchestrator_input,
        expected_symbol_idxs,
        submitted_position_sizes,
        submitted_global_side_enablement,
        strategy_warnings,
        unavailable_cooldowns,
    )
    return orders


def _reject_duplicate_json_object_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_nonstandard_json_constant(constant: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant {constant!r}")


def _parse_finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON float {value!r}")
    return parsed


def parse_and_validate_protective_closes(
    out_json: object, inputs: list[dict]
) -> list[dict]:
    """Validate the entire minimal Rust exit batch before consuming any order."""
    try:
        orders = json.loads(
            out_json,
            object_pairs_hook=_reject_duplicate_json_object_keys,
            parse_constant=_reject_nonstandard_json_constant,
            parse_float=_parse_finite_json_float,
        )
    except (TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise FatalBotException(
            "Rust protective closes returned malformed JSON"
        ) from exc
    if not isinstance(orders, list):
        raise FatalBotException("Rust protective closes must be a list")
    expected = {
        (item["symbol_idx"], item["pside"]): item
        for item in inputs
        if item["position_size"] != 0.0
    }
    seen = set()
    for order in orders:
        if not isinstance(order, dict):
            raise FatalBotException("Rust protective close must be a mapping")
        idx, pside = order.get("symbol_idx"), order.get("pside")
        if type(idx) is not int or not isinstance(pside, str):
            raise FatalBotException("Rust protective close has invalid scope")
        pair = (idx, pside)
        if pair not in expected or pair in seen:
            raise FatalBotException(
                "Rust protective close has unexpected or duplicate scope"
            )
        seen.add(pair)
        item = expected[pair]
        qty = _validated_rust_finite_number(order.get("qty"), "protective close qty")
        price = _validated_rust_finite_number(
            order.get("price"), "protective close price"
        )
        if qty != -item["position_size"] or price <= 0.0:
            raise FatalBotException(
                "Rust protective close must close the whole current position"
            )
        if (
            "keep_order_ref" in order
            or "residual_order_ref" in order
            or order.get("order_type") != f"close_panic_{pside}"
            or order.get("execution_type") != item["execution_type"]
            or order.get("execution_priority") != "risk_critical"
        ):
            raise FatalBotException(
                "Rust protective close disagrees with submitted execution policy"
            )
        _validate_rust_panic_price(
            price,
            pside,
            (item["order_book"]["bid"], item["order_book"]["ask"]),
            item["price_step"],
            "Rust protective close",
        )
    if seen != set(expected):
        raise FatalBotException("Rust protective closes omitted an exposed scope")
    return orders


def parse_and_validate_rust_orchestrator_output(
    out_json: object,
    idx_to_symbol: dict[int, str],
    orchestrator_input: object,
    *,
    active_entry_cooldowns: set[tuple[int, str]] | None = None,
) -> tuple[dict, list[dict]]:
    """Decode and validate Rust output, preserving malformed-output fatality."""
    try:
        out = json.loads(
            out_json,
            object_pairs_hook=_reject_duplicate_json_object_keys,
            parse_constant=_reject_nonstandard_json_constant,
            parse_float=_parse_finite_json_float,
        )
    except (TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise FatalBotException("Rust orchestrator returned malformed JSON") from exc
    orders = validate_rust_orchestrator_output(
        out, idx_to_symbol, orchestrator_input, active_entry_cooldowns=active_entry_cooldowns
    )
    return out, orders


def order_churn_risk_active_pairs_from_rust_output(
    out: dict, idx_to_symbol: dict[int, str]
) -> tuple[tuple[str, str], ...]:
    """Return symbol/pside pairs whose Rust plan is under an active risk phase.

    Raw balance is intentionally not an epoch scalar: quote-valued collateral may
    move on every market tick.  Rust remains authoritative for raw-balance risk
    behavior, and its emitted risk-critical orders plus realized-loss blocks are
    the behavioral phase boundary needed by churn reconciliation.
    """
    if not isinstance(out, dict):
        raise ValueError("Rust orchestrator output must be a dict")
    pairs: set[tuple[str, str]] = set()

    def add_pair(item: dict, *, context: str) -> None:
        if not isinstance(item, dict):
            raise ValueError(f"Rust {context} item must be a dict")
        try:
            symbol_idx = int(item["symbol_idx"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Rust {context} item missing valid symbol_idx") from exc
        symbol = idx_to_symbol.get(symbol_idx)
        if not symbol:
            raise ValueError(f"Rust {context} item has unknown symbol_idx {symbol_idx}")
        pside = str(item.get("pside") or "").lower()
        if pside not in {"long", "short"}:
            raise ValueError(f"Rust {context} item missing valid pside")
        pairs.add((str(symbol), pside))

    orders = out["orders"]
    if not isinstance(orders, list):
        raise ValueError("Rust orchestrator orders must be a list")
    for order in orders:
        if not isinstance(order, dict):
            raise ValueError("Rust orchestrator order must be a dict")
        if str(order.get("execution_priority") or "").lower() == "risk_critical":
            add_pair(order, context="risk-critical order")

    diagnostics = out["diagnostics"]
    if not isinstance(diagnostics, dict):
        raise ValueError("Rust orchestrator diagnostics must be a dict")
    loss_gate_blocks = diagnostics.get("loss_gate_blocks", [])
    if not isinstance(loss_gate_blocks, list):
        raise ValueError("Rust loss_gate_blocks must be a list")
    for block in loss_gate_blocks:
        add_pair(block, context="loss-gate block")
    return tuple(sorted(pairs))


def _emit_order_churn_evidence_summary(
    bot,
    *,
    state: OrderChurnGateState,
    generation: int,
    reset: bool,
    decisions: Iterable[ChurnDecision],
    symbols: Iterable[str],
    snapshot_status: str = "observed",
) -> None:
    emitter = getattr(bot, "_emit_order_churn_evidence_event", None)
    if not callable(emitter):
        return
    decisions = list(decisions)
    reason_counts = Counter(decision.reason for decision in decisions)
    try:
        emitter(
            generation=generation,
            reset=reset,
            reset_count=state.reset_count,
            reason_counts=reason_counts,
            churn_count=sum(decision.churn_evidenced for decision in decisions),
            order_count=len(decisions),
            symbols=symbols,
            history_symbol_count=len(state.history_by_symbol),
            snapshot_status=snapshot_status,
        )
    except Exception as exc:
        logging.debug(
            "[event] order churn evidence emitter failed | error_type=%s",
            bounded_exception_type(exc),
        )


def prepare_order_churn_evidence(bot, ideal_orders: dict, *, generation: int) -> None:
    """Annotate Rust ideals from recent behavior without gating reconciliation."""
    state = bot._order_churn_gate_state
    activation_count = int(
        bot.live_value("order_replacement_churn_gate_activation_count")
    )
    reset = False
    if not state.history_started:
        state.history_started = True
        reset = True
        logging.info(
            "[order] churn evidence history initialized empty | reason=process_start"
        )
    current_universe = set(ideal_orders)
    current_universe.update(getattr(bot, "active_symbols", []) or [])
    current_universe.update((getattr(bot, "open_orders", {}) or {}).keys())
    current_universe.update(
        symbol
        for symbol in (getattr(bot, "positions", {}) or {})
        if _symbol_position_state(bot, symbol) != "flat"
    )
    history_symbols = state.symbols_with_history()
    if activation_count > 0:
        for symbol in history_symbols - current_universe:
            reset = state.clear_symbol_history(symbol) or reset
    complete_ideals = {
        str(symbol): list(ideal_orders.get(symbol, [])) for symbol in current_universe
    }
    if activation_count <= 0:
        reset = state.clear_history() or reset
        for orders in complete_ideals.values():
            for order in orders:
                order["_churn_evidence"] = False
                order["_churn_reason"] = "disabled"
        _emit_order_churn_evidence_summary(
            bot,
            state=state,
            generation=generation,
            reset=reset,
            decisions=[
                ChurnDecision(False, "disabled")
                for orders in complete_ideals.values()
                for _order in orders
            ],
            symbols=complete_ideals,
        )
        return
    window_seconds = (
        float(bot.live_value("order_replacement_churn_gate_window_minutes")) * 60.0
    )
    stability_seconds = (
        float(bot.live_value("order_replacement_churn_gate_stability_minutes")) * 60.0
    )
    decisions = state.evaluate_and_record(
        complete_ideals,
        now_monotonic=time.monotonic(),
        tolerance=float(bot.live_value("order_match_tolerance_fraction")),
        stability_seconds=stability_seconds,
        window_seconds=window_seconds,
        max_sample_gap_seconds=_order_churn_max_generation_gap_seconds(bot),
    )
    reset = state.history_reset_during_evaluation or reset
    risk_active_pairs = set(getattr(bot, "_order_churn_risk_active_pairs", ()) or ())
    for orders in complete_ideals.values():
        for order in orders:
            decision = decisions.get(id(order), ChurnDecision(False, "unavailable"))
            pair = (
                str(order.get("symbol") or ""),
                str(order.get("position_side") or ""),
            )
            if pair in risk_active_pairs:
                # Raw-balance risk behavior remains owned by Rust.  Never let
                # economy-only churn admission delay any order sharing the
                # affected symbol/pside while that risk phase is active.
                decision = ChurnDecision(False, "rust_risk_phase_active")
                decisions[id(order)] = decision
            order["_churn_evidence"] = bool(decision.churn_evidenced)
            order["_churn_reason"] = decision.reason
    _emit_order_churn_evidence_summary(
        bot,
        state=state,
        generation=generation,
        reset=reset,
        decisions=decisions.values(),
        symbols=complete_ideals,
    )


async def calc_orders_to_cancel_and_create_from_ideal(
    bot,
    ideal_orders,
    *,
    actual_symbols: Optional[Iterable[str]] = None,
    actual_psides_by_symbol: Optional[dict[str, Iterable[str]]] = None,
    apply_mode_filters: bool = True,
    collect_fresh_entry_eligibility: bool = True,
    sort_prices=None,
    close_unavailable: Optional[Iterable[tuple[str, str]]] = None,
    degraded_loss_gate_blocked_closes: Optional[dict[str, Iterable[dict]]] = None,
    degraded_unstuck: Optional[Iterable[tuple[str, str]]] = None,
):
    """Reconcile exchange orders against a supplied ideal order map.

    ``close_unavailable`` holds Rust-reported (symbol, pside) pairs whose close
    branch could not be evaluated; their valid resting reduce-only closes are
    preserved instead of cancelled (see ``reconcile_symbol_orders``).
    ``degraded_loss_gate_blocked_closes`` holds Rust-reported blocked limit
    closes while realized-loss memory is transiently degraded; matching resting
    reduce-only closes within tolerance are preserved instead of retired.
    ``degraded_unstuck`` holds Rust-reported (symbol, pside) pairs where
    configured auto-unstuck is transiently disabled because realized PnL is
    unavailable; at most one bot-owned resting reduce-only limit unstuck close
    is preserved across the account unless superseded by panic/WEL/TWEL.
    """
    close_unavailable_psides: dict[str, set[str]] = {}
    for symbol, pside in close_unavailable or ():
        close_unavailable_psides.setdefault(symbol, set()).add(pside)
    degraded_blocked_by_symbol: dict[str, tuple[dict, ...]] = {}
    for symbol, items in (degraded_loss_gate_blocked_closes or {}).items():
        blocked_items = tuple(items or ())
        if blocked_items:
            degraded_blocked_by_symbol[symbol] = blocked_items
    degraded_unstuck_psides: dict[str, set[str]] = {}
    for symbol, pside in degraded_unstuck or ():
        if pside in ("long", "short"):
            degraded_unstuck_psides.setdefault(symbol, set()).add(pside)
    bot._fresh_entry_eligibility_trace = None
    if not hasattr(bot, "_last_plan_detail"):
        bot._last_plan_detail = {}

    if actual_symbols is None:
        open_orders = getattr(bot, "open_orders", {})
        actual_symbols = sorted(
            set(getattr(bot, "active_symbols", []) or [])
            | set(ideal_orders if isinstance(ideal_orders, dict) else {})
            | {
                symbol for symbol in (open_orders if isinstance(open_orders, dict) else ())
                if isinstance(symbol, str) and symbol
            }
            | set((getattr(bot, "positions", {}) or {}).keys())
        )
    snapshot_preserve_psides: dict[str, set[str]] = {}
    for source in (close_unavailable_psides, degraded_unstuck_psides):
        for sym, psides in source.items():
            snapshot_preserve_psides.setdefault(sym, set()).update(psides)
    actual_orders = bot._snapshot_actual_orders(
        actual_symbols, psides_by_symbol=actual_psides_by_symbol,
        **({"close_unavailable": snapshot_preserve_psides} if snapshot_preserve_psides else {}),
    )
    for symbol_orders in actual_orders.values():
        for idx, order in enumerate(symbol_orders):
            tracked_pb_type = _resolve_tracked_unstuck_pb_order_type(bot, order)
            if tracked_pb_type is not None:
                symbol_orders[idx] = {**order, "pb_order_type": tracked_pb_type}
    trace = (
        _initialize_fresh_entry_trace(bot, ideal_orders, actual_orders)
        if collect_fresh_entry_eligibility and isinstance(ideal_orders, dict)
        else None
    )
    malformed_actual_symbols = set(
        getattr(bot, "_malformed_actual_order_symbols", set()) or set()
    )
    malformed_actual_counts = dict(
        getattr(bot, "_malformed_actual_order_counts", {}) or {}
    )
    unscoped_malformed = UNSCOPED_OPEN_ORDERS in malformed_actual_symbols
    connector_enabled = (
        connector_supports_order_churn_gate(bot)
        or (apply_mode_filters and bot._loss_gate_enabled())
    )
    keys = (
        (
            "symbol",
            "side",
            "position_side",
            "reduce_only",
            "type",
            "pb_order_type",
            "qty",
            "price",
        )
        if connector_enabled
        else ("symbol", "side", "position_side", "qty", "price")
    )
    to_cancel, to_create = [], []
    plan_summaries = []
    deferred_closes = []
    unstuck_slot_claimed = any(
        _order_pb_type(order).startswith("close_unstuck_")
        for orders in (ideal_orders.values() if isinstance(ideal_orders, dict) else ())
        if isinstance(orders, list)
        for order in orders
        if isinstance(order, dict)
    )
    if not unstuck_slot_claimed and malformed_actual_symbols:
        unstuck_slot_claimed = any(
            _is_bot_owned_unstuck_close(bot, order)
            for symbol, symbol_orders in actual_orders.items()
            if unscoped_malformed or symbol in malformed_actual_symbols
            for order in symbol_orders
        ) or _malformed_open_orders_have_identifiable_unstuck(
            bot,
            malformed_actual_symbols,
            unscoped_malformed=unscoped_malformed,
        )
    if not unstuck_slot_claimed and apply_mode_filters:
        unstuck_slot_claimed = any(
            _is_bot_owned_unstuck_close(bot, order)
            and _mode_filter_forbids_order_cancel(bot, symbol, order)
            for symbol, symbol_orders in actual_orders.items()
            for order in symbol_orders
        )
    for symbol, symbol_orders in actual_orders.items():
        ideal_list = (
            ideal_orders.get(symbol, []) if isinstance(ideal_orders, dict) else []
        )
        if unscoped_malformed or symbol in malformed_actual_symbols:
            if any(_is_bot_owned_unstuck_close(bot, order) for order in symbol_orders):
                unstuck_slot_claimed = True
            position_sides = (
                actual_psides_by_symbol.get(symbol, ())
                if actual_psides_by_symbol is not None
                else ("long", "short")
            )
            deferred_closes.extend(
                {"symbol": symbol, "position_side": pside}
                for pside in position_sides
                if _held_position_size(bot, symbol, pside)
                and not (
                    apply_mode_filters
                    and getattr(bot, "PB_modes", {}).get(pside, {}).get(symbol) == "manual"
                )
            )
            trace = _trace_record(
                trace,
                "record_blocked_orders",
                ideal_list,
                "malformed_actual_orders",
            )
            blocked_actual = len(symbol_orders) + int(
                malformed_actual_counts.get(symbol, 0) or 0
            )
            plan_summaries.append(
                (
                    symbol,
                    blocked_actual,
                    0,
                    len(ideal_list),
                    0,
                    blocked_actual + len(ideal_list),
                )
            )
            continue
        preserve = {}
        if symbol in close_unavailable_psides:
            preserve["close_unavailable_psides"] = close_unavailable_psides[symbol]
        if symbol in degraded_blocked_by_symbol:
            preserve["degraded_loss_gate_blocked_closes"] = degraded_blocked_by_symbol[symbol]
        if symbol in degraded_unstuck_psides:
            if not unstuck_slot_claimed:
                preserve["degraded_unstuck_psides"] = degraded_unstuck_psides[symbol]
            else:
                for pside in degraded_unstuck_psides[symbol]:
                    getattr(bot, "_degraded_unstuck_preserved_log", {}).pop(
                        (symbol, pside), None
                    )
        if trace is not None:
            cancel_, create_, raw_create = bot._reconcile_symbol_orders(
                symbol,
                symbol_orders,
                ideal_list,
                keys,
                apply_mode_filters=apply_mode_filters,
                **preserve,
                return_unfiltered_create=True,
            )
            trace = _trace_record(
                trace,
                "record_satisfied_orders",
                _orders_removed_by_identity(ideal_list, raw_create),
                "exact_reconciliation_match",
            )
            trace = _trace_record(
                trace,
                "record_blocked_orders",
                _orders_removed_by_identity(raw_create, create_),
                "mode_filter",
            )
        else:
            cancel_, create_ = bot._reconcile_symbol_orders(
                symbol,
                symbol_orders,
                ideal_list,
                keys,
                apply_mode_filters=apply_mode_filters,
                **preserve,
            )
        if not unstuck_slot_claimed:
            cancel_ids = {id(order) for order in cancel_}
            if any(
                id(order) not in cancel_ids and _is_bot_owned_unstuck_close(bot, order)
                for order in symbol_orders
            ):
                unstuck_slot_claimed = True
        pre_cancel = len(cancel_)
        pre_create = len(create_)
        cancel_, create_ = bot._annotate_order_deltas(cancel_, create_)
        before_tolerance_create = list(create_)
        # Unavailable-side leftovers are definite cancels (including excess size).
        # An approximate match to a new reducer could retain too much exposure.
        forced = []
        if symbol in close_unavailable_psides:
            psides = close_unavailable_psides[symbol]
            forced = [order for order in cancel_ if order["position_side"] in psides]
            cancel_ = [order for order in cancel_ if order["position_side"] not in psides]
        preserved_psides = set(close_unavailable_psides.get(symbol, ()))
        preserved_psides.update(
            row["position_side"] for row in ideal_list
            if "keep_order_ref" in row and row["reduce_only"]
        )
        for candidate in degraded_blocked_by_symbol.get(symbol, ()):
            if isinstance(candidate, dict):
                pside = str(candidate.get("position_side") or "")
                if pside in ("long", "short"):
                    preserved_psides.add(pside)
        preserved_psides.update(preserve.get("degraded_unstuck_psides", ()))
        grid_psides = set()
        if apply_mode_filters and connector_supports_order_churn_gate(bot) and create_:
            counts = Counter(
                row["position_side"] for row in ideal_list
                if row.get("pb_order_type", "").startswith("close_grid_")
            )
            grid_psides = {side for side, n in counts.items() if n > 1} - preserved_psides
        if preserved_psides or grid_psides:
            remaining_close_budgets = _remaining_close_budgets_by_pair(
                bot,
                symbol,
                symbol_orders,
                [*cancel_, *forced],
                create_,
                psides=preserved_psides | grid_psides,
            )
            cancel_, create_, skipped = bot._apply_order_match_tolerance(
                cancel_,
                create_,
                remaining_close_budgets=remaining_close_budgets,
            )
        else:
            cancel_, create_, skipped = bot._apply_order_match_tolerance(cancel_, create_)
        if forced:
            cancel_ = [*cancel_, *forced]
        trace = _trace_record(
            trace,
            "record_satisfied_orders",
            _orders_removed_by_identity(before_tolerance_create, create_),
            "order_match_tolerance",
        )
        cancel_, create_ = _stage_grid_changes(
            bot, symbol, symbol_orders, ideal_list, cancel_, create_, grid_psides
        )
        plan_summaries.append(
            (symbol, pre_cancel, len(cancel_), pre_create, len(create_), skipped)
        )
        to_cancel += cancel_
        to_create += create_

    if deferred_closes:
        from passivbot_monitor import observe_close_deferral

        run_diagnostic_step(
            "observe malformed open-order close deferral",
            lambda: observe_close_deferral(
                bot, ReasonCodes.MALFORMED_OPEN_ORDER_SNAPSHOT, deferred_closes
            ),
        )
    if sort_prices is None:
        to_cancel = await bot._sort_orders_by_market_diff(to_cancel, "to_cancel")
        to_create = await bot._sort_orders_by_market_diff(to_create, "to_create")
    else:
        to_cancel = bot._sort_orders_at_market_prices(to_cancel, "to_cancel", sort_prices)
        to_create = bot._sort_orders_at_market_prices(to_create, "to_create", sort_prices)
    if plan_summaries:
        total_pre_cancel = sum(p[1] for p in plan_summaries)
        total_cancel = sum(p[2] for p in plan_summaries)
        total_pre_create = sum(p[3] for p in plan_summaries)
        total_create = len(to_create)
        total_skipped = sum(p[5] for p in plan_summaries)
        detail_parts = []
        untouched_cancel = total_pre_cancel - total_cancel
        untouched_create = total_pre_create - total_create
        passivbot_cls = _pb_attr("Passivbot")
        for symbol, pre_c, c, pre_cr, cr, skipped in plan_summaries:
            prev = bot._last_plan_detail.get(symbol)
            current = (c, cr, skipped)
            bot._last_plan_detail[symbol] = current
            if c or cr or skipped:
                if prev != current:
                    detail_parts.append(
                        f"{passivbot_cls._log_symbol(symbol)}:c{pre_c}->{c} "
                        f"cr{pre_cr}->{cr} skip{skipped}"
                    )
        detail = " | ".join(detail_parts[:6])
        summary_key = (
            total_pre_cancel,
            total_cancel,
            total_pre_create,
            total_create,
            total_skipped,
            untouched_cancel,
            untouched_create,
            detail,
        )
        if summary_key != getattr(bot, "_last_order_plan_summary", None):
            bot._last_order_plan_summary = summary_key
            if total_cancel or total_create or total_skipped:
                extra = []
                if untouched_cancel:
                    extra.append(f"unchanged_cancel={untouched_cancel}")
                if untouched_create:
                    extra.append(f"unchanged_create={untouched_create}")
                logging.debug(
                    "[order] order plan summary | cancel %d->%d | create %d->%d | skipped=%d%s%s",
                    total_pre_cancel,
                    total_cancel,
                    total_pre_create,
                    total_create,
                    total_skipped,
                    f" | {' '.join(extra)}" if extra else "",
                    f" | details: {detail}" if detail else "",
                )
    if collect_fresh_entry_eligibility:
        bot._fresh_entry_eligibility_trace = trace
    return to_cancel, to_create


def snapshot_actual_orders(
    bot,
    symbols: Optional[Iterable[str]] = None,
    *,
    psides_by_symbol: Optional[dict[str, Iterable[str]]] = None,
    close_unavailable: Optional[dict[str, set[str]]] = None,
) -> dict[str, list[dict]]:
    """Return a normalized snapshot of currently open orders keyed by symbol."""
    from live.partial_fills import physical_partial_leaves, working_partial

    connector_enabled = connector_supports_order_churn_gate(bot) or bot._loss_gate_enabled()
    actual_orders: dict[str, list[dict]] = {}
    malformed_counts: dict[str, int] = {}
    error_types: set[str] = set()
    open_orders_by_symbol = getattr(bot, "open_orders", {})
    if not isinstance(open_orders_by_symbol, dict):
        open_orders_by_symbol = {}
        malformed_counts[UNSCOPED_OPEN_ORDERS] = 1
        error_types.add("TypeError")
    for raw_symbol, bucket_orders in open_orders_by_symbol.items():
        valid_bucket_symbol = (
            isinstance(raw_symbol, str) and bool(raw_symbol) and raw_symbol == raw_symbol.strip()
        )
        if not valid_bucket_symbol or not isinstance(bucket_orders, list):
            symbol = raw_symbol if valid_bucket_symbol else UNSCOPED_OPEN_ORDERS
            malformed_counts[symbol] = malformed_counts.get(symbol, 0) + max(
                1, len(bucket_orders) if isinstance(bucket_orders, list) else 1,
            )
            error_types.add("TypeError")
    if symbols is None:
        requested_symbols = set(
            set(getattr(bot, "active_symbols", []) or [])
            | {
                symbol
                for symbol in open_orders_by_symbol
                if isinstance(symbol, str) and symbol.strip()
            }
            | set((getattr(bot, "positions", {}) or {}).keys())
        )
    else:
        requested_symbols = {str(symbol) for symbol in symbols if symbol}
    # Also diagnose malformed rows outside the requested reconciliation scopes.
    validation_symbols = requested_symbols | set(
        symbol
        for symbol in open_orders_by_symbol
        if isinstance(symbol, str) and symbol.strip()
    )
    pside_filter = None
    if psides_by_symbol is not None:
        pside_filter = {
            str(symbol): {str(pside) for pside in psides if pside}
            for symbol, psides in psides_by_symbol.items()
        }
    for symbol in sorted(str(symbol) for symbol in validation_symbols if symbol):
        return_symbol = symbol in requested_symbols
        symbol_orders = []
        allowed_psides = (
            pside_filter.get(symbol, set()) if pside_filter is not None else None
        )
        bucket_orders = open_orders_by_symbol.get(symbol, [])
        if not isinstance(bucket_orders, list) or symbol != symbol.strip():
            bucket_orders = []
        for order in bucket_orders:
            # A bucket cannot establish scope when its row disagrees or carries no symbol.
            order_symbol = order.get("symbol") if isinstance(order, dict) else None
            if not isinstance(order_symbol, str) or not order_symbol or order_symbol != symbol:
                malformed_counts[UNSCOPED_OPEN_ORDERS] = (
                    malformed_counts.get(UNSCOPED_OPEN_ORDERS, 0) + 1
                )
                error_types.add("ValueError" if isinstance(order, dict) else "TypeError")
                continue
            try:
                exchange_order_id = extract_order_exchange_id(order)
                if connector_enabled and not exchange_order_id:
                    raise ValueError("missing authoritative exchange order id")
                missing = [
                    key
                    for key in ("side", "position_side", "price")
                    if key not in order
                ]
                if missing:
                    raise ValueError(f"missing required fields {','.join(missing)}")
                raw_side = order["side"]
                raw_position_side = order["position_side"]
                if raw_side is None or raw_position_side is None:
                    raise ValueError("null side or position_side")
                side = str(raw_side).strip().lower()
                position_side = str(raw_position_side).strip().lower()
                if side not in {"buy", "sell"}:
                    raise ValueError("invalid side")
                if position_side not in {"long", "short"}:
                    raise ValueError("invalid position_side")
                if connector_enabled:
                    close_only_resolver = getattr(
                        bot, "_canonical_open_order_reduce_only", None
                    )
                    reduce_only = (
                        close_only_resolver(order)
                        if callable(close_only_resolver)
                        else extract_order_reduce_only(order)
                    )
                    if not isinstance(reduce_only, bool):
                        raise ValueError("missing authoritative close-only semantics")
                else:
                    reduce_only = (position_side == "long" and side == "sell") or (
                        position_side == "short" and side == "buy"
                    )
                preserve_candidate = close_unavailable and position_side in close_unavailable.get(symbol, ())
                if preserve_candidate and not connector_enabled:
                    resolver = getattr(bot, "_canonical_open_order_reduce_only", extract_order_reduce_only)
                    reduce_only = resolver(order) is True
                # Even a legacy match must prove close-only semantics before
                # binding a partially filled order to the strategy.
                partial = working_partial(
                    order, getattr(bot, "exchange", ""),
                    reduce_only=reduce_only if connector_enabled else getattr(
                        bot, "_canonical_open_order_reduce_only", extract_order_reduce_only
                    )(order),
                )
                # Protection applies to all working limits, including panic and
                # exposure reducers. Only attributed strategy orders may satisfy
                # a Rust continuation binding.
                partial_leaves = (
                    partial["remaining_qty"] if partial
                    else physical_partial_leaves(order, getattr(bot, "exchange", ""))
                )
                raw_execution_type = str(
                    order.get("type") or order.get("execution_type") or ""
                ).lower()
                execution_type = "limit" if raw_execution_type == "limit" else "unknown"
                if preserve_candidate and raw_execution_type == "market":
                    execution_type = "market"
                # Some unified open orders omit the original amount. Positive
                # fills and leaves still require a fresh account after cancel.
                has_partial = partial_leaves is not None or (
                    execution_type == "limit"
                    and (extract_order_float(order, ("filled",)) or 0) > 0
                )
                if partial_leaves is not None:
                    remaining_qty = partial_leaves
                elif has_partial or connector_enabled or (preserve_candidate and reduce_only):
                    remaining_qty = extract_order_remaining_qty(order)
                else:
                    remaining_qty = abs(float(order["qty"])) if "qty" in order else None
                if remaining_qty is None or remaining_qty <= 0.0:
                    raise ValueError(
                        "missing or contradictory authoritative remaining quantity"
                    )
                qty = float(remaining_qty)
                price = float(order["price"])
                if (
                    not math.isfinite(qty)
                    or not math.isfinite(price)
                    or qty <= 0.0
                    or price <= 0.0
                ):
                    raise ValueError("non-positive or non-finite qty or price")
                custom_id = extract_order_custom_id(order)
                pb_order_type = (
                    str(_pb_attr("custom_id_to_snake")(custom_id)).lower()
                    if custom_id
                    and _pb_attr("custom_id_has_explicit_passivbot_marker")(custom_id)
                    else "unknown"
                )
                if pb_order_type == "unknown":
                    tracked_pb_type = _resolve_tracked_unstuck_pb_order_type(
                        bot,
                        {
                            "symbol": order_symbol,
                            "side": side,
                            "position_side": position_side,
                            "reduce_only": reduce_only,
                            "pb_order_type": pb_order_type,
                            "id": exchange_order_id or order.get("id"),
                            "custom_id": custom_id,
                            "info": order.get("info"),
                        },
                    )
                    if tracked_pb_type is not None:
                        pb_order_type = tracked_pb_type
                if connector_enabled and pb_order_type != "unknown":
                    if pb_order_type.startswith("close_") and not reduce_only:
                        raise ValueError(
                            "close pb_order_type contradicts authoritative close-only semantics"
                        )
                    if pb_order_type.startswith("entry_") and reduce_only:
                        raise ValueError(
                            "entry pb_order_type contradicts authoritative close-only semantics"
                        )
                if not return_symbol or (
                    allowed_psides is not None and position_side not in allowed_psides
                ):
                    continue
                if partial:
                    exchange_order_id = partial["order_ref"]
                    pb_order_type = partial["order_type"]
                    execution_type = "limit"
                symbol_orders.append(
                    {
                        **({"_working_partial": True} if has_partial else {}),
                        **({"_partial_keep_eligible": True} if partial else {}),
                        "symbol": order_symbol,
                        "side": side,
                        "position_side": position_side,
                        "qty": qty,
                        "price": price,
                        "reduce_only": reduce_only,
                        "type": execution_type,
                        "pb_order_type": pb_order_type,
                        "id": exchange_order_id or order.get("id"),
                        "custom_id": custom_id,
                    }
                )
            except (TypeError, KeyError, ValueError, OverflowError) as exc:
                malformed_counts[symbol] = malformed_counts.get(symbol, 0) + 1
                error_types.add(bounded_exception_type(exc))
        if return_symbol:
            actual_orders[symbol] = symbol_orders
    bot._malformed_actual_order_symbols = set(malformed_counts)
    bot._malformed_actual_order_counts = malformed_counts
    unscoped_malformed = UNSCOPED_OPEN_ORDERS in malformed_counts
    if unscoped_malformed:
        mark_dirty = getattr(bot, "_mark_account_critical_state_dirty", None)
        kwargs = dict(
            reason=ReasonCodes.MALFORMED_OPEN_ORDER_SNAPSHOT,
            source="snapshot_actual_orders",
            level=logging.ERROR,
        )
        if callable(mark_dirty):
            mark_dirty(**kwargs)
        else:
            mark_account_critical_state_dirty(bot, **kwargs)
    run_diagnostic_step(
        "report malformed open orders",
        lambda: event_emitters.emit_malformed_open_orders(
            bot, malformed_counts, error_types, account_wide=unscoped_malformed
        ),
    )
    return actual_orders


def _stale_keep():
    from live.hsl_live import OrdinaryPlanDeferred

    # A revision or disappearance requires a fresh portfolio decision. Never
    # recreate from the stale leaves or silently skip part of a planned wave.
    raise OrdinaryPlanDeferred("account_cohort_changed_during_consumption")


def _consume_keeps(actual, ideal):
    """Reserve each physical order before ordinary exact or tolerant matching."""
    if not any("keep_order_ref" in order for order in ideal):
        return actual, ideal
    consumed = set()
    ordinary = []
    for intent in ideal:
        if "keep_order_ref" not in intent:
            ordinary.append(intent)
            continue
        ref = intent["keep_order_ref"]
        matches = [
            row for row in actual
            if row["position_side"] == intent["position_side"] and row.get("id") == ref
        ]
        if len(matches) != 1 or id(matches[0]) in consumed:
            _stale_keep()
        row = matches[0]
        if (
            not row.get("_working_partial")
            or not row.get("_partial_keep_eligible")
            or row.get("type") != "limit"
            or any(
                row.get(key) != intent[key]
                for key in ("symbol", "side", "reduce_only", "type", "pb_order_type", "qty", "price")
            )
        ):
            _stale_keep()
        consumed.add(id(row))
    return [order for order in actual if id(order) not in consumed], ordinary


def reconcile_symbol_orders(
    bot,
    symbol: str,
    actual_orders: list[dict],
    ideal_orders: list,
    keys: tuple[str, ...],
    *,
    apply_mode_filters: bool = True,
    return_unfiltered_create: bool = False,
    close_unavailable_psides: Iterable[str] = (),
    degraded_loss_gate_blocked_closes: Iterable[dict] = (),
    degraded_unstuck_psides: Iterable[str] = (),
) -> tuple[list[dict], list[dict]] | tuple[list[dict], list[dict], list[dict]]:
    """Return cancel/create lists for a single symbol after mode filtering."""
    original_by_classified_id: dict[int, dict] = {}
    classified_actual: list[dict] = []
    for order in actual_orders:
        tracked_pb_type = _resolve_tracked_unstuck_pb_order_type(bot, order)
        if tracked_pb_type is None and _is_bot_owned_unstuck_close(bot, order):
            pb_type = _order_pb_type(order)
            if pb_type.startswith("close_unstuck_") and not str(
                order.get("pb_order_type") or ""
            ).strip():
                tracked_pb_type = pb_type
        if tracked_pb_type is not None:
            classified = {**order, "pb_order_type": tracked_pb_type}
            original_by_classified_id[id(classified)] = order
            classified_actual.append(classified)
        else:
            classified_actual.append(order)
    original_ideal_by_classified_id: dict[int, dict] = {}
    classified_ideal: list[dict] = []
    for order in ideal_orders:
        if (
            isinstance(order, dict)
            and not str(order.get("pb_order_type") or "").strip()
            and _order_pb_type(order).startswith("close_unstuck_")
        ):
            classified = {**order, "pb_order_type": _order_pb_type(order)}
            original_ideal_by_classified_id[id(classified)] = order
            classified_ideal.append(classified)
        else:
            classified_ideal.append(order)
    match_actual, match_ideal = _consume_keeps(classified_actual, classified_ideal)
    if close_unavailable_psides:
        # A legacy connector normally matches on price, size and direction.
        # Its inferred direction alone cannot satisfy an independent risk close.
        ineligible = [
            order for order in match_actual
            if order["position_side"] in close_unavailable_psides
            and order.get("reduce_only") is not True
        ]
        ineligible_ids = {id(order) for order in ineligible}
        matchable = [
            order for order in match_actual if id(order) not in ineligible_ids
        ]
        to_cancel, to_create = filter_orders(matchable, match_ideal, keys)
        cancel_ids = ineligible_ids | {id(order) for order in to_cancel}
        to_cancel = [order for order in classified_actual if id(order) in cancel_ids]
    else:
        to_cancel, to_create = filter_orders(match_actual, match_ideal, keys)
    if (
        close_unavailable_psides
        or degraded_loss_gate_blocked_closes
        or degraded_unstuck_psides
    ):
        remaining_budgets = _init_close_preservation_budgets(
            bot, symbol, classified_actual, to_cancel, to_create
        )
        if close_unavailable_psides:
            to_cancel = preserve_close_unavailable_resting_closes(
                bot,
                symbol,
                ideal_orders,
                to_cancel,
                close_unavailable_psides,
                remaining_budgets=remaining_budgets,
            )
        if degraded_loss_gate_blocked_closes:
            cancel_ids = {id(order) for order in to_cancel}
            kept_protective_psides = {
                str(order.get("position_side") or "")
                for order in classified_actual
                if id(order) not in cancel_ids and _order_is_protective_reducer(order)
            } | {
                str(order.get("position_side") or "")
                for order in ideal_orders
                if _order_is_protective_reducer(order)
            }
            to_cancel = preserve_degraded_loss_gate_resting_closes(
                bot,
                symbol,
                ideal_orders,
                to_cancel,
                degraded_loss_gate_blocked_closes,
                remaining_budgets=remaining_budgets,
                kept_protective_psides=kept_protective_psides,
            )
        if degraded_unstuck_psides:
            cancel_ids = {id(order) for order in to_cancel}
            kept_protective_psides = {
                str(order.get("position_side") or "")
                for order in classified_actual
                if id(order) not in cancel_ids and _order_is_protective_reducer(order)
            } | {
                str(order.get("position_side") or "")
                for order in ideal_orders
                if _order_is_protective_reducer(order)
            } | {
                str(candidate.get("position_side") or "")
                for candidate in degraded_loss_gate_blocked_closes
                if isinstance(candidate, dict) and _order_is_protective_reducer(candidate)
            }
            to_cancel = preserve_degraded_unstuck_resting_closes(
                bot,
                symbol,
                ideal_orders,
                to_cancel,
                degraded_unstuck_psides,
                remaining_budgets=remaining_budgets,
                kept_protective_psides=kept_protective_psides,
            )
    raw_create = list(to_create)
    if apply_mode_filters:
        to_cancel, to_create = bot._apply_mode_filters(symbol, to_cancel, to_create)
    if original_by_classified_id:
        to_cancel = [
            original_by_classified_id.get(id(order), order) for order in to_cancel
        ]
    if original_ideal_by_classified_id:
        to_create = [
            original_ideal_by_classified_id.get(id(order), order) for order in to_create
        ]
        raw_create = [
            original_ideal_by_classified_id.get(id(order), order) for order in raw_create
        ]
    if return_unfiltered_create:
        return to_cancel, to_create, raw_create
    return to_cancel, to_create


def _held_position_size(bot, symbol: str, pside: str) -> Optional[float]:
    positions = getattr(bot, "positions", None)
    if not isinstance(positions, dict):
        return None
    sides = positions.get(symbol)
    side = sides.get(pside) if isinstance(sides, dict) else None
    if not isinstance(side, dict):
        return None
    raw_size = side.get("size")
    if isinstance(raw_size, bool) or raw_size is None:
        return None
    try:
        size = float(raw_size)
    except (TypeError, ValueError):
        return None
    return size if math.isfinite(size) else None


def _signed_close_preservation_budget(
    bot,
    symbol: str,
    pside: str,
    actual_orders: list[dict],
    cancel_ids: set[int],
    to_create: list[dict],
) -> Optional[Decimal]:
    """Return signed remaining held-size close budget for one side, or None if unproven."""
    size = _held_position_size(bot, symbol, pside)
    if size is None or size == 0.0 or (size > 0.0) != (pside == "long"):
        return None
    budget = Decimal(str(abs(size)))
    for order in actual_orders:
        if id(order) in cancel_ids:
            continue
        if order.get("position_side") != pside or not _order_is_reduce_only(order):
            continue
        remaining = extract_order_remaining_qty(order)
        if remaining is None:
            return None
        budget -= Decimal(str(abs(remaining)))
    for order in to_create:
        if order.get("position_side") != pside or not _order_is_reduce_only(order):
            continue
        try:
            qty = abs(float(order["qty"]))
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(qty):
            return None
        budget -= Decimal(str(qty))
    return budget


def _pending_grid_write(bot, order):
    """Treat an unresolved close as occupying the slot until its existing guard clears."""
    from live.realized_close_admission import has_unresolved_close

    symbol, pside = order["symbol"], order["position_side"]
    if ordinary_create_recovery_blocks(bot, order) or has_unresolved_close(bot, symbol, pside):
        return True
    now = _utc_ms()
    if any(
        item["admitted_ms"] > now - INFLIGHT_CREATE_MAX_AGE_MS
        and item["symbol"] == symbol and item["position_side"] == pside
        and item["side"] == order["side"]
        for item in (getattr(bot, "_inflight_order_creates", {}) or {}).values()
    ):
        return True
    # Ambiguous requests enter the recent-execution list without a venue id.
    return any(
        row["execution_timestamp"] > now - RECENT_CREATE_MAX_AGE_MS
        and row.get("symbol") == symbol and row.get("position_side") == pside
        and row.get("side") == order["side"] and not extract_order_exchange_id(row)
        for row in getattr(bot, "recent_order_executions", ())
    )


def _grid_step(bot, symbol, pside, resting, targets, cancels, creates):
    """Select one change from the current plan. None leaves normal reconciliation intact."""
    from live import realized_close_admission as admission

    if not resting or len(targets) < 2 or len(targets) - len(resting) not in (0, 1):
        return None
    if any(
        row.get("pb_order_type") != f"close_grid_{pside}"
        or row.get("_working_partial")
        or "keep_order_ref" in row or "residual_order_ref" in row
        or row.get("execution_priority", "ordinary") != "ordinary"
        or row.get("type") != "limit" or row.get("reduce_only") is not True
        or not admission.profitable_limit_price(bot, row)
        for row in (*resting, *targets)
    ):
        return None
    if bot._loss_gate_enabled() and (
        any(admission.spends_headroom(bot, row, resting=True) for row in resting)
        or any(admission.spends_headroom(bot, row) for row in targets)
    ):
        return None

    # A missing level can be the result of the last cancellation. Never use
    # diagnostic delta annotations or nearest-price guesses to reconstruct it.
    tolerance = float(bot.live_value("order_match_tolerance_fraction"))
    paired = {}
    for old in resting:
        matches = [
            new for new in targets
            if abs(old["price"] - new["price"]) <= tolerance * new["price"]
        ]
        if len(matches) != 1 or id(matches[0]) in paired:
            return None
        paired[id(matches[0])] = old
    if {id(row) for row in cancels} != {
        id(paired[id(row)]) for row in creates if id(row) in paired
    }:
        return None

    free = _signed_close_preservation_budget(bot, symbol, pside, resting, set(), [])
    final = _signed_close_preservation_budget(
        bot, symbol, pside, resting, {id(row) for row in cancels}, creates
    )
    if free is None or free < 0 or final is None or final < 0:
        return None

    # Never release the next slot while a previous submission can still claim it.
    if _pending_grid_write(bot, creates[0]):
        return set()
    for new in creates:
        if id(new) not in paired:
            if Decimal(str(new["qty"])) <= free:
                return {id(new)}
            # Changed quantities no longer describe a funded replacement.
            return None

    # Largest reduction first ensures that the following replacement fits.
    # A stable plan then converges even when every level changes quantity.
    next_level = min(
        creates,
        key=lambda new: (
            Decimal(str(new["qty"])) - Decimal(str(paired[id(new)]["qty"])),
            new["price"],
        ),
    )
    return {id(paired[id(next_level)])}


def _stage_grid_changes(bot, symbol, actual, ideal, cancels, creates, psides):
    """Filter only proven ordinary grids, leaving entries and other sides untouched."""
    # Match ordinary planning. Waiting on background fills here would fall
    # through to bulk cancellation even with confirmed positions and orders.
    if not psides or not creates or close_snapshot_blocker(
        bot, getattr(bot, "_current_planning_snapshot", None), require_fill_confirmation=False
    ):
        return cancels, creates
    fetched = getattr(bot, "fetched_open_orders", None)
    if not isinstance(fetched, list):
        return cancels, creates
    rows = [row for row in fetched if isinstance(row, dict) and row.get("symbol") == symbol]
    if rows != bot.open_orders.get(symbol, []):
        return cancels, creates

    deferred = set()
    for pside in sorted(psides):
        def closes(orders):
            return [o for o in orders if o["position_side"] == pside and o["reduce_only"]]

        old, new = closes(cancels), closes(creates)
        if not new:
            continue
        resting = closes(actual)
        ids = {o["id"] for o in resting}
        if len(ids) != len(resting) or any(
            order_zero_fill(row) is not True
            for row in rows if extract_order_exchange_id(row) in ids
        ):
            continue
        step = _grid_step(bot, symbol, pside, resting, closes(ideal), old, new)
        if step is not None:
            deferred.update(id(o) for o in (*old, *new) if id(o) not in step)
    return (
        [o for o in cancels if id(o) not in deferred],
        [o for o in creates if id(o) not in deferred],
    )


def _remaining_close_budgets_by_pair(
    bot,
    symbol: str,
    actual_orders: list[dict],
    to_cancel: list[dict],
    to_create: list[dict],
    *,
    psides: Iterable[str] = ("long", "short"),
) -> dict[tuple[str, str], Optional[Decimal]]:
    """Return signed remaining held-size close budgets keyed by ``(symbol, pside)``."""
    cancel_ids = {id(order) for order in to_cancel}
    return {
        (symbol, pside): _signed_close_preservation_budget(
            bot, symbol, pside, actual_orders, cancel_ids, to_create
        )
        for pside in sorted(set(psides))
        if pside in ("long", "short")
    }


def _init_close_preservation_budgets(
    bot,
    symbol: str,
    actual_orders: list[dict],
    to_cancel: list[dict],
    to_create: list[dict],
) -> dict[str, Decimal]:
    """Compute one shared per-side remaining held-size close budget.

    Charges the actual remaining quantity of every resting close kept by normal
    reconciliation plus the planned quantity of every reduce-only close to be
    created, capped at the held position size.
    """
    cancel_ids = {id(order) for order in to_cancel}
    budgets: dict[str, Decimal] = {}
    for pside in ("long", "short"):
        size = _held_position_size(bot, symbol, pside)
        if size is None or size == 0.0 or (size > 0.0) != (pside == "long"):
            continue
        budget = _signed_close_preservation_budget(
            bot, symbol, pside, actual_orders, cancel_ids, to_create
        )
        budgets[pside] = budget if budget is not None and budget > 0 else Decimal("0")
    return budgets


def preserve_close_unavailable_resting_closes(
    bot,
    symbol: str,
    ideal_orders: list[dict],
    to_cancel: list[dict],
    close_unavailable_psides: Iterable[str],
    *,
    remaining_budgets: Optional[dict[str, Decimal]] = None,
) -> list[dict]:
    """Keep valid resting reduce-only closes for sides whose Rust close branch is unavailable.

    An empty Rust close set for such a side means "not evaluated", not "no close
    desired". A resting close is preserved only when the side is not in panic or
    manual mode, Rust planned no panic close for it, the matching position is
    held with the expected sign, the order is reduce-only on the closing order
    side, and the cumulative preserved quantity (plus resting closes Rust kept
    and reduce-only creates it planned) stays within the held size. Everything
    else, including entries and excess or conflicting closes, is still cancelled.
    """
    preserved: set[int] = set()
    modes = getattr(bot, "PB_modes", None) or {}
    for pside in sorted(set(close_unavailable_psides)):
        mode = (modes.get(pside) or {}).get(symbol)
        if mode in {"panic", "manual"}:
            continue
        if any(
            order.get("position_side") == pside and _order_is_panic(order)
            for order in ideal_orders
        ):
            continue
        size = _held_position_size(bot, symbol, pside)
        if size is None or size == 0.0 or (size > 0.0) != (pside == "long"):
            continue
        close_side = "sell" if pside == "long" else "buy"
        if remaining_budgets is not None:
            budget = remaining_budgets.get(pside, Decimal("0"))
        else:
            budget = Decimal(str(abs(size)))
            # Exact matches and planned replacements already consume their ideal quantity.
            budget -= sum(
                Decimal(str(order["qty"]))
                for order in ideal_orders
                if order.get("position_side") == pside and order.get("reduce_only") is True
            )
        # Close-input unavailability applies only to strategy closes; independent
        # protective reducers (WEL, TWEL, unstuck, panic) remain under current
        # Rust authority across both preservation passes.
        candidates = [
            order
            for order in to_cancel
            if order.get("position_side") == pside
            and order.get("reduce_only") is True
            and order.get("side") == close_side
            and str(order.get("type") or "").lower() != "market"
            and not _order_is_panic(order)
            and not _order_is_protective_reducer(order)
            and not _is_bot_owned_unstuck_close(bot, order, pside=pside)
            and not str(order.get("pb_order_type", "")).startswith("entry_")
        ]
        # Nearest-to-touch first: lowest sell above a long, highest buy below a short.
        candidates.sort(key=lambda order: float(order["price"]), reverse=pside == "short")
        kept = []
        for order in candidates:
            remaining = extract_order_remaining_qty(order)
            if remaining is None:
                continue
            qty = Decimal(str(abs(remaining)))
            if 0 < qty <= budget:
                preserved.add(id(order))
                kept.append(order)
                budget -= qty
        if remaining_budgets is not None:
            remaining_budgets[pside] = budget
        if kept:
            log_key = (symbol, pside)
            log_value = (abs(size), tuple(sorted(
                (
                    (
                        order.get("id"),
                        abs(float(extract_order_remaining_qty(order) if extract_order_remaining_qty(order) is not None else order["qty"])),
                        float(order["price"]),
                    )
                    for order in kept
                ),
                key=lambda row: (row[0] is None, "" if row[0] is None else str(row[0]), row[1], row[2]),
            )))
            log_state = getattr(bot, "_close_unavailable_preserved_log", None)
            if not isinstance(log_state, dict):
                log_state = {}
                bot._close_unavailable_preserved_log = log_state
            if log_state.get(log_key) != log_value:
                log_state[log_key] = log_value
                event_emitters.emit_resting_close_preserved(bot, symbol, pside, kept, abs(size))
        else:
            getattr(bot, "_close_unavailable_preserved_log", {}).pop((symbol, pside), None)
    if not preserved:
        return to_cancel
    return [order for order in to_cancel if id(order) not in preserved]


def preserve_degraded_loss_gate_resting_closes(
    bot,
    symbol: str,
    ideal_orders: list[dict],
    to_cancel: list[dict],
    blocked_closes: Iterable[dict],
    *,
    remaining_budgets: Optional[dict[str, Decimal]] = None,
    kept_protective_psides: Optional[Iterable[str]] = None,
) -> list[dict]:
    """Keep resting reduce-only limit closes matching Rust-blocked closes during degraded PnL.

    When realized-loss memory is transiently unconfirmed or degraded so the
    loss-gate cap temporarily drops to zero, Rust reports the exact strategy and
    auto-reduce closes it would have placed in ``close_allocations`` with
    ``outcome="blocked"`` and ``reason="loss_gate_exhausted"``. A resting
    reduce-only limit close is preserved only when the side is not in panic or
    manual mode, Rust planned no panic close for it, the position is still held
    with matching sign, the resting order matches a blocked Rust close one-to-one
    in cohort and within ``order_match_tolerance_fraction``, and cumulative
    preserved plus planned/already-kept close quantity stays within the shared
    held-size budget. A smaller strategy close can also match at exactly
    the proposed price after all ordinary tolerance matches are reserved.
    """
    blocked_by_pside: dict[str, list[dict]] = {}
    for candidate in blocked_closes:
        if not isinstance(candidate, dict):
            continue
        pside = str(candidate.get("position_side") or "")
        if pside in ("long", "short"):
            blocked_by_pside.setdefault(pside, []).append(candidate)
    if not blocked_by_pside:
        return to_cancel

    live_value = getattr(bot, "live_value", None)
    try:
        tolerance = (
            float(live_value("order_match_tolerance_fraction"))
            if callable(live_value)
            else 0.0
        )
    except (KeyError, TypeError, ValueError):
        tolerance = 0.0
    if not math.isfinite(tolerance) or tolerance < 0.0:
        return to_cancel

    preserved: set[int] = set()
    modes = getattr(bot, "PB_modes", None) or {}
    existing_protective_psides = set(kept_protective_psides or ())
    for pside, side_blocked in sorted(blocked_by_pside.items()):
        mode = (modes.get(pside) or {}).get(symbol)
        if mode in {"panic", "manual"}:
            continue
        if any(
            order.get("position_side") == pside and _order_is_panic(order)
            for order in ideal_orders
        ):
            continue
        if pside in existing_protective_psides or any(
            order.get("position_side") == pside and _order_is_protective_reducer(order)
            for order in ideal_orders
        ):
            side_blocked = [
                candidate
                for candidate in side_blocked
                if not _order_is_protective_reducer(candidate)
            ]
            if not side_blocked:
                getattr(bot, "_degraded_loss_gate_preserved_log", {}).pop((symbol, pside), None)
                continue
        size = _held_position_size(bot, symbol, pside)
        if size is None or size == 0.0 or (size > 0.0) != (pside == "long"):
            continue
        close_side = "sell" if pside == "long" else "buy"
        if remaining_budgets is not None:
            budget = remaining_budgets.get(pside, Decimal("0"))
        else:
            budget = Decimal(str(abs(size)))
            budget -= sum(
                Decimal(str(order["qty"]))
                for order in ideal_orders
                if order.get("position_side") == pside and order.get("reduce_only") is True
            )
        if budget <= 0:
            getattr(bot, "_degraded_loss_gate_preserved_log", {}).pop((symbol, pside), None)
            continue
        candidates = [
            order
            for order in to_cancel
            if order.get("position_side") == pside
            and order.get("reduce_only") is True
            and order.get("side") == close_side
            and str(order.get("type") or "").lower() == "limit"
            and not _order_is_panic(order)
            and not _is_bot_owned_unstuck_close(bot, order, pside=pside)
            and not str(order.get("pb_order_type", "")).startswith(
                ("entry_", "close_unstuck_")
            )
        ]
        try:
            current = normalize_ideal_orders(side_blocked)
        except (KeyError, TypeError, ValueError):
            continue
        matchable_resting: list[dict] = []
        for order in candidates:
            try:
                normalize_ideal_orders([order])
            except (KeyError, TypeError, ValueError):
                continue
            matchable_resting.append(order)
        if not matchable_resting:
            getattr(bot, "_degraded_loss_gate_preserved_log", {}).pop((symbol, pside), None)
            continue
        previous = normalize_ideal_orders(matchable_resting)
        matches = deterministic_one_to_one_matches(current, previous, tolerance)
        # Rust reports the pre-trim proposal when the budget drops to zero.
        # Keep a smaller live strategy slice only at the identical executable
        # price. Reserve normal matches first and never reuse a proposal or
        # apply this exception to a protective reducer. Normalized observations
        # sort by cohort, price and ascending quantity.
        used = set(matches.values())
        for idx, proposal in enumerate(current):
            if idx in matches or proposal.cohort.pb_order_type not in {
                f"close_grid_{pside}", f"close_trailing_{pside}", f"close_ema_anchor_{pside}",
            }:
                continue
            for prev_idx in reversed(range(len(previous))):
                resting = previous[prev_idx]
                if (
                    prev_idx not in used
                    and resting.cohort == proposal.cohort
                    and resting.price == proposal.price
                    and resting.qty < proposal.qty
                    and extract_order_remaining_qty(
                        matchable_resting[resting.source_index]
                    ) == resting.qty
                ):
                    matches[idx] = prev_idx
                    used.add(prev_idx)
                    break
        matched_orders = [
            matchable_resting[previous[prev_idx].source_index]
            for prev_idx in matches.values()
        ]
        # Nearest-to-touch first: lowest sell above a long, highest buy below a short.
        matched_orders.sort(
            key=lambda order: float(order["price"]), reverse=pside == "short"
        )
        kept = []
        preserved_protective_reducer = False
        for order in matched_orders:
            is_protective = _order_is_protective_reducer(order)
            if is_protective and preserved_protective_reducer:
                continue
            remaining = extract_order_remaining_qty(order)
            if remaining is None:
                continue
            qty = Decimal(str(abs(remaining)))
            if 0 < qty <= budget:
                preserved.add(id(order))
                kept.append(order)
                budget -= qty
                if is_protective:
                    preserved_protective_reducer = True
        if remaining_budgets is not None:
            remaining_budgets[pside] = budget
        if kept:
            log_key = (symbol, pside)
            log_value = (
                abs(size),
                tuple(sorted(
                    (
                        (
                            order.get("id"),
                            abs(float(extract_order_remaining_qty(order) if extract_order_remaining_qty(order) is not None else order["qty"])),
                            float(order["price"]),
                        )
                        for order in kept
                    ),
                    key=lambda row: (row[0] is None, "" if row[0] is None else str(row[0]), row[1], row[2]),
                )),
            )
            log_state = getattr(bot, "_degraded_loss_gate_preserved_log", None)
            if not isinstance(log_state, dict):
                log_state = {}
                bot._degraded_loss_gate_preserved_log = log_state
            if log_state.get(log_key) != log_value:
                log_state[log_key] = log_value
                from live.event_bus import ReasonCodes

                event_emitters.emit_resting_close_preserved(
                    bot,
                    symbol,
                    pside,
                    kept,
                    abs(size),
                    reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
                )
        else:
            getattr(bot, "_degraded_loss_gate_preserved_log", {}).pop((symbol, pside), None)
    if not preserved:
        return to_cancel
    return [order for order in to_cancel if id(order) not in preserved]


def _resolve_tracked_unstuck_pb_order_type(bot, order: dict) -> Optional[str]:
    """Return canonical ``close_unstuck_{pside}`` when an untagged reduce-only close matches a tracked unstuck attempt."""
    if not isinstance(order, dict):
        return None
    pside = str(order.get("position_side") or "").strip().lower()
    if pside not in ("long", "short"):
        return None
    close_side = "sell" if pside == "long" else "buy"
    if str(order.get("side") or "").strip().lower() != close_side:
        return None
    if order.get("reduce_only") is not True:
        return None
    pb_type = _order_pb_type(order)
    if pb_type and pb_type != "unknown":
        return None
    from live import realized_close_admission

    if realized_close_admission.matches_tracked_unstuck(bot, order):
        return f"close_unstuck_{pside}"
    return None


def _is_bot_owned_unstuck_close(
    bot, order: dict, *, pside: Optional[str] = None
) -> bool:
    if not isinstance(order, dict):
        return False
    order_pside = str(order.get("position_side") or "").lower()
    if pside is not None and order_pside != pside:
        return False
    if order_pside not in ("long", "short"):
        return False
    if _order_pb_type(order) == f"close_unstuck_{order_pside}":
        return True
    from live import realized_close_admission

    return realized_close_admission.matches_tracked_unstuck(bot, order)


def _is_identifiable_raw_unstuck_order(
    bot, order: dict, *, bucket_symbol: Optional[str] = None
) -> bool:
    """Identify bot-owned unstuck rows even when snapshot validation dropped them."""
    if not isinstance(order, dict):
        return False
    raw_pside = order.get("position_side")
    pside = str(raw_pside).strip().lower() if raw_pside is not None else ""
    if pside not in ("long", "short"):
        pside = ""
    raw_side = order.get("side")
    side = str(raw_side).strip().lower() if raw_side is not None else ""
    if side not in ("buy", "sell"):
        side = ""
    if pside and side and side != ("sell" if pside == "long" else "buy"):
        return False
    close_only_resolver = getattr(bot, "_canonical_open_order_reduce_only", None)
    try:
        reduce_only = (
            close_only_resolver(order)
            if callable(close_only_resolver)
            else extract_order_reduce_only(order)
        )
    except (KeyError, TypeError, ValueError):
        reduce_only = extract_order_reduce_only(order)
    if reduce_only is False:
        return False
    custom_id = extract_order_custom_id(order)
    pb_type = ""
    if custom_id and _pb_attr("custom_id_has_explicit_passivbot_marker")(custom_id):
        pb_type = str(_pb_attr("custom_id_to_snake")(custom_id)).strip().lower()
    else:
        raw_pb_type = str(order.get("pb_order_type") or "").strip().lower()
        if raw_pb_type and raw_pb_type != "unknown":
            pb_type = raw_pb_type
    if pb_type:
        if not pb_type.startswith("close_unstuck_"):
            return False
        pb_pside = pb_type.rsplit("_", 1)[-1]
        if pb_pside in ("long", "short"):
            if pside and pside != pb_pside:
                return False
            if side and side != ("sell" if pb_pside == "long" else "buy"):
                return False
        return True
    raw_symbol = order.get("symbol")
    candidate = order
    if (
        (not isinstance(raw_symbol, str) or not raw_symbol.strip())
        and isinstance(bucket_symbol, str)
        and bucket_symbol.strip()
    ):
        candidate = {**order, "symbol": bucket_symbol}
    from live import realized_close_admission

    return realized_close_admission.matches_tracked_unstuck(bot, candidate)


def _malformed_open_orders_have_identifiable_unstuck(
    bot,
    malformed_actual_symbols: set[str],
    *,
    unscoped_malformed: bool,
) -> bool:
    raw_open_orders = getattr(bot, "open_orders", None)
    if not isinstance(raw_open_orders, dict):
        return False
    for bucket_symbol, raw_orders in raw_open_orders.items():
        if not unscoped_malformed and bucket_symbol not in malformed_actual_symbols:
            continue
        if not isinstance(raw_orders, list):
            continue
        for order in raw_orders:
            if _is_identifiable_raw_unstuck_order(
                bot,
                order,
                bucket_symbol=bucket_symbol if isinstance(bucket_symbol, str) else None,
            ):
                return True
    return False


def preserve_degraded_unstuck_resting_closes(
    bot,
    symbol: str,
    ideal_orders: list[dict],
    to_cancel: list[dict],
    degraded_unstuck_psides: Iterable[str],
    *,
    remaining_budgets: Optional[dict[str, Decimal]] = None,
    kept_protective_psides: Optional[Iterable[str]] = None,
) -> list[dict]:
    """Keep at most one bot-owned resting reduce-only limit unstuck close during unavailable PnL.

    While realized PnL is transiently unavailable and auto-unstuck is configured,
    Rust suppresses new unstuck proposals (reporting ``planning_disabled`` in
    ``diagnostics.unstuck``). An already-admitted bot-owned resting limit
    ``close_unstuck_*`` order is preserved only when the side is not in panic or
    manual mode, no panic/WEL/TWEL reducer supersedes it, the position is still
    held with matching sign, and its remaining quantity fits inside the shared
    per-side held-size budget. At most one unstuck close is preserved per symbol
    here (and account-wide across ``calc_orders_to_cancel_and_create_from_ideal``).
    """
    preserved: set[int] = set()
    modes = getattr(bot, "PB_modes", None) or {}
    existing_protective_psides = set(kept_protective_psides or ())
    preserved_any_unstuck = False
    for pside in sorted(set(degraded_unstuck_psides)):
        if pside not in ("long", "short"):
            continue
        mode = (modes.get(pside) or {}).get(symbol)
        if mode in {"panic", "manual"}:
            getattr(bot, "_degraded_unstuck_preserved_log", {}).pop((symbol, pside), None)
            continue
        if (
            preserved_any_unstuck
            or pside in existing_protective_psides
            or any(
                order.get("position_side") == pside
                and (_order_is_panic(order) or _order_is_protective_reducer(order))
                for order in ideal_orders
            )
        ):
            getattr(bot, "_degraded_unstuck_preserved_log", {}).pop((symbol, pside), None)
            continue
        size = _held_position_size(bot, symbol, pside)
        if size is None or size == 0.0 or (size > 0.0) != (pside == "long"):
            getattr(bot, "_degraded_unstuck_preserved_log", {}).pop((symbol, pside), None)
            continue
        close_side = "sell" if pside == "long" else "buy"
        if remaining_budgets is not None:
            budget = remaining_budgets.get(pside, Decimal("0"))
        else:
            budget = Decimal(str(abs(size)))
            budget -= sum(
                Decimal(str(order["qty"]))
                for order in ideal_orders
                if order.get("position_side") == pside and order.get("reduce_only") is True
            )
        if budget <= 0:
            getattr(bot, "_degraded_unstuck_preserved_log", {}).pop((symbol, pside), None)
            continue
        candidates = [
            order
            for order in to_cancel
            if order.get("position_side") == pside
            and order.get("reduce_only") is True
            and order.get("side") == close_side
            and str(order.get("type") or "").lower() == "limit"
            and not _order_is_panic(order)
            and _is_bot_owned_unstuck_close(bot, order, pside=pside)
        ]
        # Nearest-to-touch first: lowest sell above a long, highest buy below a short.
        candidates.sort(
            key=lambda order: float(order["price"]), reverse=pside == "short"
        )
        kept = []
        for order in candidates:
            remaining = extract_order_remaining_qty(order)
            if remaining is None:
                continue
            qty = Decimal(str(abs(remaining)))
            if 0 < qty <= budget:
                preserved.add(id(order))
                kept.append(order)
                budget -= qty
                preserved_any_unstuck = True
                break
        if remaining_budgets is not None:
            remaining_budgets[pside] = budget
        if kept:
            log_key = (symbol, pside)
            log_value = (
                abs(size),
                tuple(sorted(
                    (
                        (
                            order.get("id"),
                            abs(float(extract_order_remaining_qty(order) if extract_order_remaining_qty(order) is not None else order["qty"])),
                            float(order["price"]),
                        )
                        for order in kept
                    ),
                    key=lambda row: (row[0] is None, "" if row[0] is None else str(row[0]), row[1], row[2]),
                )),
            )
            log_state = getattr(bot, "_degraded_unstuck_preserved_log", None)
            if not isinstance(log_state, dict):
                log_state = {}
                bot._degraded_unstuck_preserved_log = log_state
            if log_state.get(log_key) != log_value:
                log_state[log_key] = log_value
                event_emitters.emit_resting_close_preserved(
                    bot,
                    symbol,
                    pside,
                    kept,
                    abs(size),
                    reason_code=ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED,
                )
        else:
            getattr(bot, "_degraded_unstuck_preserved_log", {}).pop((symbol, pside), None)
    if not preserved:
        return to_cancel
    return [order for order in to_cancel if id(order) not in preserved]


def _order_is_reduce_only(order: dict) -> bool:
    if not isinstance(order, dict):
        return False
    reduced = extract_order_reduce_only(order)
    if reduced is not None:
        return bool(reduced)
    side = str(order.get("side") or "").lower()
    pside = str(order.get("position_side") or order.get("positionSide") or "").lower()
    return (pside == "long" and side == "sell") or (pside == "short" and side == "buy")


def _order_is_panic(order: dict) -> bool:
    if not isinstance(order, dict):
        return False
    pb_type = str(order.get("pb_order_type") or "")
    if pb_type:
        return "panic" in pb_type
    custom_id = str(order.get("custom_id") or "")
    if not custom_id:
        return False
    try:
        return "panic" in str(_pb_attr("custom_id_to_snake")(custom_id))
    except Exception:
        return False


def _order_is_market_panic(order: dict) -> bool:
    execution_type = str(order.get("type") or order.get("execution_type") or "").lower()
    return (
        execution_type == "market"
        and _order_is_panic(order)
        and _order_is_reduce_only(order)
    )


def _symbol_position_state(bot, symbol: str) -> str:
    positions = getattr(bot, "positions", None)
    if not isinstance(positions, dict) or symbol not in positions:
        return "unproven"
    sides = positions.get(symbol)
    if not isinstance(sides, dict):
        return "unproven"
    has_nonzero = False
    for pside in ("long", "short"):
        if pside not in sides:
            return "unproven"
        position = sides.get(pside)
        if not isinstance(position, dict) or "size" not in position:
            return "unproven"
        raw_size = position["size"]
        if isinstance(raw_size, bool) or raw_size is None:
            return "unproven"
        try:
            size = float(raw_size)
        except (TypeError, ValueError):
            return "unproven"
        if not math.isfinite(size):
            return "unproven"
        if size != 0.0:
            has_nonzero = True
    return "nonzero" if has_nonzero else "flat"


def _order_pb_type(order: dict) -> str:
    if not isinstance(order, dict):
        return ""
    pb_type = str(order.get("pb_order_type") or "").strip().lower()
    if pb_type:
        return pb_type
    custom_id = str(order.get("custom_id") or "")
    if not custom_id:
        return ""
    try:
        return str(_pb_attr("custom_id_to_snake")(custom_id)).strip().lower()
    except Exception:
        return ""


def _reduce_only_order_family(order: dict) -> tuple[str, str] | None:
    if not _order_is_reduce_only(order):
        return None
    pb_type = _order_pb_type(order)
    if not pb_type:
        return None
    parts = pb_type.split("_")
    pside = str(order.get("position_side") or order.get("positionSide") or "").lower()
    if parts and parts[-1] in {"long", "short"}:
        pside = pside or parts[-1]
        parts = parts[:-1]
    family = "_".join(parts) if parts else pb_type
    return pside, family


def _order_is_protective_reducer(order: dict) -> bool:
    family = _reduce_only_order_family(order)
    return family is not None and family[1] in _PROTECTIVE_REDUCE_ONLY_FAMILIES


def annotate_order_deltas(
    bot, to_cancel: list[dict], to_create: list[dict]
) -> tuple[list[dict], list[dict]]:
    """
    Attach best-effort delta info between existing and desired orders to aid logging.

    Matches orders by symbol/side/position_side and closest price distance.
    """
    remaining_create = list(to_create)
    for order in to_create:
        order.setdefault("_context", "new")
        order.setdefault("_reason", "new")
    for cancel_order in to_cancel:
        cancel_order.setdefault("_context", "retire")
        cancel_order.setdefault("_reason", "retire")

    def relative_difference_percent(a: float, b: float) -> float:
        if a == 0 and b == 0:
            return 0.0
        if a == 0:
            return float("inf")
        return abs(b - a) / abs(a) * 100.0

    for cancel_order in to_cancel:
        candidates = [
            (idx, co)
            for idx, co in enumerate(remaining_create)
            if co.get("symbol") == cancel_order.get("symbol")
            and co.get("side") == cancel_order.get("side")
            and co.get("position_side") == cancel_order.get("position_side")
        ]
        if not candidates:
            continue
        best_idx, best_order = min(
            candidates,
            key=lambda c: abs(
                float(c[1].get("price", 0.0)) - float(cancel_order.get("price", 0.0))
            ),
        )
        raw_price_diff = relative_difference_percent(
            float(cancel_order.get("price", 0.0)),
            float(best_order.get("price", 0.0)),
        )
        raw_qty_diff = relative_difference_percent(
            float(cancel_order.get("qty", 0.0)), float(best_order.get("qty", 0.0))
        )
        price_diff = (
            round(raw_price_diff, 4)
            if math.isfinite(raw_price_diff)
            else raw_price_diff
        )
        qty_diff = (
            round(raw_qty_diff, 4) if math.isfinite(raw_qty_diff) else raw_qty_diff
        )
        reason_parts = []
        if price_diff > 0:
            reason_parts.append("price")
        if qty_diff > 0:
            reason_parts.append("qty")
        reason = "+".join(reason_parts) if reason_parts else "adjustment"
        cancel_order["_delta"] = {
            "price_old": cancel_order.get("price"),
            "price_new": best_order.get("price"),
            "price_difference_percent": price_diff,
            "qty_old": cancel_order.get("qty"),
            "qty_new": best_order.get("qty"),
            "qty_difference_percent": qty_diff,
        }
        cancel_order["_context"] = "replace"
        cancel_order["_reason"] = reason
        best_order["_delta"] = {
            "price_old": cancel_order.get("price"),
            "price_new": best_order.get("price"),
            "price_difference_percent": price_diff,
            "qty_old": cancel_order.get("qty"),
            "qty_new": best_order.get("qty"),
            "qty_difference_percent": qty_diff,
        }
        best_order["_context"] = "replace"
        best_order["_reason"] = reason
        remaining_create.pop(best_idx)

    for order in remaining_create:
        order.setdefault("_context", "new")
        order.setdefault("_reason", "fresh")
    return to_cancel, to_create


def apply_order_match_tolerance(
    bot,
    to_cancel: list[dict],
    to_create: list[dict],
    *,
    remaining_close_budgets: Optional[dict[tuple[str, str], Optional[Decimal]]] = None,
) -> tuple[list[dict], list[dict], int]:
    """Drop cancel/create pairs that are within tolerance to avoid churn.

    When ``remaining_close_budgets`` is supplied for preserved sides, any
    tolerance substitution whose actual resting remaining quantity would expand
    kept + created close quantity past the remaining held-size budget is
    rejected so combined resting + created closes never exceed ``abs(pos_size)``.

    Returns (remaining_cancel, remaining_create, skipped_pairs)
    """
    tolerance = float(bot.live_value("order_match_tolerance_fraction"))
    if tolerance <= 0.0:
        return to_cancel, to_create, 0

    gate_enabled = bot._loss_gate_enabled()
    from live import realized_close_admission
    close_budgets = (
        dict(remaining_close_budgets) if remaining_close_budgets is not None else None
    )

    def close_budget_delta(
        create_order: dict, resting_order: dict
    ) -> Optional[tuple[tuple[str, str], Decimal]]:
        if close_budgets is None:
            return None
        if not (_order_is_reduce_only(create_order) or _order_is_reduce_only(resting_order)):
            return None
        symbol = str(create_order.get("symbol") or resting_order.get("symbol") or "")
        pside = str(
            create_order.get("position_side") or resting_order.get("position_side") or ""
        )
        pair = (symbol, pside)
        if pair not in close_budgets:
            return None
        if _order_is_reduce_only(resting_order):
            resting_remaining = extract_order_remaining_qty(resting_order)
            if resting_remaining is None:
                return pair, Decimal("Infinity")
            resting_qty = Decimal(str(abs(resting_remaining)))
        else:
            resting_qty = Decimal("0")
        if _order_is_reduce_only(create_order):
            try:
                planned = abs(float(create_order["qty"]))
            except (KeyError, TypeError, ValueError):
                return pair, Decimal("Infinity")
            if not math.isfinite(planned):
                return pair, Decimal("Infinity")
            create_qty = Decimal(str(planned))
        else:
            create_qty = Decimal("0")
        return pair, resting_qty - create_qty

    def branch(order):
        return order.get("symbol"), order.get("position_side"), order.get("side")

    # A changed partial may have no one-to-one replacement (a grid can
    # merge or split). No sibling may stand in for the new residual within
    # tolerance. Preserve ordinary matching on unrelated symbols and legs.
    changed_branches = {branch(order) for order in to_cancel if order.get("_working_partial")}

    def risk_requires_exact_match(order, *, resting=False):
        if not _order_is_reduce_only(order):
            return False
        if _order_pb_type(order).startswith("close_unstuck_") or (
            resting and _is_bot_owned_unstuck_close(bot, order)
        ):
            return True
        return gate_enabled and (
            order.get("type") != "limit"
            or realized_close_admission.spends_headroom(bot, order, resting=resting)
        )

    # Only the credited source may stand in for a repriced residual. It
    # already passed new-order admission. Never increase quantity, entry
    # notional or loss spending, even within the usual price tolerance.
    own_matches = set()
    own_creates = set()
    for i, intent in enumerate(to_create):
        ref = intent.get("residual_order_ref")
        if not ref or risk_requires_exact_match(intent):
            continue
        candidates = [
            (j, row) for j, row in enumerate(to_cancel)
            if row.get("id") == ref and branch(row) == branch(intent)
        ]
        if len(candidates) != 1:
            continue
        j, row = candidates[0]
        if (
            j not in own_matches and row.get("_partial_keep_eligible")
            and row.get("type") == intent.get("type") == "limit"
            and row.get("pb_order_type") == intent.get("pb_order_type")
            and row.get("reduce_only") == intent.get("reduce_only")
            and row["qty"] == intent["qty"]
            and (intent["reduce_only"] or row["price"] <= intent["price"])
            and not risk_requires_exact_match(row, resting=True)
            and abs(row["price"] - intent["price"]) / intent["price"] <= tolerance
        ):
            own_matches.add(j)
            own_creates.add(i)
    if own_matches:
        to_cancel = [o for j, o in enumerate(to_cancel) if j not in own_matches]
        to_create = [o for i, o in enumerate(to_create) if i not in own_creates]

    def requires_exact_match(order, *, resting=False):
        return (
            "residual_order_ref" in order
            or (bool(changed_branches) and branch(order) in changed_branches)
            or risk_requires_exact_match(order, resting=resting)
        )

    def pct_diff(a: float, b: float) -> float:
        if b == 0:
            return 0.0 if a == 0 else float("inf")
        return abs(a - b) / abs(b) * 100.0

    if not connector_supports_order_churn_gate(bot):
        used_cancel: set[int] = set()
        kept_create: list[dict] = []
        skipped = len(own_matches)
        for order in to_create:
            match_idx = None
            match_budget_update = None
            if requires_exact_match(order):
                kept_create.append(order)
                continue
            for idx, existing in enumerate(to_cancel):
                if idx in used_cancel or requires_exact_match(existing, resting=True):
                    continue
                try:
                    if gate_enabled and (
                        _order_is_reduce_only(order) or _order_is_reduce_only(existing)
                    ) and order_cohort(order) != order_cohort(existing):
                        continue
                    if _pb_attr("orders_matching")(
                        order,
                        existing,
                        tolerance_qty=tolerance,
                        tolerance_price=tolerance,
                    ):
                        budget_check = close_budget_delta(order, existing)
                        if budget_check is not None:
                            pair, delta = budget_check
                            budget = close_budgets[pair]
                            if not delta.is_finite() or (
                                delta > 0 and (budget is None or delta > budget)
                            ):
                                continue
                            match_budget_update = (pair, delta)
                        match_idx = idx
                        break
                except Exception:
                    continue
            if match_idx is None:
                kept_create.append(order)
                continue
            if match_budget_update is not None:
                pair, delta = match_budget_update
                if close_budgets[pair] is not None:
                    close_budgets[pair] -= delta
            used_cancel.add(match_idx)
            skipped += 1
            try:
                logging.debug(
                    "skipped_recreate | %s | tolerance=%.4f%% price_diff=%.4f%% qty_diff=%.4f%%",
                    order.get("symbol", "?"),
                    tolerance * 100.0,
                    pct_diff(
                        float(order["price"]), float(to_cancel[match_idx]["price"])
                    ),
                    pct_diff(float(order["qty"]), float(to_cancel[match_idx]["qty"])),
                )
            except Exception:
                logging.debug(
                    "skipped_recreate | %s | tolerance=%.4f%%",
                    order.get("symbol", "?"),
                    tolerance * 100.0,
                )
        return (
            [order for idx, order in enumerate(to_cancel) if idx not in used_cancel],
            kept_create,
            skipped,
        )

    matchable_create_indices = [
        idx for idx, order in enumerate(to_create) if not requires_exact_match(order)
    ]
    try:
        current = normalize_ideal_orders([to_create[idx] for idx in matchable_create_indices])
    except (KeyError, TypeError, ValueError):
        # Current ideals are expected to be complete. Preserve the pre-existing
        # fail-open behavior here; validation at the producer boundary owns the
        # malformed-ideal failure contract.
        return to_cancel, to_create, len(own_matches)

    matchable_cancel: list[dict] = []
    matchable_cancel_indices: list[int] = []
    for idx, order in enumerate(to_cancel):
        if requires_exact_match(order, resting=True):
            continue
        try:
            normalize_ideal_orders([order])
        except (KeyError, TypeError, ValueError):
            continue
        matchable_cancel.append(order)
        matchable_cancel_indices.append(idx)
    previous = normalize_ideal_orders(matchable_cancel)
    matches = deterministic_one_to_one_matches(current, previous, tolerance)
    if close_budgets is not None and matches:
        accepted_matches: dict[int, int] = {}
        expanding: list[tuple[int, int, tuple[str, str], Decimal]] = []
        for current_idx, previous_idx in sorted(matches.items()):
            create_idx = matchable_create_indices[current[current_idx].source_index]
            match_idx = matchable_cancel_indices[previous[previous_idx].source_index]
            budget_check = close_budget_delta(
                to_create[create_idx], to_cancel[match_idx]
            )
            if budget_check is None:
                accepted_matches[current_idx] = previous_idx
                continue
            pair, delta = budget_check
            if not delta.is_finite():
                continue
            if delta <= 0:
                if close_budgets[pair] is not None:
                    close_budgets[pair] -= delta
                accepted_matches[current_idx] = previous_idx
            else:
                expanding.append((current_idx, previous_idx, pair, delta))
        for current_idx, previous_idx, pair, delta in expanding:
            budget = close_budgets[pair]
            if budget is not None and delta <= budget:
                close_budgets[pair] = budget - delta
                accepted_matches[current_idx] = previous_idx
        matches = accepted_matches
    used_cancel = {
        matchable_cancel_indices[previous[previous_idx].source_index]
        for previous_idx in matches.values()
    }
    matched_create = {
        matchable_create_indices[current[current_idx].source_index] for current_idx in matches
    }
    kept_create = [
        order for idx, order in enumerate(to_create) if idx not in matched_create
    ]
    skipped = len(matches) + len(own_matches)

    for current_idx, previous_idx in sorted(matches.items()):
        create_idx = matchable_create_indices[current[current_idx].source_index]
        order = to_create[create_idx]
        match_idx = matchable_cancel_indices[previous[previous_idx].source_index]
        try:
            price_diff = pct_diff(
                float(order["price"]), float(to_cancel[match_idx]["price"])
            )
            qty_diff = pct_diff(float(order["qty"]), float(to_cancel[match_idx]["qty"]))
            logging.debug(
                "skipped_recreate | %s | tolerance=%.4f%% price_diff=%.4f%% qty_diff=%.4f%%",
                order.get("symbol", "?"),
                tolerance * 100.0,
                price_diff,
                qty_diff,
            )
        except Exception:
            logging.debug(
                "skipped_recreate | %s | tolerance=%.4f%%",
                order.get("symbol", "?"),
                tolerance * 100.0,
            )

    remaining_cancel = [o for i, o in enumerate(to_cancel) if i not in used_cancel]
    return remaining_cancel, kept_create, skipped


def _mode_filter_forbids_order_cancel(bot, symbol: str, order: dict) -> bool:
    """Return True when mode filtering leaves ``order`` uncancelable (operator-owned)."""
    if not isinstance(order, dict):
        return False
    pside = str(order.get("position_side") or "").strip().lower()
    if pside not in ("long", "short"):
        return False
    pb_modes = getattr(bot, "PB_modes", None)
    if not isinstance(pb_modes, dict):
        return False
    pside_modes = pb_modes.get(pside)
    if not isinstance(pside_modes, dict):
        return False
    mode = pside_modes.get(symbol)
    if mode == "manual":
        authorized_ema_entry_cancellation_order_keys = set(
            getattr(bot, "_orchestrator_ema_entry_cancellation_order_keys", set())
            or set()
        )
        if (
            authorized_ema_entry_cancellation_order_keys
            and not order.get("reduce_only")
            and bool(
                ema_entry_cancellation_order_keys(order)
                & authorized_ema_entry_cancellation_order_keys
            )
        ):
            return False
        return True
    if mode == "tp_only":
        return not bool(order.get("reduce_only"))
    return False


def apply_mode_filters(
    bot,
    symbol: str,
    to_cancel: list[dict],
    to_create: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Apply mode-specific cancel/create filtering rules."""
    authorized_ema_entry_cancellation_order_keys = set(
        getattr(bot, "_orchestrator_ema_entry_cancellation_order_keys", set()) or set()
    )
    for pside in ["long", "short"]:
        mode = bot.PB_modes[pside].get(symbol)
        if mode == "manual":
            if authorized_ema_entry_cancellation_order_keys:
                # This pair was dynamically managed by forager when its required
                # EMA became unavailable. Preserve cancellation only for the
                # exact proven resting entry; do not broaden manual mode to
                # closes, creations, replacements, or operator-owned orders.
                to_cancel = [
                    x
                    for x in to_cancel
                    if x["position_side"] != pside
                    or (
                        not x["reduce_only"]
                        and bool(
                            ema_entry_cancellation_order_keys(x)
                            & authorized_ema_entry_cancellation_order_keys
                        )
                    )
                ]
            else:
                to_cancel = [x for x in to_cancel if x["position_side"] != pside]
            to_create = [x for x in to_create if x["position_side"] != pside]
        elif mode == "tp_only":
            to_cancel = [
                x
                for x in to_cancel
                if (
                    x["position_side"] != pside
                    or (x["position_side"] == pside and x["reduce_only"])
                )
            ]
            to_create = [
                x
                for x in to_create
                if (
                    x["position_side"] != pside
                    or (x["position_side"] == pside and x["reduce_only"])
                )
            ]
        elif mode == "tp_only_with_active_entry_cancellation":
            to_create = [
                x
                for x in to_create
                if (
                    x["position_side"] != pside
                    or (x["position_side"] == pside and x["reduce_only"])
                )
            ]
    return to_cancel, to_create


def to_executable_orders(
    bot, ideal_orders: dict, last_prices: dict[str, float]
) -> tuple[dict[str, list], set[str]]:
    """Convert raw order tuples into api-ready dicts and find WEL-restricted symbols."""
    bot._fresh_entry_conversion_blocked_counts = {}
    ideal_orders_f: dict[str, list] = {}
    wel_blocked_symbols: set[str] = set()
    conversion_blocked_counts: Counter = Counter()
    order_market_diff = _pb_attr("order_market_diff")
    snake_of = _pb_attr("snake_of")

    for symbol, orders in ideal_orders.items():
        ideal_orders_f[symbol] = []
        last_mprice = last_prices[symbol]
        seen = {}
        with_mprice_diff = []
        for order in orders:
            side = determine_side_from_order_tuple(order)
            diff = order_market_diff(side, order[1], last_mprice)
            with_mprice_diff.append((diff, order, side))
            if (
                isinstance(order, tuple)
                and isinstance(order[2], str)
                and "close_auto_reduce_wel" in order[2]
            ):
                wel_blocked_symbols.add(symbol)
        for mprice_diff, order, order_side in sorted(
            with_mprice_diff, key=lambda item: item[0]
        ):
            position_side = "long" if "long" in order[2] else "short"
            if order[0] == 0.0:
                if str(order[2]).startswith("entry_initial_"):
                    conversion_blocked_counts[(symbol, position_side)] += 1
                continue
            seen_key = rust_order_conversion_identity(
                symbol, order[0], order[1], order[2]
            )
            pb_order_type = snake_of(order[3])
            # The Rust orchestrator is the single source of execution-type
            # truth. Every live tuple carries execution_type, execution_priority
            # and an optional keep reference. A short tuple indicates a broken producer and
            # silently defaulting could downgrade a panic market close.
            if len(order) < 6:
                raise ValueError(
                    f"ideal order for {symbol} missing execution_type or execution_priority: {order!r}; "
                    "the Rust orchestrator must supply both"
                )
            execution_type = str(order[4]).lower()
            if execution_type not in {"limit", "market"}:
                raise ValueError(
                    f"ideal order for {symbol} has invalid execution_type "
                    f"{order[4]!r}; expected limit or market"
                )
            execution_priority = str(order[5]).lower()
            if execution_priority not in {"ordinary", "risk_critical"}:
                raise ValueError(
                    f"ideal order for {symbol} has invalid execution_priority "
                    f"{order[5]!r}; expected ordinary or risk_critical"
                )
            binding = {}
            if len(order) > 6:
                residual = len(order) == 8 and order[6] is None
                ref = order[-1]
                if (
                    (len(order) != 7 and not residual)
                    or not isinstance(ref, str) or not ref.strip()
                    or execution_type != "limit"
                    or _rust_order_requires_risk_critical_priority(str(order[2]))
                ):
                    raise FatalBotException(f"Rust ideal order for {symbol} has invalid keep binding")
                binding["residual_order_ref" if residual else "keep_order_ref"] = ref
            _record_conversion_identity(
                seen, seen_key, len(ideal_orders_f[symbol]), binding.get("keep_order_ref"),
                f"Rust ideal orders for {symbol}",
            )
            _validate_intrinsic_rust_execution_priority(
                str(order[2]),
                execution_priority,
                f"Rust ideal order for {symbol}",
            )
            ideal_orders_f[symbol].append(
                {
                    **binding,
                    "symbol": symbol,
                    "side": order_side,
                    "position_side": position_side,
                    "qty": abs(order[0]),
                    "price": order[1],
                    "reduce_only": "close" in order[2],
                    "custom_id": bot.format_custom_id_single(order[3]),
                    "type": execution_type,
                    "pb_order_type": pb_order_type,
                    "execution_priority": execution_priority,
                }
            )
    bot._fresh_entry_conversion_blocked_counts = dict(conversion_blocked_counts)
    return (
        bot._finalize_reduce_only_orders(ideal_orders_f, last_prices),
        wel_blocked_symbols,
    )


def finalize_reduce_only_orders(
    bot, orders_by_symbol: dict[str, list], last_prices: dict[str, float]
) -> dict[str, list]:
    """Bound reduce-only quantities so they never exceed the current position size."""
    order_market_diff = _pb_attr("order_market_diff")
    for symbol, orders in orders_by_symbol.items():
        market_price = float(last_prices.get(symbol, 0.0))

        for order in orders:
            if not order.get("reduce_only"):
                continue
            pos = bot.positions.get(order["symbol"], {}).get(order["position_side"], {})
            pos_size_abs = abs(float(pos.get("size", 0.0)))
            if abs(order["qty"]) > pos_size_abs:
                if "keep_order_ref" in order:
                    if abs(order["qty"]) - pos_size_abs <= _rust_representation_tolerance(
                        order["qty"], pos_size_abs
                    ):
                        continue
                    _stale_keep()
                logging.warning(
                    "trimmed reduce-only qty to position size | order=%s | position=%s",
                    order,
                    pos,
                )
                order["qty"] = pos_size_abs

        for pside in ("long", "short"):
            pos_size_abs = abs(
                float(bot.positions.get(symbol, {}).get(pside, {}).get("size", 0.0))
            )
            if pos_size_abs <= 0.0:
                continue
            ro = [
                o
                for o in orders
                if o.get("reduce_only") and o.get("position_side") == pside
            ]
            if not ro:
                continue
            total = sum(float(o.get("qty", 0.0)) for o in ro)
            aggregate_tolerance = _rust_representation_tolerance(total, pos_size_abs)
            if total <= pos_size_abs + aggregate_tolerance:
                continue
            if any("keep_order_ref" in order for order in ro):
                _stale_keep()
            excess = total - pos_size_abs
            # Rust already caps a planned wave, but the position may shrink before live
            # reconciliation. Preserve the selected protective reducer and trim ordinary closes
            # first when this final exchange-state cap has to intervene.
            ro_sorted = sorted(
                ro,
                key=lambda o: (
                    0 if _order_is_protective_reducer(o) else 1,
                    order_market_diff(
                        o.get("side", ""), float(o.get("price", 0.0)), market_price
                    ),
                ),
                reverse=True,
            )
            for order in ro_sorted:
                if excess <= 0.0:
                    break
                qty = float(order.get("qty", 0.0))
                if qty <= 0.0:
                    continue
                reduce_by = min(qty, excess)
                new_qty = qty - reduce_by
                order["qty"] = float(round(new_qty, 12))
                excess -= reduce_by
            orders_by_symbol[symbol] = [
                order
                for order in orders_by_symbol[symbol]
                if not (
                    order.get("reduce_only") and float(order.get("qty", 0.0)) <= 0.0
                )
            ]

    return orders_by_symbol
