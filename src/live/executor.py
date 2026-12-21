from __future__ import annotations

import inspect
import logging
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from passivbot_exceptions import RestartBotException, FatalBotException
from live import close_replacement_diagnostics, entry_confirmation, hsl_live, position_fill_sync, realized_close_admission, reconciler
from live.diagnostic_safety import bounded_exception_type
from live.event_bus import EventTypes, ReasonCodes
from live.events import run_diagnostic_step
from live.freshness import ACCOUNT_SURFACES
from live.fresh_entry_eligibility import FreshEntryEligibilityTrace
from live.order_churn_gate import connector_supports_order_churn_gate
from pure_funcs import shorten_custom_id
from utils import utc_ms as _utils_utc_ms


_CLOSE_SIDES = {"long": "sell", "short": "buy"}


@dataclass(frozen=True)
class DeferredOrderCreation:
    """An order deliberately withheld before exchange submission."""

    reason_code: str = ReasonCodes.STATE_CHANGE_DETECTED
    retry_remaining_seconds: float | None = None


@dataclass(frozen=True)
class DeferredOrderCancellation:
    """A cancellation withheld before exchange submission."""

    reason_code: str = ReasonCodes.CANCEL_ADMISSION_DENIED


@dataclass(frozen=True)
class _UnconfirmedCancelResponse:
    response_count: int | None = None


def _passivbot_module():
    module = sys.modules.get("passivbot")
    if module is None:
        import passivbot as module  # type: ignore
    return module


def _pb_attr(name: str):
    return getattr(_passivbot_module(), name)


def _utc_ms() -> int:
    module = sys.modules.get("passivbot")
    if module is not None and hasattr(module, "utc_ms"):
        return int(module.utc_ms())
    return int(_utils_utc_ms())


def _callable_accepts_keyword(fn, keyword: str) -> bool:
    """Whether a connector/test-double callable accepts a named keyword."""
    try:
        parameters = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        or (
            parameter.name == keyword
            and parameter.kind
            in {
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }
        )
        for parameter in parameters
    )


def _live_event_console_available(bot, passivbot_cls) -> bool:
    checker = getattr(passivbot_cls, "_live_event_console_available", None)
    return bool(checker(bot)) if callable(checker) else False


def _authoritative_full_confirmation_surfaces(bot, passivbot_cls) -> set[str]:
    getter = getattr(bot, "_authoritative_full_confirmation_surfaces", None)
    if callable(getter):
        return set(getter())
    return set(passivbot_cls._authoritative_full_confirmation_surfaces(bot))


def _request_authoritative_confirmation(bot, passivbot_cls, surfaces) -> None:
    batch = (
        hsl_live.active_protective_batch(bot)
        or hsl_live.active_ordinary_cancel_wave(bot)
        or hsl_live.active_ordinary_create_wave(bot)
        or hsl_live.active_ordinary_scope_wave(bot)
    )
    if batch is not None:
        batch.confirmations.update(surfaces)
        return
    requester = getattr(bot, "_request_authoritative_confirmation", None)
    if callable(requester):
        requester(surfaces)
    else:
        passivbot_cls._request_authoritative_confirmation(bot, surfaces)


def _order_is_reduce_only(order: dict) -> bool:
    if not isinstance(order, dict):
        return False
    for key in ("reduce_only", "reduceOnly"):
        if key in order:
            return bool(order[key])
    info = order.get("info")
    if isinstance(info, dict):
        for key in ("reduceOnly", "reduce_only"):
            if key in info:
                return bool(info[key])
    return False


def _order_pb_type(order: dict) -> str:
    if not isinstance(order, dict):
        return ""
    pb_type = str(order.get("pb_order_type") or "")
    if pb_type:
        return pb_type
    custom_id = str(order.get("custom_id") or "")
    if not custom_id:
        info = order.get("info")
        if isinstance(info, dict):
            custom_id = str(
                info.get("clientOrderId")
                or info.get("clientOid")
                or info.get("clOrdId")
                or ""
            )
    if not custom_id:
        return ""
    return str(_pb_attr("custom_id_to_snake")(custom_id))


def _order_is_panic(order: dict) -> bool:
    return "panic" in _order_pb_type(order)


def _order_is_risk_critical(order: dict) -> bool:
    return str(order.get("execution_priority") or "ordinary").lower() == "risk_critical"


OPEN_ORDER_CONFIRMATION_SURFACES = frozenset({"open_orders"})
WRITE_ACCOUNT_SURFACES = frozenset({"balance", "positions", "open_orders"})
_FAILED_WRITE_STATUSES = frozenset({"rejected", "failed", "fail", "error"})
# A create in any of these states is not a resting order.
_NOT_RESTING_CREATE_STATUSES = frozenset({"canceled", "cancelled", "expired"})
# A cancel reply in any of these unified or raw states left the order live.
_LIVE_ORDER_STATUSES = frozenset(
    {"open", "new", "live", "active", "pending", "pending_new", "untriggered"}
)
_WRITE_REPLY_FILL_FIELDS = (
    "filled", "cumExecQty", "accFillSz", "executedQty", "dealSize", "fillSz",
    "cumQty", "filledQty", "sizeFilled", "tradeQty", "dealAmount",
)


def write_reply_reports_fill_or_conflict(result: dict) -> bool:
    """A raw cumulative fill can contradict an optimistic unified response."""
    for source in (result, result.get("info")):
        if not isinstance(source, dict):
            continue
        for key in _WRITE_REPLY_FILL_FIELDS:
            value = source.get(key)
            if value in (None, ""):
                continue
            try:
                quantity = Decimal(str(value))
            except InvalidOperation:
                return True
            if not quantity.is_finite() or quantity != 0:
                return True
    return False


def _write_result_statuses(result) -> set[str]:
    """Return the unified and raw venue status tokens of one write response."""
    if not isinstance(result, dict):
        return set()
    values = [result.get("status")]
    info = result.get("info")
    if isinstance(info, dict):
        values.extend(info.get(key) for key in ("status", "state", "ordStatus", "orderStatus"))
    return {value.strip().lower() for value in values if isinstance(value, str) and value.strip()}


def _write_result_contradicts_action(result, action: str) -> bool:
    """Return whether a reply with an ID still reports failure, a fill or the wrong state."""
    statuses = _write_result_statuses(result)
    if statuses & _FAILED_WRITE_STATUSES:
        return True
    if any("fill" in status and "unfill" not in status for status in statuses):
        return True
    if action == "create":
        return bool(statuses & _NOT_RESTING_CREATE_STATUSES)
    return bool(statuses & _LIVE_ORDER_STATUSES)


def _write_reply_reports_positive_fill(result) -> bool:
    """Return True only when a write reply carries valid finite positive fill evidence."""
    if not isinstance(result, dict):
        return False
    saw_fill_field = False
    saw_positive = False
    for source in (result, result.get("info")):
        if not isinstance(source, dict):
            continue
        for key in _WRITE_REPLY_FILL_FIELDS:
            value = source.get(key)
            if value in (None, ""):
                continue
            saw_fill_field = True
            try:
                quantity = Decimal(str(value))
            except InvalidOperation:
                return False
            if not quantity.is_finite() or quantity < 0:
                return False
            if quantity > 0:
                saw_positive = True
    if saw_fill_field:
        return saw_positive
    for source in (result, result.get("info")):
        if not isinstance(source, dict):
            continue
        raw_amount = source.get("amount")
        raw_remaining = source.get("remaining")
        if raw_amount in (None, "") or raw_remaining in (None, ""):
            continue
        try:
            amount = Decimal(str(raw_amount))
            remaining = Decimal(str(raw_remaining))
        except InvalidOperation:
            return False
        if not (amount.is_finite() and remaining.is_finite()):
            return False
        if amount <= 0 or remaining < 0 or remaining > amount:
            return False
        if remaining < amount:
            return True
    return False


def create_reply_reports_failure(result) -> bool:
    """Return whether a create reply reports failure or ended without a fill.

    Such a reply cannot acknowledge a create, even when it names the order.
    """
    statuses = _write_result_statuses(result)
    return bool(statuses & _FAILED_WRITE_STATUSES) or bool(
        statuses & _NOT_RESTING_CREATE_STATUSES
        and not _write_reply_reports_positive_fill(result)
    )


UNIDENTIFIED_CREATE_REPLY = "create reply did not identify the submitted order"


def write_fill_may_spend_loss_headroom(bot, order: dict, *, resting: bool) -> bool:
    """Return whether a fill of this close could realize a budgeted loss."""
    if not _order_is_reduce_only(order):
        return False
    if "unstuck" in _order_pb_type(order) or (
        resting and realized_close_admission.matches_tracked_unstuck(bot, order)
    ):
        return True
    if not bot._loss_gate_enabled():
        return False
    if not resting and realized_close_admission.proven_profitable_passive_close(bot, order):
        return False
    return realized_close_admission.spends_headroom(bot, order, resting=resting)


def _close_spends_loss_headroom(bot, order: dict) -> bool:
    """Return whether creating this close could spend realized-loss gate headroom."""
    return bot._loss_gate_enabled() and write_fill_may_spend_loss_headroom(
        bot, order, resting=False
    )


def write_confirmation_surfaces(
    bot, order: dict, action: str, *, result=None, error=None
) -> set[str]:
    """Choose the post-write confirmation cohort for one connector write outcome.

    An acknowledged limit create or clean zero-fill cancel of a non-loss-spending
    order proves only an open-order change. The next open-order refresh must then
    prove absence for cancels or zero fill for creates by exact identity, or it
    escalates to full confirmation (see ``reconciler.local_writes_lack_fill_proof``).
    Fill evidence, failed or contradictory replies, uncertainty, market, panic and
    risk-critical execution, and creates or cancels of loss-spending or unstuck
    closes require fills directly. A working partial also requires all surfaces:
    its absence cannot tell us whether another fragment raced cancellation.
    """
    if isinstance(result, list) and len(result) == 1:
        # Connectors may return the supported singleton-list reply shape.
        result = result[0]
    if error is None and isinstance(
        result, (DeferredOrderCreation, DeferredOrderCancellation)
    ):
        # Nothing was written; reread the account without claiming fill evidence.
        return set(WRITE_ACCOUNT_SURFACES)
    if error is not None:
        return set(ACCOUNT_SURFACES)
    if not isinstance(result, dict):
        return set(ACCOUNT_SURFACES)
    if action == "create":
        clean = (
            bot.did_create_order(result)
            and not reconciler.write_reply_conflicts_with_target(
                order, result, check_exchange_id=False
            )
            and not _write_result_contradicts_action(result, action)
            and not bot._cancel_result_requires_full_authoritative_confirmation(result)
            and not bot._is_market_execution_order(order)
            and not _order_is_panic(order)
            and not _order_is_risk_critical(order)
            and not write_fill_may_spend_loss_headroom(bot, order, resting=False)
        )
    elif action == "cancel":
        clean = (
            not order.get("_working_partial")
            and bot.did_cancel_order(result, order)
            and not reconciler.write_reply_conflicts_with_target(order, result)
            and not _write_result_contradicts_action(result, action)
            and not bot._cancel_result_requires_full_authoritative_confirmation(result)
            and not write_fill_may_spend_loss_headroom(bot, order, resting=True)
        )
    else:
        raise ValueError(f"unsupported write action {action!r}")
    return set(OPEN_ORDER_CONFIRMATION_SURFACES if clean else ACCOUNT_SURFACES)


def _is_dedicated_protective_market_panic(
    bot, order: dict, *, configure_creations: bool
) -> bool:
    return (
        not configure_creations
        and _order_is_panic(order)
        and _order_is_reduce_only(order)
        and bot._is_market_execution_order(order)
    )


def _order_is_protective_create(order: dict) -> bool:
    return _order_is_reduce_only(order)


def _order_requires_exchange_config_before_create(bot, order: dict) -> bool:
    checker = getattr(bot, "_order_requires_exchange_config_before_create", None)
    if callable(checker):
        return bool(checker(order))
    return True


def _pending_exchange_config_consumes_error_budget(
    bot, blocked_orders: list[dict]
) -> bool:
    checker = getattr(bot, "_pending_exchange_config_consumes_error_budget", None)
    if callable(checker):
        return bool(checker(blocked_orders))
    return False


def _cancel_first_scope(bot, order: dict) -> tuple[str, str] | None:
    """Return the independent exchange scope affected by a stale actual order."""
    if not isinstance(order, dict):
        return None
    symbol = str(order.get("symbol") or "")
    if not symbol:
        return None
    effective_hedge_mode = bool(
        getattr(bot, "_config_hedge_mode", False) and getattr(bot, "hedge_mode", False)
    )
    if not effective_hedge_mode:
        return symbol, ""
    position_side = str(order.get("position_side") or "").lower()
    if position_side not in {"long", "short"}:
        return None
    return symbol, position_side


def _symbols_from_orders(orders: list[dict]) -> list[str]:
    return sorted(str(order["symbol"]) for order in orders if order.get("symbol"))


def _orders_removed_by_identity(before: list[dict], after: list[dict]) -> list[dict]:
    remaining = Counter(id(order) for order in after)
    removed = []
    for order in before:
        order_id = id(order)
        if remaining[order_id] > 0:
            remaining[order_id] -= 1
        else:
            removed.append(order)
    return removed


def _record_create_submission_skip(bot, passivbot_cls, order, deferred, wave) -> None:
    reason_code = deferred.reason_code
    _observe_close_create_defer(bot, [order], reason_code)
    if wave is not None:
        wave["skipped_create"] = wave.get("skipped_create", 0) + 1
    _record_fresh_entry_orders(bot, "record_blocked_orders", [order], reason_code)

    data = None
    if reason_code == ReasonCodes.ORDINARY_CREATE_WAVE_STOPPED:
        message = "create order skipped because an earlier create stopped the wave"
    elif reason_code == ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED:
        message = "close order deferred by realized-close admission"
    elif reason_code == ReasonCodes.WRITE_CONFIRMATION_PENDING:
        message = "create order deferred until the previous write is confirmed"
    elif reason_code == ReasonCodes.ENTRY_ORDER_MISSING:
        message = "entry deferred until the previous missing order is reconciled"
        data = {"position_side": order["position_side"]}
    elif reason_code == ReasonCodes.EXCHANGE_MARGIN_RETRY:
        message = "entry order deferred during the exchange margin retry interval"
        data = {
            "position_side": order.get("position_side"),
            "retry_remaining_seconds": deferred.retry_remaining_seconds,
        }
    else:
        message = "create order skipped because account state changed before exchange submission"
        pending = getattr(bot, "_authoritative_pending_confirmations", None)
        if isinstance(pending, dict):
            data = {"pending_confirmations": sorted(ACCOUNT_SURFACES.intersection(pending))}
    passivbot_cls._emit_execution_create_filter_event(
        bot,
        event_type=EventTypes.EXECUTION_CREATE_SKIPPED,
        status="skipped",
        reason_code=reason_code,
        order_count=1,
        symbols=[order["symbol"]],
        wave=wave,
        message=message,
        data=data,
    )


def _filter_connector_deferred_creations(bot, passivbot_cls, orders, wave) -> list[dict]:
    """Keep connector-deferred orders out of create batch capacity."""
    get_deferral = getattr(bot, "_create_order_deferral", None)
    admitted = []
    for order in orders:
        if entry_confirmation.blocked(bot, order):
            deferred = DeferredOrderCreation(ReasonCodes.ENTRY_ORDER_MISSING)
        else:
            deferred = get_deferral(order) if callable(get_deferral) else None
        if deferred is None:
            admitted.append(order)
        else:
            _record_create_submission_skip(bot, passivbot_cls, order, deferred, wave)
    return admitted


def _is_reduce_only_close(order: dict) -> bool:
    position_side = order.get("position_side")
    return (
        order.get("reduce_only") is True
        and isinstance(position_side, str)
        and position_side in _CLOSE_SIDES
        and order.get("side") == _CLOSE_SIDES[position_side]
    )


def _is_ordinary_limit_close(order: dict) -> bool:
    return (
        _is_reduce_only_close(order)
        and order.get("type") == "limit"
        and not _order_is_risk_critical(order)
    )


def _hyperliquid_close_priority(bot, orders: list[dict], snapshot) -> tuple[dict, dict]:
    """Return the account proof and per-order verdict used for capacity priority."""
    loss_spending = (
        {id(order) for order in orders if _close_spends_loss_headroom(bot, order)}
        if snapshot is not None and bot._loss_gate_enabled()
        else set()
    )
    if loss_spending and len(loss_spending) == len(orders):
        # Keep the native order when Rust allocated the realized-loss budget.
        reason = "realized_loss_order_preserved"
        return {"reason": reason}, dict.fromkeys(map(id, orders), reason)

    groups, proof, coverage = _confirmed_uncovered_close_groups(bot, orders, snapshot)
    if proof["reason"] != "account_snapshot_confirmed":
        return proof, {
            id(order): (
                "realized_loss_order_preserved"
                if id(order) in loss_spending
                else proof["reason"]
            )
            for order in orders
        }

    positions = getattr(bot, "positions", {})
    reasons = {}
    for order in orders:
        if id(order) in loss_spending:
            reasons[id(order)] = "realized_loss_order_preserved"
            continue
        scope = _cancel_first_scope(bot, order)
        if scope is None:
            reason = "close_scope_unavailable"
        elif scope not in groups:
            reason = "resting_close_present" if coverage[scope] else "ambiguous_resting_order"
        else:
            position = positions.get(order["symbol"], {}).get(order["position_side"], {})
            size = position.get("size")
            if (
                not isinstance(size, (int, float))
                or isinstance(size, bool)
                or not math.isfinite(size)
            ):
                reason = "position_size_unavailable"
            elif size == 0.0:
                reason = "position_not_held"
            elif not position_fill_sync.permits(bot, order, "create"):
                reason = "position_fill_settling"
            else:
                reason = "eligible_for_priority"
        reasons[id(order)] = reason
    return proof, reasons


def _apply_creation_batch_capacity(
    bot,
    orders: list[dict],
    *,
    wave=None,
    planning_snapshot=None,
    planned_creations: list[dict] | None = None,
    scope_wave=None,
) -> list[dict]:
    """Order admitted creates by stable execution priority and apply batch capacity."""
    if not orders:
        return []
    live_value = getattr(bot, "live_value", None)
    max_batch = (
        max(0, int(live_value("max_n_creations_per_batch")))
        if callable(live_value)
        else len(orders)
    )
    exchange = getattr(bot, "exchange", None)
    uncovered = {
        id(order) for order in orders
        if exchange != "hyperliquid"
        and order.get("_churn_gate_reason") == "uncovered_close_exempt"
    }
    if exchange != "hyperliquid":
        candidates = _uncovered_close_candidates(
            bot, orders if planned_creations is None else planned_creations, planning_snapshot
        )
        uncovered.update(id(order) for order in orders if id(order) in candidates)
    if uncovered:
        uncovered = {
            id(order)
            for order in orders
            if id(order) in uncovered
            and not _close_spends_loss_headroom(bot, order)
            and position_fill_sync.permits(bot, order, "create")
        }

    proof, close_reasons = {}, {}
    if exchange == "hyperliquid":
        ordinary_closes = [order for order in orders if _is_ordinary_limit_close(order)]
        if ordinary_closes:
            proof, close_reasons = _hyperliquid_close_priority(
                bot, ordinary_closes, planning_snapshot
            )
            uncovered = {
                order_id for order_id, reason in close_reasons.items()
                if reason == "eligible_for_priority"
            }

    def creation_priority(order):
        if _order_is_risk_critical(order):
            return 0
        return 1 if id(order) in uncovered else 2

    prioritized_orders = sorted(orders, key=creation_priority)
    if scope_wave is None:
        selected = prioritized_orders[:max_batch]
        deferred = prioritized_orders[max_batch:]
    else:
        selected = scope_wave.independent_orders(prioritized_orders)[:max_batch]
        deferred = _orders_removed_by_identity(prioritized_orders, selected)
    for order in deferred:
        order["_churn_gate_reason"] = "batch_capacity"
    if deferred:
        _record_fresh_entry_orders(
            bot, "record_blocked_orders", deferred, "batch_capacity"
        )
        data = {"max_n_creations_per_batch": max_batch}
        deferred_closes = [order for order in deferred if id(order) in close_reasons]
        if deferred_closes:
            risk_count = sum(_order_is_risk_critical(order) for order in selected)
            uncovered_count = sum(id(order) in uncovered for order in selected)
            data["uncovered_close_priority"] = {
                "proof": proof,
                "selected_risk_critical": risk_count,
                "selected_uncovered": uncovered_count,
                "selected_ordinary": len(selected) - risk_count - uncovered_count,
                "deferred_ordinary_closes": len(deferred_closes),
                "deferred_sample": [
                    {
                        "symbol": order.get("symbol"),
                        "position_side": order["position_side"],
                        "eligibility": close_reasons[id(order)],
                    }
                    for order in deferred_closes[:8]
                ],
            }
        run_diagnostic_step(
            "emit create capacity deferral",
            lambda: _pb_attr("Passivbot")._emit_execution_create_filter_event(
                bot,
                event_type=EventTypes.EXECUTION_CREATE_DEFERRED,
                status="deferred",
                reason_code=ReasonCodes.BATCH_CAPACITY,
                order_count=len(deferred),
                symbols=_symbols_from_orders(deferred),
                wave=wave if wave is not None else getattr(bot, "_order_wave_in_progress", None),
                data=data,
            ),
        )
    return selected


def _confirmed_uncovered_close_groups(
    bot, orders: list[dict], snapshot
) -> tuple[dict, dict, dict]:
    """Return uncovered groups, account proof and resting closes (None if ambiguous)."""

    def blocked(reason, *, surface=None):
        proof = {"reason": reason}
        if surface is not None:
            proof["surface"] = surface
        return {}, proof, {}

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

    by_scope = defaultdict(list)
    for order in orders:
        if (
            _is_reduce_only_close(order)
            and (scope := _cancel_first_scope(bot, order)) is not None
        ):
            by_scope[scope].append(order)

    # Use the committed exchange snapshot rather than the local order list,
    # which can include optimistic changes from recent cancel/create responses.
    coverage = {}
    proof = {"reason": "account_snapshot_confirmed"}
    if not by_scope:
        return by_scope, proof, coverage
    resting_orders = getattr(bot, "fetched_open_orders", None)
    if not isinstance(resting_orders, list):
        return blocked("committed_open_orders_unavailable")
    for order in resting_orders:
        if not isinstance(order, dict):
            return blocked("committed_open_order_malformed")
        symbol, pside, side = order.get("symbol"), order.get("position_side"), order.get("side")
        if not isinstance(symbol, str) or not symbol:
            return blocked("committed_open_order_malformed")
        if not isinstance(pside, str) or pside not in _CLOSE_SIDES or side not in ("buy", "sell"):
            for possible_pside in ("long", "short", ""):
                scope = (symbol, possible_pside)
                if by_scope.pop(scope, None) or scope in coverage:
                    coverage[scope] = None
        elif side == _CLOSE_SIDES[pside]:
            scope = _cancel_first_scope(bot, order)
            if by_scope.pop(scope, None):
                coverage[scope] = [order]
            elif coverage.get(scope):
                coverage[scope].append(order)

    return by_scope, proof, coverage


def _order_scope_is_held(bot, order: dict) -> bool:
    position = bot.positions.get(order["symbol"], {}).get(order["position_side"], {})
    size = position.get("size", 0.0)
    return type(size) in (float, int) and math.isfinite(size) and size != 0.0


def _uncovered_close_candidates(bot, orders: list[dict], snapshot) -> set[int]:
    if not any(_is_ordinary_limit_close(order) for order in orders):
        return set()
    groups, _, _ = _confirmed_uncovered_close_groups(bot, orders, snapshot)
    return _uncovered_ids(bot, groups)


def _uncovered_ids(bot, groups) -> set[int]:
    """Keep Bitunix recovery restricted to a sole close in hedge mode."""
    bitunix = getattr(bot, "exchange", None) == "bitunix"
    if bitunix and not getattr(bot, "hedge_mode", False):
        return set()
    return {
        id(order) for closes in groups.values()
        if not bitunix or len(closes) == 1
        for order in closes
        if _is_ordinary_limit_close(order) and _order_scope_is_held(bot, order)
    }


def _ordinary_create_recovery_blocks(bot, order) -> bool:
    recovery = getattr(getattr(bot, "cca", None), "ordinary_create_recovery", None)
    blocks_order = getattr(recovery, "blocks_order", None)
    if callable(blocks_order):
        return blocks_order(order)
    pending = getattr(bot, "_ordinary_create_recovery_pending", None)
    return callable(pending) and pending()


def _sole_strategy_reprice(bot, old, resting, replacements) -> bool:
    """Only a one-for-one reprice can yield its slot to a conflicting entry."""
    if not resting or len(resting) != 1 or len(replacements) != 1:
        return False
    new = replacements[0]
    return (
        _is_ordinary_limit_close(old) and _is_ordinary_limit_close(new)
        and not old.get("_working_partial") and "residual_order_ref" not in new
        and bool(old.get("id"))
        and old["id"] == reconciler.extract_order_exchange_id(resting[0])
        and old["position_side"] == new["position_side"]
        and old["pb_order_type"] == new["pb_order_type"]
        and realized_close_admission.is_strategy_take_profit(new)
        and _order_scope_is_held(bot, new) and old["qty"] <= new["qty"]
        and not write_fill_may_spend_loss_headroom(bot, old, resting=True)
        and not _close_spends_loss_headroom(bot, new)
    )


def _ordinary_close_priorities(bot, cancels, creates, snapshot):
    """Find independent closes, blocked uncovered scopes and sole close reprices."""
    if (
        not cancels or bot.debug_mode
        or not any(_is_ordinary_limit_close(order) for order in creates)
        or any(_order_is_risk_critical(o) or _order_is_panic(o) for o in (*cancels, *creates))
    ):
        return [], set(), set()
    scopes = {_cancel_first_scope(bot, order) for order in cancels}
    if None in scopes or not callable(getattr(bot, "_loss_gate_enabled", None)):
        return [], set(), set()

    groups, _, coverage = _confirmed_uncovered_close_groups(bot, creates, snapshot)
    candidates = _uncovered_ids(bot, groups)
    priority = []
    blockers = set()
    replacements = defaultdict(list)
    for order in creates:
        if not _order_is_reduce_only(order):
            continue
        scope = _cancel_first_scope(bot, order)
        if scope in coverage:
            replacements[scope].append(order)
        elif (
            id(order) in candidates
            and not _close_spends_loss_headroom(bot, order)
            and not _ordinary_create_recovery_blocks(bot, order)
            and position_fill_sync.permits(bot, order, "create")
        ):
            if scope in scopes:
                blockers.add(scope)
            else:
                priority.append(order)

    reprices = {
        scope for order in cancels
        if (scope := _cancel_first_scope(bot, order)) in coverage
        and _sole_strategy_reprice(bot, order, coverage[scope], replacements[scope])
    }
    return priority, blockers, reprices


def _rank_cancels(bot, cancels, blockers, reprices):
    """Keep reconciliation's market-distance order within each priority tier."""
    if len(cancels) < 2:
        return cancels
    entries = {_cancel_first_scope(bot, o) for o in cancels if not _order_is_reduce_only(o)}
    modes = getattr(bot, "PB_modes", None) or {}

    def rank(order):
        scope = _cancel_first_scope(bot, order)
        if _order_is_reduce_only(order):
            if scope not in reprices:
                return 0  # Never demote a withdrawal, reduction or unproven reprice.
            return 3 if scope in entries else 2
        mode = modes.get(order.get("position_side"), {}).get(order.get("symbol"))
        # These entry retirements have already passed the mode filter, including
        # the narrow manual exception for missing EMA inputs.
        if mode in {"panic", "manual", "tp_only_with_active_entry_cancellation"}:
            return 0
        if scope in blockers:
            return 1
        return 2 if scope in reprices else 4

    return sorted(cancels, key=rank)


def _apply_order_churn_admission(
    bot,
    orders: list[dict],
    *,
    planning_snapshot=None,
    planned_creations: list[dict] | None = None,
) -> list[dict]:
    if not orders:
        return []
    if not connector_supports_order_churn_gate(bot):
        return orders
    state = getattr(bot, "_order_churn_gate_state", None)
    if state is None:
        return orders
    activation_count = int(
        bot.live_value("order_replacement_churn_gate_activation_count")
    )
    admission_orders = list(orders)
    if activation_count <= 0:
        for order in admission_orders:
            order["_churn_gate_reason"] = "disabled"
        emitter = getattr(bot, "_emit_order_churn_admission_event", None)
        if callable(emitter):
            try:
                emitter(
                    orders=admission_orders,
                    rolling_count=0,
                    activation_count=activation_count,
                    market_distance_threshold=float(
                        bot.live_value("order_replacement_churn_gate_market_distance_fraction")
                    ),
                    wave=getattr(bot, "_order_wave_in_progress", None),
                )
            except Exception as exc:
                logging.debug(
                    "[event] order churn admission emitter failed | error_type=%s",
                    bounded_exception_type(exc),
                )
        return admission_orders
    window_seconds = (
        float(bot.live_value("order_replacement_churn_gate_window_minutes")) * 60.0
    )
    now_monotonic = time.monotonic()
    projected_usage = state.action_attempt_count(
        now_monotonic=now_monotonic, window_seconds=window_seconds
    )
    threshold = float(bot.live_value("order_replacement_churn_gate_market_distance_fraction"))
    admission: dict[int, tuple[str, bool]] = {}
    for order in admission_orders:
        churn_evidenced = bool(order.get("_churn_evidence"))
        always_allowed = (
            bot._is_market_execution_order(order)
            or _order_is_risk_critical(order)
            or not churn_evidenced
        )
        if always_allowed:
            admission[id(order)] = ("ready", True)
            continue
        try:
            signed_distance = float(order["_churn_gate_market_distance"])
            if not math.isfinite(signed_distance):
                raise ValueError("invalid market distance")
        except (KeyError, TypeError, ValueError):
            admission[id(order)] = ("market_distance_unavailable", False)
            continue
        admission[id(order)] = ("ready", signed_distance <= threshold)
    selected: list[dict] = []
    deferred: list[dict] = []
    if planned_creations is None:
        planned_creations = admission_orders
    uncovered_close_candidates = None
    for order in admission_orders:
        churn_evidenced = bool(order.get("_churn_evidence"))
        admission_status, exempt = admission[id(order)]
        if admission_status != "ready":
            if uncovered_close_candidates is None:
                uncovered_close_candidates = _uncovered_close_candidates(
                    bot, planned_creations, planning_snapshot
                )
            if id(order) not in uncovered_close_candidates:
                deferred.append(order)
                order["_churn_gate_reason"] = admission_status
                continue
            reason = "uncovered_close_exempt"
        elif (
            activation_count > 0
            and churn_evidenced
            and not exempt
            and projected_usage + 1 > activation_count
        ):
            if uncovered_close_candidates is None:
                uncovered_close_candidates = _uncovered_close_candidates(
                    bot, planned_creations, planning_snapshot
                )
            if id(order) not in uncovered_close_candidates:
                deferred.append(order)
                order["_churn_gate_reason"] = "allowance_exhausted"
                continue
            reason = "uncovered_close_exempt"
        elif not churn_evidenced:
            reason = "no_churn_evidence"
        elif bot._is_market_execution_order(order):
            reason = "market_order_exempt"
        elif _order_is_risk_critical(order):
            reason = "risk_critical_exempt"
        elif exempt:
            reason = "market_distance_exempt"
        else:
            reason = "allowance"
        order["_churn_gate_reason"] = reason
        selected.append(order)
        projected_usage += 1
    if deferred:
        rolling_count = state.action_attempt_count(
            now_monotonic=now_monotonic, window_seconds=window_seconds
        )
        console_signature = tuple(
            sorted(
                (
                    str(order.get("_churn_gate_reason") or ""),
                    str(order.get("symbol") or ""),
                    str(order.get("position_side") or ""),
                    str(order.get("pb_order_type") or ""),
                )
                for order in deferred
            )
        )
        should_log, suppressed = state.should_log_console_event(
            "create_deferred",
            console_signature,
            now_monotonic=now_monotonic,
        )
        log = logging.info if should_log else logging.debug
        log(
            "[order] churn gate deferred %d far unstable creates | rolling_usage=%d "
            "activation_count=%d suppressed_repeats=%d symbols=%s",
            len(deferred),
            rolling_count,
            activation_count,
            suppressed,
            ",".join(sorted(set(_symbols_from_orders(deferred)))[:6]),
        )
        _record_fresh_entry_orders(
            bot, "record_blocked_orders", deferred, "order_churn_gate"
        )
        reason_codes = {
            "allowance_exhausted": ReasonCodes.ORDER_CHURN_ALLOWANCE_EXHAUSTED,
            "market_distance_unavailable": ReasonCodes.ORDER_CHURN_MARKET_DATA_UNAVAILABLE,
        }
        for reason in sorted(
            {str(order.get("_churn_gate_reason")) for order in deferred}
        ):
            grouped = [
                order
                for order in deferred
                if str(order.get("_churn_gate_reason")) == reason
            ]
            reason_code = reason_codes.get(reason, ReasonCodes.ORDER_CHURN_ADMISSION)
            _observe_close_create_defer(bot, grouped, reason_code)
            _pb_attr("Passivbot")._emit_execution_create_filter_event(
                bot,
                event_type=EventTypes.EXECUTION_CREATE_DEFERRED,
                status="deferred",
                reason_code=reason_code,
                order_count=len(grouped),
                symbols=_symbols_from_orders(grouped),
                wave=getattr(bot, "_order_wave_in_progress", None),
                data={
                    "rolling_count": state.action_attempt_count(
                        now_monotonic=now_monotonic, window_seconds=window_seconds
                    ),
                    "activation_count": activation_count,
                    "market_distance_threshold_percent": threshold * 100.0,
                },
            )
    admission_summary = state.record_admission_reasons(
        Counter(
            str(order.get("_churn_gate_reason") or "unknown")
            for order in admission_orders
        ),
        now_monotonic=now_monotonic,
    )
    if admission_summary:
        usage = state.action_attempt_count(
            now_monotonic=now_monotonic, window_seconds=window_seconds
        )
        quiet = usage == 0 and set(admission_summary) == {"no_churn_evidence"}
        log = logging.debug if quiet else logging.info
        log(
            "[order] churn gate admission summary | candidates=%d reasons=%s "
            "rolling_usage=%d activation_count=%d",
            sum(admission_summary.values()),
            ",".join(
                f"{reason}:{count}"
                for reason, count in sorted(admission_summary.items())
            ),
            usage,
            activation_count,
        )
    emitter = getattr(bot, "_emit_order_churn_admission_event", None)
    if callable(emitter):
        try:
            emitter(
                orders=admission_orders,
                rolling_count=state.action_attempt_count(
                    now_monotonic=now_monotonic, window_seconds=window_seconds
                ),
                activation_count=activation_count,
                market_distance_threshold=threshold,
                wave=getattr(bot, "_order_wave_in_progress", None),
            )
        except Exception as exc:
            logging.debug(
                "[event] order churn admission emitter failed | error_type=%s",
                bounded_exception_type(exc),
            )
    return selected


def _fresh_entry_trace(bot) -> FreshEntryEligibilityTrace | None:
    trace = getattr(bot, "_fresh_entry_eligibility_trace", None)
    return trace if isinstance(trace, FreshEntryEligibilityTrace) else None


def _record_fresh_entry_orders(
    bot, method: str, orders: list[dict], reason: str | None = None
) -> None:
    """Record one existing executor decision without allowing diagnostics to affect it."""
    trace = _fresh_entry_trace(bot)
    if trace is None:
        return
    try:
        recorder = getattr(trace, method)
        if reason is None:
            recorder(orders)
        else:
            recorder(orders, reason)
    except Exception as exc:
        bot._fresh_entry_eligibility_trace = None
        logging.debug(
            "[entry] fresh-entry eligibility trace disabled during execution | "
            "method=%s error_type=%s",
            method,
            bounded_exception_type(exc),
        )


def _emit_fresh_entry_eligibility(bot, passivbot_cls, wave) -> None:
    """Consume and emit the cycle trace exactly once on a completed local plan."""
    trace = _fresh_entry_trace(bot)
    bot._fresh_entry_eligibility_trace = None
    if trace is None:
        return
    try:
        data = trace.to_event_data()
    except Exception as exc:
        logging.debug(
            "[entry] fresh-entry eligibility payload build failed | error_type=%s",
            bounded_exception_type(exc),
        )
        return
    try:
        passivbot_cls._emit_initial_entry_eligibility_event(bot, data=data, wave=wave)
    except Exception as exc:
        logging.debug(
            "[entry] fresh-entry eligibility event emission failed | error_type=%s",
            bounded_exception_type(exc),
        )


def _create_response_statuses(result: dict) -> tuple[str, str]:
    status = str(result.get("status") or "").lower()
    info = result.get("info")
    info_status = ""
    if isinstance(info, dict):
        info_status = str(
            info.get("status") or info.get("state") or info.get("ordStatus") or info.get("orderStatus") or ""
        ).lower()
    return status, info_status


def _definitive_create_response(result: dict) -> bool:
    terminal_without_execution = {"canceled", "cancelled", "expired"}
    statuses = {status.strip() for status in _create_response_statuses(result) if status.strip()}
    if not statuses or not statuses <= terminal_without_execution | {"rejected", "failed"}:
        return False

    zero_fill = False
    for source in (result, result.get("info")):
        if not isinstance(source, dict):
            continue
        if any(
            str(source.get(key, "")).strip().lower() == "part_filled_canceled"
            for key in ("status", "state", "ordStatus", "orderStatus")
        ):
            return False
        for key in _WRITE_REPLY_FILL_FIELDS:
            if key not in source:
                continue
            try:
                quantity = Decimal(str(source[key]))
            except InvalidOperation:
                return False
            if not quantity.is_finite() or quantity != 0:
                return False
            zero_fill = True

    if statuses & terminal_without_execution or reconciler.extract_order_exchange_id(result):
        return zero_fill
    return True


def definitive_create_rejection(bot, result, *, order=None) -> bool:
    from ccxt.base.errors import (
        DuplicateOrderId, ExchangeError, InsufficientFunds, NetworkError,
        OrderNotCached, OrderNotFound,
    )

    recovery = getattr(getattr(bot, "cca", None), "ordinary_create_recovery", None)
    if order is not None and hasattr(recovery, "attempts"):
        if (
            recovery.error
            or reconciler.extract_order_custom_id(order) in recovery.attempts
        ):
            return False
    else:
        recovery_pending = getattr(bot, "_ordinary_create_recovery_pending", None)
        if callable(recovery_pending) and recovery_pending():
            return False
    if isinstance(result, dict):
        return _definitive_create_response(result) and not bot.did_create_order(result)
    if not isinstance(result, ExchangeError) or isinstance(
        result, (DuplicateOrderId, OrderNotFound, OrderNotCached, NetworkError)
    ):
        return False

    message = str(result).lower()
    code = str(getattr(result, "code", ""))
    if (
        code in {"51016", "51011", "-4116", "110072", "170141"}
        or re.search(r"(?<![\w-])(?:51016|51011|-4116|110072|170141)(?!\w)", message)
        or any(phrase in message for phrase in ("duplicate", "already exists", "client order id"))
    ):
        return False
    return (
        isinstance(result, InsufficientFunds)
        or getattr(result, "_passivbot_create_rejected", False) is True
        or code in {"51025", "126011", "-2025"}
        or bool(re.search(
            r"""(?:^|["']?(?:code|scode)["']?\s*[:=]\s*["']?)(?:51025|126011|-2025)(?!\w)""",
            message,
        ))
        or any(
            phrase in message
            for phrase in (
                "too many open orders", "open order limit", "open order cap",
                "order count exceeds the limit", "too many orders",
            )
        )
    )


def _create_rejection_reason(result) -> str:
    if isinstance(result, BaseException):
        return "result_exception"
    if not isinstance(result, dict):
        return "create_not_acknowledged"
    status, info_status = _create_response_statuses(result)
    terminal = {
        "canceled",
        "cancelled",
        "closed",
        "expired",
        "failed",
        "rejected",
    }
    if status in terminal or info_status in terminal:
        return "terminal_rejection"
    if not (result.get("id") or result.get("order_id")):
        return "missing_exchange_order_id"
    return "create_not_acknowledged"


def _remember_ambiguous_create(
    bot,
    passivbot_cls,
    order: dict,
    emitted_ts: int,
    *,
    status: str,
    reason: str,
    error: BaseException | None = None,
) -> None:
    bot.add_to_recent_order_executions(order)
    passivbot_cls._record_emitted_order_custom_id(
        bot,
        order,
        emitted_ts=emitted_ts,
        status=status,
    )
    logging.debug(
        "[order] remembered ambiguous create | symbol=%s type=%s custom_id=%s status=%s reason=%s error_type=%s",
        passivbot_cls._log_symbol(order.get("symbol")),
        bot._resolve_pb_order_type(order),
        shorten_custom_id(str(order.get("custom_id", ""))),
        status,
        reason,
        bounded_exception_type(error) if error is not None else "",
    )


async def execute_to_exchange(bot, *, prepare_cycle: bool = True):
    """Run one execution cycle including config sync and order placement/cancellation."""
    bot._fresh_entry_eligibility_trace = None
    try:
        if prepare_cycle:
            await bot.execution_cycle()
        to_cancel, to_create = await bot.calc_orders_to_cancel_and_create()
        return await execute_order_plan(bot, to_cancel, to_create)
    finally:
        bot._fresh_entry_eligibility_trace = None


def _observe_close_create_defer(bot, orders, reason):
    from passivbot_monitor import observe_close_deferral

    closes = [order for order in orders if _is_reduce_only_close(order)]
    if closes:
        run_diagnostic_step(
            "observe held close create deferral",
            lambda: observe_close_deferral(bot, reason, closes),
        )
    if getattr(bot, "_console_close_replacements", None):
        run_diagnostic_step(
            "observe close create defer",
            lambda: close_replacement_diagnostics.observe_create_defer(bot, orders, reason),
        )


def assert_creatable(order: dict) -> None:
    if "keep_order_ref" in order:
        raise FatalBotException("A keep-only partial limit order cannot be submitted")


async def execute_order_plan(
    bot,
    to_cancel: list[dict],
    to_create: list[dict],
    *,
    configure_creations: bool = True,
):
    """Execute a precomputed order plan against the exchange."""
    for order in to_create:
        assert_creatable(order)
    passivbot_cls = _pb_attr("Passivbot")
    snapshot = getattr(bot, "_current_planning_snapshot", None)
    planned_creations = to_create
    planned_generation = int(
        getattr(snapshot, "account_invalidation_generation", 0) or 0
    )
    may_batch_ordinary = (
        configure_creations
        and not bot.debug_mode
        and not any(
            _order_is_panic(order) or _order_is_risk_critical(order)
            for order in to_create
        )
    )
    may_create_wave = (
        may_batch_ordinary
        and not to_cancel
        and len(to_create) >= 2
        and getattr(getattr(bot, "cca", None), "supports_ordinary_create_wave", False)
        and getattr(bot.cca, "ordinary_create_recovery", None) is not None
        and not any("unstuck" in _order_pb_type(order) for order in to_create)
    )
    order_wave = passivbot_cls._begin_order_wave(bot, to_cancel, to_create)
    if configure_creations and not bot.debug_mode:
        run_diagnostic_step(
            "observe close replacement plan",
            lambda: close_replacement_diagnostics.observe_plan(
                bot, order_wave, to_cancel, to_create, _utc_ms()
            ),
        )
    postponed_cancels = []
    if configure_creations:
        priority, blockers, reprices = _ordinary_close_priorities(
            bot, to_cancel, to_create, snapshot
        )
        to_cancel = _rank_cancels(bot, to_cancel, blockers, reprices)
        if priority and hsl_live.active_ordinary_cancel_wave(bot) is None:
            postponed_cancels, to_cancel = to_cancel, []
            to_create = priority
    close_cancels = [
        order for order in to_cancel
        if _order_is_reduce_only(order) and not _order_is_panic(order)
    ]
    account_close_barrier = (
        configure_creations and bool(close_cancels) and bot._loss_gate_enabled()
        and any(
            realized_close_admission.spends_headroom(bot, order, resting=True)
            for order in close_cancels
        )
    )
    partial_cancel = any(
        order.get("_working_partial") for order in (to_cancel or postponed_cancels)
    )
    connector_cancel_barrier = connector_supports_order_churn_gate(bot) or partial_cancel
    scope_cancel_wave = (
        hsl_live.bind_ordinary_scope_wave(bot, "cancel", to_cancel, snapshot)
        if may_batch_ordinary and not account_close_barrier
        and hsl_live.active_ordinary_cancel_wave(bot) is None
        else None
    )
    cancel_first_barrier = (
        bool(to_cancel) and not bot.debug_mode
        and (account_close_barrier or connector_cancel_barrier or scope_cancel_wave is not None)
    )
    protective_batch = (
        hsl_live.active_protective_batch(bot) if not configure_creations else None
    )
    ordinary_cancel_wave = hsl_live.active_ordinary_cancel_wave(bot)
    market_panics = [
        order
        for order in to_create
        if protective_batch is not None and _is_dedicated_protective_market_panic(
            bot, order, configure_creations=configure_creations
        )
    ]
    panic_scopes = {_cancel_first_scope(bot, order) for order in market_panics}
    # A fill can invalidate the wave. Cancel entries and resting orders that
    # could reserve the panic's close quantity before submitting the close.
    prioritize_panic = bool(market_panics) and None not in panic_scopes and all(
        _order_is_reduce_only(order)
        and (scope := _cancel_first_scope(bot, order)) is not None
        and scope not in panic_scopes
        for order in to_cancel
    )

    seen = set()
    for elm in to_cancel:
        key = str(elm["price"]) + str(elm["qty"])
        if key in seen:
            logging.debug(
                "[order] duplicate cancel candidate | symbol=%s type=%s",
                passivbot_cls._log_symbol(elm.get("symbol")),
                _order_pb_type(elm),
            )
        seen.add(key)

    seen = set()
    for elm in to_create:
        key = str(elm["price"]) + str(elm["qty"])
        if key in seen:
            logging.debug(
                "[order] duplicate create candidate | symbol=%s type=%s",
                passivbot_cls._log_symbol(elm.get("symbol")),
                _order_pb_type(elm),
            )
        seen.add(key)
    low_balance = False
    balance_independent = not configure_creations and all(
        _order_is_panic(order) and _order_is_reduce_only(order) for order in to_create
    )
    if not bot.debug_mode and not balance_independent:
        raw_balance = float(bot.get_raw_balance())
        if not math.isfinite(raw_balance):
            raise RuntimeError(
                f"invalid raw balance for order execution: {raw_balance!r}"
            )
        balance_threshold = float(getattr(bot, "balance_threshold", 0.0) or 0.0)
        low_balance = raw_balance < balance_threshold
        if low_balance and (to_cancel or to_create):
            blocked_creates = [
                order for order in to_create if not _order_is_protective_create(order)
            ]
            to_create = [
                order for order in to_create if _order_is_protective_create(order)
            ]
            if order_wave is not None:
                order_wave["skipped_create"] += len(blocked_creates)
            if blocked_creates:
                _record_fresh_entry_orders(
                    bot, "record_blocked_orders", blocked_creates, "low_balance"
                )
                passivbot_cls._emit_execution_create_filter_event(
                    bot,
                    event_type=EventTypes.EXECUTION_CREATE_SKIPPED,
                    status="skipped",
                    reason_code=ReasonCodes.LOW_BALANCE,
                    order_count=len(blocked_creates),
                    symbols=_symbols_from_orders(blocked_creates),
                    wave=order_wave,
                    message="exposure-increasing creates skipped because balance is below threshold",
                    data={
                        "raw_balance": raw_balance,
                        "balance_threshold": balance_threshold,
                        "quote": bot.quote,
                        "allowed_cancel": len(to_cancel),
                        "allowed_protective_create": len(to_create),
                    },
                )
            if not _live_event_console_available(bot, passivbot_cls):
                logging.info(
                    "[balance] too low: %.2f %s; skipped %d exposure-increasing order creates; "
                    "allowing %d cancellations and %d protective creates",
                    raw_balance,
                    bot.quote,
                    len(blocked_creates),
                    len(to_cancel),
                    len(to_create),
                )
    async def execute_cancels():
        cancel_started_ms = _utc_ms()
        res = None
        bot._order_wave_in_progress = order_wave
        try:
            with hsl_live.ordinary_scope_dispatch(bot, scope_cancel_wave):
                res = await bot.execute_cancellations_parent(to_cancel)
        finally:
            if scope_cancel_wave is None and (
                connector_cancel_barrier or account_close_barrier
            ) and protective_batch is None and (
                ordinary_cancel_wave is None or ordinary_cancel_wave.confirmations
            ):
                # Clean passive cancels need only the fast open-order cohort.
                # That refresh escalates if the cancels are not reflected.
                surfaces = set(OPEN_ORDER_CONFIRMATION_SURFACES)
                if (
                    res is None or (postponed_cancels and len(res) != len(to_cancel))
                    or not configure_creations
                    or account_close_barrier
                    or partial_cancel
                    or any(
                        write_fill_may_spend_loss_headroom(bot, order, resting=True)
                        for order in to_cancel
                    )
                    or bot.state_change_detected_by_symbol
                ):
                    surfaces = set(ACCOUNT_SURFACES)
                _request_authoritative_confirmation(
                    bot,
                    passivbot_cls,
                    surfaces,
                )
            if ordinary_cancel_wave is not None:
                # Later creates use normal connector admission and the scoped
                # cancel-first barrier below, not the cancel-only wave.
                hsl_live.end_ordinary_cancel_wave(bot, ordinary_cancel_wave)
            bot._order_wave_in_progress = None
        if order_wave is not None:
            order_wave["cancel_ms"] = int(max(0, _utc_ms() - cancel_started_ms))
            order_wave["cancel_posted"] = len(res or [])

    if bot.debug_mode:
        if to_cancel:
            logging.info(
                "[order] debug mode would cancel orders | count=%d", len(to_cancel)
            )
    elif to_cancel and not prioritize_panic:
        await execute_cancels()
    if protective_batch is not None:
        unacknowledged_cancels = [
            order for order in to_cancel
            if id(order) not in protective_batch.acknowledged_cancels
        ]
        pending_cancel_scopes = {
            _cancel_first_scope(bot, order) for order in unacknowledged_cancels
        }
        pending_entry_risk_scopes = {
            decision.scope
            for decision in protective_batch.wave.decisions
            if any(
                not _order_is_reduce_only(order)
                and hsl_live.matches(decision.scope, order["symbol"], order["position_side"])
                for order in unacknowledged_cancels
            )
        }

        def waits_for_protective_cancel(order):
            scope = _cancel_first_scope(bot, order)
            return (
                None in pending_cancel_scopes
                or scope is None and bool(pending_cancel_scopes)
                or scope in pending_cancel_scopes
                or any(
                    hsl_live.matches(risk_scope, order["symbol"], order["position_side"])
                    for risk_scope in pending_entry_risk_scopes
                )
            )

        waiting = [order for order in to_create if waits_for_protective_cancel(order)]
        if waiting:
            to_create = _orders_removed_by_identity(to_create, waiting)
            if order_wave is not None:
                order_wave["deferred_create"] += len(waiting)
            passivbot_cls._emit_execution_create_filter_event(
                bot,
                event_type=EventTypes.EXECUTION_CANCEL_FIRST_BARRIER,
                status="deferred",
                reason_code=ReasonCodes.ACCOUNT_CANCEL_FIRST_BARRIER,
                order_count=len(waiting),
                symbols=_symbols_from_orders(waiting),
                wave=order_wave,
            )
    if cancel_first_barrier:
        cancel_scopes = {_cancel_first_scope(bot, order) for order in to_cancel}
        has_unscoped_cancel = None in cancel_scopes
        cancel_scopes.discard(None)

        def must_wait_for_cancel_confirmation(order: dict) -> bool:
            scope = _cancel_first_scope(bot, order)
            return (
                (ordinary_cancel_wave is not None and account_close_barrier)
                or (
                    account_close_barrier
                    and _order_is_reduce_only(order)
                    and realized_close_admission.spends_headroom(bot, order)
                )
                or (
                    (connector_cancel_barrier or scope_cancel_wave is not None)
                    and (has_unscoped_cancel or scope is None or scope in cancel_scopes)
                )
            )

        barrier_deferred = [
            order
            for order in to_create
            if not _is_dedicated_protective_market_panic(
                bot, order, configure_creations=configure_creations
            )
            and must_wait_for_cancel_confirmation(order)
        ]
        bypass_creates = [
            order
            for order in to_create
            if _is_dedicated_protective_market_panic(
                bot, order, configure_creations=configure_creations
            )
            or not must_wait_for_cancel_confirmation(order)
        ]
        _record_fresh_entry_orders(
            bot,
            "record_blocked_orders",
            barrier_deferred,
            "account_cancel_first_barrier",
        )
        if order_wave is not None:
            order_wave["deferred_create"] += len(barrier_deferred)
        if barrier_deferred:
            _observe_close_create_defer(
                bot, barrier_deferred, ReasonCodes.ACCOUNT_CANCEL_FIRST_BARRIER
            )
            logging.debug(
                "[order] cancel-first barrier deferred %d creates until confirmation and replanning",
                len(barrier_deferred),
            )
            passivbot_cls._emit_execution_create_filter_event(
                bot,
                event_type=EventTypes.EXECUTION_CANCEL_FIRST_BARRIER,
                status="deferred",
                reason_code=ReasonCodes.ACCOUNT_CANCEL_FIRST_BARRIER,
                order_count=len(barrier_deferred),
                symbols=_symbols_from_orders(barrier_deferred),
                wave=order_wave,
                data={
                    "cancel_count": len(to_cancel),
                    "cancel_scope_count": len(cancel_scopes),
                    "unscoped_cancel_count": sum(
                        _cancel_first_scope(bot, order) is None for order in to_cancel
                    ),
                    "dedicated_market_panic_bypass_count": sum(
                        _is_dedicated_protective_market_panic(
                            bot, order, configure_creations=configure_creations
                        )
                        for order in to_create
                    ),
                    "unaffected_scope_create_count": sum(
                        not _is_dedicated_protective_market_panic(
                            bot, order, configure_creations=configure_creations
                        )
                        and not must_wait_for_cancel_confirmation(order)
                        for order in to_create
                    ),
                    "required_surfaces": sorted(getattr(bot, "_authoritative_pending_confirmations", {})),
                },
            )
        to_create = bypass_creates
    if bot.debug_mode:
        if to_create:
            _record_fresh_entry_orders(
                bot, "record_blocked_orders", to_create, "debug_mode"
            )
            logging.info(
                "[order] debug mode would create orders | count=%d", len(to_create)
            )
    else:
        blocked = [
            order
            for order in to_create
            if (
                protective_batch is None
                or not protective_batch.contains(order, "create")
            )
            and _ordinary_create_recovery_blocks(bot, order)
        ]
        if blocked:
            to_create = _orders_removed_by_identity(to_create, blocked)
            reason = ReasonCodes.UNRESOLVED_CREATE_ATTEMPT
            _observe_close_create_defer(bot, blocked, reason)
            _record_fresh_entry_orders(bot, "record_blocked_orders", blocked, reason)
            if order_wave is not None:
                order_wave["deferred_create"] += len(blocked)
            passivbot_cls._emit_execution_create_filter_event(
                bot,
                event_type=EventTypes.EXECUTION_CREATE_DEFERRED,
                status="deferred",
                reason_code=reason,
                order_count=len(blocked),
                symbols=_symbols_from_orders(blocked),
                wave=order_wave,
            )

        to_create_mod = []
        recent_execution_deferred: list[tuple[dict, float]] = []
        for order in to_create:
            xf_log = (
                f"{passivbot_cls._log_symbol(order['symbol'])} {order['side']} "
                f"{order['position_side']} {order['qty']} @ {order['price']}"
            )
            if delay_time_ms := bot.order_was_recently_updated(order):
                recent_execution_deferred.append((order, float(delay_time_ms)))
                logging.info(
                    "[order] recent execution found; delaying for up to %.1f secs: %s",
                    delay_time_ms / 1000,
                    xf_log,
                )
            else:
                to_create_mod.append(order)
        if recent_execution_deferred:
            deferred_orders = [order for order, _delay in recent_execution_deferred]
            _observe_close_create_defer(bot, deferred_orders, ReasonCodes.RECENT_EXECUTION)
            _record_fresh_entry_orders(
                bot,
                "record_blocked_orders",
                deferred_orders,
                ReasonCodes.RECENT_EXECUTION,
            )
            passivbot_cls._emit_execution_create_filter_event(
                bot,
                event_type=EventTypes.EXECUTION_CREATE_DEFERRED,
                status="deferred",
                reason_code=ReasonCodes.RECENT_EXECUTION,
                order_count=len(recent_execution_deferred),
                symbols=_symbols_from_orders(deferred_orders),
                wave=order_wave,
                message="create orders deferred because a matching recent execution exists",
                data={
                    "max_delay_ms": int(
                        max(delay for _order, delay in recent_execution_deferred)
                    ),
                    "delays_sample_ms": [
                        int(delay) for _order, delay in recent_execution_deferred[:8]
                    ],
                },
            )
        if order_wave is not None:
            order_wave["deferred_create"] += max(0, len(to_create) - len(to_create_mod))
        if bot.state_change_detected_by_symbol:
            state_filtered_orders = [
                order
                for order in to_create_mod
                if order["symbol"] in bot.state_change_detected_by_symbol
                and not _is_dedicated_protective_market_panic(
                    bot, order, configure_creations=configure_creations
                )
            ]
            if state_filtered_orders:
                logging.info(
                    "[order] state change detected; skipping order creation for %s until next cycle",
                    passivbot_cls._log_symbols(
                        sorted(set(_symbols_from_orders(state_filtered_orders))), limit=12
                    ),
                )
                _observe_close_create_defer(
                    bot, state_filtered_orders, ReasonCodes.STATE_CHANGE_DETECTED
                )
                _record_fresh_entry_orders(
                    bot,
                    "record_blocked_orders",
                    state_filtered_orders,
                    "state_change_detected",
                )
                passivbot_cls._emit_execution_create_filter_event(
                    bot,
                    event_type=EventTypes.EXECUTION_CREATE_SKIPPED,
                    status="skipped",
                    reason_code=ReasonCodes.STATE_CHANGE_DETECTED,
                    order_count=len(state_filtered_orders),
                    symbols=_symbols_from_orders(state_filtered_orders),
                    wave=order_wave,
                    message="create orders skipped until authoritative state settles",
                    data={
                        "blocked_symbols_count": len(
                            bot.state_change_detected_by_symbol
                        )
                    },
                )
            before_state_filter = len(to_create_mod)
            to_create_mod = [
                order
                for order in to_create_mod
                if order["symbol"] not in bot.state_change_detected_by_symbol
                or _is_dedicated_protective_market_panic(
                    bot, order, configure_creations=configure_creations
                )
            ]
            if order_wave is not None:
                order_wave["skipped_create"] += max(
                    0, before_state_filter - len(to_create_mod)
                )
        pending_config_error_budget = False
        config_required_orders = [
            order
            for order in to_create_mod
            if _order_requires_exchange_config_before_create(bot, order)
        ]
        config_eligibility_now_ms = _utc_ms()
        if config_required_orders and configure_creations:
            creation_symbols = sorted(
                {order["symbol"] for order in config_required_orders}
            )
            if _callable_accepts_keyword(
                bot.update_exchange_configs, "eligibility_now_ms"
            ):
                configured_symbols = await bot.update_exchange_configs(
                    creation_symbols,
                    eligibility_now_ms=config_eligibility_now_ms,
                )
            else:
                configured_symbols = await bot.update_exchange_configs(creation_symbols)
            if bot._shutdown_requested():
                bot._order_wave_in_progress = None
                bot._fresh_entry_eligibility_trace = None
                return None
            pending_config = sorted(
                set(creation_symbols) - set(configured_symbols or set())
            )
            if pending_config:
                pending_config_orders = [
                    order
                    for order in config_required_orders
                    if order["symbol"] in pending_config
                ]
                protective_config_bypasses = [
                    order
                    for order in to_create_mod
                    if order["symbol"] in pending_config
                    and not _order_requires_exchange_config_before_create(bot, order)
                ]
                logging.warning(
                    "[config] skipping exposure-increasing order creation for symbols pending "
                    "exchange config: %s | blocked=%d protective_allowed=%d",
                    passivbot_cls._log_symbols(pending_config, limit=12),
                    len(pending_config_orders),
                    len(protective_config_bypasses),
                )
                if pending_config_orders:
                    _observe_close_create_defer(
                        bot, pending_config_orders, ReasonCodes.PENDING_EXCHANGE_CONFIG
                    )
                    _record_fresh_entry_orders(
                        bot,
                        "record_blocked_orders",
                        pending_config_orders,
                        "pending_exchange_config",
                    )
                    passivbot_cls._emit_execution_create_filter_event(
                        bot,
                        event_type=EventTypes.EXECUTION_CREATE_SKIPPED,
                        status="skipped",
                        reason_code=ReasonCodes.PENDING_EXCHANGE_CONFIG,
                        order_count=len(pending_config_orders),
                        symbols=_symbols_from_orders(pending_config_orders),
                        wave=order_wave,
                        level="warning",
                        message="create orders skipped while exchange config update is pending",
                        data={
                            "configured_symbols_count": len(
                                configured_symbols or set()
                            ),
                            "pending_symbols_count": len(pending_config),
                            "protective_allowed_count": len(protective_config_bypasses),
                        },
                    )
                    pending_config_error_budget = (
                        _pending_exchange_config_consumes_error_budget(
                            bot, pending_config_orders
                        )
                    )
                before_config_filter = len(to_create_mod)
                to_create_mod = [
                    order
                    for order in to_create_mod
                    if order["symbol"] not in pending_config
                    or not _order_requires_exchange_config_before_create(bot, order)
                ]
                if order_wave is not None:
                    order_wave["skipped_create"] += max(
                        0, before_config_filter - len(to_create_mod)
                    )
        elif to_create_mod and not configure_creations:
            logging.info(
                "[risk] executing protective order plan without exchange config sync | symbols=%s orders=%d",
                passivbot_cls._log_symbols(
                    sorted({order["symbol"] for order in to_create_mod}), limit=12
                ),
                len(to_create_mod),
            )
        before_market_filter = to_create_mod
        to_create_mod = await passivbot_cls._filter_fresh_market_snapshot_creations(
            bot,
            to_create_mod,
            planning_snapshot=snapshot,
        )
        market_filtered = _orders_removed_by_identity(
            before_market_filter, to_create_mod
        )
        if market_filtered:
            _observe_close_create_defer(
                bot, market_filtered, ReasonCodes.PRE_CREATE_MARKET_SNAPSHOT_UNAVAILABLE
            )
        if order_wave is not None:
            order_wave["skipped_create"] += len(market_filtered)
        to_create_mod = _filter_connector_deferred_creations(
            bot, passivbot_cls, to_create_mod, order_wave
        )
        before_churn_admission = list(to_create_mod)
        to_create_mod = _apply_order_churn_admission(
            bot,
            to_create_mod,
            planning_snapshot=snapshot,
            planned_creations=planned_creations,
        )
        if order_wave is not None:
            order_wave["deferred_create"] += max(
                0,
                len(before_churn_admission) - len(to_create_mod),
            )
        to_create_mod, exact_balance_deferred = (
            hsl_live.filter_stale_exact_raw_balance_creates(bot, to_create_mod)
        )
        if exact_balance_deferred:
            _observe_close_create_defer(
                bot, exact_balance_deferred, "raw_balance_changed"
            )
            if order_wave is not None:
                order_wave["deferred_create"] += len(exact_balance_deferred)
        before_capacity = to_create_mod
        if market_panics:
            to_create_mod.sort(key=lambda order: not bot._is_market_execution_order(order))
        to_create_mod = realized_close_admission.prioritize(bot, to_create_mod)
        scope_create_wave = (
            hsl_live.bind_ordinary_scope_wave(bot, "create", to_create_mod, snapshot)
            if may_batch_ordinary and not to_cancel and not postponed_cancels
            else None
        )
        to_create_mod = _apply_creation_batch_capacity(
            bot,
            to_create_mod,
            wave=order_wave,
            planning_snapshot=snapshot,
            planned_creations=planned_creations,
            scope_wave=scope_create_wave,
        )
        capacity_deferred = _orders_removed_by_identity(before_capacity, to_create_mod)
        if capacity_deferred:
            _observe_close_create_defer(
                bot, capacity_deferred, ReasonCodes.BATCH_CAPACITY
            )
        if order_wave is not None:
            order_wave["deferred_create"] += len(capacity_deferred)
        current_generation = int(
            getattr(bot, "_account_invalidation_generation", 0) or 0
        )
        if to_create_mod and current_generation != planned_generation:
            # Configuration and quote reads above can yield to private fill updates.
            # Their account-wide invalidation supersedes every ordinary planned create.
            blocked = [
                order
                for order in to_create_mod
                if not _is_dedicated_protective_market_panic(
                    bot, order, configure_creations=configure_creations
                )
            ]
            blocked_ids = {id(order) for order in blocked}
            to_create_mod = [
                order for order in to_create_mod if id(order) not in blocked_ids
            ]
            if blocked:
                _observe_close_create_defer(bot, blocked, ReasonCodes.STATE_CHANGE_DETECTED)
                if order_wave is not None:
                    order_wave["skipped_create"] += len(blocked)
                _record_fresh_entry_orders(
                    bot, "record_blocked_orders", blocked, "state_change_detected"
                )
                passivbot_cls._emit_execution_create_filter_event(
                    bot,
                    event_type=EventTypes.EXECUTION_CREATE_SKIPPED,
                    status="skipped",
                    reason_code=ReasonCodes.STATE_CHANGE_DETECTED,
                    order_count=len(blocked),
                    symbols=_symbols_from_orders(blocked),
                    wave=order_wave,
                    message="create orders skipped because account state changed after planning",
                    data={
                        "blocked_symbols_count": len(set(_symbols_from_orders(blocked)))
                    },
                )
                logging.info(
                    "[order] account state changed after planning; skipped %d creates until refresh and replanning",
                    len(blocked),
                )
        with hsl_live.priority_confirmation_scope(bot, postponed_cancels, to_create_mod):
            release_cancels = not to_create_mod
            if to_create_mod:
                for order in to_create_mod:
                    order["_planned_account_invalidation_generation"] = planned_generation
                    order["_dedicated_protective_market_panic"] = (
                        _is_dedicated_protective_market_panic(
                            bot, order, configure_creations=configure_creations
                        )
                    )
                res = None
                try:
                    create_started_ms = _utc_ms()
                    bot._order_wave_in_progress = order_wave
                    create_wave = None
                    try:
                        if may_create_wave and len(to_create_mod) >= 2:
                            create_wave = hsl_live.bind_ordinary_create_wave(
                                bot, to_create_mod, snapshot
                            )
                            if create_wave is not None:
                                bot._hsl_live._ordinary_create_wave = create_wave
                        with hsl_live.ordinary_scope_dispatch(bot, scope_create_wave):
                            res = await bot.execute_orders_parent(to_create_mod)
                        release_cancels = isinstance(res, _AllCreatesDeferredOrRejected)
                    finally:
                        try:
                            if create_wave is not None:
                                bot._hsl_live._ordinary_create_wave = None
                                create_wave.confirm(bot)
                        finally:
                            bot._order_wave_in_progress = None
                    if order_wave is not None:
                        order_wave["create_ms"] = int(max(0, _utc_ms() - create_started_ms))
                        order_wave["create_posted"] = len(res or [])
                except (RestartBotException, FatalBotException):
                    raise
                except Exception as exc:
                    if not _live_event_console_available(bot, passivbot_cls):
                        logging.error(
                            "[order] create batch raised before completion | count=%d error_type=%s",
                            len(to_create_mod),
                            bounded_exception_type(exc),
                        )
                    await bot.restart_bot_on_too_many_errors()
                if postponed_cancels and not release_cancels and not res:
                    _request_authoritative_confirmation(
                        bot, passivbot_cls, {"open_orders", "positions", "fills", "balance"}
                    )
            if pending_config_error_budget:
                await bot.restart_bot_on_too_many_errors()
            if (
                postponed_cancels and release_cancels
                and planned_generation == int(getattr(bot, "_account_invalidation_generation", 0) or 0)
                and not bot.state_change_detected_by_symbol
                and not passivbot_cls._shutdown_requested(bot)
            ):
                to_cancel = postponed_cancels
                await execute_cancels()
        if prioritize_panic:
            await execute_cancels()
    _emit_fresh_entry_eligibility(bot, passivbot_cls, order_wave)
    if to_cancel or to_create:
        bot.execution_scheduled = True
    if not passivbot_cls._shutdown_requested(bot):
        schedule_forager_refresh = getattr(
            bot, "_schedule_forager_candidate_candle_refresh", None
        )
        if callable(schedule_forager_refresh):
            schedule_forager_refresh()
    if protective_batch is not None:
        bot._order_wave_in_progress = order_wave
        try:
            protective_batch.confirm(bot)
        finally:
            bot._order_wave_in_progress = None
    passivbot_cls._track_order_wave_confirmation(bot, order_wave)
    passivbot_cls._log_order_wave_summary(bot, order_wave)
    if bot.debug_mode:
        return to_cancel, to_create


def record_create_connector_admission(bot, order: dict) -> None:
    """Publish ownership only after the final guarded transport admission."""
    assert_creatable(order)
    if position_fill_sync.defer_submission(
        lambda: record_create_connector_admission(bot, order)
    ):
        return
    passivbot_cls = _pb_attr("Passivbot")
    context = getattr(bot, "_execution_connector_call_context", None) or {}
    wave = context.get("wave")
    index = next(
        (
            idx
            for idx, candidate in enumerate(context.get("orders", []))
            if candidate is order
        ),
        None,
    )
    guard = getattr(bot, "_create_failure_guard", None)
    if guard is not None:
        guard.submitted(order)
    realized_close_admission.submitted(bot, order)
    passivbot_cls._record_emitted_order_custom_id(bot, order, status="submitted")
    # A private WS echo can arrive before the create reply; see connector_write.
    reconciler.register_inflight_create(bot, order)
    passivbot_cls._record_order_churn_allowance_attempts(bot, 1, action_kind="create")
    passivbot_cls._emit_execution_order_event(
        bot,
        event_type=EventTypes.EXECUTION_CREATE_SENT,
        order=order,
        action="create",
        status="started",
        reason_code=ReasonCodes.SUBMITTED_TO_EXCHANGE,
        index=index,
        wave=wave,
    )
    if getattr(bot, "_console_close_replacements", None):
        run_diagnostic_step(
            "observe close replacement create send",
            lambda: close_replacement_diagnostics.observe_create_sent(
                bot, wave, order, _utc_ms(), action_index=index
            ),
        )
    _record_fresh_entry_orders(bot, "record_eligible_orders", [order])


def record_cancel_connector_admission(bot, order: dict) -> None:
    """Cancellation provenance starts only after final transport admission."""
    if position_fill_sync.defer_submission(
        lambda: record_cancel_connector_admission(bot, order)
    ):
        return
    passivbot_cls = _pb_attr("Passivbot")
    context = getattr(bot, "_execution_connector_call_context", None) or {}
    index = next(
        (
            idx
            for idx, candidate in enumerate(context.get("orders", []))
            if candidate is order
        ),
        None,
    )
    wave = context.get("wave")
    if wave is not None:
        wave["cancel_sent"] = wave.get("cancel_sent", 0) + 1
    bot.add_to_recent_order_cancellations(order)
    bot.log_order_action(
        order,
        "cancelling order",
        context=order.get("_context", "plan_sync"),
        level=logging.DEBUG,
        delta=order.get("_delta"),
    )
    bot._log_order_action_summary({order["symbol"]: [order]}, "cancel")
    passivbot_cls._emit_execution_order_event(
        bot,
        event_type=EventTypes.EXECUTION_CANCEL_SENT,
        order=order,
        action="cancel",
        status="started",
        reason_code=ReasonCodes.SUBMITTED_TO_EXCHANGE,
        index=index,
        wave=context.get("wave"),
    )


async def _execute_ordinary_creates_serially(bot, orders, wave):
    results = []
    for index, order in enumerate(orders):
        try:
            result = await bot.execute_order(order)
        except (RestartBotException, FatalBotException):
            raise
        except Exception as exc:
            result = exc
            await bot._handle_order_write_failures([("create", order, exc)])
        results.append(result)
        if len(wave.submitted) == index + 1 and bot.did_create_order(result):
            wave.acknowledged_ids.add(result["id"])
        else:
            results.extend(
                DeferredOrderCreation(ReasonCodes.ORDINARY_CREATE_WAVE_STOPPED)
                for _ in orders[index + 1 :]
            )
            break
    return results


async def _execute_scope_wave_serially(bot, orders, wave):
    """Keep the connector's singleton handling and stop before sending a sibling."""
    create = wave.action == "create"
    submit = bot.execute_orders if create else bot.execute_cancellations

    def deferred():
        return (
            DeferredOrderCreation(ReasonCodes.ORDINARY_CREATE_WAVE_STOPPED)
            if create else DeferredOrderCancellation(ReasonCodes.ORDINARY_CANCEL_WAVE_STOPPED)
        )

    results = []
    for index, order in enumerate(orders):
        try:
            response = await submit([order])
            result = response[0] if len(response) == 1 else (
                None if create else _UnconfirmedCancelResponse(len(response))
            )
        except BaseException:
            if wave.submitted_order(order):
                wave.confirmations.update(ACCOUNT_SURFACES)
            raise
        if isinstance(result, list) and len(result) == 1:
            result = result[0]
        proceed = wave.acknowledge(bot, order, result)
        # An accepted create keeps its exchange reply even when the wave stops.
        if not proceed and not wave.accepted_submission(order) and not isinstance(
            result, (DeferredOrderCreation, DeferredOrderCancellation)
        ):
            reports_success = (
                bot.did_create_order(result) if create else bot.did_cancel_order(result, order)
            )
            if not wave.submitted_order(order):
                if reports_success:
                    # The connector bypassed its write guard. Assume the
                    # request may exist and discard the rest of the wave.
                    wave.confirmations.update(ACCOUNT_SURFACES)
                else:
                    result = deferred()
            if create and not isinstance(result, (Exception, DeferredOrderCreation)):
                if not definitive_create_rejection(bot, result, order=order):
                    # Preserve the submitted identity. An apparent success
                    # can still describe a different order.
                    result = RuntimeError(UNIDENTIFIED_CREATE_REPLY)
            elif not create and reports_success:
                result = _UnconfirmedCancelResponse()
        results.append(result)
        if not proceed:
            results.extend(deferred() for _ in orders[index + 1 :])
            break
    return results


class _AllCreatesDeferredOrRejected(list):
    """Empty acknowledged list with definitive non-submission or rejection for every order."""


async def execute_orders_parent(bot, orders: list[dict]) -> list[dict]:
    """Submit a batch of orders after throttling and bookkeeping."""
    try:
        return await _execute_orders_parent(bot, orders)
    finally:
        # Acknowledged creates were recorded as recent executions above, or
        # their batch outcome was ambiguous and requires full confirmation.
        reconciler.discard_acknowledged_inflight_creates(bot)


async def _execute_orders_parent(bot, orders: list[dict]) -> list[dict]:
    passivbot_cls = _pb_attr("Passivbot")
    create_wave = hsl_live.active_ordinary_create_wave(bot)
    scope_wave = hsl_live.active_ordinary_scope_wave(bot)
    if create_wave is not None:
        selected = [member.order for member in create_wave.members]
        capacity_deferred = _orders_removed_by_identity(orders, selected)
        if capacity_deferred:
            _record_fresh_entry_orders(
                bot, "record_blocked_orders", capacity_deferred, "batch_capacity"
            )
            order_wave = getattr(bot, "_order_wave_in_progress", None)
            if order_wave is not None:
                order_wave["deferred_create"] += len(capacity_deferred)
            passivbot_cls._emit_execution_create_filter_event(
                bot,
                event_type=EventTypes.EXECUTION_CREATE_DEFERRED,
                status="deferred",
                reason_code=ReasonCodes.BATCH_CAPACITY,
                order_count=len(capacity_deferred),
                symbols=_symbols_from_orders(capacity_deferred),
                wave=order_wave,
                data={"max_n_creations_per_batch": len(selected)},
            )
        orders = selected
    for order in orders:
        assert_creatable(order)
    requested_orders = list(orders)
    orders = [order for order in orders if position_fill_sync.permits(bot, order, "create")]
    settling_orders = _orders_removed_by_identity(requested_orders, orders)
    _observe_close_create_defer(bot, settling_orders, "position_fill_settling")
    _record_fresh_entry_orders(
        bot,
        "record_blocked_orders",
        settling_orders,
        "position_fill_settling",
    )
    if not orders:
        return _AllCreatesDeferredOrRejected()
    wave = getattr(bot, "_order_wave_in_progress", None)
    orders = _filter_connector_deferred_creations(bot, passivbot_cls, orders, wave)
    if not orders:
        _emit_fresh_entry_eligibility(bot, passivbot_cls, wave)
        return _AllCreatesDeferredOrRejected()
    requested_orders = orders
    orders = orders[: int(bot.live_value("max_n_creations_per_batch"))]
    _record_fresh_entry_orders(
        bot,
        "record_blocked_orders",
        _orders_removed_by_identity(requested_orders, orders),
        "batch_capacity",
    )
    if getattr(bot, "_console_close_replacements", None):
        run_diagnostic_step(
            "observe close replacement create admission",
            lambda: close_replacement_diagnostics.observe_admission(bot, orders, _utc_ms()),
        )
    grouped_orders: dict[str, list[dict]] = defaultdict(list)
    emitted_ts = (
        int(bot.get_exchange_time()) if hasattr(bot, "get_exchange_time") else _utc_ms()
    )
    for order in orders:
        bot.log_order_action(
            order,
            "selecting create",
            context=order.get("_context", "plan_sync"),
            level=logging.DEBUG,
            delta=order.get("_delta"),
        )
    connector_call_context = {
        "action": "create",
        "orders": orders,
        "wave": wave,
    }
    bot._execution_connector_call_context = connector_call_context
    try:
        if create_wave is not None:
            res = await _execute_ordinary_creates_serially(bot, orders, create_wave)
        elif scope_wave is not None:
            res = await _execute_scope_wave_serially(bot, orders, scope_wave)
        else:
            res = await bot.execute_orders(orders)
        guard = getattr(bot, "_create_failure_guard", None)
        if guard is not None:
            guard.check(bot)
    except (RestartBotException, FatalBotException):
        # Batch results were not classified; do not publish a partial cycle trace.
        bot._fresh_entry_eligibility_trace = None
        raise
    except Exception as exc:
        for idx, order in enumerate(orders):
            guarded_wave = create_wave or scope_wave
            if guarded_wave is not None and not any(
                order is submitted for submitted in guarded_wave.submitted
            ):
                continue
            passivbot_cls._emit_execution_order_event(
                bot,
                event_type=EventTypes.EXECUTION_AMBIGUOUS,
                order=order,
                action="create",
                status="degraded",
                reason_code=ReasonCodes.EXCHANGE_EXCEPTION,
                level="warning",
                index=idx,
                wave=wave,
                error=exc,
            )
            _remember_ambiguous_create(
                bot,
                passivbot_cls,
                order,
                emitted_ts,
                status="create_error_ambiguous",
                reason=ReasonCodes.EXCHANGE_EXCEPTION,
                error=exc,
            )
        _emit_fresh_entry_eligibility(bot, passivbot_cls, wave)
        raise
    finally:
        if (
            getattr(bot, "_execution_connector_call_context", None)
            is connector_call_context
        ):
            bot._execution_connector_call_context = None
    if not res:
        for idx, order in enumerate(orders):
            passivbot_cls._emit_execution_order_event(
                bot,
                event_type=EventTypes.EXECUTION_AMBIGUOUS,
                order=order,
                action="create",
                status="degraded",
                reason_code="empty_response",
                level="warning",
                index=idx,
                wave=wave,
                extra={"response_count": 0, "request_count": len(orders)},
            )
            _remember_ambiguous_create(
                bot,
                passivbot_cls,
                order,
                emitted_ts,
                status="create_response_missing",
                reason="empty_response",
            )
        _emit_fresh_entry_eligibility(bot, passivbot_cls, wave)
        return []
    if len(orders) != len(res):
        for idx, order in enumerate(orders):
            passivbot_cls._emit_execution_order_event(
                bot,
                event_type=EventTypes.EXECUTION_AMBIGUOUS,
                order=order,
                action="create",
                status="degraded",
                reason_code=ReasonCodes.LENGTH_MISMATCH,
                level="warning",
                index=idx,
                wave=wave,
                extra={"response_count": len(res), "request_count": len(orders)},
            )
            _remember_ambiguous_create(
                bot,
                passivbot_cls,
                order,
                emitted_ts,
                status="create_response_partial",
                reason=ReasonCodes.LENGTH_MISMATCH,
            )
        if not _live_event_console_available(bot, passivbot_cls):
            logging.warning(
                "[order] create response count mismatch | requested=%d returned=%d",
                len(orders),
                len(res),
            )
        _emit_fresh_entry_eligibility(bot, passivbot_cls, wave)
        return []
    all_definitive = True
    to_return = []
    for idx, (ex, order) in enumerate(zip(res, orders)):
        if isinstance(ex, DeferredOrderCreation):
            _record_create_submission_skip(bot, passivbot_cls, order, ex, wave)
            continue
        grouped_orders[order["symbol"]].append(order)
        if not bot.did_create_order(ex):
            definitive = definitive_create_rejection(bot, ex, order=order)
            extra = None
            if isinstance(ex, Exception) and not definitive:
                reason_code = "result_exception"
                passivbot_cls._emit_execution_order_event(
                    bot,
                    event_type=EventTypes.EXECUTION_AMBIGUOUS,
                    order=order,
                    action="create",
                    status="degraded",
                    reason_code=reason_code,
                    level="warning",
                    index=idx,
                    wave=wave,
                    result=ex,
                )
                _remember_ambiguous_create(
                    bot,
                    passivbot_cls,
                    order,
                    emitted_ts=emitted_ts,
                    status="create_error_ambiguous",
                    reason=reason_code,
                    error=ex,
                )
            else:
                reason_code = "terminal_rejection" if definitive else _create_rejection_reason(ex)
                event_type = (
                    EventTypes.EXECUTION_CREATE_REJECTED
                    if reason_code == "terminal_rejection"
                    else EventTypes.EXECUTION_CREATE_FAILED
                )
                if (
                    isinstance(ex, dict)
                    and event_type == EventTypes.EXECUTION_CREATE_REJECTED
                ):
                    # This private field is set by the connector when it starts a retry window.
                    retry_delay_seconds = ex.get("_retry_delay_seconds")
                    if (
                        type(retry_delay_seconds) in (int, float)
                        and 0 < retry_delay_seconds <= sys.float_info.max
                    ):
                        extra = {"retry_delay_seconds": retry_delay_seconds}
                passivbot_cls._emit_execution_order_event(
                    bot,
                    event_type=event_type,
                    order=order,
                    action="create",
                    status="failed",
                    reason_code=reason_code,
                    level="warning",
                    index=idx,
                    wave=wave,
                    result=ex if isinstance(ex, dict) else None,
                    extra=extra,
                )
            all_definitive &= definitive
            if not _live_event_console_available(bot, passivbot_cls):
                logging.warning(
                    "[order] create not acknowledged | symbol=%s type=%s reason=%s error_type=%s%s",
                    passivbot_cls._log_symbol(order.get("symbol")),
                    bot._resolve_pb_order_type(order),
                    reason_code,
                    bounded_exception_type(ex) if isinstance(ex, BaseException) else "",
                    f" retry_delay={extra['retry_delay_seconds']:g}s" if extra else "",
                )
            continue
        normalized_fields: dict[str, list[str]] = {}
        for key in order:
            if key not in ex:
                normalized_fields.setdefault("missing", []).append(str(key))
                ex[key] = order[key]
            elif ex[key] is None:
                normalized_fields.setdefault("is_none", []).append(str(key))
                ex[key] = order[key]
        if normalized_fields and bot.debug_mode:
            logging.debug(
                "[order] normalized create response fields | missing_keys=%s none_keys=%s",
                sorted(normalized_fields.get("missing", []))[:12],
                sorted(normalized_fields.get("is_none", []))[:12],
            )
        passivbot_cls._record_emitted_order_custom_id(bot, ex, emitted_ts=emitted_ts)
        bot.add_to_recent_order_executions(ex)
        reconciler.discard_inflight_create(bot, order)
        passivbot_cls._emit_execution_order_event(
            bot,
            event_type=EventTypes.EXECUTION_CREATE_SUCCEEDED,
            order=order,
            action="create",
            status="succeeded",
            reason_code=ReasonCodes.EXCHANGE_ACKNOWLEDGED,
            index=idx,
            wave=wave,
            result=ex,
        )
        to_return.append(ex)
    if to_return:
        for elm in to_return:
            bot.add_new_order(elm, source="POST")
            bot._monitor_record_event(
                "order.opened",
                ("order", "open"),
                bot._monitor_order_payload(elm, source="POST"),
                symbol=elm.get("symbol"),
                pside=elm.get("position_side"),
            )
        bot._health_orders_placed += len(to_return)
        _request_authoritative_confirmation(bot, passivbot_cls, {"open_orders"})
    if grouped_orders:
        def report_candidates():
            for group in grouped_orders.values():
                for order in group:
                    if bot._is_market_execution_order(order):
                        bot._log_market_execution_notice(order, context=order.get("_context", "plan_sync"))
            bot._log_order_action_summary(grouped_orders, "create candidate")

        run_diagnostic_step("report submitted create candidates", report_candidates)
    _emit_fresh_entry_eligibility(bot, passivbot_cls, wave)
    return _AllCreatesDeferredOrRejected() if all_definitive and not to_return else to_return


async def _execute_ordinary_cancels_serially(bot, orders, wave):
    results = []
    for index, order in enumerate(orders):
        wave.continuing = index > 0
        response = await bot.execute_cancellations([order])
        result = (
            response[0] if len(response) == 1 else _UnconfirmedCancelResponse(len(response))
        )
        acknowledged = bot.did_cancel_order(result, order)
        if acknowledged and (
            not bot.cca.ordinary_cancel_acknowledged(order, result)
            or bot._cancel_result_requires_full_authoritative_confirmation(result)
            or write_reply_reports_fill_or_conflict(result)
        ):
            result = _UnconfirmedCancelResponse()
            if wave.submitted:
                wave.confirmations.update(ACCOUNT_SURFACES)
        results.append(result)
        if not acknowledged or isinstance(result, _UnconfirmedCancelResponse):
            results.extend(
                DeferredOrderCancellation(ReasonCodes.ORDINARY_CANCEL_WAVE_STOPPED)
                for _ in orders[index + 1 :]
            )
            break
    return results


async def execute_cancellations_parent(bot, orders: list[dict]) -> list[dict]:
    """Select independent scopes and capacity in plan order."""
    passivbot_cls = _pb_attr("Passivbot")
    max_cancellations = int(bot.live_value("max_n_cancellations_per_batch"))
    orders = [order for order in orders if position_fill_sync.permits(bot, order, "cancel")]
    if not orders:
        return []
    protective_batch = hsl_live.active_protective_batch(bot)
    scope_wave = hsl_live.active_ordinary_scope_wave(bot)
    if protective_batch is not None:
        orders.sort(key=_order_is_reduce_only)
    requested_orders = list(orders)
    if scope_wave is not None:
        orders = scope_wave.independent_orders(orders)
    orders = orders[:max_cancellations]
    if len(orders) < len(requested_orders):
        deferred = _orders_removed_by_identity(requested_orders, orders)
        emitter = getattr(bot, "_emit_execution_cancel_filter_event", None)
        if callable(emitter):
            try:
                emitter(
                    event_type=EventTypes.EXECUTION_CANCEL_DEFERRED,
                    status="deferred",
                    reason_code=ReasonCodes.CANCEL_BATCH_CAPACITY,
                    order_count=len(deferred),
                    symbols=_symbols_from_orders(deferred),
                    wave=getattr(bot, "_order_wave_in_progress", None),
                    data={
                        "requested_count": len(requested_orders),
                        "selected_count": len(orders),
                        "submitted_count": len(orders),  # v9.0.0 name for the selection count
                        "max_n_cancellations_per_batch": max_cancellations,
                    },
                )
            except Exception as exc:
                logging.debug(
                    "[event] cancellation-capacity emitter failed | error_type=%s",
                    bounded_exception_type(exc),
                )
    wave = getattr(bot, "_order_wave_in_progress", None)
    if wave is not None:
        wave["cancel_selected"] = len(orders)
    connector_call_context = {
        "action": "cancel",
        "orders": orders,
        "wave": wave,
    }
    bot._execution_connector_call_context = connector_call_context
    try:
        ordinary_cancel_wave = hsl_live.active_ordinary_cancel_wave(bot)
        if ordinary_cancel_wave is not None:
            res = await _execute_ordinary_cancels_serially(
                bot, orders, ordinary_cancel_wave
            )
        elif scope_wave is not None:
            res = await _execute_scope_wave_serially(bot, orders, scope_wave)
        else:
            res = await bot.execute_cancellations(orders)
    except (RestartBotException, FatalBotException):
        raise
    except Exception as exc:
        for idx, order in enumerate(orders):
            passivbot_cls._emit_execution_order_event(
                bot,
                event_type=EventTypes.EXECUTION_CANCEL_FAILED,
                order=order,
                action="cancel",
                status="failed",
                reason_code=ReasonCodes.EXCHANGE_EXCEPTION,
                level="warning",
                index=idx,
                wave=wave,
                error=exc,
            )
        raise
    finally:
        if (
            getattr(bot, "_execution_connector_call_context", None)
            is connector_call_context
        ):
            bot._execution_connector_call_context = None
    to_return = []
    if len(orders) != len(res):
        bot.execution_scheduled = True
        for idx, order in enumerate(orders):
            passivbot_cls._emit_execution_order_event(
                bot,
                event_type=EventTypes.EXECUTION_AMBIGUOUS,
                order=order,
                action="cancel",
                status="degraded",
                reason_code=ReasonCodes.LENGTH_MISMATCH,
                level="warning",
                index=idx,
                wave=wave,
                extra={"response_count": len(res), "request_count": len(orders)},
            )
            bot.state_change_detected_by_symbol.add(order["symbol"])
        if not _live_event_console_available(bot, passivbot_cls):
            logging.warning(
                "[order] cancel response count mismatch | requested=%d returned=%d",
                len(orders),
                len(res),
            )
        return []
    for idx, (ex, order) in enumerate(zip(res, orders)):
        if isinstance(ex, DeferredOrderCancellation):
            if wave is not None:
                counts = wave.setdefault("cancel_deferrals", {})
                counts[ex.reason_code] = counts.get(ex.reason_code, 0) + 1
            continue
        if isinstance(ex, _UnconfirmedCancelResponse):
            bot.execution_scheduled = True
            bot.state_change_detected_by_symbol.add(order["symbol"])
            mismatch = ex.response_count is not None
            passivbot_cls._emit_execution_order_event(
                bot,
                event_type=(
                    EventTypes.EXECUTION_AMBIGUOUS
                    if mismatch
                    else EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL
                ),
                action="cancel",
                order=order,
                status="degraded",
                reason_code=(
                    ReasonCodes.LENGTH_MISMATCH
                    if mismatch
                    else "requires_full_authoritative_confirmation"
                ),
                level="warning",
                index=idx,
                wave=wave,
                extra=(
                    {"response_count": ex.response_count, "request_count": 1}
                    if mismatch
                    else None
                ),
            )
            continue
        if not bot.did_cancel_order(ex, order):
            bot.state_change_detected_by_symbol.add(order["symbol"])
            passivbot_cls._emit_execution_order_event(
                bot,
                event_type=EventTypes.EXECUTION_CANCEL_FAILED,
                order=order,
                action="cancel",
                status="failed",
                reason_code="cancel_not_acknowledged",
                level="warning",
                index=idx,
                wave=wave,
                result=ex if isinstance(ex, dict) else None,
                error=ex if isinstance(ex, BaseException) else None,
            )
            if not _live_event_console_available(bot, passivbot_cls):
                logging.warning(
                    "[order] cancel not acknowledged | symbol=%s type=%s error_type=%s",
                    passivbot_cls._log_symbol(order.get("symbol")),
                    bot._resolve_pb_order_type(order),
                    bounded_exception_type(ex) if isinstance(ex, BaseException) else "",
                )
            continue
        ambiguous_terminal_state = (
            bot._cancel_result_requires_full_authoritative_confirmation(ex)
        )
        if ambiguous_terminal_state:
            bot.state_change_detected_by_symbol.add(order["symbol"])
        raw_cancel_response = dict(ex)
        normalized_fields: dict[str, list[str]] = {}
        for key in order:
            if key not in ex:
                normalized_fields.setdefault("missing", []).append(str(key))
                ex[key] = order[key]
            elif ex[key] is None:
                normalized_fields.setdefault("is_none", []).append(str(key))
                ex[key] = order[key]
        if normalized_fields and bot.debug_mode:
            logging.debug(
                "[order] normalized cancel response fields | missing_keys=%s none_keys=%s",
                sorted(normalized_fields.get("missing", []))[:12],
                sorted(normalized_fields.get("is_none", []))[:12],
            )
        if ambiguous_terminal_state:
            passivbot_cls._emit_execution_order_event(
                bot,
                event_type=EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL,
                order=order,
                action="cancel",
                status="degraded",
                reason_code="requires_full_authoritative_confirmation",
                level="warning",
                index=idx,
                wave=wave,
                result=ex,
            )
        else:
            realized_close_admission.cancel_result(
                bot, order, response=raw_cancel_response
            )
            if wave and wave.get("close_replacement_candidates"):
                run_diagnostic_step(
                    "observe close replacement cancel acknowledgment",
                    lambda: close_replacement_diagnostics.observe_cancel_ack(
                        bot, wave, order, _utc_ms()
                    ),
                )
            passivbot_cls._emit_execution_order_event(
                bot,
                event_type=EventTypes.EXECUTION_CANCEL_SUCCEEDED,
                order=order,
                action="cancel",
                status="succeeded",
                reason_code=ReasonCodes.EXCHANGE_ACKNOWLEDGED,
                index=idx,
                wave=wave,
                result=ex,
            )
        to_return.append(ex)
    if to_return:
        for elm in to_return:
            bot.remove_order(elm, source="POST")
            bot._monitor_record_event(
                "order.canceled",
                ("order", "cancel"),
                bot._monitor_order_payload(elm, source="POST"),
                symbol=elm.get("symbol"),
                pside=elm.get("position_side"),
            )
        bot._health_orders_cancelled += len(to_return)
        confirmation_surfaces = (
            set(ACCOUNT_SURFACES) if any(o.get("_working_partial") for o in orders)
            else {"open_orders"}
        )
        ambiguous_symbols = sorted(
            {
                elm.get("symbol")
                for elm in to_return
                if bot._cancel_result_requires_full_authoritative_confirmation(elm)
                and elm.get("symbol")
            }
        )
        if ambiguous_symbols:
            confirmation_surfaces = _authoritative_full_confirmation_surfaces(
                bot, passivbot_cls
            )
            if not (
                _live_event_console_available(bot, passivbot_cls)
                and getattr(
                    getattr(bot, "_live_event_pipeline", None), "console_sink", None
                )
                is not None
            ):
                logging.info(
                    "[order] ambiguous cancel terminal state; forcing full account confirmation "
                    "before next cycle | symbols=%s",
                    passivbot_cls._log_symbols(ambiguous_symbols, limit=12),
                )
        _request_authoritative_confirmation(bot, passivbot_cls, confirmation_surfaces)
    return to_return
