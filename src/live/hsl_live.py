"""HSL live orchestration.

Nothing in this module persists a permission: a wave carries an immutable observation and
must be admitted again from current facts immediately before a connector write.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
import json
import logging
from math import isfinite
from random import uniform
import re
from time import monotonic
from typing import TYPE_CHECKING
import weakref
from uuid import uuid4

from ccxt.base.errors import (
    ArgumentsRequired,
    AuthenticationError,
    BadRequest,
    DDoSProtection,
    ExchangeClosedByUser,
    ExchangeError,
    InsufficientFunds,
    InvalidAddress,
    InvalidNonce,
    InvalidOrder,
    InvalidProxySettings,
    NetworkError,
    NotSupported,
    OnMaintenance,
    OperationRejected,
    RateLimitExceeded,
)

from live import hsl_runtime as runtime
from live import entry_confirmation, position_fill_sync, realized_close_admission, reconciler
from live.console_health import observe_ordinary_acceptance, observe_ordinary_outer_cycle
from live.diagnostic_safety import log_process_recovery
from live.events import run_diagnostic_step
from live.freshness import ACCOUNT_SURFACES, unmet_confirmations
from live.market_snapshot import MarketSnapshotUnavailable
from live.ordinary_diagnostics import describe_ordinary_admission
from live.position_fill_sync import deny_write, observe_admission

if TYPE_CHECKING:
    from live.bitunix_create_wave import OrdinaryCloseWaveMember
    from live.planning_snapshot import PlanningSnapshot


ORDINARY_DEFERRAL_LIMIT = 3
ORDINARY_DEFERRAL_SECONDS = 30
_ORDINARY_RECOVERY_WAIT_SECONDS = 1.0
_ORDINARY_EXPIRY_ALARM_SECONDS = 300
_PERIODIC_HISTORY_INTERVAL_SECONDS = 5.0
_IDLE_PERIODIC_HISTORY_INTERVAL_SECONDS = 60.0
# Multi-currency/unified accounts can jitter by ~0.01%-0.05% between reads from
# collateral mark-to-market rounding with no fills or transfers. Tolerate small
# sub-threshold raw-balance jitter on ordinary plans while snapped balance,
# positions, open orders, and low-balance threshold state remain unchanged.
ORDINARY_RAW_BALANCE_TOLERANCE_FRACTION = 0.001
_CHURN_REASONS = frozenset(
    {
        "account_facts_changed",
        "account_facts_changed_during_preparation",
        "account_cohort_changed_during_protection",
        "account_cohort_changed_during_consumption",
        "raw_balance_changed",
        "required_fill_facts_changed",
        "hsl_fill_receipt_replaced",
        "hsl_candle_receipt_replaced",
    }
)
# Pre-plan input retries. No exchange or order state has diverged, so they must
# not wipe order-replacement churn history.
_CHURN_PRESERVING_DEFERRALS = frozenset(
    {
        "prepared_market_inputs_unavailable",
        "prepared_strategy_inputs_expired",
        "prepared_strategy_inputs_unavailable",
        "current_account_inputs_unavailable",
        "current_account_refresh_unavailable",
        "account_refresh_in_progress",
        "shutdown",
    }
)
_EXCHANGE_BACKPRESSURE_ERRORS = (DDoSProtection, OnMaintenance, RateLimitExceeded)
_TRANSIENT_EXCHANGE_ERROR_MAX_RETRIES = 5
_NON_TRANSIENT_EXCHANGE_ERRORS = (
    ArgumentsRequired,
    AuthenticationError,
    BadRequest,
    ExchangeClosedByUser,
    InsufficientFunds,
    InvalidAddress,
    InvalidOrder,
    InvalidProxySettings,
    NotSupported,
    OperationRejected,
)
_TRANSIENT_EXCHANGE_READ_MARKERS = (
    "internal server error",
    "service unavailable",
    "temporarily unavailable",
    "system busy",
    "server busy",
    "system error",
    "server error",
    "bad gateway",
    "gateway timeout",
    "too many requests",
    "request timeout",
    "timed out",
    "try again later",
    "please try again",
    "overloaded",
    "under maintenance",
    "system upgrade",
)
_TRANSIENT_EXCHANGE_READ_HTTP_RE = re.compile(
    r"(?:\bhttp\s*50[0234]\b|\bstatus(?:\s*code)?\s*[:=]?\s*50[0234]\b|"
    r'"code"\s*:\s*(?:"50[0234]"|50[0234](?!\d))|'
    r"\b50[234]\s+(?:bad gateway|service unavailable|gateway timeout)\b)"
)


class _TransientReadExchangeError(Exception):
    """Internal marker for a classified transient ExchangeError caught strictly on a read boundary."""

    def __init__(self, exc: ExchangeError, retry_after: float, *, surface: str = "account_refresh"):
        super().__init__(str(exc))
        self.exc = exc
        self.retry_after = float(retry_after)
        self.surface = str(surface)


def _is_transient_exchange_read_error(bot, exc: BaseException) -> bool:
    """Return True only when an ExchangeError carries positive transient-upstream evidence."""
    if not isinstance(exc, ExchangeError) or isinstance(
        exc, _NON_TRANSIENT_EXCHANGE_ERRORS
    ):
        return False
    is_time_sync = getattr(bot, "_is_exchange_time_sync_error", None)
    if callable(is_time_sync) and is_time_sync(exc):
        return False
    if isinstance(exc, _EXCHANGE_BACKPRESSURE_ERRORS):
        return True
    retry_after = getattr(exc, "retry_after_seconds", 0.0)
    if isinstance(retry_after, (int, float)) and isfinite(retry_after) and retry_after > 0.0:
        return True
    msg_l = str(exc).lower()
    if any(marker in msg_l for marker in _TRANSIENT_EXCHANGE_READ_MARKERS):
        return True
    return bool(_TRANSIENT_EXCHANGE_READ_HTTP_RE.search(msg_l))


def policy(bot, side, symbol=None):
    if bot.config["bot"]["portfolio"]["risk"]["hsl"]["scope"] == "portfolio":
        return dict(bot.config["bot"]["portfolio"]["risk"]["hsl"])
    result = dict(bot.config["bot"][side]["risk"]["hsl"])
    if symbol is not None and bot.config["bot"]["portfolio"]["risk"]["hsl"]["scope"] == "coin":
        result.update(
            bot.coin_overrides.get(symbol, {})
            .get("bot", {})
            .get(side, {})
            .get("risk", {}).get("hsl", {})
        )
    return result


def owner(bot):
    instance = getattr(bot, "_hsl_live", None)
    if instance is None:
        instance = Owner(bot)
        bot._hsl_live = instance
    return instance


def history_tasks(instance):
    """Owned history wrappers shared by live supervision and offline settlement."""
    return tuple(
        task for name in ("_fill_task", "_source_cache_task", "_source_task")
        if (task := getattr(instance, name, None)) is not None
    )


def active_protective_batch(bot):
    return getattr(getattr(bot, "_hsl_live", None), "_protective_batch", None)


def active_ordinary_cancel_wave(bot):
    return getattr(getattr(bot, "_hsl_live", None), "_ordinary_cancel_wave", None)


def end_ordinary_cancel_wave(bot, cancel_wave):
    """Release the connector once the wave's serial cancels have finished."""
    instance = getattr(bot, "_hsl_live", None)
    if getattr(instance, "_ordinary_cancel_wave", None) is cancel_wave:
        instance._ordinary_cancel_wave = None
    cancel_wave.confirm(bot)


def active_ordinary_create_wave(bot):
    return getattr(getattr(bot, "_hsl_live", None), "_ordinary_create_wave", None)


def active_ordinary_scope_wave(bot):
    return getattr(getattr(bot, "_hsl_live", None), "_ordinary_scope_wave", None)


@contextmanager
def ordinary_scope_dispatch(bot, wave):
    if wave is None:
        yield
        return
    instance = owner(bot)
    instance._ordinary_scope_wave = wave
    try:
        yield
    finally:
        instance._ordinary_scope_wave = None
        if wave.submitted:
            instance._last_write_wave = wave.token
        if wave.confirmations:
            bot._request_authoritative_confirmation(wave.confirmations)


async def _submit_before_wave_deadline(operation, bot, order, transport, deadline):
    import asyncio

    timeout = asyncio.timeout_at(deadline)
    # Keep the connector's normal timeout once a request enters transport.
    transport.callbacks.append(lambda: timeout.reschedule(None))
    try:
        async with timeout:
            return await operation(bot, order)
    except TimeoutError:
        if timeout.expired() and not transport.submitted:
            raise position_fill_sync.WriteDeferred(predicate="wave_deadline") from None
        raise


_priority_confirmations = ContextVar("priority_confirmations", default=None)


@contextmanager
def priority_confirmation_scope(bot, postponed, creates):
    if not postponed:
        yield
        return
    confirmations = set()
    token = _priority_confirmations.set((bot, {id(order) for order in creates}, confirmations))
    try:
        yield
    finally:
        _priority_confirmations.reset(token)
        if confirmations:
            bot._request_authoritative_confirmation(confirmations)


def connector_write(action):
    """Serialize connector writes and recheck admission at the wire boundary."""

    def decorate(operation):
        @wraps(operation)
        async def submit(bot, order):
            from live import executor

            if action == "create":
                executor.assert_creatable(order)
            deferred = (
                executor.DeferredOrderCreation
                if action == "create"
                else executor.DeferredOrderCancellation
            )

            def denied(predicate):
                if action != "create":
                    return deferred()
                return deferred(denial_stage="admission", denial_predicate=predicate)

            if not position_fill_sync.permits(bot, order, action):
                return denied("position_fill_settling")
            instance = owner(bot)
            try:
                async with instance._write_lock:
                    # An earlier create may have started a backoff while we waited.
                    if action == "create":
                        if entry_confirmation.blocked(bot, order):
                            return deferred(executor.ReasonCodes.ENTRY_ORDER_MISSING)
                        get_deferral = getattr(bot, "_create_order_deferral", None)
                        if callable(get_deferral):
                            if delay := get_deferral(order):
                                return delay
                    batch = getattr(instance, "_protective_batch", None)
                    cancel_wave = active_ordinary_cancel_wave(bot)
                    create_wave = active_ordinary_create_wave(bot)
                    scope_wave = active_ordinary_scope_wave(bot)
                    ordinary_wave = cancel_wave or create_wave or scope_wave
                    if ordinary_wave is not None:
                        allowed, failure = observe_admission(ordinary_wave.permits, bot, order, action)
                        if not allowed:
                            return denied(failure or "ordinary_wave")
                    if batch is not None and (
                        batch.needs_refresh or not batch.contains(order, action)
                    ):
                        return denied("protective_batch")
                    allowed, failure = observe_admission(instance.admit, order, action)
                    if not allowed:
                        if (
                            action == "create" and order.get("_hsl_wave")
                            and instance.waiting_for_local_write(order)
                        ):
                            return deferred(executor.ReasonCodes.WRITE_CONFIRMATION_PENDING)
                        return denied(failure or "write_admission")
                    if action == "create" and not realized_close_admission.permits(bot, order):
                        from live.event_bus import ReasonCodes

                        return deferred(ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED)

                    def recheck(order):
                        return (
                            active_protective_batch(bot) is batch
                            and active_ordinary_cancel_wave(bot) is cancel_wave
                            and active_ordinary_create_wave(bot) is create_wave
                            and active_ordinary_scope_wave(bot) is scope_wave
                            and instance.admit(order, action)
                            and (
                                action != "create"
                                or (
                                    not entry_confirmation.blocked(bot, order)
                                    and realized_close_admission.permits(bot, order)
                                )
                            )
                            and (
                                ordinary_wave is None
                                or ordinary_wave.permits(bot, order, action)
                            )
                        )

                    with position_fill_sync.connector_context(
                        bot,
                        order,
                        action,
                        recheck=recheck,
                    ) as transport:
                        if action == "cancel":
                            executor.record_cancel_connector_admission(bot, order)
                        if ordinary_wave is not None:
                            transport.callbacks.append(
                                lambda: ordinary_wave.record_submission(order)
                            )
                        entry_create = action == "create" and order.get("reduce_only") is False
                        if entry_create:
                            pending_entry = entry_confirmation.prepare(bot, order)
                        needs_confirmation = True
                        rejected = False
                        result = error = None
                        try:
                            if scope_wave is not None or (
                                ordinary_wave is not None and ordinary_wave.continuing
                            ):
                                result = await _submit_before_wave_deadline(
                                    operation, bot, order, transport, ordinary_wave.deadline
                                )
                            else:
                                result = await operation(bot, order)
                            rejected = (
                                action == "create"
                                and executor.definitive_create_rejection(
                                    bot, result, order=order
                                )
                            )
                            if entry_create and (
                                scope_wave is None
                                or scope_wave.identifies_create(bot, order, result)
                            ):
                                entry_confirmation.acknowledge(bot, order, result, pending_entry)
                            if action == "create" and transport.submitted:
                                realized_close_admission.result(bot, order, response=result)
                            elif action == "cancel" and not isinstance(
                                result, executor.DeferredOrderCancellation
                            ):
                                entry_confirmation.cancellation(bot, order, result)
                                realized_close_admission.cancel_result(
                                    bot, order, response=result, request_confirmation=False
                                )
                            if batch is not None:
                                if action == "create":
                                    batch.needs_refresh = not bot.did_create_order(result)
                                else:
                                    batch.needs_refresh = (
                                        not bot.did_cancel_order(result, order)
                                        or bot._cancel_result_requires_full_authoritative_confirmation(
                                            result
                                        )
                                    )
                                    if not batch.needs_refresh:
                                        batch.acknowledged_cancels.add(id(order))
                            return result
                        except position_fill_sync.WriteDeferred:
                            needs_confirmation = False
                            raise
                        except BaseException as exc:
                            error = exc
                            rejected = (
                                action == "create"
                                and executor.definitive_create_rejection(
                                    bot, exc, order=order
                                )
                            )
                            if action == "create" and transport.submitted:
                                realized_close_admission.result(bot, order, error=exc)
                            if batch is not None:
                                batch.needs_refresh = True
                            raise
                        finally:
                            if action == "create" and reconciler.inflight_create_registered(
                                bot, order
                            ):
                                # Only an acknowledged create may keep vouching for
                                # its WS echo until the batch records it.
                                reconciler.settle_inflight_create(
                                    bot,
                                    order,
                                    acknowledged=(
                                        error is None
                                        and not rejected
                                        and (
                                            scope_wave.clean_reply(bot, order, result)
                                            if scope_wave is not None
                                            else bot.did_create_order(result)
                                        )
                                    ),
                                    result=result,
                                )
                            # A read made during submission cannot confirm its result.
                            if needs_confirmation and (
                                scope_wave is None or transport.submitted
                            ):
                                if create_wave is not None:
                                    # A create wave confirms its account and fills once.
                                    surfaces = set(ACCOUNT_SURFACES)
                                else:
                                    surfaces = executor.write_confirmation_surfaces(
                                        bot, order, action, result=result, error=error
                                    )
                                if batch is not None:
                                    # A protective ack can omit a fill that raced it.
                                    # Protection itself reads only account surfaces.
                                    surfaces = set(ACCOUNT_SURFACES)
                                if scope_wave is not None and (
                                    rejected or not scope_wave.clean_reply(bot, order, result)
                                ):
                                    surfaces = set(ACCOUNT_SURFACES)
                                if surfaces == executor.OPEN_ORDER_CONFIRMATION_SURFACES:
                                    # A later open-order snapshot must prove no fill.
                                    reconciler.record_write_fill_proof(
                                        bot, order, action, result
                                    )
                                scope = _priority_confirmations.get()
                                if scope_wave is not None:
                                    scope_wave.confirmations.update(surfaces)
                                elif rejected and scope and scope[0] is bot and id(order) in scope[1]:
                                    scope[2].update(surfaces)
                                elif ordinary_wave is not None:
                                    if transport.submitted:
                                        if (
                                            active_ordinary_cancel_wave(bot) is cancel_wave
                                            and active_ordinary_create_wave(bot) is create_wave
                                        ):
                                            ordinary_wave.confirmations.update(surfaces)
                                        else:
                                            bot._request_authoritative_confirmation(surfaces)
                                elif batch is not None and active_protective_batch(bot) is batch:
                                    batch.confirmations.update(surfaces)
                                else:
                                    if transport.submitted:
                                        instance._last_write_wave = order.get("_hsl_wave")
                                    bot._request_authoritative_confirmation(surfaces)
            except position_fill_sync.WriteDeferred as exc:
                if action == "create":
                    if entry_confirmation.blocked(bot, order):
                        return deferred(executor.ReasonCodes.ENTRY_ORDER_MISSING)
                    return deferred(denial_stage="pre_transport", denial_predicate=exc.predicate)
                return deferred()

        return submit

    return decorate


def matches(scope, symbol, side):
    return (scope.symbol is None or scope.symbol == symbol) and (
        scope.pside is None or scope.pside == side
    )


class OrdinaryPlanDeferred(RuntimeError):
    """Discard preparation when its current-account facts cannot be confirmed."""

    def __init__(self, reason, missing=(), *, changed_account_facts=()):
        self.reason = str(reason)
        self.missing = tuple(missing)
        self.changed_account_facts = tuple(changed_account_facts)
        super().__init__(self.reason)

    @property
    def preserves_churn_history(self) -> bool:
        """True when this retry observed no exchange or order divergence."""
        return self.reason in _CHURN_PRESERVING_DEFERRALS


class _OrdinaryAccountExpired(OrdinaryPlanDeferred):
    """Only account age blocked this handoff during an active expiry episode."""

    def __init__(self, missing):
        super().__init__("current_account_inputs_unavailable", missing)


@dataclass(frozen=True, eq=False)
class OrdinaryReceipts:
    """Strong references retained from actual ordinary input consumption."""

    sources: tuple
    fills: object

    def mismatch_reason(self, other, *, decisions_unchanged=False):
        if decisions_unchanged:
            return None
        if self.fills is not other.fills and self.fills != other.fills:
            return "hsl_fill_receipt_replaced"
        if self.sources != other.sources:
            return "hsl_candle_receipt_replaced"
        return None

    def matches(self, other):
        return self.mismatch_reason(other) is None


@dataclass(frozen=True)
class _OrdinaryPreparation:
    account: tuple
    strategy: object
    strategy_minute: int
    trailing_anchors: dict
    quotes: dict
    quotes_reacquired: bool = False
    post_protection_retry: bool = False


@dataclass(frozen=True)
class Wave:
    captured_ms: int
    position_observed_ms: int
    mark_observed_ms: tuple[int, ...]
    decisions: tuple
    unavailable: tuple
    positions: str
    open_orders: tuple
    balance: float
    generation: int
    required_fills: tuple | None = None
    ordinary_receipts: OrdinaryReceipts | None = None
    balance_observed_ms: int | None = None
    ordinary_receipt_ref: object | None = None
    ordinary: bool = False
    close_only: bool = False
    snapped_balance: float | None = None
    fill_write_facts: tuple | None = None
    plan_symbols: frozenset[str] | None = None
    omitted_close_scopes: frozenset[tuple[str, str]] = frozenset()

    def permission(self, symbol, side):
        if any(matches(item.scope, symbol, side) for item in self.unavailable):
            return "unavailable", None
        decisions = [d for d in self.decisions if matches(d.scope, symbol, side)]
        if len(decisions) > 1:
            raise runtime.InvalidHslOutput("overlapping HSL scopes")
        return (
            (decisions[0].action, decisions[0].execution_type)
            if decisions
            else (None, None)
        )


@dataclass
class ProtectiveBatch:
    """The exact risk-reducing operations owned by one protection dispatch."""

    wave: Wave
    cancels: tuple[dict, ...]
    creates: tuple[dict, ...]
    confirmations: set[str] = field(default_factory=set)
    acknowledged_cancels: set[int] = field(default_factory=set)
    needs_refresh: bool = False

    def contains(self, order, action=None):
        if action in (None, "cancel") and any(order is o for o in self.cancels):
            return True
        return action in (None, "create") and any(order is o for o in self.creates)

    def confirm(self, bot):
        if self.confirmations:
            bot._request_authoritative_confirmation(self.confirmations)
            self.confirmations.clear()


@dataclass
class OrdinaryCancelWave:
    """Serial cancels sharing a plan when there is no active HSL policy."""

    orders: tuple[dict, ...]
    deadline: float
    confirmations: set[str] = field(default_factory=set)
    submitted: set[tuple[str, str]] = field(default_factory=set)
    continuing: bool = False

    def permits(self, bot, order, action):
        import asyncio

        return (
            action == "cancel"
            and any(order is candidate for candidate in self.orders)
            and not runtime.enabled(bot)
            and (
                not self.continuing or asyncio.get_running_loop().time() < self.deadline
            )
        )

    def record_submission(self, order):
        self.submitted.add((order["symbol"], str(order["id"])))

    def matches_submission(self, order):
        return (order.get("symbol"), str(order.get("id"))) in self.submitted

    def confirm(self, bot):
        if self.confirmations:
            bot._request_authoritative_confirmation(self.confirmations)
            self.confirmations.clear()


@dataclass
class OrdinaryScopeWave:
    """Serial writes to distinct exchange position scopes from one Rust plan."""

    action: str
    token: str
    snapshot: "PlanningSnapshot"
    account_cohort: tuple
    deadline: float
    scopes: dict[int, tuple[str, str]]
    confirmations: set[str] = field(default_factory=set)
    submitted: list[dict] = field(default_factory=list)
    submitted_scopes: set[tuple[str, str]] = field(default_factory=set)
    acknowledged_creates: set[tuple[str, str]] = field(default_factory=set)
    existing_orders: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    accepted: list[dict] = field(default_factory=list)

    def permits(self, bot, order, action):
        import asyncio
        from utils import utc_ms
        from live.executor import _cancel_first_scope, write_fill_may_spend_loss_headroom

        instance = owner(bot)
        scope = self.scopes.get(id(order))
        require_exact_raw_balance = (
            action == "create"
            and realized_close_admission.requires_exact_raw_balance(bot, order)
        )
        return (
            action == self.action
            and scope is not None
            and scope == _cancel_first_scope(bot, order)
            and scope not in self.submitted_scopes
            and order.get("_hsl_wave") == self.token
            and bot._current_planning_snapshot is self.snapshot
            and instance._ordinary_account_cohort_matches(
                self.account_cohort,
                require_exact_raw_balance=require_exact_raw_balance,
            )
            and not bot.state_change_detected_by_symbol
            and (
                instance._fresh_quote(order["symbol"], int(utc_ms()))
                or deny_write("quote_not_fresh")
            )
            and not write_fill_may_spend_loss_headroom(bot, order, resting=action == "cancel")
            and asyncio.get_running_loop().time() < self.deadline
        )

    def record_submission(self, order):
        self.submitted.append(order)
        self.submitted_scopes.add(self.scopes[id(order)])

    def independent_orders(self, orders):
        seen = set()
        selected = []
        for order in orders:
            scope = self.scopes[id(order)]
            if scope not in seen:
                seen.add(scope)
                selected.append(order)
        return selected

    def submitted_order(self, order):
        return bool(self.submitted) and self.submitted[-1] is order

    def accepted_create(self, bot, order, result):
        """Return whether a create reply acknowledges exactly this submission.

        Exchanges may omit fill fields from a create reply. That reply still
        names an accepted order; fill and continuation checks are separate.
        """
        from live.executor import create_reply_reports_failure

        if isinstance(result, list) and len(result) == 1:
            result = result[0]
        return (
            isinstance(result, dict)
            and not create_reply_reports_failure(result)
            and bot.did_create_order(result)
            and self.identifies_create(bot, order, result)
        )

    def identifies_create(self, bot, order, result):
        """Check identity separately from acceptance for terminal executions."""
        if isinstance(result, list) and len(result) == 1:
            result = result[0]
        if not isinstance(result, dict):
            return False

        identity = order["symbol"], reconciler.extract_order_exchange_id(result)
        order_client_id = reconciler.canonical_passivbot_custom_id(
            reconciler.extract_order_custom_id(order)
        )

        def _row_conflicts_with_create(row):
            row_id = reconciler.extract_order_exchange_id(row)
            if row_id == identity[1]:
                return reconciler.write_reply_conflicts_with_target(
                    order, row, check_exchange_id=False
                )
            if order_client_id and row_id:
                row_client_id = reconciler.canonical_passivbot_custom_id(
                    reconciler.extract_order_custom_id(row)
                )
                if row_client_id == order_client_id:
                    return True
            return False

        return (
            bool(identity[1])
            and result.get("symbol") in (None, order["symbol"])
            # Orders resting before the wave cannot be this submission. Rows
            # observed since then may be this order's own echo, but not one
            # naming a different client order or a different venue ID for our client ID.
            and identity not in self.existing_orders
            and identity not in self.acknowledged_creates
            and not reconciler.write_reply_conflicts_with_target(order, result)
            and not any(
                _row_conflicts_with_create(row)
                for row in _open_order_rows(bot, order["symbol"])
            )
        )

    def create_guard_outcome(self, bot, order, result):
        """Return failure-guard evidence for this wave's create reply.

        A reply this wave cannot accept, and that is not a definitive
        rejection, becomes ambiguous. The guard counts it as unconfirmed
        instead of clearing the streak.
        """
        from live.executor import UNIDENTIFIED_CREATE_REPLY, definitive_create_rejection

        if self.action != "create" or not self.submitted_order(order):
            return {"result": result}
        if self.accepted_create(bot, order, result):
            return {"result": result, "acknowledged": True}
        if definitive_create_rejection(bot, result, order=order):
            return {"result": result}
        return {"error": RuntimeError(UNIDENTIFIED_CREATE_REPLY)}

    def clean_reply(self, bot, order, result):
        """Return whether a reply proves only an open-order change for this write."""
        from live.executor import (
            OPEN_ORDER_CONFIRMATION_SURFACES,
            write_confirmation_surfaces,
        )

        if isinstance(result, list) and len(result) == 1:
            result = result[0]
        if (
            not isinstance(result, dict)
            or result.get("symbol") not in (None, order["symbol"])
            or write_confirmation_surfaces(bot, order, self.action, result=result)
            != OPEN_ORDER_CONFIRMATION_SURFACES
        ):
            return False
        return self.action == "cancel" or self.accepted_create(bot, order, result)

    def accepted_submission(self, order):
        return any(order is accepted for accepted in self.accepted)

    def acknowledge(self, bot, order, result):
        """Record one submitted reply and return whether the wave may continue."""
        if not self.submitted_order(order):
            return False
        if isinstance(result, list) and len(result) == 1:
            result = result[0]
        clean = self.clean_reply(bot, order, result)
        if not clean:
            # A fill-bearing, contradictory or malformed reply needs full
            # confirmation even when it still names this accepted order.
            self.confirmations.update(ACCOUNT_SURFACES)
        if self.action == "cancel":
            return clean
        if not self.accepted_create(bot, order, result):
            return False
        self.accepted.append(order)
        self.acknowledged_creates.add(
            (order["symbol"], reconciler.extract_order_exchange_id(result))
        )
        # Without explicit zero-fill proof, only a post-only create proves that
        # it rested. Its exact-identity fill proof still applies after the wave.
        return clean and (
            reconciler.order_zero_fill(result) is True
            or bot._create_order_is_post_only(order)
        )


def bind_ordinary_scope_wave(bot, action, orders, snapshot):
    import asyncio
    from utils import utc_ms
    from live.executor import _cancel_first_scope, write_fill_may_spend_loss_headroom

    instance = getattr(bot, "_hsl_live", None)
    client = getattr(bot, "cca", None)
    # Bitunix owns its own acknowledgement and durable create capacity rules.
    if (
        len(orders) < 2
        or not isinstance(instance, Owner)
        or instance._protective_batch is not None
        or snapshot is None
        or getattr(bot, "exchange", None) == "bitunix"
        or getattr(client, "ordinary_create_recovery", None) is not None
        or not (
            callable(getattr(client, "fetch", None))
            or getattr(client, "_position_fill_transport_guard", False)
        )
    ):
        return None
    token = orders[0].get("_hsl_wave")
    plan = instance._waves.get(token)
    cap_key = (
        "max_n_creations_per_batch" if action == "create" else "max_n_cancellations_per_batch"
    )
    cap = int(bot.live_value(cap_key))
    if cap < 2 or plan is None or not plan.ordinary or plan.close_only:
        return None
    scopes = {id(order): _cancel_first_scope(bot, order) for order in orders}
    if (
        len(set(scopes.values())) < 2
        or None in scopes.values()
        or any(
            order.get("_hsl_wave") != token
            or (action == "create" and bot._is_market_execution_order(order))
            or write_fill_may_spend_loss_headroom(bot, order, resting=action == "cancel")
            for order in orders
        )
    ):
        return None
    now_ms = int(utc_ms())
    ledger = bot._ensure_freshness_ledger()
    oldest_ms = min(ledger.surface_updated_ms(surface) for surface in (
        "balance", "positions", "open_orders"
    ))
    account_time_left = (oldest_ms + bot._live_market_snapshot_max_age_ms() - now_ms) / 1000
    interval = float(bot.live_value("execution_delay_seconds"))
    if not isfinite(interval) or min(interval, account_time_left) <= 0:
        return None
    return OrdinaryScopeWave(
        action, token, snapshot, instance._ordinary_account_cohort(),
        asyncio.get_running_loop().time() + min(interval, account_time_left), scopes,
        existing_orders=frozenset(
            (symbol, order_id)
            for symbol in {order["symbol"] for order in orders}
            for row in _open_order_rows(bot, symbol)
            if (order_id := reconciler.extract_order_exchange_id(row))
        ),
    )


def create_guard_outcome(bot, order, result):
    """Return create-failure-guard evidence for one transport-admitted create reply."""
    wave = active_ordinary_scope_wave(bot)
    if isinstance(wave, OrdinaryScopeWave):
        return wave.create_guard_outcome(bot, order, result)
    return {"result": result}


def filter_stale_exact_raw_balance_creates(bot, orders):
    """Remove ordinary creates whose exact raw balance drifted before capacity selection."""
    instance = getattr(bot, "_hsl_live", None)
    if (
        not orders
        or not isinstance(instance, Owner)
        or not any(order.get("reduce_only") for order in orders)
    ):
        return orders, []
    eligible = []
    dropped = []
    for order in orders:
        wave = instance._waves.get(order.get("_hsl_wave"))
        if (
            order.get("reduce_only")
            and isinstance(wave, Wave)
            and wave.ordinary
            and not instance._exact_raw_balance_matches(wave)
            and realized_close_admission.requires_exact_raw_balance(bot, order)
        ):
            dropped.append(order)
        else:
            eligible.append(order)
    return eligible, dropped


def _open_order_rows(bot, symbol):
    """Return the order rows of one open-order bucket, skipping malformed data.

    Reconciliation and admission own the policy for a malformed bucket.
    """
    rows = bot.open_orders.get(symbol)
    if not isinstance(rows, (list, tuple)):
        return ()
    return tuple(row for row in rows if isinstance(row, dict))


@dataclass
class OrdinaryCreateWave:
    """At most two close creates bound to the same ordinary planning snapshot."""

    members: tuple["OrdinaryCloseWaveMember", "OrdinaryCloseWaveMember"]
    snapshot: "PlanningSnapshot"
    deadline: float
    account_cohort: tuple
    existing_order_ids: frozenset[str] = field(default_factory=frozenset)
    wave_id: str = field(default_factory=lambda: uuid4().hex)
    confirmations: set[str] = field(default_factory=set)
    submitted: list[dict] = field(default_factory=list)
    acknowledged_ids: set[str] = field(default_factory=set)

    @property
    def continuing(self):
        return bool(self.acknowledged_ids)

    def permits(self, bot, order, action):
        import asyncio
        from utils import utc_ms
        from live.bitunix_create_wave import close_is_passive
        from live.planning_gates import current_planning_snapshot_invalid_for_creations

        index = len(self.submitted)
        if (
            action != "create"
            or index != len(self.acknowledged_ids)
            or index >= len(self.members)
            or self.members[index].order is not order
            or getattr(bot, "_current_planning_snapshot", None) is not self.snapshot
            or runtime.enabled(bot)
            or not realized_close_admission.wave_allowed(bot)
            or bot.live_value("time_in_force") != "post_only"
            or (self.continuing and asyncio.get_running_loop().time() >= self.deadline)
        ):
            return False
        member = self.members[index]
        symbol = order["symbol"]
        instance = owner(bot)
        return (
            instance._ordinary_account_cohort() == self.account_cohort
            and bot.cca._position_ids.get((symbol, order["position_side"]))
            == member.position_id
            and not current_planning_snapshot_invalid_for_creations(
                bot, (symbol,), snapshot=self.snapshot
            )
            and close_is_passive(
                member,
                instance.quotes.get(symbol),
                now_ms=int(utc_ms()),
                max_age_ms=bot._live_market_snapshot_fetch_max_age_ms(),
            )
        )

    def record_submission(self, order):
        self.submitted.append(order)

    def confirm(self, bot):
        if self.confirmations:
            bot._request_authoritative_confirmation(self.confirmations)
            self.confirmations.clear()


def bind_ordinary_create_wave(bot, orders, snapshot):
    """Choose a wave after order-specific admission, while the original plan is current."""
    import asyncio
    from utils import utc_ms
    from live.bitunix_create_wave import select_ordinary_close_wave

    instance = getattr(bot, "_hsl_live", None)
    if instance is None or snapshot is None or runtime.enabled(bot):
        return None
    recovery = getattr(getattr(bot, "cca", None), "ordinary_create_recovery", None)
    if recovery is not None and recovery.pending:
        return None
    now_ms = int(utc_ms())
    members = select_ordinary_close_wave(
        bot,
        orders,
        instance.quotes,
        now_ms=now_ms,
        max_age_ms=bot._live_market_snapshot_fetch_max_age_ms(),
    )
    if not members:
        return None
    if not all(
        position_fill_sync.permits(bot, member.order, "create") for member in members
    ):
        return None
    ledger = bot._ensure_freshness_ledger()
    oldest_ms = min(
        ledger.surface_updated_ms(surface)
        for surface in ("balance", "positions", "open_orders")
    )
    account_time_left = (
        oldest_ms + bot._live_market_snapshot_max_age_ms() - now_ms
    ) / 1000
    interval = float(bot.live_value("execution_delay_seconds"))
    if not isfinite(interval) or min(interval, account_time_left) <= 0:
        return None
    return OrdinaryCreateWave(
        members,
        snapshot,
        asyncio.get_running_loop().time() + min(interval, account_time_left),
        account_cohort=instance._ordinary_account_cohort(),
        existing_order_ids=frozenset(order["id"] for order in bot.fetched_open_orders),
    )


@dataclass
class CurrentIoRetry:
    """Transport retry state shared by replacement bots in one live process."""

    failures: int = 0
    category: str | None = None
    retry_at: float = 0.0
    next_outage_log_at: float = 0.0

    def record_failure(self, *, now, category, error_type, retry_after, execution_delay):
        self.failures += 1
        base = 10.0 if category == "exchange_backpressure" else 2.0
        delay = min(60.0, base * 2 ** min(self.failures - 1, 5) * uniform(1.0, 1.25))
        delay = max(delay, retry_after, execution_delay)
        self.retry_at = now + delay
        if self.failures == 10 or (self.failures > 1 and now >= self.next_outage_log_at):
            logging.error(
                "[risk] current I/O outage persists | failures=%d error_type=%s retry_seconds=%.4g",
                self.failures, error_type, delay,
            )
        elif category != self.category:
            logging.warning(
                "[risk] current I/O retry | category=%s error_type=%s retry_seconds=%.4g",
                category, error_type, delay,
            )
        if self.failures in (1, 10) or now >= self.next_outage_log_at:
            self.next_outage_log_at = now + 900.0
        self.category = category

    def recover(self):
        if self.failures:
            logging.info("[risk] current I/O recovered | failed_cycles=%d", self.failures)
        self.failures = 0
        self.category = None
        self.retry_at = 0.0
        self.next_outage_log_at = 0.0


class Owner:
    def __init__(self, bot):
        import asyncio

        self._write_lock = asyncio.Lock()
        self._refresh_lock = asyncio.Lock()
        from time import monotonic

        self._schedule_clock = monotonic
        self._next_sources = self._next_history = 0.0
        self._last_periodic_history_at = 0.0
        self._next_history_is_idle = False
        self._fill_task_is_idle_periodic = False
        self._ordinary = None
        self._ordinary_quote_retry = None
        self._ordinary_recovery_cohort = None
        self._reset_ordinary_expiry()
        self._account_report = None
        self._ordinary_started_ms = None
        self._cycle_running = False
        self._running = False
        self.bot = bot
        self._current_io_retry = getattr(bot, "_current_io_retry_state", None)
        if self._current_io_retry is None:
            self._current_io_retry = CurrentIoRetry()
        self._transient_exchange_error_failures = 0
        self._ordinary_prep_transient_exchange_error_failures = 0
        self._last_transient_exchange_error = None
        self.sources = {}
        self._source_cache_task = None
        self._source_task = None
        self.quotes = {}
        self._waves = {}
        self._protective_batch = None
        self._ordinary_cancel_wave = None
        self._ordinary_create_wave = None
        self._ordinary_scope_wave = None
        self._retired_ordinary_receipts = weakref.WeakSet()
        self._ordinary_deferral_count = 0
        self._ordinary_deferred_since = None
        self._ordinary_starvation_reported = False
        self._quote_tasks = {}
        self._quote_started = {}
        self._discard_quote_tasks = set()
        self._quote_cursor = 0
        self._position_observation = None
        # Transport clock configuration survives replacement of disposable
        # HSL observation/replay owners; real live uses UTC by default.
        self._observation_clock_offset = getattr(bot, "_hsl_observation_clock_offset", None)
        self._account_clock_projector = getattr(bot, "_hsl_account_clock_projector", None)

    def capture(
        self, quotes=None, *, target=None, ordinary_receipts=None, on_source_symbols=None
    ):
        # Factual caches only. The adapter clips every observation again to the
        # current window; neither prior GREEN nor prior RED is an input.
        bot = self.bot
        if quotes is not None:
            self.quotes.update(quotes)
        now_utc, max_age = self.remember_position()
        balance_observed_ms = bot._ensure_freshness_ledger().surfaces["balance"].updated_ms
        requests, unavailable = runtime.capture(
            bot,
            self.quotes,
            self.sources,
            symbols={
                side: set(bot.approved_coins_minus_ignored_coins[side])
                for side in ("long", "short")
            },
            now_ms=int(bot.get_exchange_time()),
            utc_now_ms=now_utc,
            max_current_age_ms=max_age,
            position_observation=self._position_observation,
            use_observed_fills=True,
            on_source_symbols=on_source_symbols,
            target=target,
            observation_clock_offset_ms=(
                0 if self._observation_clock_offset is None
                else self._observation_clock_offset(now_utc)
            ),
            account_clock_projector=self._account_clock_projector,
            fact_clock_projector=getattr(bot, "_hsl_fact_clock_projector", None),
        )
        evaluated = runtime.evaluate(requests)
        if any(not isinstance(item, (runtime.Decision, runtime.Unavailable)) for item in evaluated):
            raise runtime.InvalidHslOutput("invalid HSL evaluation result type")
        decisions = tuple(item for item in evaluated if isinstance(item, runtime.Decision))
        unavailable += tuple(item for item in evaluated if isinstance(item, runtime.Unavailable))
        wave = Wave(
            now_utc,
            self._position_observation.observed_ms,
            tuple(stamp for request in requests for stamp in request.mark_observed_ms),
            decisions,
            unavailable,
            runtime.observe_positions(bot).payload,
            runtime.observe_open_orders(bot),
            bot.get_raw_balance(),
            int(getattr(bot, "_account_invalidation_generation", 0)),
            balance_observed_ms=balance_observed_ms,
            ordinary_receipts=ordinary_receipts,
            ordinary=ordinary_receipts is not None,
            snapped_balance=(
                bot.get_hysteresis_snapped_balance()
                if ordinary_receipts is not None
                else None
            ),
            fill_write_facts=(
                self._fill_write_facts() if ordinary_receipts is not None else None
            ),
        )
        return wave

    def remember_position(self):
        from utils import utc_ms

        bot = self.bot
        current_position = runtime.observe_positions(bot)
        previous = self._position_observation
        now_utc = int(utc_ms())
        max_age = int(bot._live_market_snapshot_max_age_ms())
        retain = (
            previous is not None
            and previous.payload == current_position.payload
            and previous.generation == current_position.generation
            and 0 <= now_utc - previous.observed_ms <= max_age // 2
        )
        if retain and self._account_clock_projector is not None:
            observed = self._account_clock_projector(
                "positions", previous.revision, previous.observed_ms
            )
            now_event = int(bot.get_exchange_time())
            if type(observed) is not int or not 0 < observed <= now_event:
                raise ValueError("invalid projected HSL account clock")
            retain = now_event - observed <= max_age // 2
        if not retain:
            self._position_observation = current_position
        return now_utc, max_age

    def report(self, wave):
        from live.hsl_diagnostics import record

        record(self.bot, wave)

    def waiting_for_local_write(self, order):
        from utils import utc_ms

        token = order.get("_hsl_wave")
        if token is None or token != getattr(self, "_last_write_wave", None):
            return False
        wave = self._waves.get(token)
        now = int(utc_ms())
        if (
            wave is None
            or self._account_facts_mismatch_reason(wave) is not None
            or (
                wave.ordinary
                and order.get("reduce_only")
                and not self._exact_raw_balance_matches(wave)
                and realized_close_admission.requires_exact_raw_balance(self.bot, order)
            )
        ):
            return False
        reason = self._account_mismatch_reason(wave, now)
        if reason not in {"current_account_inputs_unavailable", "required_fill_facts_changed"}:
            return False
        if reason == "required_fill_facts_changed":
            current = self.required_fill_facts()
            if current is None or current[0] != wave.required_fills[0] or current[1]:
                return False
        ledger = self.bot._ensure_freshness_ledger()
        max_age = self.bot._live_market_snapshot_max_age_ms()
        pending = getattr(self.bot, "_authoritative_pending_confirmations", {})
        return all(
            0 <= now - ledger.surfaces[name].updated_ms <= max_age
            for name in ("balance", "positions", "open_orders")
        ) and any(ledger.surfaces[name].epoch < epoch for name, epoch in pending.items())

    def _account_matches(self, wave, now):
        return self._account_mismatch_reason(wave, now) is None

    def _account_mismatch_reason(self, wave, now, *, check_plan_decisions=True):
        if self._shutdown_requested():
            return "shutdown"
        if self._refresh_lock.locked():
            return "account_refresh_in_progress"
        receipts = wave.ordinary_receipts
        if wave.ordinary_receipt_ref is not None:
            receipts = wave.ordinary_receipt_ref()
            if receipts is None:
                return "ordinary_plan_retired"
        if receipts is not None and receipts in self._retired_ordinary_receipts:
            return "ordinary_plan_retired"
        if self._current_account_unavailable(now):
            return "current_account_inputs_unavailable"
        if receipts is not None and check_plan_decisions:
            reason = self._ordinary_receipt_mismatch(wave, receipts)
            if reason is not None:
                return reason
        reason = self._account_facts_mismatch_reason(wave)
        if reason == "account_facts_changed":
            return reason
        if (
            wave.required_fills is not None
            and wave.required_fills != self.required_fill_facts()
        ):
            return "required_fill_facts_changed"
        return reason

    def _ordinary_receipt_mismatch(self, wave, receipts):
        current = self.ordinary_receipts()
        if receipts.matches(current):
            return None
        if runtime.enabled(self.bot):
            current_wave = self.capture()
            symbols = wave.plan_symbols
            if symbols is None:
                symbols = set(self.bot.positions) | {
                    symbol for symbol, _ in runtime.known_open_order_buckets(self.bot)
                }
            unchanged = all(
                wave.permission(symbol, pside) == current_wave.permission(symbol, pside)
                for symbol in symbols
                for pside in ("long", "short")
            )
        else:
            unchanged = True
        return receipts.mismatch_reason(current, decisions_unchanged=unchanged)

    def _fill_write_facts(self):
        bot = self.bot
        state = bot._ensure_freshness_ledger().surfaces["fills"]
        minimum = max(
            1, getattr(bot, "_authoritative_pending_confirmations", {}).get("fills", 0)
        )
        return state.signature, state.epoch >= minimum

    def _needs_fill_write_facts(self, order):
        if order.get("reduce_only"):
            order_type = order.get("pb_order_type", "")
            return order_type.startswith("close_unstuck_") or (
                self.bot._loss_gate_enabled()
                and not realized_close_admission.proven_profitable_passive_close(
                    self.bot, order
                )
            )
        cooldown = getattr(self.bot, "_entry_cooldown_horizon", None)
        return (
            callable(cooldown) and cooldown(order["position_side"], order["symbol"]) > 0
        )

    def _record_ordinary_deferral(self, reason):
        from live import event_emitters
        from live.event_bus import EventTypes

        now = monotonic()
        if self._ordinary_deferred_since is None:
            self._ordinary_deferred_since = now
        self._ordinary_deferral_count += 1
        elapsed = now - self._ordinary_deferred_since
        if self._ordinary_starved() and not self._ordinary_starvation_reported:
            self._ordinary_starvation_reported = True
            event_emitters.emit_close_liveness_alarm(
                self.bot,
                EventTypes.ORDINARY_PLANNING_STARVED,
                reason_code=reason,
                data={
                    "deferral_count": self._ordinary_deferral_count,
                    "stalled_seconds": elapsed,
                },
            )

    def _ordinary_starved(self):
        return self._ordinary_deferred_since is not None and (
            self._ordinary_deferral_count >= ORDINARY_DEFERRAL_LIMIT
            or monotonic() - self._ordinary_deferred_since >= ORDINARY_DEFERRAL_SECONDS
        )

    def _next_deferral_is_starved(self):
        return (
            self._ordinary_deferral_count + 1 >= ORDINARY_DEFERRAL_LIMIT
            or self._ordinary_starved()
        )

    def _reset_ordinary_deferrals(self):
        self._ordinary_deferral_count = 0
        self._ordinary_deferred_since = None
        self._ordinary_starvation_reported = False

    def _fresh_quote(self, symbol, now):
        quote = self.quotes.get(symbol)
        return (
            quote is not None
            and quote.is_valid()
            and 0 < quote.fetched_ms <= now
            and now - quote.fetched_ms <= self.bot._live_market_snapshot_max_age_ms()
        )

    def _scoped_closes(self, wave, orders, now):
        """Keep Rust's close intent for positions and orders that still match."""
        from live.executor import _is_ordinary_limit_close, _order_is_panic

        bot = self.bot
        if (
            self._shutdown_requested()
            or self._refresh_lock.locked()
            or self._current_account_unavailable(now)
            or wave.snapped_balance != bot.get_hysteresis_snapped_balance()
        ):
            return []
        positions = {}
        for symbol, pside, size, basis in json.loads(wave.positions):
            positions.setdefault(symbol, {})[pside] = (size, basis)
        before_orders = {}
        after_orders = {}
        for source, grouped in (
            (wave.open_orders, before_orders),
            (runtime.observe_open_orders(bot), after_orders),
        ):
            for symbol, row in source:
                grouped.setdefault(symbol, []).append(row)
        allowed = []
        for order in orders:
            if not _is_ordinary_limit_close(order) or _order_is_panic(order):
                continue
            symbol, pside = order["symbol"], order["position_side"]
            current = {
                side: (pos["size"], pos["price"])
                for side, pos in bot.positions.get(symbol, {}).items()
                if pos["size"] != 0
            }
            if (
                pside not in current
                or not 0 < abs(order["qty"]) <= abs(current[pside][0])
                or current != positions.get(symbol)
                or before_orders.get(symbol) != after_orders.get(symbol)
                or not self._fresh_quote(symbol, now)
                or bot.get_forced_PB_mode(pside, symbol) == "manual"
                or self._needs_fill_write_facts(order)
                or (
                    not self._exact_raw_balance_matches(wave)
                    and realized_close_admission.requires_exact_raw_balance(bot, order)
                )
            ):
                continue
            allowed.append(order)
        return allowed

    def _raw_balances_equal(self, previous, current) -> bool:
        return (
            not isinstance(previous, bool)
            and isinstance(previous, (int, float))
            and not isinstance(current, bool)
            and isinstance(current, (int, float))
            and isfinite(previous)
            and isfinite(current)
            and previous == current
        )

    def _exact_raw_balance_matches(self, wave) -> bool:
        return self._raw_balances_equal(wave.balance, self.bot.get_raw_balance())

    def _filter_stale_exact_raw_balance_creates(self, wave, creates):
        if (
            not creates
            or not any(order.get("reduce_only") for order in creates)
            or self._exact_raw_balance_matches(wave)
        ):
            return creates, []
        eligible = []
        dropped = []
        for order in creates:
            if realized_close_admission.requires_exact_raw_balance(self.bot, order):
                dropped.append(order)
            else:
                eligible.append(order)
        return eligible, dropped

    def _note_dropped_exact_raw_balance_creates(self, wave, dropped):
        from passivbot_monitor import observe_close_deferral

        if not dropped:
            return wave
        if hasattr(self.bot, "positions"):
            run_diagnostic_step(
                "observe stale exact raw balance close deferral",
                lambda: observe_close_deferral(
                    self.bot, "raw_balance_changed", dropped
                ),
            )
        scopes = frozenset(
            (order["symbol"], order["position_side"]) for order in dropped
        )
        return replace(wave, omitted_close_scopes=wave.omitted_close_scopes | scopes)

    def _ordinary_raw_balance_tolerance_fraction(self) -> float:
        snap = getattr(self.bot, "balance_hysteresis_snap_fraction", None)
        if snap is None:
            return ORDINARY_RAW_BALANCE_TOLERANCE_FRACTION
        if isinstance(snap, bool):
            return 0.0
        try:
            snap_fraction = float(snap)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not isfinite(snap_fraction) or snap_fraction <= 0.0:
            return 0.0
        return min(ORDINARY_RAW_BALANCE_TOLERANCE_FRACTION, snap_fraction)

    def _raw_balance_within_jitter(self, previous, current) -> bool:
        if self._raw_balances_equal(previous, current):
            return True
        if (
            isinstance(previous, bool)
            or not isinstance(previous, (int, float))
            or isinstance(current, bool)
            or not isinstance(current, (int, float))
            or not (isfinite(previous) and isfinite(current))
        ):
            return False
        if min(previous, current) <= 0.0 <= max(previous, current):
            return False
        raw_threshold = getattr(self.bot, "balance_threshold", None)
        if raw_threshold is not None:
            if isinstance(raw_threshold, bool):
                return False
            try:
                threshold = float(raw_threshold)
            except (TypeError, ValueError, OverflowError):
                return False
            if not isfinite(threshold):
                return False
            if threshold > 0.0 and (previous < threshold) != (current < threshold):
                return False
        tolerance = self._ordinary_raw_balance_tolerance_fraction()
        if tolerance <= 0.0:
            return False
        return abs(current - previous) < abs(previous) * tolerance

    def _raw_balance_changed(self, wave, *, ordinary=None) -> bool:
        previous = wave.balance
        current = self.bot.get_raw_balance()
        if self._raw_balances_equal(previous, current):
            return False
        is_ordinary = (
            bool(ordinary)
            if ordinary is not None
            else bool(wave.ordinary or wave.ordinary_receipts is not None)
        )
        if not is_ordinary:
            return True
        return not self._raw_balance_within_jitter(previous, current)

    def _account_facts_mismatch_reason(self, wave):
        bot = self.bot
        # A complete plan requires its original account generation and facts.
        if (
            wave.generation != int(getattr(bot, "_account_invalidation_generation", 0))
            or wave.positions != runtime.observe_positions(bot).payload
            or wave.open_orders != runtime.observe_open_orders(bot)
        ):
            return "account_facts_changed"
        if (
            wave.snapped_balance is not None
            and wave.snapped_balance != bot.get_hysteresis_snapped_balance()
        ):
            return "account_facts_changed"
        if self._raw_balance_changed(wave):
            return "raw_balance_changed"
        return None

    def _can_retry_expired_account(self, wave, now):
        """Check whether an account-unavailable rejection was caused only by expiry."""
        bot = self.bot
        ledger = bot._ensure_freshness_ledger()
        pending = getattr(bot, "_authoritative_pending_confirmations", {})
        for surface in ("balance", "positions", "open_orders"):
            state = ledger.surfaces[surface]
            if not 0 < state.updated_ms <= now or int(pending.get(surface, 0)) > state.epoch:
                return False
        return self._account_facts_mismatch_reason(wave) is None

    def _defer_ordinary(self, reason, *, phase, missing=(), changed_account_facts=()):
        # This describes an existing discard, never an admission decision.
        from live.events import run_diagnostic_step

        from passivbot_monitor import observe_close_deferral

        bot = self.bot
        if reason in _CHURN_REASONS:
            self._record_ordinary_deferral(reason)
        if hasattr(bot, "positions"):
            run_diagnostic_step(
                "observe held close deferral",
                lambda: observe_close_deferral(bot, reason),
            )
        details = dict(
            context=f"ordinary {phase}: {reason}",
            defer_reason=reason,
            missing=list(missing),
            required=["balance", "positions", "open_orders"],
            invalid={"ordinary_plan": [{"reason": reason}]},
            epoch=bot._ensure_freshness_ledger().epoch,
        )
        if changed_account_facts:
            details["changed_account_facts"] = changed_account_facts
        run_diagnostic_step(
            "observe ordinary plan discard",
            lambda: bot._log_staged_execution_defer(details, ordinary_discard=True),
        )

    async def prepare_ordinary_consumption(
        self, prepared_account, *, joined_epoch=None, preparation=None, quotes=None,
    ):
        """Rebuild fill-dependent inputs after remote work, then freeze their cohort."""
        candles = await self.bot._preload_trailing_candles(allow_remote_fetch=False)
        if preparation is not None and not self.bot._orchestrator_preparation_is_current(preparation):
            raise OrdinaryPlanDeferred("prepared_universe_changed")
        return await self._consume_ordinary_candles(
            prepared_account, candles, joined_epoch=joined_epoch, quotes=quotes
        )

    async def _consume_ordinary_candles(self, prepared_account, candles, *, joined_epoch=None, quotes=None):
        if prepared_account is not None:
            self.require_ordinary_account(prepared_account, joined_epoch=joined_epoch)
        receipts = self.ordinary_receipts()
        # The prepared-candle route is a complete nonyielding derivation: no
        # confirmation state can leak from an abandoned cache-read cohort.
        await self.bot.update_trailing_data(
            allow_remote_fetch=False, prepared_candles=candles, quotes=quotes
        )
        if prepared_account is not None:
            self.require_ordinary_account(prepared_account, joined_epoch=joined_epoch)
        reason = receipts.mismatch_reason(self.ordinary_receipts())
        if reason is not None:
            raise OrdinaryPlanDeferred(reason)
        return receipts

    def _current_account_unavailable(self, now):
        bot = self.bot
        ledger = bot._ensure_freshness_ledger()
        pending = getattr(bot, "_authoritative_pending_confirmations", {})
        return tuple(
            surface
            for surface in ("balance", "positions", "open_orders")
            if (
                (state := ledger.surfaces[surface]).updated_ms <= 0
                or not 0 <= now - state.updated_ms <= bot._live_market_snapshot_max_age_ms()
                or int(pending.get(surface, 0)) > state.epoch
            )
        )

    def _missing_ordinary_account(self, now):
        # Classify at observation time. A later account refresh can replace
        # the stamps before the owner collects the preparation task.
        missing = self._current_account_unavailable(now)
        if missing and self._ordinary_expiries and not self._unmet_confirmations():
            ledger = self.bot._ensure_freshness_ledger()
            cutoff = now - self.bot._live_market_snapshot_max_age_ms()
            if all(0 < ledger.surfaces[name].updated_ms < cutoff for name in missing):
                raise _OrdinaryAccountExpired(missing)
        return missing

    async def refresh_ordinary_account(
        self, prepared_account, *, allow_new_refresh: bool = True,
        join_timeout_s: float | None = None,
    ) -> bool:
        """Confirm unchanged facts after slow preparation, before capturing permission.

        A confirming read may advance receipt times, never rewrite an old one.
        Changed economic facts still invalidate the prepared universe. This work
        stays in the ordinary task. Protection never awaits EMA preparation.
        With no new read allowed, return whether an existing refresh was joined.
        """
        import asyncio
        from utils import utc_ms

        bot = self.bot
        if self._refresh_lock.locked():
            # Timing out cancels only the ordinary lock waiter.
            try:
                async with asyncio.timeout(join_timeout_s):
                    async with self._refresh_lock:
                        pass
            except TimeoutError as exc:
                raise OrdinaryPlanDeferred("account_refresh_in_progress") from exc
        elif not allow_new_refresh:
            return False
        if self._shutdown_requested():
            raise OrdinaryPlanDeferred("shutdown")
        if changed := self._ordinary_account_fact_changes(prepared_account):
            raise OrdinaryPlanDeferred(
                "account_facts_changed_during_preparation", changed_account_facts=changed
            )
        if allow_new_refresh and self._current_account_unavailable(int(utc_ms())):
            from ccxt.base.errors import InvalidNonce, NetworkError
            from live.state_refresh import AuthoritativeSurfaceUnavailable

            try:
                refreshed = await bot.refresh_protective_authoritative_state(
                    require_balance=True
                )
            except InvalidNonce:
                raise
            except (NetworkError, AuthoritativeSurfaceUnavailable) as exc:
                if (
                    isinstance(exc, _EXCHANGE_BACKPRESSURE_ERRORS)
                    or (getattr(exc, "retry_after_seconds", 0.0) or 0.0) > 0.0
                ):
                    raise
                raise OrdinaryPlanDeferred(
                    "current_account_refresh_unavailable",
                    self._current_account_unavailable(int(utc_ms())),
                ) from exc
            if not refreshed:
                raise OrdinaryPlanDeferred(
                    "current_account_refresh_unavailable",
                    self._current_account_unavailable(int(utc_ms())),
                )
        self.require_ordinary_account(prepared_account)
        return True

    def require_ordinary_account(self, prepared_account, *, joined_epoch=None):
        from utils import utc_ms

        if self._shutdown_requested():
            raise OrdinaryPlanDeferred("shutdown")
        if changed := self._ordinary_account_fact_changes(prepared_account):
            raise OrdinaryPlanDeferred(
                "account_facts_changed_during_preparation", changed_account_facts=changed
            )
        missing = self._missing_ordinary_account(int(utc_ms()))
        if missing:
            raise OrdinaryPlanDeferred("current_account_inputs_unavailable", missing)
        if self._refresh_lock.locked():
            raise OrdinaryPlanDeferred("account_refresh_in_progress")
        if joined_epoch is not None:
            ledger = self.bot._ensure_freshness_ledger()
            if ledger.epoch != joined_epoch:
                raise OrdinaryPlanDeferred("account_cohort_changed_during_consumption")
            # A failed refresh can release its lock with prior young receipts.
            stamped = ledger.surfaces_at_epoch(joined_epoch)
            missing = tuple(
                surface for surface in ("balance", "positions", "open_orders")
                if surface not in stamped
            )
            if missing:
                raise OrdinaryPlanDeferred("current_account_inputs_unavailable", missing)

    def admit(self, order, action=None):
        from live import executor
        from utils import utc_ms

        if not position_fill_sync.permits(self.bot, order):
            return deny_write("position_fill_settling")
        wave = self._waves.get(order.get("_hsl_wave"))
        now = int(utc_ms())
        if not isinstance(wave, Wave):
            return deny_write("wave_unavailable")
        scoped = wave.close_only
        if not scoped:
            # Reevaluate only the target's applicable HSL scope below. The
            # handoff already checked the complete plan against new receipts.
            reason = self._account_mismatch_reason(
                wave, now, check_plan_decisions=False
            )
            if reason is not None:
                scoped = wave.ordinary and reason in {
                    "raw_balance_changed",
                    "required_fill_facts_changed",
                }
                if not scoped:
                    return deny_write(reason)
        if scoped:
            receipt = (
                wave.ordinary_receipt_ref()
                if wave.ordinary_receipt_ref is not None
                else None
            )
            if (
                action != "create"
                or receipt is None
                or receipt in self._retired_ordinary_receipts
                or not self._scoped_closes(wave, (order,), now)
            ):
                return deny_write("scoped_close")
        if wave.ordinary and action == "create":
            if self._needs_fill_write_facts(order):
                facts = self._fill_write_facts()
                if not facts[1]:
                    return deny_write("fill_write_unconfirmed")
                if facts != wave.fill_write_facts:
                    return deny_write("fill_write_facts_changed")
            if (
                order.get("reduce_only")
                and not self._exact_raw_balance_matches(wave)
                and realized_close_admission.requires_exact_raw_balance(self.bot, order)
            ):
                return deny_write("raw_balance_changed")
        # Capture is side-effect free with respect to diagnostic sinks. Reporting
        # happens after the protective wave, outside the write freshness budget.
        if order.get("_hsl_retired_panic") and self.bot.get_forced_PB_mode(
            order["position_side"], order["symbol"]
        ) in {"panic", "manual"}:
            return deny_write("retired_panic_mode")
        scope_wave = active_ordinary_scope_wave(self.bot)
        current = self.capture(
            target=None if scope_wave is not None and runtime.enabled(self.bot)
            else (order["symbol"], order["position_side"])
        )
        if scope_wave is not None:
            before_protection = {
                (decision.scope, decision.action, decision.execution_type)
                for decision in wave.decisions if decision.action in {"panic", "halted"}
            }
            if any(
                (decision.scope, decision.action, decision.execution_type) not in before_protection
                for decision in current.decisions if decision.action in {"panic", "halted"}
            ):
                return deny_write("new_protection")
        now = int(utc_ms())
        # A long synchronous reconstruction can consume the remaining freshness
        # budget even without an await. Recheck at the actual write boundary.
        if scoped:
            if not self._scoped_closes(wave, (order,), now):
                return deny_write("scoped_close")
        else:
            reason = self._account_mismatch_reason(wave, now, check_plan_decisions=False)
            if reason is not None:
                return deny_write(reason)
        if (
            wave.ordinary
            and action == "create"
            and order.get("reduce_only")
            and not self._exact_raw_balance_matches(wave)
            and realized_close_admission.requires_exact_raw_balance(self.bot, order)
        ):
            return deny_write("raw_balance_changed")
        scopes = [
            d.scope
            for d in current.decisions
            if matches(d.scope, order["symbol"], order["position_side"])
        ]
        for symbol, sides in self.bot.positions.items():
            if any(
                p["size"] != 0 and any(matches(scope, symbol, side) for scope in scopes)
                for side, p in sides.items()
            ):
                if not self._fresh_quote(symbol, now):
                    return deny_write("quote_not_fresh")
        before = wave.permission(order["symbol"], order["position_side"])
        after = current.permission(order["symbol"], order["position_side"])
        if before != after:
            return deny_write("permission_changed")
        if after[0] == "unavailable":
            return (
                wave.ordinary
                and (
                    self._fresh_quote(order["symbol"], now)
                    or deny_write("quote_not_fresh")
                )
                and self.bot.get_forced_PB_mode(order["position_side"], order["symbol"])
                != "manual"
                and (
                    (
                        action == "create"
                        and executor._is_ordinary_limit_close(order)
                        and realized_close_admission.is_strategy_take_profit(order)
                    )
                    or (
                        action == "cancel"
                        and self.bot._canonical_open_order_reduce_only(order) is False
                    )
                )
            )
        # A standalone create can outlive its pre-create quote in the
        # connector queue even when no HSL scope needs a mark.
        if (
            wave.ordinary
            and action == "create"
            and scope_wave is None
            and active_ordinary_create_wave(self.bot) is None
            and not executor._order_is_risk_critical(order)
            and not executor._order_is_panic(order)
        ):
            return self._fresh_quote(order["symbol"], int(utc_ms())) or deny_write(
                "quote_not_fresh"
            )
        return True

    def _shutdown_requested(self):
        from passivbot import Passivbot

        return Passivbot._shutdown_requested(self.bot)

    def bind(self, wave, cancels, creates, *, ordinary=False):
        if ordinary:
            wave = replace(
                wave,
                ordinary=True,
                required_fills=(
                    self.required_fill_facts()
                    if not wave.close_only
                    else wave.required_fills
                ),
                plan_symbols=frozenset(
                    order["symbol"] for order in (*cancels, *creates)
                ),
                ordinary_receipt_ref=(
                    weakref.ref(wave.ordinary_receipts)
                    if wave.ordinary_receipts is not None
                    else None
                ),
                ordinary_receipts=None,
            )
        # A fresh owner must not recycle an old order's receipt identifier.
        token = uuid4().hex
        self._waves[token] = wave
        while len(self._waves) > 8:
            del self._waves[next(iter(self._waves))]
        for order in (*cancels, *creates):
            order["_hsl_wave"] = token
        return token

    async def protect(self, *, deferred_reports=None):
        """One finite wave over all currently evaluable RED scopes.

        Account refresh belongs to the caller. This does not wait for flattening,
        history repair, cooldown, or another scope's close to fill.
        An outer execution pass may collect reports until its ordinary writes finish.
        """
        bot = self.bot
        if self._shutdown_requested():
            return False
        if not runtime.enabled(bot):
            return False
        if self._protective_batch is not None:
            return False
        symbols = {
            symbol
            for symbol, sides in bot.positions.items()
            if any(position["size"] != 0 for position in sides.values())
        }
        symbols.update(runtime.resting_open_order_symbols(bot))
        quotes = await self.acquire_quotes(symbols)
        if self._shutdown_requested():
            return False
        wave = self.capture(quotes, on_source_symbols=self.schedule_sources)
        try:
            targets, execution_types = {}, {}
            for symbol in sorted(symbols):
                for side in ("long", "short"):
                    action, execution_type = wave.permission(symbol, side)
                    if action in {"panic", "halted"}:
                        targets.setdefault(symbol, set()).add(side)
                        execution_types[symbol, side] = execution_type
            from live import reconciler

            green_symbols = [
                symbol
                for symbol in runtime.resting_open_order_symbols(bot)
                if any(
                    wave.permission(symbol, side)[0] == "normal"
                    for side in ("long", "short")
                )
            ]
            actual = (
                reconciler.snapshot_actual_orders(bot, green_symbols)
                if green_symbols
                else {}
            )
            malformed = getattr(bot, "_malformed_actual_order_symbols", ())
            retired = [
                dict(order, _hsl_retired_panic=True)
                for symbol, orders in actual.items()
                if symbol not in malformed and reconciler.UNSCOPED_OPEN_ORDERS not in malformed
                for order in orders
                if wave.permission(symbol, order["position_side"])[0] == "normal"
                and order["pb_order_type"].rsplit("_", 1)[0] == "close_panic"
                and bot.get_forced_PB_mode(order["position_side"], symbol)
                not in {"panic", "manual"}
            ]
            if not targets and not retired:
                return False
            bot._record_market_snapshot_surface(sorted(quotes), quotes)
            cancels, creates = [], []
            if targets:
                cancels, creates = (
                    await bot.calc_protective_panic_orders_to_cancel_and_create(
                        target_psides_by_symbol=targets,
                        market_snapshots=quotes,
                        execution_types=execution_types,
                    )
                )
            cancels.extend(retired)
            if self._shutdown_requested() or self._protective_batch is not None:
                return False
            if any(
                order.get("reduce_only") is not True
                or order.get("pb_order_type") != f"close_panic_{order['position_side']}"
                for order in creates
            ):
                raise runtime.InvalidHslOutput("non-protective creation in HSL batch")
            token = self.bind(wave, cancels, creates)
            batch = self._protective_batch = ProtectiveBatch(wave, tuple(cancels), tuple(creates))
            try:
                await bot.execute_order_plan_to_exchange(
                    cancels, creates, configure_creations=False
                )
            finally:
                self._protective_batch = None
                self._waves.pop(token, None)
                # The normal executor records confirmations with its wave.
                # Flush any remaining debt on error or cancellation too.
                batch.confirm(bot)
            return bool(cancels or creates)
        finally:
            # Synchronous projection/logging must not age a wave before its
            # protective writes. Report even when no targets or orders remain.
            if deferred_reports is None:
                self.report(wave)
            else:
                deferred_reports.append(wave)

    async def acquire_quotes(self, symbols):
        import asyncio
        from time import monotonic
        from ccxt.base.errors import NetworkError

        # Reuse slots occupied by cancellation-resistant requests. No delayed
        # symbol can grow an unbounded queue or suspend independent protection.
        quotes = {}

        def collect():
            for symbol, task in list(self._quote_tasks.items()):
                if not task.done():
                    continue
                del self._quote_tasks[symbol]
                del self._quote_started[symbol]
                discarded = task in self._discard_quote_tasks
                self._discard_quote_tasks.discard(task)
                if task.cancelled():
                    continue
                try:
                    result = task.result()
                except (NetworkError, MarketSnapshotUnavailable):
                    # A transient refresh failure does not invalidate a prior
                    # observation or change its fetch time.
                    continue
                if not discarded:
                    quotes.update(result)

        collect()
        ordered = sorted(symbols)
        if ordered:
            start = self._quote_cursor % len(ordered)
            ordered = ordered[start:] + ordered[:start]
        for symbol in ordered:
            if symbol not in self._quote_tasks and len(self._quote_tasks) < 8:
                self._quote_tasks[symbol] = asyncio.create_task(
                    self.bot._get_orchestrator_market_snapshots(
                        [symbol], record_surface=False
                    )
                )
                self._quote_started[symbol] = monotonic()
                self._quote_cursor += 1
        if self._quote_tasks:
            await asyncio.wait(tuple(self._quote_tasks.values()), timeout=0.25)
            for symbol, task in self._quote_tasks.items():
                # The wave's time slice is not the network deadline. Keep a
                # slow, useful read alive across waves; after five seconds its
                # slot remains owned until cancellation actually completes.
                if (
                    not task.done()
                    and task not in self._discard_quote_tasks
                    and monotonic() - self._quote_started[symbol] >= 5.0
                ):
                    self._discard_quote_tasks.add(task)
                    task.cancel()
        collect()
        self.quotes.update(quotes)
        # Capture and admission enforce the original TTL for held marks.
        return {
            symbol: quote for symbol, quote in self.quotes.items() if symbol in symbols
        }

    def poll_inputs(self):
        for task in history_tasks(self):
            if task.done():
                task.result()

        # A timed-out manager read can fail after its wrapper completes.
        # Surface that failure even if the last symbol has since gone flat.
        reader = getattr(self, "_reader", None)
        if reader is not None:
            reader._raise_late_failure()

    async def wait_for_ordinary_fill_refresh(self):
        """Give the owned fill refresh a bounded head start before ordinary capture."""

        if self._refresh_lock.locked():
            # Join the account read before selecting the current fill task.
            # Eager refreshes are scheduled before the owner yields to waiters.
            async with self._refresh_lock:
                pass
        await self._wait_for_owned_fill_task(getattr(self, "_fill_task", None))

    async def _wait_for_owned_fill_task(self, task):
        import asyncio

        if self._shutdown_requested():
            raise OrdinaryPlanDeferred("shutdown")
        if task is None:
            return
        if not task.done():
            # Neither a timeout nor ordinary cancellation cancels the owner's read.
            await asyncio.wait((task,), timeout=2.0)
            if self._shutdown_requested():
                raise OrdinaryPlanDeferred("shutdown")
        if task.done():
            task.result()

    def _history_window_coverage_ready(self, start_ms: int, end_ms: int) -> bool:
        bot = self.bot
        status_fn = getattr(bot, "_fill_history_coverage_status", None)
        if callable(status_fn):
            status = status_fn(start_ms=start_ms, end_ms=end_ms)
            return bool(isinstance(status, dict) and status.get("ready", False))
        manager = getattr(bot, "_pnls_manager", None)
        get_coverage_status = getattr(manager, "get_coverage_status", None)
        if not callable(get_coverage_status):
            return False
        status = get_coverage_status(start_ms=start_ms, end_ms=end_ms)
        return bool(isinstance(status, dict) and status.get("ready", False))

    def _history_window_repair_start_ms(self, now):
        if not runtime.enabled(self.bot) or now < getattr(
            self, "_next_history_window", 0.0
        ):
            return None
        end = int(self.bot.get_exchange_time())
        start_ms = runtime.history_start_ms(self.bot, end)
        if self._history_window_coverage_ready(start_ms, end):
            return None
        return start_ms

    def _strict_fill_coverage_ready(self) -> bool:
        ready_fn = getattr(self.bot, "_fill_history_coverage_ready", None)
        if not callable(ready_fn):
            return True
        return bool(ready_fn())

    def schedule_history(self) -> bool:
        import asyncio

        task = getattr(self, "_fill_task", None)
        if not position_fill_sync.fetch_ready(self.bot):
            return False
        if task is not None:
            if not task.done():
                return False
            task.result()  # Unexpected failures remain fatal, including late ones.
        # Ordinary fill consumers keep their own readiness gates. This task only
        # refreshes their canonical manager; it does not stamp synthetic readiness.
        now = self._schedule_clock()
        if now < getattr(self, "_history_retry_after", 0.0):
            return False
        if now < getattr(self, "_strict_lookback_retry_at", 0.0):
            if not self._strict_fill_coverage_ready():
                # Poll local coverage at the fast cadence until the gap ages out.
                self._next_history = max(
                    self._next_history,
                    min(self._strict_lookback_retry_at, now + _PERIODIC_HISTORY_INTERVAL_SECONDS),
                )
                return False
            self._strict_lookback_retry_at = 0.0
        kwargs = {}
        if runtime.enabled(self.bot) and now >= getattr(
            self, "_next_history_window", 0.0
        ):
            if self._history_window_repair_start_ms(now) is not None:
                kwargs["prove_hsl_window"] = True
            else:
                self._history_window_retry_failures = 0
                self._strict_lookback_retry_at = 0.0
            self._next_history_window = now + 900.0
        self._fill_task_is_idle_periodic = False
        self._fill_task = asyncio.create_task(self._refresh_history(kwargs))
        return True

    def _periodic_history_idle(self, now) -> bool:
        bot = self.bot
        if (
            getattr(bot, "_pnls_manager", None) is None
            or not hasattr(bot, "config")
            or not callable(getattr(bot, "_ensure_freshness_ledger", None))
            or not callable(getattr(bot, "_staged_planner_required_surfaces", None))
        ):
            return False
        if runtime.enabled(bot):
            return False
        task = getattr(self, "_fill_task", None)
        if (
            task is not None
            and not task.done()
            and not getattr(self, "_fill_task_is_idle_periodic", False)
        ):
            return False
        ledger = bot._ensure_freshness_ledger()
        fill_state = ledger.surfaces.get("fills")
        if fill_state is None or int(getattr(fill_state, "revision", 0) or 0) <= 0:
            return False
        fill_epoch = ledger.surface_epoch("fills")
        pending = getattr(bot, "_authoritative_pending_confirmations", {}) or {}
        if int(pending.get("fills", 0) or 0) > fill_epoch or (
            "fills" in pending and getattr(bot, "_fills_overlap_request", None) is not None
        ):
            return False
        required_fills = self.required_fill_facts()
        if required_fills is not None and not required_fills[1]:
            return False
        if not self._strict_fill_coverage_ready():
            return False
        if getattr(bot, "_last_fill_refresh_block_reason", None) is not None:
            return False
        sync = getattr(bot, "_position_fill_sync", None)
        if getattr(sync, "pending", None):
            return False
        anchors = getattr(bot, "_trailing_anchors", None) or {}
        if anchors:
            anchor_now = float(sync.clock()) if sync is not None else float(now)
            for anchor in anchors.values():
                if getattr(anchor, "timestamp", None) is not None:
                    continue
                wait_started = getattr(anchor, "wait_started_monotonic", None)
                if (
                    wait_started is None
                    or anchor_now - float(wait_started)
                    < position_fill_sync.MAX_WAIT_SECONDS
                ):
                    return False
        guard = getattr(bot, "_create_failure_guard", None)
        if guard is not None and (
            getattr(guard, "unconfirmed_ids", None)
            or getattr(guard, "realized_close_attempts", None)
            or entry_confirmation.waiting(bot)
        ):
            return False
        recovery = getattr(getattr(bot, "cca", None), "ordinary_create_recovery", None)
        if recovery is not None and getattr(recovery, "pending", False):
            return False
        if int(getattr(bot, "_last_fill_refresh_pending_pnl_count", 0) or 0) > 0:
            return False
        return True

    def _wake_idle_periodic_history(self):
        if not getattr(self, "_next_history_is_idle", False):
            return
        fast_deadline = max(
            float(getattr(self, "_last_periodic_history_at", 0.0) or 0.0)
            + _PERIODIC_HISTORY_INTERVAL_SECONDS,
            float(getattr(self, "_history_retry_after", 0.0) or 0.0),
        )
        self._next_history = min(
            float(getattr(self, "_next_history", 0.0) or 0.0), fast_deadline
        )
        self._next_history_is_idle = False

    def _schedule_periodic_history(self, now):
        idle = self._periodic_history_idle(now)
        if not idle:
            self._wake_idle_periodic_history()
        if now < self._next_history or not self.schedule_history():
            return
        self._fill_task_is_idle_periodic = idle
        self._last_periodic_history_at = now
        self._next_history_is_idle = idle
        self._next_history = now + (
            _IDLE_PERIODIC_HISTORY_INTERVAL_SECONDS if idle else _PERIODIC_HISTORY_INTERVAL_SECONDS
        )

    def _can_delay_periodic_history(self, now):
        bot = self.bot
        task = getattr(self, "_fill_task", None)
        if (
            # Keep bootstrap and history-window repair eager.
            getattr(bot, "_hsl_fill_observation", None) is None
            or self._history_window_repair_start_ms(now) is not None
            or (task is not None and not task.done())
        ):
            return False
        pending = getattr(bot, "_authoritative_pending_confirmations", {})
        fill_epoch = bot._ensure_freshness_ledger().surfaces["fills"].epoch
        if int(pending.get("fills", 0)) > fill_epoch:
            return False
        required_fills = self.required_fill_facts()
        return required_fills is None or required_fills[1]

    async def _refresh_history(self, kwargs):
        import asyncio
        from ccxt.base.errors import NetworkError
        from live.state_refresh import AuthoritativeSurfaceUnavailable
        from passivbot_exceptions import FillEventDataError

        # Give the actual millisecond clock a chance to separate the account
        # read from the tail read. A tied observation stays explicitly uncertain.
        await asyncio.sleep(0.001)
        retry_after = 0.0
        attempted_exc = False
        self.bot._last_fill_refresh_retry_after_seconds = 0.0
        self.bot._last_fill_refresh_block_reason = None
        self.bot._last_fill_refresh_hsl_window_attempted = True
        try:
            ready = await self.bot.update_pnls(source="hsl", **kwargs)
            retry_after = max(
                0.0,
                float(getattr(self.bot, "_last_fill_refresh_retry_after_seconds", 0.0) or 0.0),
            )
        except (
            NetworkError,
            OSError,
            AuthoritativeSurfaceUnavailable,
            FillEventDataError,
        ) as exc:
            attempted_exc = True
            retry_after = max(0.0, float(getattr(exc, "retry_after_seconds", 0.0) or 0.0))
            logging.warning(
                "[risk] hsl history repair unavailable | error_type=%s",
                type(exc).__name__,
            )
            ready = False
        except ExchangeError as exc:
            if not _is_transient_exchange_read_error(self.bot, exc):
                raise
            attempted_exc = True
            retry_after = max(0.0, float(getattr(exc, "retry_after_seconds", 0.0) or 0.0))
            logging.warning(
                "[risk] hsl history repair unavailable | error_type=%s",
                type(exc).__name__,
            )
            ready = False
        clock_now = self._schedule_clock()
        if retry_after > 0.0:
            retry_until = clock_now + retry_after
            self._history_retry_after = max(
                getattr(self, "_history_retry_after", 0.0), retry_until
            )
            self._next_history = max(getattr(self, "_next_history", 0.0), retry_until)
        # A successful read, including startup preparation with a zero deadline,
        # can itself satisfy the overdue confirmation.
        # A position change or a new overlap request during the read still needs
        # the next eligible pass, even if publication advanced the fills epoch.
        if (
            ready
            and self._next_history <= clock_now
            and not position_fill_sync.state(self.bot).pending
            and getattr(self.bot, "_fills_overlap_request", None) is None
        ):
            self._next_history = clock_now + _PERIODIC_HISTORY_INTERVAL_SECONDS
        if not ready:
            # A failed/incomplete refresh cannot leave an older tape certified
            # for ordinary fill consumers. The canonical successful refresh owns
            # renewal; account-only and protective actions do not require fills.
            self.bot._request_authoritative_confirmation({"fills"})
            self._wake_idle_periodic_history()
        if kwargs.get("prove_hsl_window"):
            if runtime.enabled(self.bot):
                end = int(self.bot.get_exchange_time())
                window_ready = self._history_window_coverage_ready(
                    runtime.history_start_ms(self.bot, end), end
                )
            else:
                window_ready = True
            if window_ready:
                self._history_window_retry_failures = 0
                self._strict_lookback_retry_at = 0.0
            else:
                io_retry_at = float(
                    getattr(getattr(self, "_current_io_retry", None), "retry_at", 0.0) or 0.0
                )
                block_reason = getattr(self.bot, "_last_fill_refresh_block_reason", None)
                local_skip = (
                    not ready
                    and not attempted_exc
                    and retry_after <= 0.0
                    and block_reason in {"position_fill_settling", "fill_refresh_skipped"}
                )
                strict_bootstrap_only = (
                    ready
                    and not attempted_exc
                    and retry_after <= 0.0
                    and not getattr(
                        self.bot, "_last_fill_refresh_hsl_window_attempted", True
                    )
                )
                if local_skip or strict_bootstrap_only:
                    if strict_bootstrap_only:
                        self._strict_lookback_retry_at = 0.0
                    self._next_history_window = max(
                        clock_now,
                        float(getattr(self, "_history_retry_after", 0.0) or 0.0),
                        io_retry_at,
                    )
                else:
                    failures = int(getattr(self, "_history_window_retry_failures", 0)) + 1
                    self._history_window_retry_failures = failures
                    backoff = min(900.0, 60.0 * (2 ** min(failures - 1, 4)))
                    if retry_after > 0.0 or clock_now < io_retry_at:
                        self._next_history_window = max(
                            getattr(self, "_next_history_window", 0.0),
                            clock_now + backoff,
                            clock_now + retry_after,
                            io_retry_at,
                        )
                    else:
                        self._next_history_window = clock_now + backoff
                    if not self._strict_fill_coverage_ready():
                        self._strict_lookback_retry_at = max(
                            getattr(self, "_strict_lookback_retry_at", 0.0),
                            self._next_history_window,
                        )
                    else:
                        self._strict_lookback_retry_at = 0.0
        return ready

    def schedule_sources(self, symbols):
        if not runtime.enabled(self.bot):
            return
        import asyncio
        from live.hsl_candles import CandleSourceReader

        for task in (self._source_cache_task, self._source_task):
            if task is not None and task.done():
                task.result()
        if self._source_cache_task is not None and not self._source_cache_task.done():
            return
        refreshing = self._source_task is not None and not self._source_task.done()
        # A remote cohort owns its symbols until it finishes. Its first
        # cache pass already published them, so additions are disjoint.
        if not refreshing:
            for symbol in self.sources.keys() - set(symbols):
                del self.sources[symbol]
        if not symbols:
            return
        now = self._schedule_clock()
        local = [symbol for symbol in symbols if symbol not in self.sources]
        refresh = not refreshing and now >= self._next_sources
        if not local and not refresh:
            return
        if not hasattr(self, "_reader"):
            from utils import utc_ms

            self._reader = CandleSourceReader(
                self.bot.cm, observation_clock=lambda: int(utc_ms()),
                receipt_observer=getattr(self.bot, "_hsl_candle_receipt_observer", None),
            )
        if local:
            self._source_cache_task = asyncio.create_task(
                self._read_sources(local, remote=False, overlapping=refreshing)
            )
        if refresh:
            self._next_sources = now + 60.0
            self._source_task = asyncio.create_task(
                self._read_sources(sorted(symbols), remote=True, after=self._source_cache_task)
            )

    async def _read_sources(self, symbols, *, remote, after=None, overlapping=False):
        if after is not None:
            await after
        now = int(self.bot.get_exchange_time())
        start = runtime.history_start_ms(self.bot, now)
        for symbol in symbols:
            # Avoid repeatedly starting a partial batch while another
            # acquisition or cancellation-resistant read occupies the slots.
            if overlapping and not self._reader.can_overlap_batches():
                return
            if (
                remote and self._source_cache_task is not None
                and not self._source_cache_task.done()
                and not self._reader.can_overlap_batches()
            ):
                # A timeout during overlap can leave too few slots for
                # the next remote symbol. Only the background sweep joins
                # the already running cache batch. New additions yield above.
                await self._source_cache_task
            source = await self._reader.acquire(
                symbol,
                start=start,
                end=now,
                timeout_seconds=15.0,
                allow_remote_fetch=remote,
            )
            if source.cache_busy_minutes:
                if overlapping:
                    # No local attempt for the denied resolutions. Leave this
                    # symbol eligible on the next capture, including after the
                    # sweep. Never wait here or consume the remote deadline.
                    return
                if remote and symbol in self.sources:
                    # Contention must not erase a usable receipt when even
                    # the fallback could not start. Keep its original clock.
                    retained = tuple(
                        tape for tape in self.sources[symbol].tapes
                        if tape and tape.minutes in source.cache_busy_minutes
                    )
                    source = replace(source, tapes=source.tapes + retained)
            self.sources[symbol] = source

    def required_fill_facts(self):
        bot = self.bot
        if "fills" not in bot._staged_planner_required_surfaces(
            include_market_snapshot=False
        ):
            return None
        state = bot._ensure_freshness_ledger().surfaces["fills"]
        minimum = max(
            1,
            int(
                getattr(bot, "_authoritative_pending_confirmations", {}).get("fills", 0)
            ),
        )
        return (state.signature, state.epoch >= minimum)

    def account_facts(self):
        bot = self.bot
        return (
            runtime.observe_positions(bot),
            runtime.observe_open_orders(bot),
            bot.get_hysteresis_snapped_balance(),
            self.required_fill_facts(),
        )

    def _ordinary_account_fact_changes(self, before):
        after = self.account_facts()
        # Confirming reads can advance timestamps without changing the facts.
        comparisons = (
            ("positions", before[0].payload, after[0].payload),
            ("account_generation", before[0].generation, after[0].generation),
            ("open_orders", before[1], after[1]),
            ("strategy_balance", before[2], after[2]),
            ("required_fills", before[3], after[3]),
        )
        return tuple(fact for fact, previous, current in comparisons if previous != current)

    def ordinary_receipts(self):
        # Retain exact receipts to detect a new observation. Admission compares
        # the resulting HSL permission when those observations are replaced.
        return OrdinaryReceipts(
            tuple(sorted(self.sources.items())),
            getattr(self.bot, "_hsl_fill_observation", None),
        )

    async def _ordinary_preparation_account(self):
        await realized_close_admission.recover(self.bot)
        account = self.account_facts()
        required_fills = account[3]
        task = getattr(self, "_fill_task", None)
        if (
            required_fills is not None
            and not required_fills[1]
            and task is not None
            and not task.done()
        ):
            _, details = self.bot._staged_execution_ready_state(
                include_market_snapshot=False, context="hsl ordinary planning"
            )
            if details.get("missing") == ["fills"]:
                # Give this owned read a bounded chance to settle before the
                # staged gate would discard preparation for missing fills.
                await self._wait_for_owned_fill_task(task)
                return self.account_facts()
        return account

    async def _ordinary_plan(self):
        account = await self._ordinary_preparation_account()
        plan = None
        try:
            plan = await self._prepare_ordinary_plan(account)
            return plan
        finally:
            self._release_planning_wave(plan)

    async def _prepare_ordinary_universe(self, account, *, tolerate_scope_churn=False):
        bot = self.bot
        await bot.prepare_planning_universe()
        changed = self._ordinary_account_fact_changes(account)
        if changed and (not tolerate_scope_churn or "strategy_balance" in changed):
            self._defer_ordinary(
                "account_facts_changed", phase="preparation", changed_account_facts=changed
            )
            return None
        if not await bot.refresh_market_state_if_needed(trailing_acquisition_only=True):
            self._defer_ordinary("market_inputs_unavailable", phase="preparation")
            return None
        changed = self._ordinary_account_fact_changes(account)
        if changed and (not tolerate_scope_churn or "strategy_balance" in changed):
            self._defer_ordinary(
                "account_facts_changed", phase="preparation", changed_account_facts=changed
            )
            return None
        ready, details = bot._staged_execution_ready_state(
            include_market_snapshot=False, context="hsl ordinary planning"
        )
        if not ready:
            self._defer_ordinary(
                "staged_inputs_unavailable", phase="preparation",
                missing=details.get("missing", ()),
            )
            return None
        return True

    async def _prepare_ordinary_plan(self, account):
        bot = self.bot
        if not await self._prepare_ordinary_universe(account):
            return None
        try:
            cancels, creates = await bot.calc_orders_to_cancel_and_create()
        except OrdinaryPlanDeferred as exc:
            self._defer_ordinary(
                exc.reason, phase="consumption", missing=exc.missing,
                changed_account_facts=exc.changed_account_facts,
            )
            return None
        return self._freeze_ordinary_plan(account, cancels, creates)

    async def _acquire_ordinary_inputs(self):
        from live import reconciler
        from utils import utc_ms

        if self._shutdown_requested():
            return None
        missing = self._missing_ordinary_account(int(utc_ms()))
        if missing:
            self._defer_ordinary(
                "current_account_inputs_unavailable", phase="preparation", missing=missing
            )
            return None
        bot = self.bot
        account = await self._ordinary_preparation_account()
        tolerate_scope_churn = self._next_deferral_is_starved()
        if not await self._prepare_ordinary_universe(
            account, tolerate_scope_churn=tolerate_scope_churn
        ):
            return None
        try:
            symbols = sorted(set(bot.active_symbols))
            strategy_minute = bot._completed_candle_health_now_ms() // 60_000

            def entry_anchors():
                getter = getattr(bot, "_get_last_increase_fill_timestamps", None)
                return getter(symbols) if getter is not None else {}

            initial_open_order_symbols = runtime.resting_open_order_symbols(bot)
            initial_entry_anchors = entry_anchors()
            initial_anchors = bot._get_last_position_change_anchors()
            strategy = await bot._prepare_orchestrator_inputs(symbols)
            await self.wait_for_ordinary_fill_refresh()
            anchors = bot._get_last_position_change_anchors()
            quotes = await self._acquire_ordinary_quotes(symbols)
            if changed := self._ordinary_account_fact_changes(account):
                universe_current = (
                    not (runtime.resting_open_order_symbols(bot) - initial_open_order_symbols)
                    and symbols == sorted(set(bot.active_symbols))
                    and strategy_minute
                    == bot._completed_candle_health_now_ms() // 60_000
                    and bot._orchestrator_preparation_is_current(strategy)
                )
                anchors_current = (
                    initial_entry_anchors == entry_anchors()
                    and initial_anchors == anchors
                    and anchors == bot._get_last_position_change_anchors()
                )
                if (
                    universe_current
                    and tolerate_scope_churn
                    and "strategy_balance" not in changed
                    and ("positions" in changed or not anchors_current)
                ):
                    return _OrdinaryPreparation(
                        account, strategy, strategy_minute, initial_anchors, quotes
                    )
                if (
                    not universe_current
                    or "positions" in changed
                    or not anchors_current
                ):
                    raise OrdinaryPlanDeferred(
                        "account_facts_changed_during_preparation", changed_account_facts=changed
                    )
                account = self.account_facts()
                if account[3] is not None and not account[3][1]:
                    raise OrdinaryPlanDeferred("current_account_inputs_unavailable", ("fills",))
                self.require_ordinary_account(account)
            return _OrdinaryPreparation(account, strategy, strategy_minute, anchors, quotes)
        except Exception as exc:
            reconciler.record_ordinary_planning_failure(bot, exc)
            raise

    async def _acquire_ordinary_quotes(self, symbols, *, refresh=False):
        try:
            getter = getattr(self.bot, "_get_ordinary_market_snapshots", None)
            if getter is None:
                getter = self.bot._get_orchestrator_market_snapshots
            return await getter(symbols, record_surface=False, refresh=refresh)
        except MarketSnapshotUnavailable as exc:
            raise OrdinaryPlanDeferred("prepared_market_inputs_unavailable") from exc

    def _current_close_emas(self, preparation):
        from utils import utc_ms

        deadline = getattr(preparation.strategy, "close_ema_valid_until_ms", None)
        return deadline is None or int(utc_ms()) <= deadline

    def _reusable_strategy(self, preparation):
        return (
            preparation.strategy.allow_quote_retry
            and preparation.strategy_minute == self.bot._completed_candle_health_now_ms() // 60_000
            and self._current_close_emas(preparation)
        )

    async def _reacquire_prepared_quotes(self, preparation):
        from live import reconciler

        try:
            if not self._reusable_strategy(preparation):
                raise OrdinaryPlanDeferred("prepared_strategy_inputs_expired")
            # Refresh the full set once. Successive partial reads can keep
            # aging the previous cache hits on symbol-scoped connectors.
            quotes = await self._acquire_ordinary_quotes(
                preparation.strategy.symbols, refresh=True
            )
            return replace(preparation, quotes=quotes, quotes_reacquired=True)
        except Exception as exc:
            reconciler.record_ordinary_planning_failure(self.bot, exc)
            raise

    def _ready_ordinary_quotes(self, preparation):
        bot = self.bot
        symbols = preparation.strategy.symbols
        if not symbols:
            return {}
        # Consumption uses the safety TTL. The shorter fetch TTL only refreshes
        # cache hits while quotes are being acquired.
        max_age_ms = bot._live_market_snapshot_max_age_ms()
        quotes = bot.market_snapshot_provider.get_cached_snapshots(
            symbols, max_age_ms=max_age_ms
        )
        if quotes is not None:
            return quotes
        # A partial ordinary set or Hyperliquid's canonical fallback need
        # not populate every prepared symbol in the provider.
        if (
            bot.exchange == "hyperliquid"
            or hasattr(bot, "_get_ordinary_market_snapshots")
        ) and self._prepared_ordinary_quotes_current(preparation):
            return preparation.quotes
        return None

    def _prepared_ordinary_quotes_current(self, preparation):
        from utils import utc_ms

        now = int(utc_ms())
        max_age_ms = self.bot._live_market_snapshot_max_age_ms()
        quotes = preparation.quotes
        symbols = set(preparation.strategy.symbols)
        required = symbols
        if hasattr(self.bot, "_get_ordinary_market_snapshots"):
            resting_symbols = runtime.resting_open_order_symbols(self.bot)
            required = {
                symbol
                for symbol in symbols
                if any(
                    pos["size"] for pos in self.bot.positions.get(symbol, {}).values()
                )
                or symbol in resting_symbols
            }
        return required <= quotes.keys() <= symbols and all(
            0 < snap.fetched_ms <= now
            and now - snap.fetched_ms <= max_age_ms
            and snap.is_valid()
            for snap in quotes.values()
        )

    def _require_ordinary_quotes(self, preparation):
        if not self._current_close_emas(preparation):
            raise OrdinaryPlanDeferred("prepared_strategy_inputs_expired")
        quotes = self._ready_ordinary_quotes(preparation)
        if quotes is None:
            raise OrdinaryPlanDeferred("prepared_market_inputs_unavailable")
        if preparation.quotes_reacquired or not self._prepared_ordinary_quotes_current(preparation):
            if not self._reusable_strategy(preparation):
                raise OrdinaryPlanDeferred("prepared_strategy_inputs_expired")
        return quotes

    def _can_renew_quotes(self, preparation, reason):
        return (
            reason == "prepared_market_inputs_unavailable"
            and not preparation.post_protection_retry
            and self._reusable_strategy(preparation)
        )

    async def _recover_expired_preparation(self, preparation, *, renew):
        """Give one owned task a short turn after protection, outside the slow read."""
        import asyncio
        from utils import utc_ms

        if (
            self._shutdown_requested()
            or self._current_account_unavailable(int(utc_ms()))
            or self._ordinary is not None
        ):
            return None
        cohort = self._ordinary_account_cohort()
        if renew:
            preparation = replace(preparation, post_protection_retry=True)
        self._ordinary_started_ms = int(utc_ms())
        self._ordinary = asyncio.create_task(
            self._reacquire_prepared_quotes(preparation) if renew else self._acquire_ordinary_inputs()
        )
        # Leave slow work with the normal owner. Its result (including read
        # errors and backpressure) still passes through the same collector.
        await asyncio.wait((self._ordinary,), timeout=_ORDINARY_RECOVERY_WAIT_SECONDS)
        if not self._ordinary.done():
            # Only this task can use the next pre-read handoff, and only on
            # the very same account cohort that started the recovery.
            self._ordinary_recovery_cohort = cohort
            return None
        recovered, _ = self._collect_completed_ordinary(int(utc_ms()), record_expiry=False)
        self.poll_inputs()
        return recovered

    def _can_use_late_recovery(self, preparation, cohort):
        from utils import utc_ms

        return (
            cohort is not None
            and not self._refresh_lock.locked()
            and not self._unmet_confirmations()
            and not self.bot.state_change_detected_by_symbol
            and not self._current_account_unavailable(int(utc_ms()))
            and self._ordinary_account_cohort() == cohort
            and not self._ordinary_account_fact_changes(preparation.account)
            and self._late_recovery_expiry(preparation) is None
        )

    def _late_recovery_expiry(self, preparation):
        if (
            preparation.strategy_minute != self.bot._completed_candle_health_now_ms() // 60_000
            or not self._current_close_emas(preparation)
        ):
            return "prepared_strategy_inputs_expired"
        if not self._prepared_ordinary_quotes_current(preparation):
            return "prepared_market_inputs_unavailable"
        return None

    def _reset_ordinary_expiry(self):
        self._ordinary_expiries = 0
        self._ordinary_expired_since = None
        self._ordinary_expiry_alarm_at = None

    def _record_ordinary_expiry(self):
        # This streak must never grant the close-only account churn exception.
        if not self._ordinary_expiries:
            self._ordinary_expired_since = monotonic()
            self._ordinary_expiry_alarm_at = (
                self._ordinary_expired_since + _ORDINARY_EXPIRY_ALARM_SECONDS
            )
        self._ordinary_expiries += 1

    async def _plan_after_protection(self, preparation, account_cohort):
        try:
            return await self._plan_with_current_account(preparation, account_cohort)
        except OrdinaryPlanDeferred as exc:
            if exc.reason not in {
                "prepared_market_inputs_unavailable", "prepared_strategy_inputs_expired"
            }:
                raise
            self._record_ordinary_expiry()
            renew = self._can_renew_quotes(preparation, exc.reason)
            if self._ordinary_expiries == 1 and not (renew and preparation.quotes_reacquired):
                if renew:
                    self._ordinary_quote_retry = preparation
                raise
            self._defer_ordinary(exc.reason, phase="consumption")
            recovered = await self._recover_expired_preparation(preparation, renew=renew)
        if recovered is None or self._shutdown_requested():
            return None
        # Full recovery may have captured new facts. Never rebase it against
        # itself as a churn-scoped close without protecting those facts first.
        if self._ordinary_account_cohort() != account_cohort:
            raise OrdinaryPlanDeferred("account_cohort_changed_during_protection")
        return await self._plan_with_current_account(recovered, account_cohort)

    async def _calculate_ordinary(self, preparation, account_cohort, timings, *, before_read=False):
        from time import perf_counter

        bot = self.bot
        phase_started = perf_counter()
        expiries_before = self._ordinary_expiries
        try:
            if before_read:
                # Never start more recovery work ahead of the scheduled read.
                self.require_ordinary_account(preparation.account, joined_epoch=account_cohort[0])
                return await self._plan_with_current_account(
                    preparation, account_cohort, before_read=True
                )
            return await self._plan_after_protection(preparation, account_cohort)
        except OrdinaryPlanDeferred as exc:
            if before_read and (self._unmet_confirmations() or bot.state_change_detected_by_symbol):
                self._reset_ordinary_expiry()
            elif isinstance(exc, _OrdinaryAccountExpired) or (
                before_read and exc.reason in {
                    "prepared_strategy_inputs_expired", "prepared_market_inputs_unavailable"
                }
            ):
                if self._ordinary_expiries == expiries_before:
                    self._record_ordinary_expiry()
            elif exc.reason == "current_account_inputs_unavailable":
                self._reset_ordinary_expiry()
            self._defer_ordinary(
                exc.reason, phase="consumption", missing=exc.missing,
                changed_account_facts=exc.changed_account_facts,
            )
        except RuntimeError as exc:
            handled, details = bot._handle_staged_execution_precondition_error(exc)
            if not handled:
                raise
            bot._log_staged_execution_defer(details, ordinary_discard=True)
        finally:
            timings["ordinary_calculate"] = int((perf_counter() - phase_started) * 1000)

    def _check_ordinary_expiry(self, previous_count):
        from live import event_emitters
        from live.event_bus import EventTypes, ReasonCodes

        if self._ordinary_expiries < ORDINARY_DEFERRAL_LIMIT:
            return
        now = monotonic()
        alarm_due = now >= self._ordinary_expiry_alarm_at
        if alarm_due:
            self._ordinary_expiry_alarm_at = now + _ORDINARY_EXPIRY_ALARM_SECONDS
        if previous_count < ORDINARY_DEFERRAL_LIMIT or alarm_due:
            event_emitters.emit_close_liveness_alarm(
                self.bot,
                EventTypes.ORDINARY_PLANNING_STARVED,
                level="error" if alarm_due else "warning",
                reason_code=ReasonCodes.PREPARED_INPUTS_EXPIRED,
                data={
                    "deferral_count": self._ordinary_expiries,
                    "stalled_seconds": now - self._ordinary_expired_since,
                },
            )

    def _ordinary_account_cohort(self):
        bot = self.bot
        ledger = bot._ensure_freshness_ledger()
        return (
            ledger.epoch,
            int(getattr(bot, "_account_invalidation_generation", 0)),
            bot.get_raw_balance(),
            bot.get_hysteresis_snapped_balance(),
            tuple(ledger.surfaces[name].revision for name in ("balance", "positions", "open_orders")),
        )

    def _ordinary_account_cohort_matches(
        self, expected, *, require_exact_raw_balance: bool = False
    ) -> bool:
        current = self._ordinary_account_cohort()
        if not isinstance(expected, tuple) or len(expected) != len(current):
            return False
        (
            exp_epoch,
            exp_generation,
            exp_raw_balance,
            exp_snapped_balance,
            exp_revisions,
        ) = expected
        (
            cur_epoch,
            cur_generation,
            cur_raw_balance,
            cur_snapped_balance,
            cur_revisions,
        ) = current
        if (
            cur_epoch != exp_epoch
            or cur_generation != exp_generation
            or cur_snapped_balance != exp_snapped_balance
            or cur_revisions != exp_revisions
        ):
            return False
        if require_exact_raw_balance:
            return self._raw_balances_equal(exp_raw_balance, cur_raw_balance)
        return self._raw_balance_within_jitter(exp_raw_balance, cur_raw_balance)

    async def _plan_with_current_account(self, preparation, account_cohort, *, before_read=False):
        """Calculate and reconcile under the account cohort that just ran protection."""
        from live import reconciler

        bot = self.bot
        plan = None
        reconciling = False
        try:
            account = preparation.account
            current_cohort = self._ordinary_account_cohort()
            changed = self._ordinary_account_fact_changes(account)
            rebase_reason = None
            if current_cohort != account_cohort:
                rebase_reason = "account_cohort_changed_during_protection"
            elif changed:
                rebase_reason = "account_facts_changed_during_preparation"
            if rebase_reason is not None:
                if (
                    not self._next_deferral_is_starved()
                    or "strategy_balance" in changed
                    or current_cohort[3] != account_cohort[3]
                ):
                    raise OrdinaryPlanDeferred(
                        rebase_reason, changed_account_facts=changed
                    )
                # Reuse prepared strategy inputs against confirmed current
                # account facts. The old cohort will restrict the result to
                # closes with unchanged size, orders and trailing anchors.
                account = self.account_facts()
                account_cohort = current_cohort
            self.require_ordinary_account(account)
            strategy = preparation.strategy
            if not bot._orchestrator_preparation_is_current(strategy):
                raise OrdinaryPlanDeferred("prepared_universe_changed")
            anchors = bot._get_last_position_change_anchors()
            if rebase_reason is None and anchors != preparation.trailing_anchors:
                raise OrdinaryPlanDeferred("prepared_trailing_inputs_changed")
            quotes = self._require_ordinary_quotes(preparation)
            candles = {}
            if anchors:
                # The remote preload ran in preparation. Read the current local
                # rows after protection, including same-minute corrections.
                candles = await bot._preload_trailing_candles(allow_remote_fetch=False)
                self.poll_inputs()
                if self._ordinary_account_cohort() != account_cohort:
                    raise OrdinaryPlanDeferred("account_cohort_changed_during_consumption")
                if anchors != bot._get_last_position_change_anchors():
                    raise OrdinaryPlanDeferred("prepared_trailing_inputs_changed")
                if not bot._orchestrator_preparation_is_current(strategy):
                    raise OrdinaryPlanDeferred("prepared_universe_changed")
                if before_read:
                    # Even a local trailing read can cross a completed minute.
                    if preparation.strategy_minute != bot._completed_candle_health_now_ms() // 60_000:
                        raise OrdinaryPlanDeferred("prepared_strategy_inputs_expired")
                    if self._unmet_confirmations() or bot.state_change_detected_by_symbol:
                        raise OrdinaryPlanDeferred("current_account_inputs_unavailable")
                quotes = self._require_ordinary_quotes(preparation)
            receipts = await self._consume_ordinary_candles(
                account, candles, quotes=quotes
            )
            if self._ordinary_account_cohort() != account_cohort:
                raise OrdinaryPlanDeferred("account_cohort_changed_during_consumption")
            if strategy.symbols:
                bot._record_market_snapshot_surface(strategy.symbols, quotes)
            reconciling = True
            cancels, creates = await bot._reconcile_prepared_ordinary(strategy, quotes, receipts)
            ready = self._freeze_ordinary_plan(account, cancels, creates)
            if before_read and ready is not None:
                if self._unmet_confirmations() or bot.state_change_detected_by_symbol:
                    raise OrdinaryPlanDeferred("current_account_inputs_unavailable")
                if self._ordinary_account_cohort() != account_cohort:
                    raise OrdinaryPlanDeferred("account_cohort_changed_during_consumption")
                # Recheck the quotes that Rust consumed. A new cache hit cannot
                # extend the lifetime of an already calculated recovery plan.
                if reason := self._late_recovery_expiry(replace(preparation, quotes=quotes)):
                    raise OrdinaryPlanDeferred(reason)
            if ready is None or rebase_reason is None:
                plan = ready
            else:
                from utils import utc_ms

                cancels, creates, snapshot, wave = ready
                before_positions, before_orders, before_balance, _ = preparation.account
                before = replace(
                    wave,
                    positions=before_positions.payload,
                    open_orders=before_orders,
                    snapped_balance=before_balance,
                )
                unchanged_anchors = [
                    order
                    for order in creates
                    if anchors.get(order["symbol"])
                    == preparation.trailing_anchors.get(order["symbol"])
                ]
                reduced = self._reduce_ordinary_plan(
                    cancels, unchanged_anchors, before, rebase_reason, int(utc_ms())
                )
                if reduced is None:
                    self._defer_ordinary(rebase_reason, phase="after_reconciliation")
                else:
                    cancels, creates, wave = reduced
                    plan = cancels, creates, snapshot, wave
            return plan
        except Exception as exc:
            if not reconciling:
                reconciler.record_ordinary_planning_failure(bot, exc)
            raise
        finally:
            self._release_planning_wave(plan)

    def _release_planning_wave(self, plan):
        # The returned plan owns the consumed receipts until execution finishes.
        wave = getattr(self.bot, "_hsl_planning_wave", None)
        if isinstance(wave, Wave) and wave.ordinary_receipts is not None:
            if plan is None:
                self._retired_ordinary_receipts.add(wave.ordinary_receipts)
            self.bot._hsl_planning_wave = replace(wave, ordinary_receipts=None)

    def _freeze_ordinary_plan(self, account, cancels, creates):
        from live import close_replacement_diagnostics
        from utils import utc_ms

        bot = self.bot
        wave = replace(
            bot._hsl_planning_wave,
            plan_symbols=frozenset(order["symbol"] for order in (*cancels, *creates)),
        )
        receipts = wave.ordinary_receipts
        if not isinstance(receipts, OrdinaryReceipts):
            raise RuntimeError("ordinary plan is missing its consumed input receipt")
        changed = self._ordinary_account_fact_changes(account)
        reason = (
            "required_fill_facts_changed"
            if changed == ("required_fills",)
            else "account_facts_changed" if changed else None
        )
        if reason is None:
            reason = self._ordinary_receipt_mismatch(wave, receipts)
        if reason is None and (
            wave.snapped_balance is not None
            and wave.snapped_balance != bot.get_hysteresis_snapped_balance()
        ):
            reason = "account_facts_changed"
        if reason is None and self._raw_balance_changed(wave, ordinary=True):
            reason = "raw_balance_changed"
        if reason is None:
            creates, dropped_exact = self._filter_stale_exact_raw_balance_creates(
                wave, creates
            )
            if dropped_exact:
                if not cancels and not creates:
                    reason = "raw_balance_changed"
                else:
                    wave = replace(
                        self._note_dropped_exact_raw_balance_creates(
                            wave, dropped_exact
                        ),
                        plan_symbols=frozenset(
                            order["symbol"] for order in (*cancels, *creates)
                        ),
                    )
        wave = replace(wave, required_fills=account[3])
        if reason is not None:
            reduced = self._reduce_ordinary_plan(
                cancels, creates, wave, reason, int(utc_ms())
            )
            if reduced is None:
                self._defer_ordinary(
                    reason, phase="after_reconciliation", changed_account_facts=changed
                )
                return None
            cancels, creates, wave = reduced
        if getattr(bot, "_console_close_replacements", None) and not bot.debug_mode:
            run_diagnostic_step(
                "observe reconciled close replacement",
                lambda: close_replacement_diagnostics.observe_reconciled_plan(
                    bot, creates, int(utc_ms())
                ),
            )
        return cancels, creates, bot._current_planning_snapshot, wave

    def _reduce_ordinary_plan(self, cancels, creates, wave, reason, now):
        """Drop all cancels and entries from a churn-invalidated ordinary plan."""
        if reason not in _CHURN_REASONS or not creates:
            return None
        routine_tick = reason in {"raw_balance_changed", "required_fill_facts_changed"}
        if not routine_tick and not self._next_deferral_is_starved():
            return None
        candidates = self._scoped_closes(wave, creates, now)
        if not candidates:
            return None
        # A discarded cancellation may have freed size that Rust allocated to
        # this create. Leave such replacements for normal reconciliation.
        canceled_symbols = {order["symbol"] for order in cancels}
        candidates = [
            order for order in candidates if order["symbol"] not in canceled_symbols
        ]
        if not candidates:
            return None
        current = self.capture()
        candidates = [
            order
            for order in candidates
            if wave.permission(order["symbol"], order["position_side"])
            == current.permission(order["symbol"], order["position_side"])
        ]
        if not candidates:
            return None
        if not routine_tick or len(candidates) != len(creates) or cancels:
            self._defer_ordinary(reason, phase="scoped_close_handoff")
        return [], candidates, replace(wave, close_only=True)

    def schedule_account_reporting(self):
        import asyncio
        from live.state_refresh import publish_protective_account_report

        if self._account_report is not None and self._account_report.done():
            _retrieve_on_shutdown(self._account_report)
            self._account_report = None
        if (
            self._account_report is None
            and getattr(self.bot, "_protective_account_report", None) is not None
            and not self._shutdown_requested()
        ):
            self._account_report = asyncio.create_task(
                publish_protective_account_report(self.bot)
            )

    def _owned_tasks(self):
        return (
            self._ordinary,
            self._account_report,
            *history_tasks(self),
            *self._quote_tasks.values(),
        )

    def pending_tasks(self):
        tasks = [task for task in self._owned_tasks() if task is not None and not task.done()]
        reader = getattr(self, "_reader", None)
        if reader is not None and hasattr(reader, "pending_tasks"):
            tasks.extend(reader.pending_tasks())
        return tasks

    def cancel_inputs(self):
        self._ordinary_quote_retry = None
        for task in self._owned_tasks():
            if task is not None:
                task.cancel()
                task.add_done_callback(_retrieve_on_shutdown)
        reader = getattr(self, "_reader", None)
        if reader is not None:
            reader.cancel_pending()

    async def warmup(self):
        from ccxt.base.errors import NetworkError
        from candlestick_manager import OhlcvFetchError

        try:
            await self.bot.warmup_trading_ready_candles()
        except (NetworkError, OSError, OhlcvFetchError) as exc:
            logging.info(
                "[boot] trading-ready candle warmup skipped | error_type=%s",
                type(exc).__name__,
            )

    async def during_preparation(self, operation):
        """Keep protection scheduled during slow startup preparation."""
        import asyncio
        from ccxt.base.errors import NetworkError
        from live.state_refresh import AuthoritativeSurfaceUnavailable

        # init_markets is reused by hourly maintenance. Once the main owner is
        # running it alone schedules protection; maintenance must remain a reader.
        if self._running:
            return await operation
        task = asyncio.create_task(operation)
        try:
            while not task.done() and not self._shutdown_requested():
                self.poll_inputs()
                if self._schedule_clock() < self._current_io_retry.retry_at:
                    await asyncio.wait((task,), timeout=1.0)
                    continue
                try:
                    try:
                        refreshed = await self.bot.refresh_protective_authoritative_state(
                            require_balance=True
                        )
                    except ExchangeError as exc:
                        if not _is_transient_exchange_read_error(self.bot, exc):
                            raise
                        if not self._record_transient_exchange_error_retry(
                            surface="startup_protection",
                            category="exchange_error",
                            error_type=type(exc).__name__,
                            retry_after=getattr(exc, "retry_after_seconds", 0.0),
                        ):
                            raise
                        await asyncio.wait((task,), timeout=1.0)
                        continue
                    if refreshed:
                        self._transient_exchange_error_failures = 0
                        self.remember_position()
                        self.schedule_history()
                        await self.protect()
                        self.schedule_account_reporting()
                        self._current_io_retry.recover()
                except (
                    NetworkError,
                    AuthoritativeSurfaceUnavailable,
                    MarketSnapshotUnavailable,
                ) as exc:
                    delay = getattr(exc, "retry_after_seconds", 0.0)
                    if isinstance(exc, NetworkError) and delay > 0.0:
                        self._current_io_retry.record_failure(
                            now=self._schedule_clock(),
                            category="exchange_backpressure",
                            error_type=type(exc).__name__,
                            retry_after=delay,
                            execution_delay=float(self.bot.live_value("execution_delay_seconds")),
                        )
                    else:
                        logging.warning(
                            "[risk] hsl startup current I/O unavailable | error_type=%s",
                            type(exc).__name__,
                        )
                await asyncio.wait((task,), timeout=1.0)
            if task.done():
                return task.result()
        finally:
            if not task.done():
                task.cancel()
                task.add_done_callback(_retrieve_on_shutdown)

    def _collect_completed_ordinary(self, now_ms, *, record_expiry=True):
        self._ordinary_recovery_cohort = None
        task, self._ordinary = self._ordinary, None
        started_ms, self._ordinary_started_ms = self._ordinary_started_ms, None
        elapsed_ms = None if started_ms is None else max(0, now_ms - started_ms)
        try:
            result = task.result()
            if result is None:
                self._reset_ordinary_expiry()
            self._ordinary_prep_transient_exchange_error_failures = 0
            return result, elapsed_ms
        except OrdinaryPlanDeferred as exc:
            if exc.reason == "prepared_strategy_inputs_expired" or (
                isinstance(exc, _OrdinaryAccountExpired) and self._ordinary_expiries
            ):
                # Only a separate handoff advances the streak. A retry in
                # this same pass already counted the initial expiry.
                if record_expiry:
                    self._record_ordinary_expiry()
            else:
                self._reset_ordinary_expiry()
            self._defer_ordinary(
                exc.reason, phase="preparation", missing=exc.missing,
                changed_account_facts=exc.changed_account_facts,
            )
            return None, elapsed_ms
        except MarketSnapshotUnavailable:
            self._reset_ordinary_expiry()
            self._defer_ordinary(
                "prepared_market_inputs_unavailable",
                phase="preparation",
                missing=("market_snapshot",),
            )
            return None, elapsed_ms
        except InvalidNonce:
            raise
        except NetworkError as exc:
            self._reset_ordinary_expiry()
            # Preserve exchange-request backoff and time-sync recovery.
            if (
                isinstance(exc, _EXCHANGE_BACKPRESSURE_ERRORS)
                or getattr(exc, "retry_after_seconds", 0.0) > 0.0
            ):
                raise
            self._defer_ordinary("ordinary_transport_unavailable", phase="preparation")
            return None, elapsed_ms
        except ExchangeError as exc:
            self._reset_ordinary_expiry()
            if not _is_transient_exchange_read_error(self.bot, exc):
                raise
            self._ordinary_prep_transient_exchange_error_failures += 1
            retry_after = getattr(exc, "retry_after_seconds", 0.0)
            valid_retry_after = (
                float(retry_after)
                if isinstance(retry_after, (int, float))
                and isfinite(retry_after)
                and retry_after > 0.0
                else 0.0
            )
            if (
                self._ordinary_prep_transient_exchange_error_failures
                > _TRANSIENT_EXCHANGE_ERROR_MAX_RETRIES
            ):
                count = self._ordinary_prep_transient_exchange_error_failures
                self._ordinary_prep_transient_exchange_error_failures = 0
                if valid_retry_after > 0.0:
                    live_value = getattr(self.bot, "live_value", None)
                    execution_delay = (
                        float(live_value("execution_delay_seconds"))
                        if callable(live_value)
                        else 0.0
                    )
                    self._current_io_retry.record_failure(
                        now=self._schedule_clock(),
                        category="exchange_error",
                        error_type=type(exc).__name__,
                        retry_after=valid_retry_after,
                        execution_delay=execution_delay,
                    )
                self._emit_transient_exchange_error_escalated(
                    surface="ordinary_preparation",
                    error_type=type(exc).__name__,
                    retry_count=count,
                )
                raise
            if valid_retry_after > 0.0:
                raise _TransientReadExchangeError(
                    exc, valid_retry_after, surface="ordinary_preparation"
                ) from exc
            self._defer_ordinary("ordinary_transport_unavailable", phase="preparation")
            return None, elapsed_ms
        except RuntimeError as exc:
            self._reset_ordinary_expiry()
            handled, details = self.bot._handle_staged_execution_precondition_error(exc)
            if not handled:
                raise
            self.bot._log_staged_execution_defer(details, ordinary_discard=True)
            return None, elapsed_ms

    async def _service_ordinary(self, plan, timings, *, now):
        import asyncio
        from time import perf_counter
        from passivbot_monitor import clear_close_deferrals
        from utils import utc_ms

        bot = self.bot
        cancels, creates, snapshot, wave = plan
        if not wave.close_only:
            reason = self._account_mismatch_reason(wave, now)
            if reason is None:
                creates, dropped_exact = self._filter_stale_exact_raw_balance_creates(
                    wave, creates
                )
                if dropped_exact:
                    if not cancels and not creates:
                        reason = "raw_balance_changed"
                    else:
                        wave = self._note_dropped_exact_raw_balance_creates(
                            wave, dropped_exact
                        )
            if reason is not None:
                reduced = self._reduce_ordinary_plan(
                    cancels, creates, wave, reason, now
                )
                if reduced is None:
                    return reason
                cancels, creates, wave = reduced
        if wave.close_only:
            from live.planning_snapshot import PlanningSnapshot

            creates = self._scoped_closes(wave, creates, now)
            if not creates:
                return "account_facts_changed"
            symbols = {order["symbol"] for order in creates}
            ledger = bot._ensure_freshness_ledger()
            required = ("balance", "positions", "open_orders")
            snapshot = PlanningSnapshot.capture(
                ts_ms=now,
                exchange=snapshot.exchange,
                user=snapshot.user,
                ledger=ledger,
                required_surfaces=required,
                min_epochs={
                    surface: ledger.surface_epoch(surface) for surface in required
                },
                symbols=symbols,
                market_snapshots=self.quotes,
                market_snapshot_max_age_ms=bot._live_market_snapshot_max_age_ms(),
                account_invalidation_generation=int(
                    getattr(bot, "_account_invalidation_generation", 0)
                ),
            )
            self.bind(wave, (), creates, ordinary=True)
        else:
            self._reset_ordinary_deferrals()
        bot._current_planning_snapshot = snapshot
        started = perf_counter()
        cancel_wave = None
        # Enabled scopes (including coin overrides) retain the legacy handoff.
        # That owner evaluates protection across the account between writes.
        if (
            len(cancels) > 1
            and getattr(getattr(bot, "cca", None), "supports_ordinary_cancel_wave", False)
            and not bot.debug_mode
            and int(bot.live_value("max_n_cancellations_per_batch")) > 1
            and not runtime.enabled(bot)
        ):
            from live import executor
            from live.order_churn_gate import connector_supports_order_churn_gate

            if (
                connector_supports_order_churn_gate(bot)
                and not any(
                    executor._order_is_risk_critical(order) or executor._order_is_panic(order)
                    for order in creates
                )
                and not executor._ordinary_close_priorities(bot, cancels, creates, snapshot)[0]
            ):
                # Only siblings get the extra time bound. The first cancel keeps
                # the established timeout even when the transport limiter is busy.
                delay = max(0.05, float(bot.live_value("execution_delay_seconds")))
                surfaces = bot._ensure_freshness_ledger().surfaces
                oldest_ms = min(
                    surfaces[surface].updated_ms
                    for surface in ("balance", "positions", "open_orders")
                )
                account_time_left = (
                    oldest_ms + bot._live_market_snapshot_max_age_ms() - int(utc_ms())
                ) / 1000
                cancel_wave = OrdinaryCancelWave(
                    tuple(cancels),
                    asyncio.get_running_loop().time() + min(delay, account_time_left),
                )
        self._ordinary_cancel_wave = cancel_wave
        before_execution = monotonic()
        try:
            await bot.execute_order_plan_to_exchange(cancels, creates)
            covered_scopes = (
                {(order["symbol"], order["position_side"]) for order in creates}
                if wave.close_only
                else set(getattr(bot, "_held_close_deferrals", {}).keys())
                - set(wave.omitted_close_scopes)
            )
            run_diagnostic_step(
                "clear recovered close deferrals",
                lambda: clear_close_deferrals(
                    bot, tuple(covered_scopes), before=before_execution
                ),
            )
        finally:
            self._ordinary_cancel_wave = None
            if cancel_wave is not None:
                cancel_wave.confirm(bot)
        if not self._shutdown_requested():
            run_diagnostic_step(
                "record ordinary acceptance",
                lambda: observe_ordinary_acceptance(bot, int(utc_ms())),
            )
            log_process_recovery(bot)
        timings["ordinary_execute"] += int((perf_counter() - started) * 1000)
        return None

    def _describe_ordinary_rejection(self, plan, *, now_ms, handoff, reason):
        cancels, creates = plan[:2]
        return run_diagnostic_step(
            "describe ordinary admission",
            lambda: describe_ordinary_admission(
                self.bot, now_ms=now_ms, handoff=handoff, reason=reason,
                create_count=len(creates), cancel_count=len(cancels),
            ),
        )

    async def cycle(self):
        """One finite production pass; offline scenario stepping uses this same owner.

        Background task ownership spans passes. A caller must not overlap cycles;
        slow ordinary work never becomes a prerequisite for the protective pass.
        """
        import asyncio
        from live.state_refresh import AuthoritativeSurfaceUnavailable

        if self._cycle_running:
            raise RuntimeError("HSL execution cycle is already running")
        self._cycle_running = True
        was_running, self._running = self._running, True
        bot = self.bot
        reports = []
        from utils import utc_ms
        from time import perf_counter

        started_ms = int(utc_ms())
        completed_cycle = False
        history_after_ordinary = False
        recoverable_io_failure = False
        ordinary_executed = False
        retry_after_refresh = False
        pre_read_recovery = False
        timings = dict(authoritative=0, protection=0, ordinary_execute=0)
        cycle_id = None
        ordinary_admission = None
        ordinary_elapsed_ms = None
        completed_receipts = None
        try:
            if self._awaiting_account_confirmation():
                self._reset_ordinary_expiry()
            expiries_before = self._ordinary_expiries
            bot._begin_live_event_cycle(loop_start_ms=started_ms)
            cycle_id = getattr(bot, "_live_event_current_cycle_id", None)
            bot.execution_scheduled = False
            recovery_cohort = self._ordinary_recovery_cohort
            if getattr(bot, "state_change_detected_by_symbol", None):
                recovery_cohort = None
            bot.state_change_detected_by_symbol = set()
            self.poll_inputs()
            plan = None
            preparation = None
            late_calculation = callable(
                getattr(bot, "_prepare_orchestrator_inputs", None)
            ) and runtime.enabled(bot)
            completed_plan = self._ordinary is not None and self._ordinary.done()
            # Retrieve completed failures before any fallible account refresh.
            if completed_plan:
                plan, ordinary_elapsed_ms = self._collect_completed_ordinary(int(utc_ms()))
                if isinstance(plan, _OrdinaryPreparation):
                    preparation, plan = plan, None
                if plan is not None:
                    completed_receipts = plan[3].ordinary_receipts
            protective_work = False
            if self._shutdown_requested():
                return dict(
                    updated=False,
                    ordinary_completed=completed_plan,
                    ordinary_executed=False,
                )
            if plan is not None or (
                preparation is not None
                and not self._refresh_lock.locked()
                and not self._current_account_unavailable(int(utc_ms()))
            ):
                # Preserve the protective opportunity on a still-current
                # cohort before the scheduled account read can block or fail.
                phase_started = perf_counter()
                protective_work = await self.protect(deferred_reports=reports)
                timings["protection"] += int((perf_counter() - phase_started) * 1000)
                if self._shutdown_requested():
                    return dict(
                        updated=False,
                        ordinary_completed=completed_plan,
                        ordinary_executed=False,
                        protective_work=protective_work,
                    )
                if (
                    preparation is not None
                    and not protective_work
                    and self._can_use_late_recovery(preparation, recovery_cohort)
                ):
                    self.poll_inputs()
                    pre_read_recovery = True
                    plan = await self._calculate_ordinary(
                        preparation, recovery_cohort, timings, before_read=True
                    )
                    preparation = None
                    if plan is not None:
                        completed_receipts = plan[3].ordinary_receipts
            if plan is not None:
                gate_ms = int(utc_ms())
                reason = await self._service_ordinary(plan, timings, now=gate_ms)
                ordinary_executed = reason is None
                if reason is not None:
                    account_expired = (
                        reason == "current_account_inputs_unavailable"
                        and self._can_retry_expired_account(plan[3], gate_ms)
                    )
                    # A late recovery is valid only on its original protected
                    # cohort. The next read can outlive its quotes and EMAs.
                    retry_after_refresh = account_expired and not pre_read_recovery
                    if (
                        pre_read_recovery
                        and account_expired
                        and not self._unmet_confirmations()
                        and not bot.state_change_detected_by_symbol
                    ):
                        self._record_ordinary_expiry()
                    ordinary_admission = self._describe_ordinary_rejection(
                        plan, now_ms=gate_ms, handoff="ready_at_entry", reason=reason
                    )
                    if not retry_after_refresh:
                        self._defer_ordinary(reason, phase="after_protection")
            quote_retry, self._ordinary_quote_retry = self._ordinary_quote_retry, None
            if (
                preparation is not None
                and not self._ordinary_expiries
                and not preparation.quotes_reacquired
                and self._ready_ordinary_quotes(preparation) is None
                and self._reusable_strategy(preparation)
            ):
                quote_retry = preparation
                preparation, completed_plan = None, False
            if quote_retry is not None and not self._reusable_strategy(quote_retry):
                self._record_ordinary_expiry()
                self._defer_ordinary("prepared_strategy_inputs_expired", phase="preparation")
                quote_retry = None
            if quote_retry is not None:
                # Renew expired quotes alongside the normal owner read while
                # keeping the completed candle and EMA preparation.
                self._ordinary_started_ms = int(utc_ms())
                self._ordinary = asyncio.create_task(
                    self._reacquire_prepared_quotes(quote_retry)
                )
            phase_started = perf_counter()
            confirming_write = self._awaiting_account_confirmation()
            try:
                refreshed = await bot.refresh_protective_authoritative_state(
                    require_balance=True
                )
            except ExchangeError as exc:
                if not _is_transient_exchange_read_error(bot, exc):
                    raise
                retry_after = getattr(exc, "retry_after_seconds", 0.0)
                raise _TransientReadExchangeError(
                    exc, retry_after if isinstance(retry_after, (int, float)) and isfinite(retry_after) else 0.0
                ) from exc
            timings["authoritative"] = int((perf_counter() - phase_started) * 1000)
            if not refreshed or self._shutdown_requested():
                if retry_after_refresh and not self._shutdown_requested():
                    self._defer_ordinary(
                        "current_account_inputs_unavailable", phase="after_protection"
                    )
                return dict(
                    updated=False,
                    ordinary_completed=completed_plan,
                    ordinary_executed=ordinary_executed,
                    protective_work=protective_work,
                )
            self.remember_position()
            now = self._schedule_clock()
            # A routine Hyperliquid fill fetch shares the order limiter and can
            # replace the consumed receipt while a ready plan waits to submit.
            history_after_ordinary = (
                now >= self._next_history
                and late_calculation
                and bot.exchange == "hyperliquid"
                and (preparation is not None or self._ordinary is not None)
                and self._can_delay_periodic_history(now)
            )
            if not history_after_ordinary:
                self._schedule_periodic_history(now)
            if (
                late_calculation
                and self._ordinary is None
                and preparation is None
                and not self._current_account_unavailable(int(utc_ms()))
            ):
                # A previous write can leave no usable preparation. Start
                # from the confirming account cohort while protection runs.
                self._ordinary_started_ms = int(utc_ms())
                self._ordinary = asyncio.create_task(self._acquire_ordinary_inputs())
            account_cohort = self._ordinary_account_cohort() if late_calculation else None
            phase_started = perf_counter()
            protective_work = (
                await self.protect(deferred_reports=reports) or protective_work
            )
            timings["protection"] += int((perf_counter() - phase_started) * 1000)
            # Recheck a plan blocked only by expiry, or hand off a task that
            # just finished. Both use the protection pass just completed and
            # the same receipt and write admission checks.
            ready_at_tail = (
                not completed_plan
                and self._ordinary is not None
                and self._ordinary.done()
            )
            if (retry_after_refresh or ready_at_tail or preparation is not None) and not self._shutdown_requested():
                self.poll_inputs()  # Surface completed input failures before any write.
                if ready_at_tail:
                    completed_plan = True
                    plan, ordinary_elapsed_ms = self._collect_completed_ordinary(int(utc_ms()))
                    if isinstance(plan, _OrdinaryPreparation):
                        preparation, plan = plan, None
                    if plan is not None:
                        completed_receipts = plan[3].ordinary_receipts
                if preparation is not None:
                    plan = await self._calculate_ordinary(preparation, account_cohort, timings)
                    if plan is not None:
                        completed_receipts = plan[3].ordinary_receipts
                if plan is not None:
                    gate_ms = int(utc_ms())
                    reason = await self._service_ordinary(plan, timings, now=gate_ms)
                    ordinary_executed = reason is None
                    if reason is not None:
                        handoff = "after_protection_calculation" if preparation is not None else (
                            "after_refresh_retry" if retry_after_refresh else "same_cycle"
                        )
                        ordinary_admission = self._describe_ordinary_rejection(
                            plan, now_ms=gate_ms, handoff=handoff, reason=reason
                        )
                        self._defer_ordinary(reason, phase="after_protection")
            if ordinary_executed or confirming_write or self._awaiting_account_confirmation():
                self._reset_ordinary_expiry()
            elif self._ordinary_expiries > expiries_before and not self._shutdown_requested():
                self._check_ordinary_expiry(expiries_before)
            self.schedule_account_reporting()
            if (
                self._ordinary is None
                and self._ordinary_quote_retry is None
                and not self._shutdown_requested()
                and not self._awaiting_account_confirmation()
                and (not late_calculation or not self._current_account_unavailable(int(utc_ms())))
            ):
                self._ordinary_started_ms = int(utc_ms())
                self._ordinary = asyncio.create_task(
                    self._acquire_ordinary_inputs() if late_calculation else self._ordinary_plan()
                )
            completed_cycle = not self._shutdown_requested()
            return dict(
                updated=True,
                ordinary_completed=completed_plan,
                ordinary_executed=ordinary_executed,
                protective_work=protective_work,
                ordinary_confirmation_cleared=(
                    confirming_write and not self._awaiting_account_confirmation()
                ),
            )
        except InvalidNonce:
            raise
        except NetworkError as exc:
            category = (
                "exchange_backpressure"
                if isinstance(exc, _EXCHANGE_BACKPRESSURE_ERRORS)
                else "network"
            )
            retry_after = getattr(exc, "retry_after_seconds", 0.0)
            recoverable_io_failure = (
                history_after_ordinary and category == "network" and (retry_after or 0.0) <= 0.0
            )
            return dict(
                updated=False,
                current_io_unavailable=True,
                transport_failure=(category, type(exc).__name__, retry_after),
            )
        except _TransientReadExchangeError as wrapped:
            exc = wrapped.exc
            retry_after = wrapped.retry_after
            recoverable_io_failure = history_after_ordinary and retry_after <= 0.0
            self._last_transient_exchange_error = exc
            self._last_transient_exchange_error_surface = wrapped.surface
            return dict(
                updated=False,
                current_io_unavailable=True,
                transport_failure=("exchange_error", type(exc).__name__, retry_after),
            )
        except (AuthoritativeSurfaceUnavailable, MarketSnapshotUnavailable) as exc:
            recoverable_io_failure = True
            logging.warning(
                "[risk] hsl current I/O unavailable | error_type=%s", type(exc).__name__
            )
            return dict(updated=False, current_io_unavailable=True)
        finally:
            from passivbot_monitor import observe_held_close_liveness

            if hasattr(bot, "fetched_open_orders"):
                run_diagnostic_step(
                    "observe held close liveness",
                    lambda: observe_held_close_liveness(bot),
                )
            if not completed_cycle:
                self._reset_ordinary_expiry()
                self._ordinary_recovery_cohort = None
            if completed_receipts is not None:
                self._retired_ordinary_receipts.add(completed_receipts)
            self._running = was_running
            self._cycle_running = False
            # Keep expired samples until the newest queued observation is projected.
            self.bot._hsl_pending_diagnostic_samples = []
            try:
                for wave in reports:
                    self.report(wave)
            finally:
                from live.hsl_diagnostics import flush_pending_samples
                run_diagnostic_step("flush queued HSL status", lambda: flush_pending_samples(self.bot))
            if (
                history_after_ordinary
                and (completed_cycle or recoverable_io_failure)
                and not self._shutdown_requested()
            ):
                self._schedule_periodic_history(self._schedule_clock())
            if completed_cycle:
                ordinary_stall = run_diagnostic_step(
                    "record ordinary cycle progress",
                    lambda: observe_ordinary_outer_cycle(
                        bot, int(utc_ms()), accepted=ordinary_executed
                    ),
                )
                try:
                    from live.event_emitters import emit_live_cycle_completed

                    emit_live_cycle_completed(
                        bot,
                        cycle_id=cycle_id,
                        loop_start_ms=started_ms,
                        timings_ms=timings,
                        execution_owner="hsl",
                        ordinary_executed=ordinary_executed,
                        ordinary_admission=ordinary_admission,
                        ordinary_stall=ordinary_stall,
                        ordinary_pending=self._ordinary is not None
                        and not self._ordinary.done(),
                        ordinary_prepare_elapsed_ms=ordinary_elapsed_ms,
                        ordinary_pending_age_ms=(
                            max(0, int(utc_ms()) - self._ordinary_started_ms)
                            if self._ordinary is not None
                            and not self._ordinary.done()
                            and self._ordinary_started_ms is not None
                            else None
                        ),
                    )
                except Exception as exc:
                    logging.debug(
                        "[event] HSL cycle timing unavailable | error_type=%s",
                        type(exc).__name__,
                    )

    def _unmet_confirmations(self):
        bot = self.bot
        pending = getattr(bot, "_authoritative_pending_confirmations", {}) or {}
        if not pending:
            return ()
        return unmet_confirmations(bot._ensure_freshness_ledger(), pending)

    def _awaiting_account_confirmation(self):
        return any(surface != "fills" for surface in self._unmet_confirmations())

    def _execution_delay_seconds(self):
        """Shorten the wait for open-order-only confirmation."""
        bot = self.bot
        unmet = self._unmet_confirmations()
        if unmet:
            return float(
                bot._authoritative_confirmation_retry_delay_seconds(
                    details={"required": list(unmet)}
                )
            )
        return float(bot.live_value("execution_delay_seconds"))

    async def _wait_for_next_cycle(self, result):
        import asyncio

        sleep = self.bot._sleep_unless_shutdown
        delay = max(0.05, self._execution_delay_seconds())
        ordinary = self._ordinary
        if (
            ordinary is None
            or not result["updated"]
            or self._awaiting_account_confirmation()
            # A pass that already consumed its preparation keeps the cadence
            # on no-op plans and repeat deferrals. A fresh confirming read can
            # start the next actionable preparation in that same pass.
            or (result.get("ordinary_completed") and not result.get("ordinary_confirmation_cleared"))
        ):
            await sleep(delay, stage="hsl_execution_delay")
            return
        sleeper = asyncio.create_task(sleep(delay, stage="hsl_execution_delay"))
        try:
            done, _ = await asyncio.wait((ordinary, sleeper), return_when=asyncio.FIRST_COMPLETED)
            if sleeper in done:
                await sleeper
        finally:
            if not sleeper.done():
                sleeper.cancel()
                try:
                    await sleeper
                except asyncio.CancelledError:
                    pass

    def _emit_transient_exchange_error_escalated(
        self, *, surface: str, error_type: str, retry_count: int
    ) -> None:
        from live import event_emitters

        emitted = event_emitters.emit_transient_exchange_error_escalated_event(
            self.bot,
            surface=surface,
            error_type=error_type,
            retry_count=retry_count,
            max_retries=_TRANSIENT_EXCHANGE_ERROR_MAX_RETRIES,
        )
        console_available = getattr(self.bot, "_live_event_console_available", None)
        if not (emitted and callable(console_available) and console_available()):
            logging.error(
                "[risk] transient exchange error persisted after %d failures; escalating | surface=%s error_type=%s",
                retry_count,
                surface,
                error_type,
            )

    def _record_transient_exchange_error_retry(
        self, *, surface: str = "account_refresh", category, error_type, retry_after
    ) -> bool:
        """Record a transient read ExchangeError; return False when sustained failure escalates."""
        self._transient_exchange_error_failures += 1
        self._current_io_retry.record_failure(
            now=self._schedule_clock(),
            category=category,
            error_type=error_type,
            retry_after=retry_after,
            execution_delay=float(self.bot.live_value("execution_delay_seconds")),
        )
        if self._transient_exchange_error_failures > _TRANSIENT_EXCHANGE_ERROR_MAX_RETRIES:
            count = self._transient_exchange_error_failures
            self._transient_exchange_error_failures = 0
            self._emit_transient_exchange_error_escalated(
                surface=surface,
                error_type=error_type,
                retry_count=count,
            )
            return False
        return True

    async def run(self):
        """Serialized writes with periodic protection while preparation is pending."""
        from utils import utc_ms

        bot = self.bot
        if self._running:
            raise RuntimeError("HSL execution owner is already running")
        self._running = True
        try:
            while not self._shutdown_requested():
                retry_delay = self._current_io_retry.retry_at - self._schedule_clock()
                if retry_delay > 0.0:
                    await bot._sleep_unless_shutdown(retry_delay, stage="current_io_retry")
                    continue
                started = int(utc_ms())

                try:
                    result = await self.cycle()
                    guard = getattr(bot, "_create_failure_guard", None)
                    if guard is not None and not self._shutdown_requested():
                        guard.check(bot)
                except (ExchangeError, InvalidNonce) as exc:
                    if self._shutdown_requested():
                        break
                    if not await bot._maybe_recover_exchange_time_sync(
                        exc, source="run_execution_loop"
                    ):
                        raise
                    bot._health_errors += 1
                    await bot._sleep_unless_shutdown(0.5, stage="exchange_time_sync")
                    continue
                if transport_failure := result.get("transport_failure"):
                    category, error_type, retry_after = transport_failure
                    if category == "exchange_error":
                        exc = self._last_transient_exchange_error
                        surface = getattr(
                            self, "_last_transient_exchange_error_surface", "account_refresh"
                        )
                        self._last_transient_exchange_error = None
                        self._last_transient_exchange_error_surface = "account_refresh"
                        if surface == "ordinary_preparation":
                            # Ordinary preparation already tracks its own bounded streak
                            # independently of healthy account cycles; honor Retry-After here.
                            self._current_io_retry.record_failure(
                                now=self._schedule_clock(),
                                category=category,
                                error_type=error_type,
                                retry_after=retry_after,
                                execution_delay=float(self.bot.live_value("execution_delay_seconds")),
                            )
                            continue
                        if not self._record_transient_exchange_error_retry(
                            surface=surface,
                            category=category,
                            error_type=error_type,
                            retry_after=retry_after,
                        ):
                            raise (exc if exc is not None else ExchangeError(error_type))
                        continue
                    self._transient_exchange_error_failures = 0
                    self._last_transient_exchange_error = None
                    self._current_io_retry.record_failure(
                        now=self._schedule_clock(),
                        category=category,
                        error_type=error_type,
                        retry_after=retry_after,
                        execution_delay=float(bot.live_value("execution_delay_seconds")),
                    )
                    continue
                if result["updated"]:
                    self._transient_exchange_error_failures = 0
                    self._last_transient_exchange_error = None
                    self._current_io_retry.recover()
                if not result["updated"] and not result.get("current_io_unavailable"):
                    await bot._sleep_unless_shutdown(0.5, stage="hsl_current_inputs")
                    continue
                bot._last_loop_duration_ms = int(utc_ms()) - started
                bot._maybe_log_health_summary()
                try:
                    bot._maybe_log_trailing_status()
                except Exception as exc:
                    logging.debug(
                        "[trailing] status presentation failed | error_type=%s",
                        type(exc).__name__,
                    )
                from live.events import run_diagnostic_step

                run_diagnostic_step(
                    "unstuck status", lambda: bot._maybe_log_unstuck_status()
                )
                await self._wait_for_next_cycle(result)
        finally:
            self._running = False
            self.cancel_inputs()


def _retrieve_on_shutdown(task):
    if not task.cancelled():
        error = task.exception()
        if error is not None:
            logging.error(
                "[risk] hsl background task failed during shutdown | error_type=%s",
                type(error).__name__,
            )
