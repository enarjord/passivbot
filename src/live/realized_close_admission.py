"""Account reservation for close creates at the guarded transport boundary."""

import asyncio
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import logging
import math
import time

from ccxt.base.errors import (
    DDoSProtection,
    ExchangeError,
    InsufficientFunds,
    InvalidNonce,
    NetworkError,
    NotSupported,
    OnMaintenance,
    OrderNotFound,
    RateLimitExceeded,
)
import passivbot_rust as native

from fill_events_manager import _read_fill_raw
from live import event_emitters, reconciler
from live.event_bus import EventTypes, ReasonCodes
from live.events import run_diagnostic_step
from live.freshness import ACCOUNT_SURFACES, FreshnessLedger
from passivbot_exceptions import FatalBotException

LOOKUP_INTERVAL_SECONDS = 5.0
LOOKUP_TIMEOUT_SECONDS = 3.0
RECOVERY_DIAGNOSTIC_INTERVAL_SECONDS = 300.0
LOOKUP_HISTORY_LIMIT = 50
LOOKUP_HISTORY_OVERLAP_MS = 60_000
RESERVATION_EXPIRY_SECONDS = 600
RESERVATION_MAX_AGE_SECONDS = 1_800
CLEAN_REFRESHES_REQUIRED = 3


class _ReservationEvidenceError(ValueError):
    def __init__(self, reason_code, symbol=None):
        super().__init__(reason_code)
        self.reason_code = reason_code
        self.symbol = symbol


def _order_key(order):
    return (
        order["symbol"], order["position_side"], order["pb_order_type"],
        abs(order["qty"]), order["price"], order["type"],
    )


@dataclass(frozen=True)
class Allocation:
    """Economic authority bound to the exact Rust output and account cohort."""

    snapshot: object
    cap: float | None
    headroom: Fraction | None
    overruns: dict
    post_only: bool
    market_slippage_fraction: float
    symbols: dict
    losses: dict
    priority: dict
    fill_cutoff_ms: int
    balance_raw: float


def _executable_close_qty(row, qty_abs):
    signed = row["final_qty"]
    if signed == 0:
        signed = -1.0 if row["pside"] == "long" else 1.0
    return math.copysign(qty_abs, signed)


def _project_executable_close(inputs, symbol, row, qty_abs, price):
    """Project loss for the close that exchange finalization will submit."""
    policy = inputs["global"]
    try:
        projected = json.loads(
            native.project_close_reservation_json(
                json.dumps(
                    {
                        "pside": row["pside"],
                        "qty": _executable_close_qty(row, qty_abs),
                        "price": price,
                        "execution_type": row["execution_type"],
                        "post_only": policy["limit_orders_post_only"],
                        "position": symbol[row["pside"]]["position"],
                        "order_book": symbol["order_book"],
                        "exchange": symbol["exchange"],
                        "market_order_slippage_fraction": policy.get(
                            "market_order_slippage_fraction", 0.0
                        ),
                        "loss_gate_enabled": policy["loss_gate_enabled"],
                        "loss_gate_max_drawdown_fraction": policy[
                            "loss_gate_max_drawdown_fraction"
                        ],
                    },
                    allow_nan=False,
                )
            )
        )
        loss = projected["estimated_loss"]
        execution_price = projected["execution_price"]
        if (
            type(loss) not in (int, float)
            or type(execution_price) not in (int, float)
            or not math.isfinite(loss)
            or loss < 0
            or not math.isfinite(execution_price)
            or execution_price <= 0
        ):
            raise ValueError("non-finite executable close projection")
    except FatalBotException:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise FatalBotException(
            "Cannot project realized close loss at the venue-executable price"
        ) from exc
    return projected


def _close_allocation_identity(symbol, row):
    # A keep contributes its loss to the batch but can never authorize a
    # create. Only unbound allocations share the six-field create key.
    key = (
        symbol,
        row["pside"],
        row["order_type"],
        abs(row["final_qty"]),
        row["price"],
        row["execution_type"],
    )
    return (*key, row["keep_order_ref"]) if "keep_order_ref" in row else key


def _match_executable_close(row, symbol, orders, consumed):
    candidates = []
    for order in orders:
        if id(order) in consumed or order.get("reduce_only") is not True:
            continue
        if (
            order.get("symbol") == symbol
            and order.get("position_side") == row["pside"]
            and order.get("pb_order_type") == row["order_type"]
            and order.get("type") == row["execution_type"]
            and order.get("keep_order_ref") == row.get("keep_order_ref")
        ):
            candidates.append(order)
    exact = [
        order
        for order in candidates
        if order["price"] == row["price"] and abs(order["qty"]) == abs(row["final_qty"])
    ]
    if len(exact) == 1:
        return exact[0]
    same_price = [order for order in candidates if order["price"] == row["price"]]
    if len(same_price) == 1 and abs(same_price[0]["qty"]) < abs(row["final_qty"]):
        return same_price[0]
    return None


def allocations_for_executable_orders(bot, inputs, allocations, executable_orders):
    """Point each admitted close at the price and size that can be submitted.

    Hyperliquid significant-figure rounding, and the reduce-only position cap,
    both run after the native batch is validated. Reproject loss at the price
    exchange finalization will submit, before `bind` records that identity.
    Leave every order unchanged: finalization is the only rounding pass, and
    that rounding is not idempotent. Native rows that collapse onto one
    executable identity stay unchanged and fail closed.
    """
    if not isinstance(allocations, list):
        return allocations
    symbols = {row["symbol_idx"]: row for row in inputs["symbols"]}
    located = []
    for symbol, orders in executable_orders.items():
        for order in orders:
            if isinstance(order, dict):
                located.append((symbol, order))
    originals = [dict(row) if isinstance(row, dict) else row for row in allocations]
    adjusted = [dict(row) if isinstance(row, dict) else row for row in originals]
    consumed = set()
    for index, row in enumerate(adjusted):
        if not isinstance(row, dict) or row.get("outcome") == "blocked":
            continue
        symbol_row = symbols.get(row.get("symbol_idx"))
        if symbol_row is None:
            continue
        symbol = symbol_row["symbol"]
        order = _match_executable_close(
            row, symbol, [item[1] for item in located], consumed
        )
        if order is None:
            continue
        bucket = next(bucket for bucket, candidate in located if candidate is order)
        if "keep_order_ref" in order:
            # This exact price is already on the venue. Never round it again.
            consumed.add(id(order))
            continue
        new_price = bot._venue_executable_price(bucket, order.get("side"), order["price"])
        new_qty = abs(order["qty"])
        consumed.add(id(order))
        if (
            isinstance(new_price, bool)
            or not isinstance(new_price, (int, float))
            or not math.isfinite(new_price)
            or new_price <= 0
        ):
            raise FatalBotException(
                "Venue-executable close price is not a positive finite number"
            )
        if new_qty == 0 or (
            new_price == row["price"] and new_qty == abs(row["final_qty"])
        ):
            continue
        projected = _project_executable_close(
            inputs, symbol_row, row, new_qty, new_price
        )
        updated = dict(row)
        updated["price"] = new_price
        updated["final_qty"] = _executable_close_qty(row, new_qty)
        updated["estimated_loss"] = projected["estimated_loss"]
        updated["execution_price"] = projected["execution_price"]
        adjusted[index] = updated

    # A rounded price can land on another close. Those native identities no
    # longer describe one submitted order, so neither is rewritten.
    for _ in range(len(adjusted) + 1):
        groups = {}
        for index, row in enumerate(adjusted):
            if not isinstance(row, dict) or row.get("outcome") == "blocked":
                continue
            symbol_row = symbols.get(row.get("symbol_idx"))
            if symbol_row is None:
                continue
            key = _close_allocation_identity(symbol_row["symbol"], row)
            groups.setdefault(key, []).append(index)
        duplicates = [
            index for indexes in groups.values() if len(indexes) > 1 for index in indexes
        ]
        if not duplicates:
            break
        changed = False
        for index in duplicates:
            if adjusted[index] != originals[index]:
                adjusted[index] = originals[index]
                changed = True
        if not changed:
            raise FatalBotException("Native loss allocation repeated a close identity")
    else:
        raise FatalBotException("Native loss allocation repeated a close identity")

    return adjusted


def bind(bot, inputs, allocations, snapshot):
    """Preserve the budget and accepted close identities from the Rust batch."""
    policy = inputs["global"]
    bot._realized_close_allocation = None
    gate_enabled = policy["loss_gate_enabled"]
    if not gate_enabled and not policy["auto_unstuck_allowed"]:
        return
    balance_raw = inputs["balance_raw"]
    if (
        isinstance(balance_raw, bool)
        or not isinstance(balance_raw, (int, float))
        or not math.isfinite(balance_raw)
        or balance_raw <= 0
    ):
        raise FatalBotException(
            "Realized close allocation requires a positive finite raw balance"
        )
    balance_raw = float(balance_raw)
    cap = policy["loss_gate_max_drawdown_fraction"]
    memory = bot._realized_loss_memory_diagnostics
    headroom = None
    if gate_enabled:
        # A degraded planner may intentionally submit a zero cap while the
        # drawdown is unobservable. Zero cap buys no loss-spending permission.
        headroom = (
            Fraction()
            if cap == 0 or ("drawdown" in memory and memory["drawdown"] is None)
            else Fraction(
                native.calc_loss_gate_headroom_v9(
                    balance_raw, True, cap, policy["realized_pnl_drawdown"]
                )
            )
        )
    symbols_by_idx = {row["symbol_idx"]: row for row in inputs["symbols"]}
    losses = {}
    priorities = {}
    overruns = {}
    reserved = Fraction()
    for index, row in enumerate(allocations):
        if row["outcome"] == "blocked":
            continue
        symbol = symbols_by_idx[row["symbol_idx"]]["symbol"]
        key = _close_allocation_identity(symbol, row)
        if key in losses:
            raise FatalBotException("Native loss allocation repeated a close identity")
        loss = Fraction(row["estimated_loss"])
        losses[key] = loss
        priorities[key] = index
        after = reserved + loss
        if headroom is not None and reserved < headroom < after:
            overruns[key] = after - headroom
        reserved = after
    bot._realized_close_allocation = Allocation(
        snapshot,
        cap,
        headroom,
        overruns,
        policy["limit_orders_post_only"],
        policy.get("market_order_slippage_fraction", 0.0),
        {row["symbol"]: row for row in inputs["symbols"]},
        losses,
        priorities,
        memory["now"],
        balance_raw,
    )


@dataclass(frozen=True)
class TerminalConfirmation:
    ledger: FreshnessLedger
    epoch: int
    previous_fill_generation: int


@dataclass
class AbsenceEvidence:
    """Count independently refreshed, authoritative open-order and fill pairs."""

    ledger: FreshnessLedger | None = None
    revisions: tuple[int, int] = (0, 0)
    fill_completed_ms: int = 0
    clean_refreshes: int = 0
    confirmed_entry_qty: Fraction = Fraction(0)

    def observe(
        self,
        bot,
        *,
        fill_interval,
        refresh_after_ms,
        since_ms,
        symbol,
        pside,
        client_id,
        exchange_id,
        wire_symbol=None,
        submitted_close_at_ms=None,
        confirmed_entry_qty=Fraction(0),
    ):
        if fill_interval is None or fill_interval[0] <= refresh_after_ms:
            return
        ledger = bot._ensure_freshness_ledger()
        if self.ledger is not ledger:
            self.ledger = ledger
            self.revisions = (0, 0)
            self.fill_completed_ms = 0
            self.clean_refreshes = 0
        surfaces = tuple(ledger.surfaces[name] for name in ("open_orders", "fills"))
        revisions = tuple(state.revision for state in surfaces)
        pending = bot._authoritative_pending_confirmations
        if (
            not self.fill_completed_ms < fill_interval[1] <= surfaces[1].updated_ms
            or surfaces[0].updated_ms <= refresh_after_ms
            or any(
                state.epoch < max(1, pending.get(state.name, 0)) for state in surfaces
            )
            or any(new <= old for new, old in zip(revisions, self.revisions))
        ):
            return
        self.revisions = revisions
        self.fill_completed_ms = fill_interval[1]
        manager = getattr(bot, "_pnls_manager", None)
        orders = getattr(bot, "fetched_open_orders", None)
        if (
            manager is None
            or not isinstance(orders, list)
            or not manager.get_coverage_status(start_ms=since_ms)["ready"]
        ):
            self.clean_refreshes = 0
            return
        canonical_id = reconciler.canonical_passivbot_custom_id(client_id)

        close_side = "sell" if pside == "long" else "buy"
        entry_side = "buy" if pside == "long" else "sell"

        def matches_or_ambiguous(observed_client, order_ids, *, possible=True):
            observed_canonical = reconciler.canonical_passivbot_custom_id(
                observed_client
            )
            return (
                bool(client_id and observed_client == client_id)
                or bool(canonical_id and observed_canonical == canonical_id)
                or bool(exchange_id and exchange_id in order_ids)
                # Without an exact comparable identity, same-scope activity
                # cannot establish that the submitted close was absent.
                or (possible and not observed_client and (not exchange_id or not order_ids))
            )

        def could_be_submitted_close(fill):
            if submitted_close_at_ms is None:
                return True
            qty = getattr(fill, "qty", None) or 0.0
            wrong_sign = qty > 0.0 if close_side == "sell" else qty < 0.0
            return (
                fill.timestamp >= submitted_close_at_ms
                and getattr(fill, "side", None) != entry_side
                and not wrong_sign
            )

        def conflicting_fills():
            # Only a position-confirmed entry partial can be present in an
            # otherwise clean read. Close attempts always require full absence.
            remaining = confirmed_entry_qty
            for fill in manager.get_events(start_ms=since_ms):
                if fill.symbol not in {symbol, wire_symbol} or fill.position_side != pside:
                    continue
                ids = set(fill_exchange_order_ids(fill))
                if not matches_or_ambiguous(
                    fill.client_order_id, ids,
                    possible=bool(fill.client_order_id) or could_be_submitted_close(fill),
                ):
                    continue
                if not remaining or fill.side != entry_side or len(ids) > 1:
                    return True
                row = dict(id=next(iter(ids), ""), clientOrderId=fill.client_order_id)
                if not reconciler._row_has_identity((exchange_id, canonical_id), row):
                    return True
                remaining -= Fraction(str(abs(fill.qty)))
            return remaining != 0

        if self.confirmed_entry_qty != confirmed_entry_qty:
            self.clean_refreshes = 0
            self.confirmed_entry_qty = confirmed_entry_qty
        if any(
            not isinstance(row, dict)
            or row.get("position_side") in (None, pside)
            and row.get("symbol") == symbol
            and matches_or_ambiguous(
                reconciler.extract_order_custom_id(row),
                {reconciler.extract_order_exchange_id(row)} - {None, ""},
                possible=(
                    submitted_close_at_ms is None
                    or row.get("side") != entry_side
                ),
            )
            for row in orders
        ) or conflicting_fills():
            self.clean_refreshes = 0
        else:
            self.clean_refreshes = min(
                CLEAN_REFRESHES_REQUIRED, self.clean_refreshes + 1
            )
        return self.clean_refreshes >= CLEAN_REFRESHES_REQUIRED


@dataclass
class SubmittedClose:
    symbol: str
    pside: str
    client_id: str
    qty: Fraction
    loss: Fraction
    price: float
    route: str
    post_only: bool
    unstuck: bool
    timestamp: int
    wire_client_id: str
    exchange_id: str = ""
    submission_complete: bool = False
    terminal_fill_qty: Fraction | None = None
    confirmation: TerminalConfirmation | None = None
    next_lookup: float = 0.0
    lookup_index: int = 0
    submitted_monotonic: float = field(default_factory=time.monotonic)
    completed_ms: int = 0
    absence: AbsenceEvidence = field(default_factory=AbsenceEvidence)


def _attempts(bot):
    # The write guard outlives a bot's in-process restart. Exact observed
    # attempts remain unresolved until current account and fill truth settle.
    guard = bot._create_failure_guard
    if not hasattr(guard, "realized_close_attempts"):
        guard.realized_close_attempts = {}
    return guard.realized_close_attempts


def _native_order_type(order):
    from passivbot import custom_id_has_explicit_passivbot_marker, custom_id_to_snake

    custom_id = reconciler.extract_order_custom_id(order)
    if custom_id and custom_id_has_explicit_passivbot_marker(custom_id):
        return custom_id_to_snake(custom_id)
    return str(order.get("pb_order_type") or "")


def _identity(order):
    return (
        order["symbol"],
        reconciler.canonical_passivbot_custom_id(reconciler.extract_order_custom_id(order)),
    )


def _project_loss(allocation, symbol, pside, remaining, price, route, *, post_only):
    inputs = allocation.symbols[symbol]
    position = inputs[pside]["position"]
    size = position["size"]
    if size == 0.0:
        # A reduce-only order cannot fill while this position is flat.
        return Fraction()
    projected = json.loads(native.project_close_reservation_json(json.dumps({
        "pside": pside,
        "qty": math.copysign(min(float(remaining), abs(size)), -size),
        "price": price,
        "execution_type": route,
        "post_only": post_only,
        "position": position,
        "order_book": inputs["order_book"],
        "exchange": inputs["exchange"],
        "market_order_slippage_fraction": allocation.market_slippage_fraction,
        "loss_gate_enabled": True,
        "loss_gate_max_drawdown_fraction": allocation.cap,
    }, allow_nan=False)))
    return Fraction(projected["estimated_loss"])


def _project_resting(allocation, order, remaining):
    symbol = order["symbol"]
    pside = order.get("position_side")
    if pside not in ("long", "short") or order.get("side") != ("sell" if pside == "long" else "buy"):
        raise _ReservationEvidenceError(
            ReasonCodes.REALIZED_CLOSE_CONFLICTING_RESTING_SIDE, symbol
        )
    execution_type = order.get("type")
    if not isinstance(execution_type, str) or execution_type.lower() != "limit":
        raise _ReservationEvidenceError(
            ReasonCodes.REALIZED_CLOSE_UNKNOWN_RESTING_EXECUTION_TYPE, symbol
        )
    # A limit still on the open-order surface is resting liquidity.
    try:
        return _project_loss(
            allocation, symbol, pside, remaining, order["price"], "limit",
            post_only=True,
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise _ReservationEvidenceError(
            ReasonCodes.REALIZED_CLOSE_INVALID_RESTING_ORDER, symbol
        ) from exc


def spends_headroom(bot, order, *, resting=False):
    """Treat a close with missing projection authority as budget-consuming."""
    allocation = getattr(bot, "_realized_close_allocation", None)
    if (
        allocation is None or allocation.headroom is None
        or allocation.snapshot is not getattr(bot, "_current_planning_snapshot", None)
    ):
        return True
    try:
        if resting:
            remaining = reconciler.extract_order_remaining_qty(order)
            return remaining is None or bool(_project_resting(allocation, order, remaining))
        return bool(allocation.losses[_order_key(order)])
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return True


def _matches_attempt(attempt, order):
    if not isinstance(order, dict) or order.get("symbol") != attempt.symbol:
        return False
    client_id = _identity(order)[1]
    exchange_id = reconciler.extract_order_exchange_id(order)
    if client_id and client_id != attempt.client_id:
        return False
    if exchange_id and attempt.exchange_id and exchange_id != attempt.exchange_id:
        return False
    return (
        client_id == attempt.client_id
        or bool(attempt.exchange_id and exchange_id == attempt.exchange_id)
    )


def _working_attempt_order(bot, attempt):
    snapshot = getattr(bot, "open_orders", None)
    orders = snapshot.get(attempt.symbol) if isinstance(snapshot, dict) else None
    if not isinstance(orders, list):
        return None
    reduce_only_resolver = getattr(
        bot, "_canonical_open_order_reduce_only", reconciler.extract_order_reduce_only
    )
    for row in orders:
        if not isinstance(row, dict):
            continue
        if (
            row.get("symbol") == attempt.symbol
            and row.get("position_side") == attempt.pside
            and _matches_attempt(attempt, row)
            and reduce_only_resolver(row) is True
            and reconciler.extract_order_remaining_qty(row) is not None
        ):
            return row
    return None


def _attempt_is_working(bot, attempt):
    snapshot = getattr(bot, "open_orders", None)
    orders = snapshot.get(attempt.symbol) if isinstance(snapshot, dict) else None
    return isinstance(orders, list) and any(
        _matches_attempt(attempt, row) and row.get("position_side") == attempt.pside
        for row in orders
    )


def matches_tracked_unstuck(bot, order):
    """Return True when ``order`` matches an active tracked unstuck submission."""
    if not isinstance(order, dict):
        return False
    attempts = getattr(
        getattr(bot, "_create_failure_guard", None), "realized_close_attempts", None
    )
    if not isinstance(attempts, dict) or not attempts:
        return False
    order_pside = str(order.get("position_side") or "").strip().lower()
    order_side = str(order.get("side") or "").strip().lower()
    return any(
        attempt.unstuck
        and (not order_pside or attempt.pside == order_pside)
        and (
            order_side not in ("buy", "sell")
            or order_side == ("sell" if attempt.pside == "long" else "buy")
        )
        and _matches_attempt(attempt, order)
        for attempt in attempts.values()
    )


def fill_exchange_order_ids(fill):
    # A trade's id is its execution identity, separate from its order identity.
    for source in _read_fill_raw(fill) or ():
        if not isinstance(source, dict):
            continue
        data = source.get("data") or {}
        if not isinstance(data, dict):
            continue
        for row in (data, data.get("info") or {}):
            if not isinstance(row, dict):
                continue
            for key in ("order", "orderId", "ordId", "order_id", "oid"):
                if row.get(key) not in (None, ""):
                    yield str(row[key])


def _require_terminal_confirmation(bot, attempt, *, request_confirmation=True):
    ledger = bot._ensure_freshness_ledger()
    target_epoch = ledger.epoch + 1
    attempt.confirmation = TerminalConfirmation(
        ledger, target_epoch, getattr(bot, "_trailing_fill_refresh_started_generation", 0)
    )
    if not request_confirmation:
        return
    requester = getattr(bot, "_request_authoritative_confirmation", None)
    if not callable(requester):
        return
    from live.executor import _callable_accepts_keyword

    if _callable_accepts_keyword(requester, "min_epoch"):
        requester(ACCOUNT_SURFACES, min_epoch=target_epoch)
    else:
        requester(ACCOUNT_SURFACES)


def _same_fill_qty(allocation, attempt, observed, expected, *, bot=None):
    if observed == expected:
        return True
    if min(observed, expected) <= 0:
        return False
    step = None
    if allocation is not None and attempt.symbol in allocation.symbols:
        step = allocation.symbols[attempt.symbol]["exchange"]["qty_step"]
    elif bot is not None:
        qty_steps = getattr(bot, "qty_steps", None)
        if isinstance(qty_steps, dict):
            step = qty_steps.get(attempt.symbol)
    if (
        type(step) not in (int, float)
        or not math.isfinite(step)
        or step <= 0
    ):
        return False
    # Canonical fills can sum venue quantities in binary floats. Accept only
    # representation error well below one executable lot.
    precision = min(math.ulp(float(expected)) * 4.0, step / 1024.0)
    return abs(observed - expected) <= Fraction(precision)


def _terminal_confirmed(bot, allocation, attempt, filled):
    if attempt.terminal_fill_qty is None or not _same_fill_qty(
        allocation, attempt, filled, attempt.terminal_fill_qty, bot=bot
    ):
        return False
    confirmation = attempt.confirmation
    if confirmation is None:
        return False
    ledger = confirmation.ledger
    return (
        ledger is bot._ensure_freshness_ledger()
        and all(ledger.surface_epoch(surface) >= confirmation.epoch for surface in ACCOUNT_SURFACES)
        and getattr(bot, "_hsl_fill_capture_interval", None) is not None
        and getattr(bot, "_trailing_fill_refresh_generation", 0) > confirmation.previous_fill_generation
    )


def _sum_attempt_fills(events, attempts):
    filled = {key: Fraction() for key in attempts}
    attempts_by_order_id = {
        (attempt.symbol, attempt.exchange_id): key
        for key, attempt in attempts.items()
        if attempt.exchange_id
    }
    if len(attempts_by_order_id) != sum(
        bool(attempt.exchange_id) for attempt in attempts.values()
    ):
        raise _ReservationEvidenceError(
            ReasonCodes.REALIZED_CLOSE_DUPLICATE_EXCHANGE_ORDER_ID
        )
    seen_fills = set()
    for fill in events:
        client_id = reconciler.canonical_passivbot_custom_id(fill.client_order_id)
        key = (fill.symbol, client_id)
        if key in attempts or (attempts_by_order_id and not client_id):
            order_ids = set(fill_exchange_order_ids(fill))
            if not client_id and len(order_ids) == 1:
                key = attempts_by_order_id.get((fill.symbol, next(iter(order_ids))))
            elif key in attempts and order_ids:
                exchange_id = attempts[key].exchange_id
                if exchange_id and exchange_id not in order_ids:
                    raise _ReservationEvidenceError(
                        ReasonCodes.REALIZED_CLOSE_CONFLICTING_FILL_IDENTITY, fill.symbol
                    )
                if len(order_ids) > 1:
                    # Canonical fills may coalesce multiple real orders into
                    # one quantity and a representative client ID.
                    raise _ReservationEvidenceError(
                        ReasonCodes.REALIZED_CLOSE_AMBIGUOUS_FILL_IDENTITY, fill.symbol
                    )
        if key in attempts and fill.id not in seen_fills:
            attempt = attempts[key]
            if (
                fill.position_side == attempt.pside
                and fill.timestamp >= attempt.timestamp - LOOKUP_HISTORY_OVERLAP_MS
            ):
                filled[key] += Fraction(str(abs(fill.qty)))
                seen_fills.add(fill.id)
    return filled


def _prune_settled_attempts(bot, attempts, ledger):
    """Prune working or authoritatively confirmed terminal attempts during recovery."""
    pending = getattr(bot, "_authoritative_pending_confirmations", None) or {}
    open_orders_confirmed = ledger.surface_epoch("open_orders") >= int(
        pending.get("open_orders", 0) or 0
    )
    if open_orders_confirmed:
        for key, attempt in list(attempts.items()):
            if not attempt.submission_complete or attempt.terminal_fill_qty is not None:
                continue
            working = _working_attempt_order(bot, attempt)
            if working is None:
                continue
            if attempt.unstuck and not _native_order_type(working).startswith(
                "close_unstuck_"
            ):
                # Keep the attempt as the sole source of unstuck classification
                # when the venue stripped the client order ID from open orders.
                continue
            del attempts[key]
    if not attempts:
        return
    manager = getattr(bot, "_pnls_manager", None)
    if manager is None or not callable(getattr(manager, "get_events", None)):
        return
    allocation = getattr(bot, "_realized_close_allocation", None)
    fill_interval = getattr(bot, "_hsl_fill_capture_interval", None)
    exchange_time = getattr(bot, "get_exchange_time", None)
    end_ms = max(
        fill_interval[1]
        if isinstance(fill_interval, tuple) and len(fill_interval) >= 2
        else 0,
        allocation.fill_cutoff_ms if allocation is not None else 0,
        int(exchange_time()) if callable(exchange_time) else 0,
    )
    start_ms = max(
        0,
        min(attempt.timestamp for attempt in attempts.values())
        - LOOKUP_HISTORY_OVERLAP_MS,
    )
    try:
        events = manager.get_events(start_ms=start_ms, end_ms=end_ms)
        filled = _sum_attempt_fills(events, attempts)
    except (_ReservationEvidenceError, AttributeError, KeyError, TypeError, ValueError):
        return
    for key, attempt in list(attempts.items()):
        if not attempt.submission_complete or _attempt_is_working(bot, attempt):
            continue
        fully_filled = _same_fill_qty(
            allocation, attempt, filled[key], attempt.qty, bot=bot
        )
        if (attempt.terminal_fill_qty is None and fully_filled) or _terminal_confirmed(
            bot, allocation, attempt, filled[key]
        ):
            del attempts[key]


_TERMINAL_ZERO_REMAINING_STATUSES = frozenset(
    {"expired", "canceled", "cancelled", "failed", "rejected"}
)
_INCREMENTAL_FILL_FIELDS = frozenset({"fillSz"})


def _same_evidence_qty(
    observed: Fraction,
    expected: Fraction,
    *,
    bot=None,
    allocation=None,
    attempt=None,
) -> bool:
    if attempt is None:
        return observed == expected
    return _same_fill_qty(allocation, attempt, observed, expected, bot=bot)


def _row_raw_fill_contradicts_filled(
    row: dict,
    filled: Fraction,
    *,
    bot=None,
    allocation=None,
    attempt=None,
) -> bool:
    from live import executor

    for source in (row, row.get("info")):
        if not isinstance(source, dict):
            continue
        for key in executor._WRITE_REPLY_FILL_FIELDS:
            value = source.get(key)
            if value in (None, ""):
                continue
            if source is not row and key == "filled" and isinstance(value, dict):
                if filled == 0:
                    return True
                value = value.get("totalSz")
                if value in (None, ""):
                    return True
            if isinstance(value, bool):
                return True
            try:
                quantity = Decimal(str(value))
            except InvalidOperation:
                return True
            if not quantity.is_finite() or quantity < 0:
                return True
            raw_qty = Fraction(quantity)
            if key in _INCREMENTAL_FILL_FIELDS:
                if filled == 0:
                    if raw_qty != 0:
                        return True
                elif raw_qty > filled and not _same_evidence_qty(
                    raw_qty, filled, bot=bot, allocation=allocation, attempt=attempt
                ):
                    return True
            elif not _same_evidence_qty(
                raw_qty, filled, bot=bot, allocation=allocation, attempt=attempt
            ):
                return True
    return False


def _row_remaining_contradicts_filled(
    row: dict,
    filled: Fraction,
    *,
    status: str,
    bot=None,
    allocation=None,
    attempt=None,
) -> bool:
    remaining, amount = row.get("remaining"), row.get("amount")
    if remaining in (None, "") or amount in (None, ""):
        return False
    if isinstance(remaining, bool) or isinstance(amount, bool):
        return True
    try:
        rem_dec = Decimal(str(remaining))
        amt_dec = Decimal(str(amount))
    except InvalidOperation:
        return True
    if (
        not (rem_dec.is_finite() and amt_dec.is_finite())
        or amt_dec <= 0
        or rem_dec < 0
        or rem_dec > amt_dec
    ):
        return True
    amt_frac = Fraction(amt_dec)
    derived_filled = amt_frac - Fraction(rem_dec)
    if _same_evidence_qty(
        derived_filled, filled, bot=bot, allocation=allocation, attempt=attempt
    ):
        return False
    # Canceled/expired/rejected rows may report remaining == 0 (e.g. Bybit leavesQty=0).
    if rem_dec == 0 and status in _TERMINAL_ZERO_REMAINING_STATUSES:
        return not (
            filled <= amt_frac
            or _same_evidence_qty(
                amt_frac, filled, bot=bot, allocation=allocation, attempt=attempt
            )
        )
    return True


def _row_remaining_contradicts_zero_fill(row: dict) -> bool:
    status = str(row.get("status") or "").strip().lower() or "canceled"
    return _row_remaining_contradicts_filled(row, Fraction(0), status=status)


def _cancel_reply_has_clean_zero_fill(bot, response: dict) -> bool:
    from live import executor

    return (
        reconciler._open_row_zero_fill(bot, response) is True
        and not executor.write_reply_reports_fill_or_conflict(response)
        and not _row_remaining_contradicts_zero_fill(response)
    )


def _terminal_quantity(bot, attempt, row):
    if not _matches_attempt(attempt, row):
        return None
    status = str(row.get("status") or "").strip().lower()
    if status not in (
        "closed", "filled", "expired", "canceled", "cancelled", "failed", "rejected",
    ):
        return None
    if row.get("side") not in (None, "", "sell" if attempt.pside == "long" else "buy"):
        return None
    if reconciler.extract_order_reduce_only(row) is False:
        try:
            if bot._canonical_open_order_reduce_only(row) is not True:
                return None
        except (KeyError, TypeError, ValueError):
            return None
    filled = row.get("filled")
    if type(filled) not in (int, float) or not math.isfinite(filled):
        return None
    filled = Fraction(str(filled))
    if not (0 <= filled <= attempt.qty):
        return None
    allocation = getattr(bot, "_realized_close_allocation", None)
    if _row_raw_fill_contradicts_filled(
        row, filled, bot=bot, allocation=allocation, attempt=attempt
    ) or _row_remaining_contradicts_filled(
        row, filled, status=status, bot=bot, allocation=allocation, attempt=attempt
    ):
        return None
    return filled


def _expire_unresolved(bot, attempts, now):
    for key, attempt in tuple(attempts.items()):
        if not attempt.completed_ms or attempt.terminal_fill_qty is not None:
            continue
        age = now - attempt.submitted_monotonic
        if age >= RESERVATION_MAX_AGE_SECONDS:
            if _attempt_is_working(bot, attempt):
                continue
            expiry = "hard_ttl"
        else:
            eligible = attempt.absence.observe(
                bot,
                fill_interval=getattr(bot, "_hsl_fill_capture_interval", None),
                refresh_after_ms=attempt.completed_ms,
                since_ms=max(0, attempt.timestamp - LOOKUP_HISTORY_OVERLAP_MS),
                symbol=attempt.symbol,
                pside=attempt.pside,
                client_id=attempt.wire_client_id,
                exchange_id=attempt.exchange_id,
                submitted_close_at_ms=attempt.timestamp,
            )
            if age < RESERVATION_EXPIRY_SECONDS or not eligible:
                continue
            expiry = "clean_refreshes"
        del attempts[key]
        event_emitters.emit_close_liveness_alarm(
            bot,
            EventTypes.REALIZED_CLOSE_RESERVATION_EXPIRED,
            symbol=attempt.symbol,
            pside=attempt.pside,
            data={
                "age_seconds": age,
                "clean_refreshes": attempt.absence.clean_refreshes,
                "expiry": expiry,
            },
        )


async def recover(bot):
    """Look for positive terminal evidence outside the ordinary write lock."""
    guard = getattr(bot, "_create_failure_guard", None)
    attempts = getattr(guard, "realized_close_attempts", {})
    if not attempts or getattr(bot.cca, "ordinary_create_recovery", None) is not None:
        return
    ledger = bot._ensure_freshness_ledger()
    for attempt in attempts.values():
        if attempt.confirmation is not None and attempt.confirmation.ledger is not ledger:
            _require_terminal_confirmation(bot, attempt)
    _prune_settled_attempts(bot, attempts, ledger)
    if not attempts:
        return
    now = time.monotonic()
    _expire_unresolved(bot, attempts, now)
    if now < getattr(guard, "next_realized_close_lookup", 0.0):
        return
    ready = [
        attempt for attempt in attempts.values()
        if attempt.submission_complete
        and attempt.terminal_fill_qty is None
        and attempt.next_lookup <= now
        and not _attempt_is_working(bot, attempt)
    ]
    if not ready:
        return
    attempt = min(ready, key=lambda attempt: attempt.next_lookup)
    guard.next_realized_close_lookup = attempt.next_lookup = now + LOOKUP_INTERVAL_SECONDS
    routes = []
    lookup_routes = getattr(bot, "realized_close_lookup_routes", None)
    if callable(lookup_routes):
        routes = list(lookup_routes(
            attempt.symbol, attempt.exchange_id, attempt.wire_client_id,
            since_ms=max(0, attempt.timestamp - LOOKUP_HISTORY_OVERLAP_MS),
            limit=LOOKUP_HISTORY_LIMIT,
        ))
    reason = ReasonCodes.REALIZED_CLOSE_LOOKUP_UNSUPPORTED
    if routes:
        method, args, collection = routes[attempt.lookup_index % len(routes)]
        attempt.lookup_index += 1
        try:
            async with asyncio.timeout(LOOKUP_TIMEOUT_SECONDS):
                response = await method(*args)
        except (DDoSProtection, InvalidNonce, OnMaintenance, RateLimitExceeded):
            raise
        except (OrderNotFound, NotSupported):
            reason = ReasonCodes.REALIZED_CLOSE_ORDER_EVIDENCE_UNAVAILABLE
        except (ExchangeError, NetworkError, TimeoutError) as exc:
            if isinstance(exc, NetworkError) and getattr(exc, "retry_after_seconds", 0.0) > 0.0:
                raise
            reason = ReasonCodes.REALIZED_CLOSE_LOOKUP_UNAVAILABLE
        else:
            rows = response if collection else [response]
            if isinstance(rows, list):
                matches = [
                    (row, filled) for row in rows
                    if (filled := _terminal_quantity(bot, attempt, row)) is not None
                ]
                if len(matches) == 1:
                    row, attempt.terminal_fill_qty = matches[0]
                    attempt.exchange_id = reconciler.extract_order_exchange_id(row) or attempt.exchange_id
                    _require_terminal_confirmation(bot, attempt)
                    return
            reason = ReasonCodes.REALIZED_CLOSE_ORDER_EVIDENCE_UNAVAILABLE
    if now >= getattr(guard, "next_realized_close_recovery_log", 0.0):
        guard.next_realized_close_recovery_log = now + RECOVERY_DIAGNOSTIC_INTERVAL_SECONDS
        run_diagnostic_step(
            "emit realized close recovery",
            lambda: event_emitters.emit_realized_close_recovery(
                bot, reason, len(attempts), message="awaiting close submission evidence"
            ),
        )


def _report_reservation_evidence_error(bot, error):
    reason = error.reason_code
    guard = bot._create_failure_guard
    deadlines = getattr(guard, "realized_close_evidence_deadlines", None)
    if deadlines is None:
        guard.realized_close_evidence_deadlines = deadlines = {}
    now = time.monotonic()
    if now < deadlines.get(reason, 0.0):
        return
    deadlines[reason] = now + RECOVERY_DIAGNOSTIC_INTERVAL_SECONDS
    event_emitters.emit_realized_close_recovery(
        bot, reason, len(getattr(guard, "realized_close_attempts", ())),
        message="unresolved close reservation evidence",
        symbol=error.symbol,
    )


def _reservations(bot, allocation):
    """Account for exact working orders and outstanding transport attempts once."""
    reserved = Fraction()
    resting_unstuck = False
    observed = []
    observed_client_ids = set()
    if not isinstance(bot.open_orders, dict):
        raise _ReservationEvidenceError(ReasonCodes.REALIZED_CLOSE_INVALID_RESTING_ORDER)
    for symbol, orders in bot.open_orders.items():
        if not isinstance(orders, list):
            raise _ReservationEvidenceError(
                ReasonCodes.REALIZED_CLOSE_INVALID_RESTING_ORDER, symbol
            )
        for order in orders:
            if not isinstance(order, dict):
                raise _ReservationEvidenceError(
                    ReasonCodes.REALIZED_CLOSE_INVALID_RESTING_ORDER, symbol
                )
            reduce_only = bot._canonical_open_order_reduce_only(order)
            if reduce_only is False:
                continue
            if reduce_only is not True:
                raise _ReservationEvidenceError(
                    ReasonCodes.REALIZED_CLOSE_UNKNOWN_REDUCE_ONLY, symbol
                )
            if order.get("symbol") != symbol:
                raise _ReservationEvidenceError(
                    ReasonCodes.REALIZED_CLOSE_INVALID_RESTING_ORDER, symbol
                )
            order_type = _native_order_type(order)
            if order_type.startswith("close_panic_"):
                continue
            resting_unstuck |= order_type.startswith("close_unstuck_")
            remaining = reconciler.extract_order_remaining_qty(order)
            if remaining is None:
                raise _ReservationEvidenceError(
                    ReasonCodes.REALIZED_CLOSE_MISSING_REMAINING_QTY, symbol
                )
            key = _identity(order)
            if key[1]:
                if key in observed_client_ids:
                    raise _ReservationEvidenceError(
                        ReasonCodes.REALIZED_CLOSE_DUPLICATE_CLIENT_ORDER_ID, symbol
                    )
                observed_client_ids.add(key)
            observed.append(order)
            if allocation.headroom is not None and remaining:
                reserved += _project_resting(allocation, order, remaining)

    attempts = _attempts(bot)
    if not attempts:
        return reserved, resting_unstuck
    events = bot._pnls_manager.get_events(
        start_ms=max(0, min(attempt.timestamp for attempt in attempts.values()) - LOOKUP_HISTORY_OVERLAP_MS),
        end_ms=allocation.fill_cutoff_ms,
    )
    filled = _sum_attempt_fills(events, attempts)
    for key, attempt in list(attempts.items()):
        remaining = attempt.qty - filled[key]
        fully_filled = _same_fill_qty(allocation, attempt, filled[key], attempt.qty)
        working = next(
            (
                order for order in observed
                if order["position_side"] == attempt.pside and _matches_attempt(attempt, order)
            ),
            None,
        )
        if working is not None and attempt.terminal_fill_qty is None:
            if attempt.unstuck and not _native_order_type(working).startswith("close_unstuck_"):
                # The order is budgeted above. Keep the attempt as the only
                # source of its one-at-a-time unstuck classification.
                resting_unstuck = True
            else:
                del attempts[key]
            continue
        if (
            working is None
            and (
                (attempt.terminal_fill_qty is None and fully_filled)
                or _terminal_confirmed(bot, allocation, attempt, filled[key])
            )
        ):
            del attempts[key]
            continue
        resting_unstuck |= attempt.unstuck
        if (
            remaining < 0 and not fully_filled
            and (allocation.headroom is not None or attempt.unstuck)
        ):
            raise _ReservationEvidenceError(
                ReasonCodes.REALIZED_CLOSE_CONFLICTING_FILL_QUANTITY, attempt.symbol
            )
        if allocation.headroom is not None:
            if remaining <= 0:
                raise ValueError("full close fill awaits reservation confirmation")
            latest = _project_loss(
                allocation, attempt.symbol, attempt.pside, remaining, attempt.price,
                attempt.route, post_only=attempt.post_only,
            )
            reserved += max(latest, attempt.loss * remaining / attempt.qty)
    return reserved, resting_unstuck


def is_strategy_take_profit(order):
    return _native_order_type(order).startswith(
        ("close_grid_", "close_trailing_", "close_ema_anchor_")
    )


def proven_profitable_passive_close(bot, order):
    """Prove profit against the current exchange basis and worst tick rounding."""
    post_only = getattr(bot, "_create_order_is_post_only", None)
    if (
        order.get("reduce_only") is not True
        or order.get("type") != "limit"
        or not is_strategy_take_profit(order)
        or not callable(post_only)
        or not post_only(order)
    ):
        return False
    try:
        symbol, pside = order["symbol"], order["position_side"]
        if pside not in {"long", "short"} or order["side"] != (
            "sell" if pside == "long" else "buy"
        ):
            return False
        position = bot.positions[symbol][pside]
        qty, basis, limit, tick = (
            Fraction(str(value))
            for value in (
                position["size"],
                position["price"],
                order["price"],
                bot.price_steps[symbol],
            )
        )
        maker, taker = bot._get_exchange_fee_fractions(symbol)
        fee = max(Fraction(), Fraction(str(maker)), Fraction(str(taker)))
        if qty == 0 or min(basis, limit, tick) <= 0 or fee >= 1:
            return False
        ticks = limit / tick
        formatter = getattr(getattr(bot, "cca", None), "price_to_precision", None)
        wire_limit = (
            Fraction(str(formatter(symbol, order["price"])))
            if callable(formatter)
            else limit
        )
        if pside == "long":
            conservative = min(wire_limit, math.floor(ticks) * tick)
            return conservative * (1 - fee) > basis * (1 + fee)
        conservative = max(wire_limit, math.ceil(ticks) * tick)
        return conservative * (1 + fee) < basis * (1 - fee)
    except (
        AttributeError,
        ExchangeError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
    ):
        return False


def _current_raw_balance(bot):
    getter = getattr(bot, "get_raw_balance", None)
    if not callable(getter):
        return None
    balance = getter()
    if (
        isinstance(balance, bool)
        or not isinstance(balance, (int, float))
        or not math.isfinite(balance)
    ):
        return None
    return float(balance)


def requires_exact_raw_balance(bot, order) -> bool:
    """Return whether creating this order depends on the plan's exact raw balance."""
    if not order.get("reduce_only"):
        return False
    order_type = _native_order_type(order)
    if order_type.startswith("close_panic_"):
        return False
    if order_type.startswith("close_unstuck_") or order_type.startswith(
        "close_auto_reduce_twel_"
    ):
        return True
    if not bot._loss_gate_enabled():
        return False
    if proven_profitable_passive_close(bot, order):
        return False
    return spends_headroom(bot, order, resting=False)


def permits(bot, order):
    """Check the next write under the ordinary connector's account lock."""
    if not order.get("reduce_only") or _native_order_type(order).startswith("close_panic_"):
        return True
    unstuck = _native_order_type(order).startswith("close_unstuck_")
    gate_enabled = bot._loss_gate_enabled()
    if not gate_enabled and not unstuck:
        return True

    from live import hsl_live

    if hsl_live.active_ordinary_create_wave(bot) is not None:
        # Standalone unstuck uses standard admission after fresh fill facts.
        return False
    if not unstuck and proven_profitable_passive_close(bot, order):
        return True
    recovery = getattr(bot.cca, "ordinary_create_recovery", None)
    if recovery is not None and any(
        client_id != reconciler.extract_order_custom_id(order)
        for client_id in recovery.attempts
    ):
        # An unresolved Bitunix submission can still spend shared headroom or
        # occupy the account's unstuck slot.
        return False
    allocation = getattr(bot, "_realized_close_allocation", None)
    if (
        allocation is None
        or allocation.snapshot is not getattr(bot, "_current_planning_snapshot", None)
        or gate_enabled != (allocation.headroom is not None)
        or allocation.post_only != bot._limit_orders_are_post_only()
        or _order_key(order) not in allocation.losses
    ):
        return False
    from live.planning_gates import current_planning_snapshot_invalid_for_creations

    if current_planning_snapshot_invalid_for_creations(
        bot, (order["symbol"],), snapshot=allocation.snapshot
    ):
        return False
    loss = allocation.losses[_order_key(order)]
    if not loss and not unstuck:
        return True
    current_balance = _current_raw_balance(bot)
    bound_balance = getattr(allocation, "balance_raw", None)
    if (
        current_balance is None
        or isinstance(bound_balance, bool)
        or not isinstance(bound_balance, (int, float))
        or not math.isfinite(bound_balance)
        or current_balance != float(bound_balance)
    ):
        return False
    try:
        reserved, resting_unstuck = _reservations(bot, allocation)
    except _ReservationEvidenceError as exc:
        error = exc
        run_diagnostic_step(
            "emit close reservation evidence warning",
            lambda: _report_reservation_evidence_error(bot, error),
        )
        return False
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        logging.debug("[risk] close reservation inputs unavailable | error_type=%s", type(exc).__name__)
        return False

    if unstuck and resting_unstuck:
        return False
    if allocation.headroom is None:
        return True
    if not loss:
        return True
    overrun = allocation.overruns.get(_order_key(order), Fraction())
    return reserved < allocation.headroom and (
        reserved + loss <= allocation.headroom + overrun
    )


def prioritize(bot, orders):
    """Retain the native close priority through connector batch capacity."""
    allocation = getattr(bot, "_realized_close_allocation", None)
    if (
        allocation is None or allocation.headroom is None
        or allocation.snapshot is not getattr(bot, "_current_planning_snapshot", None)
    ):
        return orders
    return sorted(
        orders,
        key=lambda order: allocation.priority.get(_order_key(order), len(allocation.priority)),
    )


def submitted(bot, order):
    order_type = _native_order_type(order)
    if not order_type.startswith("close_") or order_type.startswith("close_panic_"):
        return
    unstuck = order_type.startswith("close_unstuck_")
    gate_enabled = bot._loss_gate_enabled()
    if (not gate_enabled and not unstuck) or proven_profitable_passive_close(
        bot, order
    ):
        return
    # Bitunix owns durably tracked ambiguity and its authoritative release.
    recovery = getattr(bot.cca, "ordinary_create_recovery", None)
    if recovery is not None:
        return
    allocation = bot._realized_close_allocation if gate_enabled else None
    loss = allocation.losses[_order_key(order)] if allocation is not None else Fraction()
    if not unstuck and allocation is not None and not loss:
        return
    key = _identity(order)
    if not key[1]:
        raise FatalBotException("Reserved close creation requires an exact client order ID")
    attempts = _attempts(bot)
    if key in attempts:
        raise FatalBotException("Unresolved close submission reused its client order ID")
    attempts[key] = SubmittedClose(
        key[0], order["position_side"], key[1], Fraction(str(abs(order["qty"]))), loss,
        order["price"], order["type"], allocation.post_only if allocation is not None else
        bot._limit_orders_are_post_only(), unstuck, int(bot.get_exchange_time()),
        reconciler.extract_order_custom_id(order),
    )


def result(bot, order, *, response=None, error=None):
    if not order.get("reduce_only") or _native_order_type(order).startswith("close_panic_"):
        return
    attempts = getattr(getattr(bot, "_create_failure_guard", None), "realized_close_attempts", {})
    attempt = attempts.get(_identity(order))
    if attempt is None:
        return
    from utils import utc_ms

    attempt.submission_complete = True
    attempt.completed_ms = int(utc_ms())
    # Some connectors report duplicate submission identities as InvalidOrder.
    # A generic invalid-order error requires exact order evidence.
    if isinstance(error, InsufficientFunds):
        attempt.terminal_fill_qty = Fraction()
    elif isinstance(response, dict):
        # The result belongs to this transport call. Check any echoed client ID
        # before adopting its exchange identity.
        client_id = reconciler.canonical_passivbot_custom_id(
            reconciler.extract_order_custom_id(response)
        )
        if client_id and client_id != attempt.client_id:
            return
        if response.get("symbol") not in (None, "", attempt.symbol):
            return
        attempt.exchange_id = reconciler.extract_order_exchange_id(response)
        evidence = {**response, "symbol": attempt.symbol}
        if response.get("status") in ("failed", "rejected") and response.get("filled") is None:
            evidence["filled"] = 0
        evidence["clientOrderId"] = attempt.wire_client_id
        attempt.terminal_fill_qty = _terminal_quantity(bot, attempt, evidence)
    if attempt.terminal_fill_qty is not None:
        _require_terminal_confirmation(bot, attempt)


def cancel_result(bot, order, *, response=None, request_confirmation=True):
    """Record explicit terminal cancel evidence for any matching tracked close attempt."""
    if not isinstance(order, dict):
        return
    attempts = getattr(
        getattr(bot, "_create_failure_guard", None), "realized_close_attempts", None
    )
    if not attempts:
        return
    if isinstance(response, list) and len(response) == 1:
        response = response[0]
    if not isinstance(response, dict):
        return
    from live import executor

    if (
        not bot.did_cancel_order(response, order)
        or reconciler.write_reply_conflicts_with_target(order, response)
        or executor._write_result_contradicts_action(response, "cancel")
        or bot._cancel_result_requires_full_authoritative_confirmation(response)
    ):
        return
    order_pside = order.get("position_side")
    matches = [
        attempt
        for attempt in attempts.values()
        if _matches_attempt(attempt, order)
        and (order_pside in (None, "") or attempt.pside == order_pside)
    ]
    if not matches:
        return
    from utils import utc_ms

    now_ms = int(utc_ms())
    reply_client_id = reconciler.canonical_passivbot_custom_id(
        reconciler.extract_order_custom_id(response)
    )
    has_clean_zero_fill = _cancel_reply_has_clean_zero_fill(bot, response)
    for attempt in matches:
        if reply_client_id and reply_client_id != attempt.client_id:
            continue
        if response.get("symbol") not in (None, "", attempt.symbol):
            continue
        attempt.submission_complete = True
        attempt.completed_ms = max(attempt.completed_ms, now_ms)
        attempt.exchange_id = (
            reconciler.extract_order_exchange_id(response)
            or reconciler.extract_order_exchange_id(order)
            or attempt.exchange_id
        )
        if attempt.terminal_fill_qty is not None or not has_clean_zero_fill:
            continue
        evidence = {**response, "symbol": attempt.symbol}
        if not str(evidence.get("status") or "").strip():
            evidence["status"] = "canceled"
        evidence["filled"] = 0
        if not reply_client_id:
            evidence["clientOrderId"] = attempt.wire_client_id
        terminal_qty = _terminal_quantity(bot, attempt, evidence)
        if terminal_qty is None:
            continue
        attempt.terminal_fill_qty = terminal_qty
        _require_terminal_confirmation(
            bot, attempt, request_confirmation=request_confirmation
        )


def wave_allowed(bot):
    """Use the same account policy at Bitunix selection and continuation."""
    if bot._loss_gate_enabled():
        return False
    recovery = getattr(bot.cca, "ordinary_create_recovery", None)
    if recovery is None:
        return True
    return not recovery.error and not any(
        _native_order_type({"clientOrderId": client_id}).startswith("close_unstuck_")
        for client_id in recovery.attempts
    )


def validate_allocations(rows, orders, inputs):
    """Validate projected reservations against the exact native order envelope."""
    policy = inputs["global"]
    enabled = policy["loss_gate_enabled"]
    cap = policy["loss_gate_max_drawdown_fraction"]
    if not isinstance(rows, list):
        raise FatalBotException("Rust orchestrator close_allocations must be a list")
    symbols = {row["symbol_idx"]: row for row in inputs["symbols"]}
    expected = {
        (row["symbol_idx"], row["pside"], row["order_type"], row["qty"], row["price"],
         row["execution_type"], row.get("keep_order_ref"))
        for row in orders
        if row["order_type"].startswith("close_") and not row["order_type"].startswith("close_panic_")
    }
    seen = set()
    try:
        for row in rows:
            symbol_idx = row["symbol_idx"]
            if type(symbol_idx) is not int:
                raise ValueError("invalid close-allocation symbol index")
            symbol = symbols[symbol_idx]
            pside = row["pside"]
            order_type = row["order_type"]
            route = row["execution_type"]
            proposed_qty = row["proposed_qty"]
            final_qty = row["final_qty"]
            price = row["price"]
            loss = row["estimated_loss"]
            outcome = row["outcome"]
            binding = row["binding_cap"]
            before, after, overrun = row["headroom_before"], row["headroom_after"], row["overshoot"]
            for value in (proposed_qty, final_qty, price, row["execution_price"], loss, row["proposed_loss"], overrun):
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError("non-finite close-allocation value")
            if (
                pside not in ("long", "short")
                or not order_type.startswith("close_") or order_type.startswith("close_panic_")
                or not order_type.endswith("_" + pside)
                or route not in ("limit", "market")
                or price <= 0.0 or row["execution_price"] <= 0.0
                or proposed_qty == 0 or (proposed_qty < 0) != (pside == "long")
                or (final_qty != 0 and (final_qty < 0) != (pside == "long"))
                or abs(final_qty) > abs(proposed_qty)
                or loss < 0 or row["proposed_loss"] < loss
                or binding not in (None, "loss_gate", "unstuck")
                or (binding == "loss_gate" and not enabled)
                or row["loss_gate_enabled"] is not enabled
                or row["loss_gate_max_drawdown_fraction"] != cap
                or isinstance(row["loss_gate_max_drawdown_fraction"], bool)
                or not isinstance(row["reason"], str) or not row["reason"]
            ):
                raise ValueError("invalid close-allocation policy or order")
            if binding is None:
                if before is not None or after is not None or overrun != 0:
                    raise ValueError("unexpected close-allocation headroom")
            elif (
                type(before) not in (int, float) or not math.isfinite(before) or before < 0
                or type(after) not in (int, float) or not math.isfinite(after)
                or after != max(0.0, before - loss) or overrun != max(0.0, loss - before)
            ):
                raise ValueError("invalid close-allocation headroom")
            # Allocation can trim the provisional objective to the exact
            # working leaves. Match the final terms and identity below.
            if "keep_order_ref" in row and (
                not isinstance(row["keep_order_ref"], str) or not row["keep_order_ref"]
                or route != "limit" or outcome not in ("admitted", "trimmed")
            ):
                raise ValueError("invalid keep-only close allocation")
            if outcome == "blocked":
                if final_qty or loss:
                    raise ValueError("blocked close reserved quantity or loss")
                continue
            if (
                outcome not in ("admitted", "trimmed")
                or (outcome == "admitted") != (final_qty == proposed_qty)
                or final_qty == 0
            ):
                raise ValueError("invalid close-allocation outcome")
            key = (symbol_idx, pside, order_type, final_qty, price, route, row.get("keep_order_ref"))
            if key not in expected or key in seen:
                raise ValueError("close allocation disagrees with submitted order batch")
            seen.add(key)
            projection = json.loads(native.project_close_reservation_json(json.dumps({
                "pside": pside,
                "qty": final_qty,
                "price": price,
                "execution_type": route,
                "post_only": policy["limit_orders_post_only"],
                "position": symbol[pside]["position"],
                "order_book": symbol["order_book"],
                "exchange": symbol["exchange"],
                "market_order_slippage_fraction": policy.get("market_order_slippage_fraction", 0.0),
                "loss_gate_enabled": enabled,
                "loss_gate_max_drawdown_fraction": cap,
            }, allow_nan=False)))
            if loss != projection["estimated_loss"] or row["execution_price"] != projection["execution_price"]:
                raise ValueError("close allocation disagrees with native projection")
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise FatalBotException(f"Malformed Rust close allocation: {exc}") from exc
    required = expected if enabled else {
        order for order in expected if order[2].startswith("close_unstuck_")
    }
    if required - seen:
        raise FatalBotException("Rust close allocation did not cover the finalized close batch")
