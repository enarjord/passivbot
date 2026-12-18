"""Reconcile acknowledged entries independently of account receipt freshness."""

from dataclasses import dataclass
from fractions import Fraction
import math
from time import monotonic

from live import realized_close_admission, reconciler
from live.event_bus import EventTags, EventTypes, ReasonCodes
from live.events import run_diagnostic_step
from live.freshness import FreshnessLedger
from utils import utc_ms

MAX_WAIT_SECONDS = 300
FILL_OVERLAP_MS = 60_000


@dataclass
class Entry:
    symbol: str
    pside: str
    identity: tuple[str, str]
    qty: float
    before: float | None
    ledger: FreshnessLedger
    epoch: int
    submitted_ms: int
    post_only: bool
    fill_evidence: bool = False
    terminal_qty: float | None = None
    filled: float = 0.0
    net_contracts: float = 0.0
    observed_fills: bool = False
    resting_filled: float | None = None
    missing_since: float | None = None
    sparse_cancel_ms: int | None = None
    absence: realized_close_admission.AbsenceEvidence | None = None


def _entries(bot):
    # The write guard survives internal bot replacements, never a process restart.
    guard = getattr(bot, "_create_failure_guard", None)
    return getattr(guard, "entry_confirmations", {})


def position_size(bot, symbol, pside):
    """Normalized position snapshots omit flat scopes."""
    if getattr(bot, "positions", None) is None:
        return None
    position = bot.positions.get(symbol, {}).get(pside)
    return abs(position["size"]) if position is not None else 0.0


def _fill_evidence(bot, row):
    from live import executor

    return (
        bot._cancel_result_requires_full_authoritative_confirmation(row)
        or executor.write_reply_reports_fill_or_conflict(row)
        or executor._write_result_contradicts_action(row, "create")
    )


def prepare(bot, order):
    """Capture pre-write facts before the connector can await an acknowledgment."""
    if getattr(bot, "_create_failure_guard", None) is None:
        return None
    ledger = bot._ensure_freshness_ledger()
    return Entry(
        order["symbol"],
        order["position_side"],
        ("", ""),
        abs(order["qty"]),
        position_size(bot, order["symbol"], order["position_side"]),
        ledger,
        ledger.epoch,
        int(bot.get_exchange_time()),
        bot._create_order_is_post_only(order),
    )


def acknowledge(bot, order, result, entry):
    from live import executor

    if entry is None:
        return
    if isinstance(result, list) and len(result) == 1:
        result = result[0]
    if (
        not isinstance(result, dict)
        or not reconciler.extract_order_exchange_id(result)
        or not bot.did_create_order(result)
        or executor.create_reply_reports_failure(result)
        or reconciler.write_reply_conflicts_with_target(order, result, check_exchange_id=False)
    ):
        return
    entry.identity = reconciler._write_identity(order, result, "create")
    # Ignore any read already in progress when the reply arrived.
    entry.epoch = entry.ledger.epoch
    entry.fill_evidence = _fill_evidence(bot, result)
    bot._create_failure_guard.entry_confirmations[(entry.symbol, entry.identity)] = entry


def cancellation(bot, order, result):
    """Distinguish a targeted cancellation from unexplained disappearance."""
    from live import executor

    entries = _entries(bot)
    if not entries or order.get("reduce_only") is True:
        return
    if isinstance(result, list) and len(result) == 1:
        result = result[0]
    if (
        not isinstance(result, dict)
        or not bot.did_cancel_order(result, order)
        or reconciler.write_reply_conflicts_with_target(order, result)
        or executor._write_result_contradicts_action(result, "cancel")
        or result.get("_passivbot_cancel_requires_full_authoritative_confirmation")
    ):
        return
    for entry in entries.values():
        if (
            entry.symbol != order.get("symbol")
            or not reconciler._row_has_identity(entry.identity, order)
            or order.get("position_side") != entry.pside
            or reconciler.write_reply_conflicts_with_target(
                {"id": entry.identity[0], "custom_id": entry.identity[1]}, result
            )
        ):
            continue
        # A book read already in flight cannot prove this cancellation.
        entry.ledger = bot._ensure_freshness_ledger()
        entry.epoch = entry.ledger.epoch
        if realized_close_admission._cancel_reply_has_clean_zero_fill(bot, result):
            if not entry.fill_evidence:
                entry.terminal_qty = 0.0
        elif (
            reconciler._open_row_zero_fill(bot, result) is None
            and not executor.write_reply_reports_fill_or_conflict(result)
        ):
            entry.sparse_cancel_ms = int(utc_ms())
            # Routine repricing: the exact resting order was observed and its
            # targeted cancel succeeded. Still require a subsequent absence.
            if (
                entry.resting_filled is not None
                and entry.missing_since is None
                and reconciler._row_has_identity(entry.identity, result)
                and (entry.resting_filled > 0 or not entry.fill_evidence)
            ):
                entry.terminal_qty = entry.resting_filled
            elif not entry.fill_evidence:
                entry.absence = realized_close_admission.AbsenceEvidence()
        else:
            entry.fill_evidence = True
            qty = result.get("filled")
            if (
                type(qty) in (float, int)
                and 0 < qty <= entry.qty
                and not realized_close_admission._row_raw_fill_contradicts_filled(
                    result, Fraction(str(qty))
                )
                and not realized_close_admission._row_remaining_contradicts_filled(
                    result, Fraction(str(qty)), status="canceled"
                )
            ):
                entry.terminal_qty = qty


def waiting(bot):
    return any(entry.missing_since is not None for entry in _entries(bot).values())


def observe_fills(bot, events, *, unchanged=False):
    """Match canonical fills, never a trade id or merely a matching order shape."""
    entries = _entries(bot)
    pending = [
        entry for entry in entries.values() if not unchanged or not entry.observed_fills
    ]
    if not pending:
        return
    # A fill can be ingested while the acknowledgment is still in flight.
    # An unchanged tape still needs one scan for each newly registered entry.
    earliest = min(entry.submitted_ms for entry in pending) - FILL_OVERLAP_MS
    by_scope = {}
    for entry in pending:
        entry.filled = entry.net_contracts = 0.0
        by_scope.setdefault((entry.symbol, entry.pside), []).append(entry)
    for fill in reversed(events):
        if fill.timestamp < earliest:
            break
        scope = by_scope.get((fill.symbol, fill.position_side))
        if not scope:
            continue
        adds = fill.side == ("buy" if fill.position_side == "long" else "sell")
        ids = set(realized_close_admission.fill_exchange_order_ids(fill))
        row = dict(id=next(iter(ids), ""), clientOrderId=fill.client_order_id)
        for entry in scope:
            matched = (
                adds
                and len(ids) <= 1
                and fill.timestamp >= entry.submitted_ms - FILL_OVERLAP_MS
                and reconciler._row_has_identity(entry.identity, row)
            )
            if matched:
                entry.filled += abs(fill.qty)
                entry.fill_evidence = True
            # Both position snapshots and canonical fill quantities are in
            # contracts. Tape psize is in base units and may lack opening history.
            # Only the exact order may use the clock-skew overlap.
            if matched or fill.timestamp >= entry.submitted_ms:
                entry.net_contracts += abs(fill.qty) if adds else -abs(fill.qty)
    for entry in pending:
        entry.observed_fills = True


def _report(bot, entry, status, now):
    run_diagnostic_step(
        "entry confirmation",
        lambda: bot._emit_live_event(
            EventTypes.ENTRY_CONFIRMATION,
            level="warning" if status == "expired" else "info",
            component="execution.entry",
            tags=(EventTags.ENTRY, EventTags.CONFIRMATION),
            symbol=entry.symbol,
            pside=entry.pside,
            order_id=entry.identity[0],
            status={"waiting": "deferred", "expired": "degraded"}.get(status, "recovered"),
            reason_code=ReasonCodes.ENTRY_ORDER_MISSING,
            data={
                "outcome": status,
                "age_seconds": now - entry.missing_since,
                "limit_seconds": MAX_WAIT_SECONDS,
            },
        ),
    )


def _settled(bot, entry):
    if not entry.fill_evidence:
        if entry.terminal_qty == 0:
            return True
        if entry.absence is None:
            return False
        return entry.absence.observe(
            bot,
            fill_interval=getattr(bot, "_hsl_fill_capture_interval", None),
            refresh_after_ms=entry.sparse_cancel_ms,
            since_ms=entry.submitted_ms - FILL_OVERLAP_MS,
            symbol=entry.symbol,
            pside=entry.pside,
            client_id=entry.identity[1],
            exchange_id=entry.identity[0],
        )
    target = entry.qty if entry.terminal_qty is None else entry.terminal_qty
    # A full fill that raced a sparse cancel supersedes the earlier resting quantity.
    if entry.sparse_cancel_ms is not None and math.isclose(entry.filled, entry.qty, rel_tol=1e-12):
        target = entry.qty
    size = position_size(bot, entry.symbol, entry.pside)
    return (
        target > 0
        and math.isclose(entry.filled, target, rel_tol=1e-12)
        and size is not None
        and entry.before is not None
        and math.isclose(
            size - entry.before,
            entry.net_contracts,
            rel_tol=1e-12,
            abs_tol=max(math.ulp(size), math.ulp(entry.before)),
        )
    )


def reconcile(bot):
    """Follow exact identities beyond the first post-write open-order proof."""
    entries = _entries(bot)
    if not entries:
        return
    ledger = bot._ensure_freshness_ledger()
    now = monotonic()
    for key, entry in tuple(entries.items()):
        if entry.ledger is ledger and ledger.surface_epoch("open_orders") <= entry.epoch:
            continue
        rows = bot.open_orders.get(entry.symbol, [])
        if not isinstance(rows, list):
            # Reconciliation separately defers malformed symbol buckets.
            continue
        matches = [
            row for row in rows if reconciler._row_identity_state(entry.identity, row) != "none"
        ]
        working = (
            len(matches) == 1
            and reconciler._row_has_identity(entry.identity, matches[0])
            and matches[0].get("position_side") == entry.pside
            and matches[0].get("side") in (None, "buy" if entry.pside == "long" else "sell")
            and matches[0].get("reduce_only") is not True
        )
        entry.resting_filled = None
        if working:
            row = matches[0]
            entry.fill_evidence |= _fill_evidence(bot, row)
            qty = row.get("filled")
            if not entry.fill_evidence and reconciler._open_row_zero_fill(bot, row) is True:
                entry.resting_filled = 0.0
            elif (
                type(qty) in (float, int)
                and 0 < qty < entry.qty
                and not realized_close_admission._row_raw_fill_contradicts_filled(
                    row, Fraction(str(qty))
                )
                and not realized_close_admission._row_remaining_contradicts_filled(
                    row, Fraction(str(qty)), status="open"
                )
            ):
                entry.resting_filled = qty
            if entry.missing_since is None:
                continue
            if entry.terminal_qty is None and (
                entry.resting_filled is not None or (entry.post_only and not entry.fill_evidence)
            ):
                _report(bot, entry, "resting", now)
                entry.missing_since = None
                entry.absence = None
                continue
        if not matches and _settled(bot, entry):
            if entry.missing_since is not None:
                _report(bot, entry, "confirmed", now)
            del entries[key]
        elif entry.missing_since is None:
            entry.missing_since = now
            _report(bot, entry, "waiting", now)
        elif now - entry.missing_since >= MAX_WAIT_SECONDS:
            _report(bot, entry, "expired", now)
            if working:
                # An inconclusive row cannot retire tracking of a visible order.
                entry.missing_since = None
                entry.terminal_qty = entry.sparse_cancel_ms = entry.absence = None
            else:
                del entries[key]


def blocked(bot, order):
    return order.get("reduce_only") is False and any(
        entry.missing_since is not None
        and entry.symbol == order.get("symbol")
        and entry.pside == order.get("position_side")
        for entry in _entries(bot).values()
    )
