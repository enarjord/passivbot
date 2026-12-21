"""Reconcile acknowledged entries independently of account receipt freshness."""

from dataclasses import dataclass
from fractions import Fraction
import math
from time import monotonic

from live import order_quantities, realized_close_admission, reconciler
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
    known_fills: frozenset[str] = frozenset()
    fill_evidence: bool = False
    terminal_qty: float | None = None
    filled: Fraction = Fraction(0)
    net_contracts: Fraction = Fraction(0)
    observed_fills: bool = False
    resting_filled: float | None = None
    max_reported_fill: float = 0.0
    missing_since: float | None = None
    sparse_cancel_ms: int | None = None
    absence: realized_close_admission.AbsenceEvidence | None = None
    removal_only: bool = False

    def clear_cancellation(self):
        self.terminal_qty = None
        self.sparse_cancel_ms = None
        self.absence = None
        self.removal_only = False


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
        getattr(bot, "_entry_position_fill_ids", {}).get(order["symbol"], frozenset()),
    )


def terminal_cancel(statuses):
    from live import executor

    # CCXT retains raw venue statuses alongside its unified status. Neither
    # "finished" nor "closed" alone establishes a cancellation.
    statuses = statuses - {"success", "ok"}
    partial = {
        "partiallyfilledcanceled", "partiallyfilledcancelled",
        "partially_filled_canceled", "partially_filled_cancelled",
    }
    if statuses & partial:
        return bool(statuses & {"closed", "canceled", "cancelled"}) and not (
            statuses - partial - {"closed", "canceled", "cancelled"}
        )
    return (
        (bool(statuses) and statuses <= executor._NOT_RESTING_CREATE_STATUSES)
        or statuses == {"canceled", "finished"}
        or statuses == {"canceled", "cancel"}
        or statuses == {"expired", "expired_in_match"}
    )


def _record_executed_qty(entry, row, *, status):
    """Keep consistent cumulative executions even if cancellation proof is lost."""
    qty = row.get("filled")
    if type(qty) not in (float, int) or not 0 < qty <= entry.qty:
        return None
    filled = Fraction(str(qty))
    if order_quantities.contradicts_filled(row, filled, status=status):
        return None
    entry.max_reported_fill = max(entry.max_reported_fill, qty)
    return qty


def _lighter_terminal_execution(result, statuses):
    # Lighter returns the inactive order on create. CCXT translates the raw
    # cancellation reason, sometimes to "rejected" even with an executed leg.
    info = result.get("info")
    if not isinstance(info, dict) or info.get("filled_base_amount") in (None, ""):
        return False
    reason, status = info.get("status"), result.get("status")
    if not isinstance(reason, str) or not reason.startswith("canceled-"):
        return False
    if status == "rejected":
        if reason not in {"canceled-position-not-allowed", "canceled-margin-not-allowed"}:
            return False
    elif status not in ("canceled", "expired"):
        return False
    return statuses == {status, reason}


def acknowledge(bot, order, result, entry):
    from live import executor

    if entry is None:
        return
    if isinstance(result, list) and len(result) == 1:
        result = result[0]
    if (
        not isinstance(result, dict)
        or not reconciler.extract_order_exchange_id(result)
        or reconciler.write_reply_conflicts_with_target(order, result, check_exchange_id=False)
    ):
        return
    statuses = executor._write_result_statuses(result)
    terminal = terminal_cancel(statuses) or _lighter_terminal_execution(result, statuses)
    if executor.create_reply_reports_failure(result) or not bot.did_create_order(result):
        if not terminal or not executor._write_reply_reports_positive_fill(result):
            return
    qty = _record_executed_qty(entry, result, status="canceled" if terminal else "open")
    if terminal:
        entry.terminal_qty = qty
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
        or (
            result.get("_passivbot_cancel_requires_full_authoritative_confirmation")
            and not result.get("_passivbot_cancel_confirmed_absent")
        )
    ):
        return
    statuses = executor._write_result_statuses(result)
    terminal = terminal_cancel(statuses)
    if not terminal and statuses - {"ok", "success"}:
        # A pending cancellation can still execute on the matching engine.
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
        # A stale zero cannot erase partial execution on the targeted resting order.
        if reconciler.cancel_target_has_fill_evidence(order):
            entry.fill_evidence = True
        zero = reconciler.order_zero_fill(result)
        if terminal and zero is True and not entry.fill_evidence and not any(
            "fill" in status for status in statuses
        ):
            entry.clear_cancellation()
            entry.terminal_qty = 0.0
        elif (
            (
                (zero is True and not entry.fill_evidence)
                or result.get("_passivbot_cancel_confirmed_absent")
                or zero is None
            )
            and order_quantities.zero_fill(result) is not False
            and not any("fill" in status for status in statuses)
        ):
            # The connector has already verified the targeted cancel. Some
            # venues return only success or put the target ID in raw fields.
            # A second cancel always needs its own post-reply fill fetch,
            # even if the earlier response already supplied a quantity.
            entry.sparse_cancel_ms = int(utc_ms())
            if result.get("_passivbot_cancel_confirmed_absent"):
                # Lighter proves removal only. A partial can still have filled
                # its remainder while the connector was polling active orders.
                entry.absence = realized_close_admission.AbsenceEvidence()
                entry.removal_only = True
                entry.terminal_qty = None
            elif (
                entry.resting_filled is not None
                and entry.missing_since is None
                and (entry.resting_filled > 0 or not entry.fill_evidence)
            ):
                entry.terminal_qty = max(entry.terminal_qty or 0, entry.resting_filled)
            elif not entry.fill_evidence and entry.terminal_qty is None:
                entry.absence = realized_close_admission.AbsenceEvidence()
        else:
            entry.fill_evidence = True
            qty = _record_executed_qty(entry, result, status="canceled") if terminal else None
            entry.clear_cancellation()
            # A lower cumulative quantity contradicts an earlier execution.
            # It cannot establish how much of the order was canceled.
            if qty is not None and qty >= entry.max_reported_fill:
                entry.terminal_qty = qty


def cancel_has_fill_evidence(bot, order):
    """A later zero cannot supersede execution already observed for this entry."""
    return reconciler.cancel_target_has_fill_evidence(order) or any(
        entry.fill_evidence
        and entry.symbol == order.get("symbol")
        and reconciler._row_has_identity(entry.identity, order)
        for entry in _entries(bot).values()
    )


def waiting(bot):
    return any(entry.missing_since is not None for entry in _entries(bot).values())


def observe_fills(bot, events, *, unchanged=False):
    """Match canonical fills, never a trade id or merely a matching order shape."""
    # Freeze identities already present in the canonical tape. A trade can
    # occur between the last position read and submission, or be stamped
    # ahead of the local clock even though it was already accounted for.
    if not unchanged or not hasattr(bot, "_entry_recent_fill_ids"):
        recent = {}
        cutoff = bot.get_exchange_time() - FILL_OVERLAP_MS
        for fill in reversed(events):
            if fill.timestamp < cutoff:
                break
            if getattr(fill, "id", None):
                recent.setdefault(fill.symbol, set()).add(fill.id)
        bot._entry_recent_fill_ids = {key: frozenset(ids) for key, ids in recent.items()}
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
        entry.filled = entry.net_contracts = Fraction(0)
        by_scope.setdefault((entry.symbol, entry.pside), []).append(entry)
    for fill in reversed(events):
        if fill.timestamp < earliest:
            break
        scope = by_scope.get((fill.symbol, fill.position_side))
        if not scope:
            continue
        qty = Fraction(str(abs(fill.qty)))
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
                entry.filled += qty
                entry.fill_evidence = True
            # Both position snapshots and canonical fill quantities are in
            # contracts. Tape psize is in base units and may lack opening history.
            if matched or (
                fill.timestamp >= entry.submitted_ms - FILL_OVERLAP_MS
                and getattr(fill, "id", None) not in entry.known_fills
            ):
                entry.net_contracts += qty if adds else -qty
    for entry in pending:
        entry.observed_fills = True
        entry.max_reported_fill = max(entry.max_reported_fill, float(entry.filled))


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


def _covered_absence(bot, entry):
    return entry.absence.observe(
        bot,
        fill_interval=getattr(bot, "_hsl_fill_capture_interval", None),
        refresh_after_ms=entry.sparse_cancel_ms,
        since_ms=entry.submitted_ms - FILL_OVERLAP_MS,
        symbol=entry.symbol,
        pside=entry.pside,
        client_id=entry.identity[1],
        exchange_id=entry.identity[0],
        confirmed_entry_qty=entry.filled,
    )


def _settled(bot, entry):
    pending = getattr(bot, "_authoritative_pending_confirmations", {})
    ledger = bot._ensure_freshness_ledger()
    if any(ledger.surface_epoch(name) < pending.get(name, 0) for name in ("positions", "fills")):
        return False
    if entry.sparse_cancel_ms is not None and entry.terminal_qty is not None:
        # A pre-cancel resting row is not a terminal execution report. Wait
        # for a real fill fetch started after the reply, even for zero fill.
        interval = getattr(bot, "_hsl_fill_capture_interval", None)
        if (
            not interval
            or interval[0] <= entry.sparse_cancel_ms
            or interval[1] > ledger.surface_updated_ms("fills")
        ):
            return False
    if not entry.fill_evidence:
        if entry.terminal_qty == 0:
            return True
        if entry.absence is None:
            return False
        return _covered_absence(bot, entry)
    minimum_epoch = entry.epoch + 1 if ledger is entry.ledger else 1
    if any(ledger.surface_epoch(name) < minimum_epoch for name in ("positions", "fills")):
        return False
    # Exact execution of the whole order supersedes a stale cancel quantity.
    # Position agreement and the latest post-write receipts still apply.
    target = entry.qty
    if entry.terminal_qty is not None and not math.isclose(entry.filled, entry.qty, rel_tol=1e-12):
        target = entry.terminal_qty
    # A fill can race a targeted sparse cancel. Only advance a previously
    # observed resting quantity after the tape and the position agree.
    if (
        entry.sparse_cancel_ms is not None
        and entry.terminal_qty is not None
        and target < float(entry.filled) <= entry.qty
    ):
        target = entry.filled
    partial_removal = entry.removal_only and 0 < float(entry.filled) < entry.qty
    if partial_removal:
        target = entry.filled
    size = position_size(bot, entry.symbol, entry.pside)
    execution_confirmed = (
        target > 0
        and math.isclose(entry.filled, entry.max_reported_fill, rel_tol=1e-12)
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
    if not execution_confirmed:
        # A missing partial or a lagging position can fail before the coverage
        # check sees the gap. Keep the read revisions, but restart the count.
        if entry.removal_only and entry.absence is not None:
            entry.absence.clean_refreshes = 0
        return False
    return not partial_removal or _covered_absence(bot, entry)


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
        if matches and entry.sparse_cancel_ms is not None:
            # Even a conflicting sighting invalidates an earlier fill read.
            entry.sparse_cancel_ms = int(utc_ms())
            if not working and entry.absence is not None:
                entry.absence = realized_close_admission.AbsenceEvidence()
        if working:
            row = matches[0]
            row_evidence = _fill_evidence(bot, row)
            entry.fill_evidence |= row_evidence
            # A lagging zero is conclusive only about this snapshot. It cannot
            # erase an earlier execution or invalidate its cancellation.
            zero = not row_evidence and reconciler.order_zero_fill(row) is True
            if zero and not entry.fill_evidence:
                entry.resting_filled = 0.0
            elif (qty := _record_executed_qty(entry, row, status="open")) is not None:
                if qty < entry.qty:
                    entry.resting_filled = qty
            if (
                entry.missing_since is not None
                or (entry.resting_filled is None and not zero)
                or (
                    entry.sparse_cancel_ms is None
                    and entry.terminal_qty is not None
                    and entry.max_reported_fill > entry.terminal_qty
                )
            ):
                # A return after absence, an inconclusive/full row or a
                # contradicted terminal reply invalidates old cancel proof.
                # Preserve observed fills for a new cancel or full execution.
                entry.clear_cancellation()
            if entry.missing_since is None:
                continue
            if entry.resting_filled is not None or (entry.post_only and not entry.fill_evidence):
                _report(bot, entry, "resting", now)
                entry.missing_since = None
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
                entry.clear_cancellation()
            else:
                del entries[key]


def blocked(bot, order):
    from live.executor import _cancel_first_scope

    if order.get("reduce_only") is not False or not (entries := _entries(bot)):
        return False
    scope = _cancel_first_scope(bot, order)
    if scope is None:
        return False
    symbol, side = scope
    return any(
        entry.missing_since is not None
        and entry.symbol == symbol
        and (not side or entry.pside == side)
        for entry in entries.values()
    )
