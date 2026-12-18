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
    latest_size: float | None = None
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


def acknowledge(bot, order, result, before):
    from live import executor

    guard = getattr(bot, "_create_failure_guard", None)
    if guard is None:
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
    identity = reconciler._write_identity(order, result, "create")
    ledger = bot._ensure_freshness_ledger()
    guard.entry_confirmations[(order["symbol"], identity)] = Entry(
        order["symbol"],
        order["position_side"],
        identity,
        abs(order["qty"]),
        before,
        ledger,
        ledger.epoch,
        int(bot.get_exchange_time()),
        bot._create_order_is_post_only(order),
        fill_evidence=_fill_evidence(bot, result),
    )


def cancellation(bot, order, result):
    """Only raw terminal evidence can establish the final executed quantity."""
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
        if realized_close_admission._cancel_reply_has_clean_zero_fill(bot, result):
            if not entry.fill_evidence:
                entry.terminal_qty = 0.0
        elif (
            reconciler._open_row_zero_fill(bot, result) is None
            and not executor.write_reply_reports_fill_or_conflict(result)
            and not entry.fill_evidence
        ):
            # Acknowledging a targeted cancellation without quantities is
            # weaker than an explicit zero. Require independent read pairs.
            entry.sparse_cancel_ms = int(utc_ms())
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
            ):
                entry.terminal_qty = qty


def observe_fills(bot, events):
    """Match canonical fills, never a trade id or merely a matching order shape."""
    entries = _entries(bot)
    if not entries:
        return
    # The tape is ordered and already materialized for the fill refresh. Only
    # inspect its tail, allowing for clock skew between order and fill receipts.
    earliest = min(entry.submitted_ms for entry in entries.values()) - FILL_OVERLAP_MS
    by_scope = {}
    for entry in entries.values():
        entry.filled = 0.0
        entry.latest_size = None
        by_scope.setdefault((entry.symbol, entry.pside), []).append(entry)
    for fill in reversed(events):
        if fill.timestamp < earliest:
            break
        scope = by_scope.get((fill.symbol, fill.position_side))
        if not scope:
            continue
        for entry in scope:
            if entry.latest_size is None:
                entry.latest_size = abs(fill.psize)
        if fill.side != ("buy" if fill.position_side == "long" else "sell"):
            continue
        ids = set(realized_close_admission.fill_exchange_order_ids(fill))
        if len(ids) > 1:
            continue
        row = dict(id=next(iter(ids), ""), clientOrderId=fill.client_order_id)
        for entry in scope:
            if (
                fill.timestamp >= entry.submitted_ms - FILL_OVERLAP_MS
                and reconciler._row_has_identity(entry.identity, row)
            ):
                entry.filled += abs(fill.qty)
                entry.fill_evidence = True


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
    size = position_size(bot, entry.symbol, entry.pside)
    return (
        target > 0
        and math.isclose(entry.filled, target, rel_tol=1e-12)
        and size is not None
        and entry.before is not None
        and size != entry.before
        and entry.latest_size is not None
        and math.isclose(size, entry.latest_size, rel_tol=1e-12)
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
        if working:
            entry.fill_evidence |= _fill_evidence(bot, matches[0])
            if entry.missing_since is None:
                continue
            if (
                entry.terminal_qty is None
                and not entry.fill_evidence
                and (reconciler._open_row_zero_fill(bot, matches[0]) is True or entry.post_only)
            ):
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
            del entries[key]


def blocked(bot, order):
    return order.get("reduce_only") is False and any(
        entry.missing_since is not None
        and entry.symbol == order.get("symbol")
        and entry.pside == order.get("position_side")
        for entry in _entries(bot).values()
    )
