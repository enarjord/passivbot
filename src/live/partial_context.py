"""Supply exchange evidence for Rust's resting-order decisions.

The ordinary position, cooldown, fill ledger and trailing bundle are never edited.
Only a coherent position episode can provide an alternate strategy input.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from itertools import groupby
import math

import numpy as np

from fill_events_manager import _unique_position_chain_order
from live import position_fill_sync
from live.event_bus import EventTypes
from live.events import DiagnosticEvent, emit_diagnostic_event
from live.partial_fills import fill_order_id, matches_execution, working_partial


def _units(value, step):
    """External terms must map exactly to representable exchange lots."""
    if not math.isfinite(value) or value < 0:
        return None
    count = Decimal(str(value)) / Decimal(str(step))
    return int(count) if count < 2**53 and count == count.to_integral_value() else None


def _groups(bot, symbols):
    groups = defaultdict(list)
    snapshot = getattr(bot, "open_orders", None)
    if not isinstance(snapshot, dict) or not getattr(bot, "exchange", None):
        return groups
    for symbol in symbols:
        rows = snapshot.get(symbol)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or row.get("symbol") != symbol:
                continue
            pside = row.get("position_side")
            if pside not in ("long", "short"):
                continue
            order = working_partial(
                row, bot.exchange, resolve_reduce_only=bot._canonical_open_order_reduce_only
            )
            if order is None:
                continue
            kind = order["order_type"]
            order["_row"] = row
            created = bot._parse_position_anchor_timestamp_ms(row.get("timestamp"))
            if created:
                order["created_ms"] = created
            groups[symbol, pside, kind.startswith("entry_")].append(order)
    return groups


def _matching_suffix(bot, symbol, pside, entry, orders):
    """Prove the cumulative across the order lifetime, replay only the affected tail."""
    by_id = {o["order_ref"]: o for o in orders}
    if len(by_id) != len(orders):
        return None
    manager = getattr(bot, "_pnls_manager", None)
    if manager is None:
        return None
    # Fill quantities are contracts, historical position sizes are base units.
    step = bot.qty_steps[symbol]
    mult = bot.c_mults[symbol]
    if not (math.isfinite(mult) and mult > 0 and math.isfinite(step) and step > 0):
        return None
    tick = bot.price_steps[symbol]
    if not math.isfinite(tick) or tick <= 0:
        return None
    for order in orders:
        if not _units(order["price"], tick) or not all(
            _units(order[field], step) for field in ("filled_qty", "remaining_qty", "original_qty")
        ):
            return None
    filled = defaultdict(list)
    totals = defaultdict(int)
    missing = set(by_id)
    seen = set()
    suffix = []
    prior = None
    earliest = min(o.get("created_ms", 0) for o in orders)
    sign = 1 if pside == "long" else -1
    last_other = None
    events = manager.iter_symbol_fills_newest_first(symbol)
    for timestamp, cohort in groupby(events, key=lambda e: e.timestamp):
        if prior is not None and timestamp < earliest and (not entry or last_other is not None):
            break
        rows = [e for e in cohort if e.position_side == pside]
        if (
            entry
            and last_other is None
            and any(e.qty * sign > 0 and e.order_id not in by_id for e in rows)
        ):
            last_other = timestamp
        if prior is not None:
            # A stale cumulative can equal just the latest fragment. An older
            # execution hidden behind an unrelated change invalidates it.
            if any(e.order_id in by_id for e in rows):
                return None
            continue
        if not rows:
            continue
        if len(rows) > 1:
            if bot.exchange == "hyperliquid":
                chains = [bot._fill_position_size_chain(e) for e in rows]
            else:
                # The order of same-direction executions is immaterial once
                # their position chain and total are verified. Never rely on
                # the store's arbitrary tie break for opposing actions.
                if len({e.side for e in rows}) != 1:
                    return None
                chains = [(abs(e.psize) / mult - sign * e.qty, abs(e.psize) / mult) for e in rows]
            if None in chains:
                return None
            ordering = _unique_position_chain_order(chains)
            if ordering is None:
                return None
            rows = [rows[i] for i in reversed(ordering)]
        for event in rows:
            if not event.id or event.id in seen:
                return None
            seen.add(event.id)
            if not missing:
                if fill_order_id(event, bot.exchange) in by_id:
                    return None
                if prior is None:
                    prior = event
                continue
            ref = fill_order_id(event, bot.exchange)
            suffix.append((event, ref))
            if ref in by_id:
                order = by_id[ref]
                units = _units(abs(event.qty), step)
                if (
                    not units
                    or not matches_execution(event, order["_row"])
                    or event.timestamp < order.get("created_ms", 0)
                ):
                    return None
                filled[ref].append(event)
                totals[ref] += units
                qty = totals[ref]
                expected = _units(order["filled_qty"], step)
                if qty == expected:
                    missing.discard(ref)
                elif qty > expected:
                    return None
    if missing or not suffix:
        return None
    # A missing prefix cannot establish an old trailing anchor. A flat initial
    # entry can still be established by the actual size and all of its fills.
    start = prior.timestamp if prior else suffix[-1][0].timestamp
    if not manager.get_coverage_status(start_ms=start).get("ready"):
        return None
    for ref, fills in filled.items():
        by_id[ref]["last_fill_ms"] = fills[0].timestamp
        by_id[ref]["fill_price"] = (
            math.fsum(abs(e.qty) * e.price for e in fills) / by_id[ref]["filled_qty"]
        )
    return prior, list(reversed(suffix)), by_id, last_other


def _reference(bot, symbol, pside, entry, orders):
    proof = _matching_suffix(bot, symbol, pside, entry, orders)
    if proof is None:
        return None
    prior, suffix, by_id, last_other = proof
    pos = bot.positions.get(symbol, {}).get(pside, {})
    size = abs(float(pos.get("size", 0.0)))
    price = float(pos.get("price", 0.0))
    if not (size > 0 and price > 0):
        return None
    sign = 1 if pside == "long" else -1
    mult = bot.c_mults[symbol]
    step = bot.qty_steps[symbol]
    tick = bot.price_steps[symbol]
    if not _units(size, step) or (float(pos["size"]) > 0) != (sign > 0):
        return None
    before = abs(prior.psize) / mult if prior else 0.0
    basis = prior.pprice if before else 0.0
    if before and not (basis > 0 and math.isfinite(basis)):
        return None
    actual, avg = before, basis
    anchor = prior.timestamp if prior else None
    for event, ref in suffix:
        qty = event.qty * sign
        if not (math.isfinite(qty) and qty != 0 and event.price > 0 and math.isfinite(event.price)):
            return None
        if event.side != ("buy" if event.qty > 0 else "sell"):
            return None
        if not entry and qty > 0:
            # An independent increase invalidates older closing objectives.
            # A different order first filled afterwards may still qualify.
            last_add = max(e.timestamp for e, _ in suffix if e.qty * sign > 0)
            earlier_ids = {r for e, r in suffix if e.timestamp <= last_add}
            survivors = [o for o in orders if o["order_ref"] not in earlier_ids]
            if not survivors or len(survivors) == len(orders):
                return None
            orders[:] = survivors
            return _reference(bot, symbol, pside, entry, orders)
        if qty > 0:
            avg = (avg * actual + event.price * qty) / (actual + qty)
        actual += qty
        if actual <= 0 or not math.isclose(
            abs(event.psize) / mult, actual, rel_tol=0, abs_tol=step * 1e-6
        ):
            return None
        if ref not in by_id:
            # Completed sibling levels remain factual in the filtered view.
            if qty > 0:
                basis = (basis * before + event.price * qty) / (before + qty)
            before += qty
            if before <= 0:
                return None
            anchor = event.timestamp
    if not (
        math.isclose(size, actual, rel_tol=0, abs_tol=step * 1e-6)
        and math.isclose(price, avg, rel_tol=0, abs_tol=tick)
    ):
        return None
    if not entry:
        basis = price  # Reductions preserve the exchange entry basis.
    # Avoid exposing accumulated binary drift from psize or contract conversion
    # to the strict Rust input validator.
    lots = _units(size, step) - (1 if entry else -1) * sum(
        _units(o["filled_qty"], step) for o in orders
    )
    if lots < 0 or lots >= 2**53:
        return None
    reference = float(lots * Decimal(str(step)))
    if not math.isclose(before, reference, rel_tol=0, abs_tol=step * 1e-6):
        return None
    if entry:
        # A reduction interleaved with additions can change the relative weight
        # of the excluded executions. Only send a basis Rust can verify.
        cost = math.fsum(o["filled_qty"] * o["fill_price"] for o in orders)
        if not math.isclose((reference * basis + cost) / size, price, rel_tol=0, abs_tol=tick):
            return None
    return {"size": sign * reference, "price": basis}, anchor, last_other


def preload_starts(bot, symbols):
    """Extend the existing candle request. Recheck all facts after the await."""
    starts = {}
    for (symbol, pside, entry), orders in _groups(bot, symbols).items():
        if not any("_trailing_" in o["order_type"] for o in orders):
            continue
        reference = _reference(bot, symbol, pside, entry, orders)
        if reference and reference[1] is not None:
            starts[symbol] = min(starts.get(symbol, reference[1]), reference[1])
    return starts


def build(bot, symbols, candles, last_prices, bundle):
    """Derive both views at the synchronous consumption boundary."""
    contexts, reasons = [], {}
    for key, orders in sorted(_groups(bot, symbols).items()):
        symbol, pside, entry = key
        reference = _reference(bot, symbol, pside, entry, orders)
        if reference is None:
            # At startup there is no previous account snapshot against which
            # to detect an open order leading its position and execution tail.
            for order in orders:
                position_fill_sync.state(bot).defer_partial(
                    (symbol, pside, order["order_ref"]), order["remaining_qty"]
                )
            reasons[key] = "unproven_history"
            continue
        position, anchor, last_other = reference
        last = last_prices[symbol]
        series = np.array([last], dtype=float)
        arrays = (series, series, series)
        if any("_trailing_" in o["order_type"] for o in orders):
            result = candles.get(symbol)
            if result is None or anchor is None:
                reasons[key] = "missing_anchor"
                continue
            subset, detail = bot._completed_trailing_candle_subset(result.candles, anchor)
            if detail and detail["reason"] == "missing_minutes":
                # Ordinary trailing uses available finalized rows even with a
                # gap. Surface degradation without inventing unseen extrema.
                reasons[key] = "degraded_candles"
            arrays = tuple(np.append(subset[k], last) for k in ("h", "l", "c"))
        for order in orders:
            del order["_row"]
        contexts.append(
            dict(
                symbol_idx=symbols[symbol],
                pside=pside,
                position_before=position,
                trailing_before=bundle(*arrays),
                last_increase_before_ms=last_other,
                orders=sorted(orders, key=lambda o: o["order_ref"]),
            )
        )
        if bot.exchange == "hyperliquid":
            contexts[-1]["price_precision"] = [bot.n_decimal_places, bot.n_significant_figures]
    return contexts, reasons


def observe(bot, symbols, groups, reasons, orders, warnings):
    """Publish transitions only. The diagnostic cache never informs planning."""
    from live.event_emitters import _event_fingerprint

    previous = getattr(bot, "_partial_fill_reports", {})
    current = {}
    kept = {
        (o["symbol_idx"], o["pside"], o["keep_order_ref"])
        for o in orders
        if o.get("keep_order_ref")
    }
    unavailable = {
        (d["symbol_idx"], d["pside"], d["is_entry"]): d["reason"]
        for warning in warnings
        if (d := warning.get("partial_fill_unavailable"))
    }
    for group in groups:
        idx, side = group["symbol_idx"], group["pside"]
        for order in group["orders"]:
            ref = order["order_ref"]
            key = symbols[idx], side, ref
            current[key] = dict(
                decision="keep" if (idx, side, ref) in kept else "reconcile",
                order_type=order["order_type"],
                order_id_hash=_event_fingerprint(ref),
                price=order["price"],
                last_fill_ms=order["last_fill_ms"],
                original_qty=order["original_qty"],
                filled_qty=order["filled_qty"],
                remaining_qty=order["remaining_qty"],
            )
            reason = unavailable.get((idx, side, order["order_type"].startswith("entry_")))
            if reason:
                current[key].update(decision="unavailable", reason=reason)
    for key, reason in reasons.items():
        current[key] = dict(
            decision="degraded" if reason == "degraded_candles" else "unavailable",
            reason=reason,
            branch="entry" if key[2] else "close",
        )
    for key in previous.keys() | current.keys():
        data = current.get(key)
        if data is None:
            data = {"decision": "ended"}
            if "order_id_hash" in previous[key]:
                data["order_id_hash"] = previous[key]["order_id_hash"]
        if data != previous.get(key):
            emit_diagnostic_event(
                bot,
                DiagnosticEvent.build(
                    EventTypes.ORDER_PARTIAL_FILL,
                    ("diagnostic", "order"),
                    data,
                    symbol=key[0],
                    pside=key[1],
                ),
            )
    bot._partial_fill_reports = current
