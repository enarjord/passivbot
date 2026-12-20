"""Exchange facts for resting limit continuation. No order placement or retention policy."""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation

import passivbot_rust as pbr

# Source fields behind CCXT's amount / filled / remaining, in the same units
# as positions. Never substitute quote turnover, last fill, or a requested qty.
# Gate contracts are signed; Hyperliquid's sz is leaves, not original size.
_PROGRESS = {
    "binance": ("origQty", "executedQty", None),
    "bitget": ("size", "baseVolume", None),  # UTA uses qty, cumExecQty
    "bitunix": ("qty", "tradeQty", None),
    "bybit": ("qty", "cumExecQty", "leavesQty"),
    "fake": (None, None, None),
    "gateio": ("size", None, "left"),
    "hyperliquid": ("origSz", None, "sz"),
    "kucoin": ("size", "filledSize", None),
    "lighter": ("initial_base_amount", "filled_base_amount", "remaining_base_amount"),
    "okx": ("sz", "accFillSz", None),
    "weex": ("origQty", "executedQty", None),
}

# The broker wrappers are applied outside the marker by format_custom_id_single.
_WRAPPERS = {
    "binance": r"x-[A-Za-z0-9]+",
    "bitget": r"[A-Za-z0-9]+#",
    "gateio": r"t-",
    "okx": r"[A-Za-z0-9]+",
    "weex": r"b-WEEX[0-9]{6}-",
}
_MARKER = re.compile(r"0x([0-9a-f]{4})[0-9a-f]{8,32}$", re.IGNORECASE)
_UNSET = object()


def _id(value) -> str | None:
    # Never round an exchange int64 through a float. Trade and order IDs
    # occupy different namespaces, even if a venue happens to reuse a value.
    if type(value) is int:
        return str(value) if value > 0 else None
    if isinstance(value, str) and value.lower() not in ("", "none", "null", "0"):
        if value.isascii() and value.isprintable() and " " not in value:
            return value
    return None


def fill_order_id(fill, exchange: str | None = None) -> str | None:
    """Return one corroborated venue order ID, including from legacy raw executions.

    The fill manager also calls this before a connector is known. A coalesced
    event spanning orders cannot prove an execution debit for any of them.
    """
    if exchange is not None and exchange not in _PROGRESS:
        return None
    if isinstance(fill, dict):
        order_id, raw = fill.get("order_id", ""), fill.get("raw")
    else:
        from fill_events_manager import _read_fill_raw

        order_id, raw = getattr(fill, "order_id", None), _read_fill_raw(fill)
    result = _id(order_id)
    if order_id != "" and result is None:
        return None
    if raw is None:
        return result
    if isinstance(raw, dict):
        raw = [{"source": "legacy", "data": raw}]
    if not isinstance(raw, (tuple, list)):
        return None
    for row in raw:
        if not isinstance(row, dict):
            return None
        data = row.get("data")
        if not isinstance(data, dict):
            continue
        source = row.get("source")
        if source == "lighter_trades":
            # Both counterparties' order IDs are present in each trade.
            account = _id(row.get("account_index"))
            if account is None:
                return None
            ask = _id(data.get("ask_account_id")) == account
            bid = _id(data.get("bid_account_id")) == account
            if ask == bid:
                return None
            data = {"order": data.get("ask_id" if ask else "bid_id")}
        elif source not in (
            "fetch_my_trades",
            "my_trades_timerange",
            "okx_fills",
            "fill_history",
            "uta_fills",
            "fake_fill_ledger",
            "legacy",
            None,
        ):
            # Settlement evidence is not execution attribution.
            continue
        info = data.get("info")
        found = False
        for fields in (data, info):
            if not isinstance(fields, dict):
                continue
            for key in ("order", "orderId", "ordId", "order_id", "oid"):
                value = fields.get(key)
                if value in (None, ""):
                    continue
                candidate = _id(value)
                if candidate is None or (result is not None and candidate != result):
                    return None
                result = candidate
                found = True
        if not found and (source in ("lighter_trades", "okx_fills") or len(raw) > 1):
            return None
    return result


def _positive(value) -> Decimal | None:
    if type(value) not in (int, float, str) or (isinstance(value, str) and len(value) > 80):
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    if number.is_finite() and number > 0 and math.isfinite(float(number)) and float(number) > 0:
        return number
    return None


def _terms(order: dict, info: dict, exchange: str):
    fields = _PROGRESS[exchange]
    if exchange == "bitget" and "cumExecQty" in info:
        fields = ("qty", "cumExecQty", None)
    if exchange == "bitunix" and "tradeQty" not in info:
        fields = ("qty", "dealAmount", None)
    terms = []
    for key, native in zip(("amount", "filled", "remaining"), fields):
        value = order.get(key)
        number = _positive(value)
        if value is not None and number is None:
            return None
        if native and info.get(native) not in (None, ""):
            raw = info[native]
            if exchange == "gateio":
                raw = str(raw).removeprefix("-")
            original = _positive(raw)
            if original is None or (number is not None and number != original):
                return None
            number = original
        terms.append(number)
    amount, filled, leaves = terms
    if amount is None or (filled is None and leaves is None):
        return None
    if filled is None:
        filled = amount - leaves
    if leaves is None:
        leaves = amount - filled
    if not (0 < filled < amount and 0 < leaves < amount) or filled + leaves != amount:
        return None
    return float(amount), float(filled), float(leaves)


def physical_partial_leaves(order: dict, exchange: str) -> float | None:
    """Identify in-flight quantity for cancel safety, without granting continuation."""
    info = order.get("info", {})
    if (
        exchange not in _PROGRESS
        or not isinstance(info, dict)
        or order.get("status") != "open"
        or order.get("type") != "limit"
        or order.get("filled") == 0
    ):
        return None
    terms = _terms(order, info, exchange)
    if terms:
        return terms[2]
    # Sparse open-order snapshots can prove progress for settling and
    # cancel safety without proving an original strategy quantity.
    if order.get("amount") is None and _positive(order.get("filled")):
        leaves = _positive(order.get("remaining"))
        if leaves:
            return float(leaves)
    return None


def working_partial(
    order: dict, exchange: str, *, reduce_only=_UNSET, resolve_reduce_only=None
) -> dict | None:
    """Normalize an authoritative open order. Missing proof gives no continuation.

    Pass the connector's *canonical* reduce-only value in hedge mode. The
    exchange's raw flag alone may be false on an unambiguous hedge close.
    """
    if not isinstance(order, dict) or exchange not in _PROGRESS or order.get("filled") == 0:
        return None
    if order.get("status") != "open" or order.get("type") != "limit":
        return None
    if str(order.get("timeInForce")).upper() in {"IOC", "FOK"}:
        return None
    if order.get("triggerPrice") or order.get("stopPrice"):
        return None
    info = order.get("info", {})
    ref = _id(order.get("id"))
    if not isinstance(info, dict) or ref is None:
        return None
    if info.get("isTrigger") or info.get("isPositionTpsl"):
        return None
    if exchange == "kucoin":
        # CCXT derives remaining = size - filledSize. STP or cancellation
        # can also remove lots; such a row cannot prove that equality.
        for key in ("canceledSize", "cancelledSize", "cancelSize"):
            value = info.get(key)
            if value not in (None, "") and (
                type(value) not in (int, float, str) or not re.fullmatch(r"0+(?:\.0+)?", str(value))
            ):
                return None
        if info.get("cancelExist") not in (None, False, "false"):
            return None
    if exchange == "weex":
        # The open endpoint overwrites the unified status even on a terminal row.
        if str(info.get("type", "LIMIT")).upper() != "LIMIT" or str(
            info.get("status", "PARTIAL_FILL")
        ).upper() not in {"PARTIAL_FILL", "PARTIALLY_FILLED"}:
            return None
    for key in ("orderId", "ordId", "oid", "order_id", "id"):
        if info.get(key) not in (None, "") and _id(info[key]) != ref:
            return None
    from live.reconciler import extract_order_custom_id, extract_order_reduce_only

    client_id = extract_order_custom_id(order)
    marker = _MARKER.search(client_id)
    if not marker:
        return None
    prefix = client_id[: marker.start()]
    if prefix and not re.fullmatch(_WRAPPERS.get(exchange, ""), prefix):
        return None
    for key in (
        "clientOrderId",
        "orderLinkId",
        "clientOid",
        "clientId",
        "clOrdId",
        "cloid",
        "text",
    ):
        if info.get(key) not in (None, "", client_id) or order.get(key) not in (
            None,
            "",
            client_id,
        ):
            return None
    try:
        kind = str(pbr.order_type_id_to_snake(int(marker[1], 16)))
    except ValueError:
        return None
    if not kind.startswith(("entry_", "close_grid_", "close_trailing_", "close_ema_anchor_")):
        return None
    if kind.startswith("entry_grid_inflated_"):  # Retired order types are not creatable.
        return None
    if order.get("pb_order_type") not in (None, "", kind):
        return None
    pside = order.get("position_side")
    closing = kind.startswith("close_")
    if pside not in ("long", "short") or not kind.endswith("_" + pside):
        return None
    if order.get("side") != ("buy" if (pside == "long") != closing else "sell"):
        return None
    if resolve_reduce_only is not None:
        try:
            reduce_only = resolve_reduce_only(order)
        except (TypeError, KeyError, ValueError, OverflowError):
            # The normal open-order validator owns malformed-row diagnostics
            # and scoped deferral. No optional evidence on this path.
            return None
    elif reduce_only is _UNSET:
        reduce_only = extract_order_reduce_only(order)
    if reduce_only is not closing:
        return None
    price = _positive(order.get("price"))
    terms = _terms(order, info, exchange)
    if price is None or terms is None:
        return None
    price_key = {"hyperliquid": "limitPx", "okx": "px"}.get(exchange, "price")
    if info.get(price_key) not in (None, "") and _positive(info[price_key]) != price:
        return None
    amount, filled, leaves = terms
    return {
        "order_ref": ref,
        "order_type": kind,
        "price": float(price),
        "original_qty": amount,
        "filled_qty": filled,
        "remaining_qty": leaves,
    }


def matches_execution(event, row: dict) -> bool:
    """Check terms after exact venue order-ID attribution by the caller."""
    from live.reconciler import extract_order_custom_id

    side = row.get("side")
    if side not in ("buy", "sell") or any(
        getattr(event, field, None) != row.get(field)
        for field in ("symbol", "position_side", "side")
    ):
        return False
    client = extract_order_custom_id(row)
    observed = getattr(event, "client_order_id", None)
    if observed and str(observed).removeprefix("t-") != client.removeprefix("t-"):
        return False
    marker = _MARKER.search(client)
    if not marker:
        return False
    try:
        kind = str(pbr.order_type_id_to_snake(int(marker[1], 16)))
    except ValueError:
        return False
    if getattr(event, "pb_order_type", None) not in (None, "", "unknown", kind):
        return False
    price, limit = _positive(event.price), _positive(row.get("price"))
    if price is None or limit is None:
        return False
    # OKX may report a quantity-weighted aggregate at a one-ULP offset.
    return (
        float(price) <= math.nextafter(float(limit), math.inf)
        if side == "buy"
        else float(price) >= math.nextafter(float(limit), -math.inf)
    )
