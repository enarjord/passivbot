"""Quantity evidence shared by write confirmation, stream hints and terminal lookups."""

from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import isfinite
from operator import eq


FILL_FIELDS = (
    # Bitget Classic stream baseVolume is only the latest execution.
    "filled", "cumExecQty", "accBaseVolume", "accFillSz", "executedQty", "dealSize", "fillSz",
    "cumQty", "filledQty", "sizeFilled", "tradeQty", "dealAmount",
)
_TERMINAL_ZERO_REMAINING = {"expired", "canceled", "cancelled", "failed", "rejected"}


def _quantity(value):
    """Parse a supplied unsigned quantity. Invalid evidence cannot establish a fill."""
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    # Reject exponents outside the runtime quantity range before creating fractions.
    if not number.is_finite() or number < 0:
        return None
    if number.is_zero():
        return Decimal(0)
    if not isfinite(float(number)) or not float(number):
        return None
    return number


def contradicts_filled(row: dict, filled: Fraction, *, status: str, same=eq) -> bool:
    """Check all supplied evidence against a proposed cumulative execution.

    Entry evidence is exact. A close reservation supplies its own lot-aware comparator.
    Missing fields alone neither contradict nor establish the proposed quantity.
    """
    amount = remaining = None
    for source in (row, row.get("info")):
        if not isinstance(source, dict):
            continue
        for key in FILL_FIELDS:
            value = source.get(key)
            if value in (None, ""):
                continue
            if source is not row and key == "filled" and isinstance(value, dict):
                if not filled:
                    return True
                value = value.get("totalSz")
            qty = _quantity(value)
            if qty is None:
                return True
            # OKX fillSz is the last increment, not a second cumulative total.
            if key == "fillSz" and qty <= filled:
                continue
            if not same(Fraction(qty), filled):
                return True

        # Retain native evidence even if CCXT supplied a different unified pair.
        use_qty = source is not row and row.get("_pb_native_amount_is_qty") is True
        amount_key = "qty" if use_qty else "amount"
        for key in (amount_key, "remaining", "leavesQty"):
            value = source.get(key)
            if value in (None, ""):
                continue
            qty = _quantity(value)
            if qty is None:
                return True
            if key == amount_key:
                if not qty or amount not in (None, qty):
                    return True
                amount = qty
            else:
                if remaining not in (None, qty):
                    return True
                remaining = qty

    if amount is None or remaining is None:
        return False
    if remaining > amount:
        return True
    # Cancellation can retire all leaves without executing the remainder.
    if remaining == 0 and status in _TERMINAL_ZERO_REMAINING:
        return filled > amount and not same(Fraction(amount), filled)
    return not same(Fraction(amount) - Fraction(remaining), filled)


def zero_fill(row: dict) -> bool | None:
    """True for proven zero, False for execution or conflict, None for sparse evidence."""
    explicit = row.get("filled") not in (None, "")
    pair = row.get("amount") not in (None, "") and row.get("remaining") not in (None, "")
    # Without a reported total, zero leaves cannot distinguish cancellation from a fill.
    status = str(row.get("status") or "").strip().lower() if explicit else ""
    if contradicts_filled(row, Fraction(0), status=status):
        return False
    return True if explicit or pair else None
