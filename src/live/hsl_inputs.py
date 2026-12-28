"""Immutable factual history transport for HSL (no trading decisions).

Consume the manager's *current canonical batch*, not a concatenation of snapshots.
Rust owns clipping, ordering, reconstruction and estimation. These copies never
use the manager's derived psize/pprice or infer execution sequence from trade IDs.
"""

from dataclasses import asdict, dataclass, field
import math
import struct
from typing import Iterable, Mapping

import numpy as np

from candlestick_manager import CANDLE_DTYPE
from fill_events_manager import (
    FillEvent,
    FEE_QUALITY_EXACT,
    FEE_QUALITY_CONVERTED,
    PNL_CONTRACT_CURRENT,
    PNL_SOURCE_AUTHORITATIVE,
    PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED,
    PNL_SOURCE_PENDING,
)


def _number(value):
    """Missing or damaged historical components stay explicitly missing."""
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _identified(value):
    return isinstance(value, str) and value.strip().lower() not in (
        "",
        "none",
        "null",
        "nan",
    )


def _timestamp(value):
    # Do not truncate fractional timestamps or invent the time of an undated fill.
    if isinstance(value, bool):
        return None
    try:
        result = int(value)
        if result != value or not 0 <= result <= 2**63 - 1:
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return result


@dataclass(frozen=True)
class Fill:
    identity: str
    timestamp: int
    delta: float | None
    price: float | None
    realized: float | None
    fee: float | None
    # The manager has already resolved revisions. No cross-snapshot merging and
    # no inference from local arrival order or numeric exchange IDs is allowed.
    sequence: None = None
    revision: int = 0


@dataclass(frozen=True)
class PairFills:
    symbol: str
    pside: str
    fills: tuple[Fill, ...]
    reasons: tuple[str, ...]

    def payload(self):
        return [asdict(fill) for fill in self.fills]


@dataclass(frozen=True)
class FillTape:
    pairs: tuple[PairFills, ...]
    # Rows without usable attribution/time are excluded and disclosed globally.
    reasons: tuple[str, ...]


def capture_fills(
    events: Iterable[FillEvent], multipliers: Mapping[str, float]
) -> FillTape:
    """Copy canonical manager fills in native contract quantities.

    This consumes the manager's normalized contract, including its supported
    optional-field defaults (complete supplied PnL and native unit multiplier 1).
    It does not demand raw-field-presence certificates from normalized objects.
    ``multipliers`` is current factual market metadata. A missing/changed normalized
    fill multiplier makes that fill's quantity unknown; independently usable cashflows
    survive. Unknown accounting contracts cannot supply gross/fee amounts. Pending
    PnL is absent, including a producer's placeholder zero. Estimated PnL under the
    current contract remains usable and disclosed. No historical defect blocks
    other fields or pairs, and no factual ledger is changed.
    """
    grouped, quality, global_reasons = {}, {}, set()
    for event in events:
        symbol, pside = event.symbol, event.position_side
        if not _identified(symbol) or pside not in ("long", "short"):
            global_reasons.add("unattributed_fill")
            continue
        key = symbol, pside
        reasons = quality.setdefault(key, set())
        rows = grouped.setdefault(key, [])
        timestamp = _timestamp(event.timestamp)
        if not _identified(event.id) or timestamp is None or timestamp == 0:
            reasons.add("unidentified_or_undated_fill")
            continue
        if len(getattr(event, "source_ids", ())) > 1:
            reasons.add("aggregate_fill_sequence_unavailable")
        quantity = _number(event.qty)
        if (
            event.side not in ("buy", "sell")
            or quantity is None
            or (event.side == "buy" and quantity < 0)
            or (event.side == "sell" and quantity > 0)
        ):
            quantity = None
            reasons.add("invalid_fill_quantity")
        fill_multiplier = _number(event.c_mult)
        current_multiplier = _number(multipliers.get(symbol))
        if (
            fill_multiplier is None
            or fill_multiplier <= 0
            or current_multiplier is None
            or current_multiplier <= 0
            or not math.isclose(
                fill_multiplier, current_multiplier, rel_tol=1e-12, abs_tol=0.0
            )
        ):
            quantity = None
            reasons.add("fill_contract_units_unavailable")
        price = _number(event.price)
        if price is None or price <= 0:
            price = None
            reasons.add("invalid_fill_price")
        realized, fee = _number(event.pnl), _number(event.fee_paid)
        if event.pnl_contract != PNL_CONTRACT_CURRENT:
            realized = fee = None
            reasons.add("fill_accounting_contract_unavailable")
        else:
            if event.pnl_status == "pending" or event.pnl_source == PNL_SOURCE_PENDING:
                realized = None
                reasons.add("pending_realized_pnl")
            elif event.pnl_status != "complete":
                realized = None
                reasons.add("unknown_pnl_completeness")
            elif event.pnl_source not in (
                PNL_SOURCE_AUTHORITATIVE,
                PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED,
            ):
                reasons.add("estimated_realized_pnl")
            if realized is None:
                reasons.add("missing_realized_pnl")
            if fee is None:
                reasons.add("missing_fill_fee")
            elif event.fee_quality not in (FEE_QUALITY_EXACT, FEE_QUALITY_CONVERTED):
                reasons.add("estimated_fill_fee")
        rows.append(Fill(event.id, timestamp, quantity, price, realized, fee))
    return FillTape(
        tuple(
            PairFills(*key, tuple(grouped[key]), tuple(sorted(quality[key])))
            for key in sorted(grouped)
        ),
        tuple(sorted(global_reasons)),
    )


# Packed native-endian int64 timestamp and four binary64 components. Bytes
# detach even a strided manager view and cannot be made writable by a consumer.
_CANDLE_DTYPE = np.dtype([("ts", "=i8"), ("ohlc", "=f8", 4)])
_OHLC = ("o", "h", "l", "c")


@dataclass(frozen=True)
class CandleTape:
    _rows: bytes = field(repr=False, hash=False)
    minutes: int | None
    available_at: int | None
    reasons: tuple[str, ...]

    def __len__(self):
        return len(self._rows) // _CANDLE_DTYPE.itemsize

    def __eq__(self, other):
        if not isinstance(other, CandleTape):
            return NotImplemented
        if (self.minutes, self.available_at, self.reasons) != (
            other.minutes, other.available_at, other.reasons
        ):
            return False
        if self._rows == other._rows:
            return True
        # Preserve the sign in transport, but compare -0.0 and 0.0 as numbers.
        left = np.frombuffer(self._rows, dtype=_CANDLE_DTYPE)
        right = np.frombuffer(other._rows, dtype=_CANDLE_DTYPE)
        return np.array_equal(left["ts"], right["ts"]) and np.array_equal(
            left["ohlc"], right["ohlc"], equal_nan=True
        )

    def native_rows(self, available_at):
        # Only the transport needs Python scalars. Never retain the expanded
        # tuples or pass the packed missing-value marker to Rust or JSON.
        missing = "missing_candle_component" in self.reasons
        for start, o, h, l, c in struct.iter_unpack("=q4d", self._rows):
            if missing:
                o, h, l, c = (None if math.isnan(v) else v for v in (o, h, l, c))
            yield start, self.minutes, o, h, l, c, available_at

    def payload(self):
        return [
            dict(start=t, minutes=m, open=o, high=h, low=l, close=c, available_at=at)
            for t, m, o, h, l, c, at in self.native_rows(self.available_at)
        ]


def _candle_rows(rows, reasons):
    if type(rows) is np.ndarray and rows.ndim == 1 and rows.dtype == CANDLE_DTYPE:
        # Only the manager schema guarantees int64 dates and float32 prices.
        # Exclude undated rows before diagnosing components, as for mappings.
        dated = rows["ts"] >= 0
        if not dated.all():
            reasons.add("undated_candle")
            rows = rows[dated]
        packed = np.empty(len(rows), dtype=_CANDLE_DTYPE)
        packed["ts"] = rows["ts"]
        # Widening a signaling NaN can raise before the shared nonfinite
        # check below. It must still be reported as a missing component.
        with np.errstate(invalid="ignore"):
            for i, name in enumerate(_OHLC):
                packed["ohlc"][:, i] = rows[name]
        return packed

    def checked():
        for row in rows:
            timestamp = _timestamp(row["ts"])
            if timestamp is None:
                reasons.add("undated_candle")
                continue
            yield timestamp, tuple(_number(row[name]) for name in _OHLC)

    return np.fromiter(checked(), dtype=_CANDLE_DTYPE)


def capture_candles(rows, *, minutes: int, observed_at: int) -> CandleTape:
    """Copy one factual manager resolution before any resampling or gap filling.

    ``rows`` has the manager's structured-array fields (ts/o/h/l/c), or
    equivalent mappings. ``observed_at`` is capture time, not exchange
    candle time. The Rust price primitive handles completeness, source conflicts,
    window clipping and the approved ephemeral projections.
    """
    if type(minutes) is not int or minutes not in (1, 5, 15, 60):
        raise ValueError("unsupported HSL candle resolution")
    observed_at = _timestamp(observed_at)
    if observed_at is None:
        raise ValueError("invalid HSL candle capture time")
    reasons = set()
    packed = _candle_rows(rows, reasons)
    if not len(packed):
        # No surviving row carries a resolution or an observation clock.
        return CandleTape(b"", None, None, tuple(sorted(reasons)))
    prices = packed["ohlc"]
    missing = ~np.isfinite(prices)
    if missing.any():
        reasons.add("missing_candle_component")
        prices[missing] = np.nan
    return CandleTape(packed.tobytes(), minutes, observed_at, tuple(sorted(reasons)))
