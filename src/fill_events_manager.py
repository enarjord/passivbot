"""Fill events management module.

Provides a reusable manager that keeps local cache of canonicalised fill events,
fetches fresh data from the exchange when requested, and exposes convenient query
APIs (PnL summaries, cumulative PnL, last fill timestamps, etc.).

Includes exchange-specific fetchers for supported canonical fill-ingestion
connectors and a shared fill-event interface.
"""

from __future__ import annotations

from passivbot_exceptions import FillEventDataError

import argparse
import asyncio
import errno
import hashlib
import inspect
import json
import logging
import marshal
import math
import os
import re
import shutil
import sys
import tempfile
import time
import zlib
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from importlib import import_module
from operator import attrgetter
from pathlib import Path
from threading import Lock
from typing import Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypedDict

import passivbot_rust as pbr
from live.partial_fills import fill_order_id
from ccxt.base.errors import OrderNotFound, RateLimitExceeded
from bitget_fill_history import BITGET_UTA_RETENTION_MS, bitget_fill_pages
from bitget_normalization import (
    deduce_side_pside,
    deduce_uta_side_pside as _deduce_uta_side_pside,
    normalize_bitget_fee_detail as _normalize_bitget_fee_detail,
    normalize_uta_fill_payload as _normalize_uta_fill_payload,
)
from config import load_input_config, prepare_config
from live.diagnostic_safety import bounded_exception_type, exception_text_contains
from live.state_refresh import AuthoritativeSurfaceUnavailable

try:
    from utils import (  # type: ignore
        AmbiguousMarketIdentifier,
        MarketIdentifierResolutionError,
        MarketIdentifierExchangeMismatch,
        UnknownMarketIdentifier,
        cancel_tasks_on_error,
        to_standard_exchange_name,
        ts_to_date,
    )
except ImportError:  # pragma: no cover - fallback for package-relative execution
    from .utils import (
        AmbiguousMarketIdentifier,
        MarketIdentifierResolutionError,
        MarketIdentifierExchangeMismatch,
        UnknownMarketIdentifier,
        cancel_tasks_on_error,
        to_standard_exchange_name,
        ts_to_date,
    )

from logging_setup import configure_logging
from procedures import load_user_info
from pure_funcs import ensure_millis

logger = logging.getLogger(__name__)
_TYPE_MARKER_RE = re.compile(r"0x([0-9a-fA-F]{4})", re.IGNORECASE)
_LEADING_HEX4_RE = re.compile(r"^(?:0x)?([0-9a-fA-F]{4})", re.IGNORECASE)

# Throttle state for spammy warnings
_pnl_discrepancy_last_log: Dict[str, float] = {}  # exchange:user -> last log time
_pnl_discrepancy_last_delta: Dict[str, float] = {}  # exchange:user -> last delta value
_PNL_DISCREPANCY_THROTTLE_SECONDS = 3600.0  # Log at most once per hour if delta unchanged
_PNL_DISCREPANCY_CHANGE_THRESHOLD = 0.10  # Consider delta "changed" if >10%
_PNL_DISCREPANCY_MIN_SECONDS = 900.0  # Minimum seconds between logs even if delta changes
PNL_SOURCE_AUTHORITATIVE = "authoritative"
PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED = "authoritative_cycle_reconciled"
PNL_SOURCE_PENDING = "pending"
PNL_SOURCE_SYNTHETIC_EXACT = "synthetic_fill_reconstruction_exact"
PNL_SOURCE_SYNTHETIC_DEGRADED = "synthetic_fill_reconstruction_degraded"
PNL_CONTRACT_GROSS_SIGNED_FEE_PAID_V1 = "gross_pnl_signed_fee_paid_v1"
PNL_CONTRACT_GROSS_QUOTE_FEE_BEST_EFFORT_V2 = "gross_pnl_quote_fee_best_effort_v2"
PNL_CONTRACT_CURRENT = PNL_CONTRACT_GROSS_QUOTE_FEE_BEST_EFFORT_V2
DEFAULT_FALLBACK_FEE_FRACTION = 0.0002
DEFAULT_MAX_ABS_FEE_FRACTION = 0.001
DEFAULT_FEE_CONVERSION_MAX_AGE_MS = 24 * 60 * 60 * 1000

FEE_SOURCE_REPORTED_QUOTE = "reported_quote"
FEE_SOURCE_REPORTED_CONVERTED = "reported_converted"
FEE_SOURCE_ESTIMATED_RATE = "estimated_rate"
FEE_SOURCE_FALLBACK_PCT = "fallback_pct"
FEE_SOURCE_EXISTING = "existing_fee_paid"
FEE_SOURCE_NONE = "none"

FEE_QUALITY_EXACT = "exact"
FEE_QUALITY_CONVERTED = "converted"
FEE_QUALITY_ESTIMATED = "estimated"
FEE_QUALITY_FALLBACK = "fallback"
FEE_QUALITY_SANITY_REPLACED = "sanity_replaced"

FEE_FALLBACK_REASON_NONE = "none"
FEE_FALLBACK_REASON_NO_FEE = "no_fee"
FEE_FALLBACK_REASON_NO_NOTIONAL = "no_notional"
FEE_FALLBACK_REASON_UNRESOLVED_NON_QUOTE = "unresolved_non_quote"
FEE_FALLBACK_REASON_RATE_UNAVAILABLE = "rate_unavailable"
FEE_FALLBACK_REASON_RATE_OUT_OF_BOUNDS = "rate_out_of_bounds"
FEE_FALLBACK_REASON_SANITY_REPLACED = "sanity_replaced"


class FillEventCacheDiskFullError(RuntimeError):
    """Raised when the trading-critical fill event cache cannot be persisted."""


class FillEventCacheContractError(RuntimeError):
    """Raised when persisted fills or their metadata violate the cache contract."""


def _fill_number(value, converter):
    try:
        return converter(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FillEventDataError("invalid numeric fill value") from exc


def _fill_float(value) -> float:
    return _fill_number(value, float)


def _fill_int(value) -> int:
    return _fill_number(value, int)


def _fill_datetime(timestamp) -> str:
    try:
        return ts_to_date(timestamp)
    except (TypeError, ValueError, OverflowError, OSError) as exc:
        raise FillEventDataError("invalid fill timestamp") from exc


def _cache_metadata_timestamp(metadata: Dict[str, object], key: str) -> int:
    """Classify invalid persisted bounds at their data boundary, not as code bugs."""
    try:
        return int(metadata.get(key, 0) or 0)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FillEventCacheContractError(f"invalid fill-cache metadata timestamp: {key}") from exc


def _is_disk_full_error(exc: BaseException) -> bool:
    try:
        if isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ENOSPC:
            return True
    except BaseException:
        pass
    return exception_text_contains(
        exc, ("No space left on device",), case_sensitive=True
    )


def _format_ms(ts: Optional[int]) -> str:
    if ts is None:
        return "None"
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@lru_cache(maxsize=4096)
def _day_key_for_index(day_index: int) -> str:
    return datetime.fromtimestamp(day_index * 86_400, tz=timezone.utc).strftime("%Y-%m-%d")


def _day_key(timestamp_ms: int) -> str:
    return _day_key_for_index(int(timestamp_ms) // 86_400_000)


def _merge_fee_lists(fees_a: object, fees_b: object) -> Optional[List[Dict[str, object]]]:
    merged: Dict[str, Dict[str, object]] = {}
    preserved: List[Dict[str, object]] = []
    for entry in _fee_entries(fees_a) + _fee_entries(fees_b):
        # Do not turn missing or malformed amounts into an authoritative zero.
        # Keep these entries visible to the fee policy, including when other
        # same-currency components have usable amounts.
        raw_cost = entry.get("cost")
        try:
            cost = float(raw_cost)
        except (TypeError, ValueError, OverflowError):
            cost = None
        if (
            isinstance(raw_cost, bool)
            or cost is None
            or not math.isfinite(cost)
            or not _fee_entry_has_reported_amount(entry)
        ):
            preserved.append(dict(entry))
            continue
        if set(entry) - {"cost", "currency", "code"}:
            # Signed fields, rebates and rates determine cashflow independently
            # of cost. Retain those components instead of inheriting only the
            # first component's sign metadata after summing costs.
            preserved.append(dict(entry))
            continue
        currency = _fee_entry_currency(entry)
        if currency not in merged:
            merged[currency] = dict(entry)
            merged[currency]["cost"] = cost
        else:
            merged[currency]["cost"] += cost
    result = [dict(value) for value in merged.values()] + preserved
    return result or None


def _fee_entries(fees: object) -> List[Dict[str, object]]:
    if fees is None:
        return []
    if isinstance(fees, dict):
        return [fees] if fees else []
    if isinstance(fees, (int, float, str, bool)):
        # Preserve both explicit zero and unusable scalar evidence. The amount
        # validator decides whether this is reported accounting or a fallback.
        return [{"cost": fees}]
    try:
        return [entry if isinstance(entry, dict) else {"cost": entry} for entry in fees]
    except TypeError:
        return [{"cost": fees}]


def _fee_cost(fees: Optional[Sequence]) -> float:
    """Sum fee costs defensively, tolerating missing/partial structures."""
    total = 0.0
    for entry in _fee_entries(fees):
        try:
            total += float(entry.get("cost", 0.0))
        except Exception:
            continue
    return total


def _fee_entry_signed_fee_paid(fee: Dict[str, object]) -> float:
    """Return signed cashflow for one raw fee entry.

    CCXT generally reports paid fees as positive absolute cost. Passivbot's
    canonical fill contract stores the balance impact instead: paid fee is
    negative and maker rebate is positive.
    """
    if "fee_paid" in fee:
        return float(fee.get("fee_paid") or 0.0)
    if fee.get("totalFee") not in (None, ""):
        return float(fee.get("totalFee") or 0.0)
    if fee.get("fee") not in (None, ""):
        value = float(fee.get("fee") or 0.0)
        return value if value < 0.0 else -abs(value)
    if fee.get("totalDeductionFee") not in (None, ""):
        return float(fee.get("totalDeductionFee") or 0.0)
    cost = float(fee.get("cost") or 0.0)
    if cost == 0.0:
        return 0.0
    try:
        rate = float(fee.get("rate"))
    except Exception:
        rate = 0.0
    fee_type = str(
        fee.get("type")
        or fee.get("feeType")
        or fee.get("liquidity")
        or fee.get("liquidity_type")
        or ""
    ).lower()
    rebate_markers = ("rebate", "maker_rebate")
    if cost < 0.0 or rate < 0.0 or any(marker in fee_type for marker in rebate_markers):
        return abs(cost)
    return -abs(cost)


def _fee_entry_currency(fee: Dict[str, object]) -> str:
    return str(fee.get("currency") or fee.get("code") or fee.get("feeCoin") or "").strip().upper()


def _fee_entry_has_reported_amount(fee: Dict[str, object]) -> bool:
    """Distinguish a finite reported amount, including zero, from a missing fee."""
    for key in ("fee_paid", "totalFee", "fee", "totalDeductionFee", "cost"):
        value = fee.get(key)
        if (key == "fee_paid" and key in fee) or value not in (None, ""):
            try:
                return not isinstance(value, bool) and math.isfinite(float(value))
            except (TypeError, ValueError, OverflowError):
                return False
    return False


def _reported_fee_amounts_by_currency(
    entries: Sequence[Dict[str, object]],
) -> Tuple[Dict[str, float], bool]:
    """Net only finite reported cashflows; retain whether any component is unknown."""
    amounts = defaultdict(float)
    unresolved = False
    for entry in entries:
        if not _fee_entry_has_reported_amount(entry):
            unresolved = True
            continue
        currency = _fee_entry_currency(entry)
        amounts[currency] += _fee_entry_signed_fee_paid(entry)
        if not math.isfinite(amounts[currency]):
            unresolved = True
    return amounts, unresolved


def _quote_currency_from_symbol(symbol: object) -> str:
    value = str(symbol or "").strip().upper()
    if ":" in value:
        suffix = value.rsplit(":", 1)[-1].strip()
        if suffix:
            return suffix
    if "/" in value:
        rhs = value.split("/", 1)[1]
        return rhs.split(":", 1)[0].strip()
    for quote in ("USDT", "USDC", "USD"):
        if value.endswith(quote) and len(value) > len(quote):
            return quote
    return ""


def _payload_quote_notional(payload: Dict[str, object]) -> float:
    raw_rows = _normalize_raw_field(payload.get("raw"))
    quote_value = _raw_quote_value(raw_rows)
    if quote_value > 0.0:
        return quote_value
    for key in ("cost", "value", "notional", "quoteQty", "quote_qty", "execValue"):
        try:
            value = abs(float(payload.get(key) or 0.0))
        except Exception:
            value = 0.0
        if value > 0.0:
            return value
    try:
        qty_abs = abs(float(payload.get("qty") or payload.get("amount") or 0.0))
        price = float(payload.get("price") or payload.get("fillPx") or 0.0)
        c_mult = _payload_contract_multiplier(payload, raw_rows)
    except Exception:
        return 0.0
    if qty_abs <= 0.0 or price <= 0.0 or c_mult <= 0.0:
        return 0.0
    return qty_abs * price * c_mult


def _fallback_fee_paid(payload: Dict[str, object], fallback_fee_fraction: float) -> float:
    notional = _payload_quote_notional(payload)
    if notional <= 0.0:
        return 0.0
    return -abs(notional * float(fallback_fee_fraction))


def _fee_rate_from_entries(fees: object) -> Optional[float]:
    rates = []
    for entry in _fee_entries(fees):
        try:
            rate = float(entry.get("rate"))
        except Exception:
            continue
        if rate == 0.0:
            continue
        rates.append(rate)
    if not rates:
        return None
    return sum(rates) / len(rates)


def _rate_estimated_fee_paid(payload: Dict[str, object], rate: float) -> float:
    notional = _payload_quote_notional(payload)
    if notional <= 0.0:
        return 0.0
    fee_abs = abs(notional * rate)
    return fee_abs if rate < 0.0 else -fee_abs


def _fee_is_estimate(payload: Dict[str, object]) -> bool:
    return (
        payload.get("fee_source") in (FEE_SOURCE_FALLBACK_PCT, FEE_SOURCE_ESTIMATED_RATE)
        or payload.get("fee_quality") == FEE_QUALITY_SANITY_REPLACED
    )


def _normalize_fee_paid_from_payload(
    payload: Dict[str, object],
    *,
    fallback_fee_fraction: float = DEFAULT_FALLBACK_FEE_FRACTION,
    max_abs_fee_fraction: float = DEFAULT_MAX_ABS_FEE_FRACTION,
    quote_currency: Optional[str] = None,
    conversion_rates: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, object]]:
    """Resolve a fill fee to signed quote-currency balance impact.

    The stored contract remains split into gross price PnL (`pnl`) and signed
    quote-currency fee impact (`fee_paid`). Missing or unusable fees are
    replaced with the configured fallback percentage; setting that percentage to
    zero makes the fallback fee exactly zero.
    """
    quote = (quote_currency or _quote_currency_from_symbol(payload.get("symbol"))).upper()
    conversion_rates = conversion_rates or {}
    entries = _fee_entries(payload.get("fees")) + _fee_entries(payload.get("fee"))
    notional = _payload_quote_notional(payload)

    fee_paid = 0.0
    fee_source = FEE_SOURCE_NONE
    fee_quality = FEE_QUALITY_FALLBACK
    fee_currency = ""
    conversion_source = "none"
    unresolved_non_quote = False
    original_fee_paid: Optional[float] = None
    original_fee_ratio: Optional[float] = None
    original_fee_source: Optional[str] = None
    original_fee_quality: Optional[str] = None
    fallback_reason = FEE_FALLBACK_REASON_NONE

    payload_fee_source = str(payload.get("fee_source") or "")
    trusted_fee_paid = (
        "fee_paid" in payload
        and (
            (payload_fee_source and payload_fee_source != FEE_SOURCE_NONE)
            or str(payload.get("pnl_contract") or "") == PNL_CONTRACT_CURRENT
            or (not entries and float(payload.get("fee_paid") or 0.0) != 0.0)
        )
    )
    # Revisit estimates only when the retained amounts can be resolved.
    # An outlier is resolved evidence too, and must pass the same sanity check.
    if entries and (not trusted_fee_paid or _fee_is_estimate(payload)):
        converted_total = 0.0
        saw_quote = False
        saw_converted = False
        saw_ticker_conversion = False
        amounts, unresolved_amount = _reported_fee_amounts_by_currency(entries)
        for currency, signed in amounts.items():
            if not fee_currency and currency:
                fee_currency = currency
            if not currency or (quote and currency == quote):
                converted_total += signed
                saw_quote = True
                continue
            rate = conversion_rates.get(currency)
            if signed == 0.0:
                # A zero balance impact needs no price conversion.
                saw_converted = True
                continue
            if rate is None or not math.isfinite(float(rate)) or float(rate) <= 0.0:
                unresolved_non_quote = True
                continue
            converted_total += signed * float(rate)
            saw_converted = True
            saw_ticker_conversion = True
        if (saw_quote or saw_converted) and not (unresolved_amount or unresolved_non_quote):
            fee_paid = converted_total
            if saw_converted:
                fee_source = FEE_SOURCE_REPORTED_CONVERTED
                fee_quality = FEE_QUALITY_CONVERTED
                conversion_source = "ticker" if saw_ticker_conversion else "zero_amount"
            else:
                fee_source = FEE_SOURCE_REPORTED_QUOTE
                fee_quality = FEE_QUALITY_EXACT
                conversion_source = "same_currency"

    if fee_source == FEE_SOURCE_NONE and trusted_fee_paid:
        fee_paid = float(payload.get("fee_paid") or 0.0)
        fee_source = str(payload.get("fee_source") or FEE_SOURCE_EXISTING)
        fee_quality = str(payload.get("fee_quality") or FEE_QUALITY_EXACT)
        fee_currency = str(payload.get("fee_currency") or quote or "").upper()
        conversion_source = str(payload.get("fee_conversion_source") or "none")
        unresolved_non_quote = False

    if fee_source == FEE_SOURCE_NONE:
        rate = _fee_rate_from_entries(entries)
        if rate is not None and abs(rate) <= max(float(max_abs_fee_fraction), 0.0):
            fee_paid = _rate_estimated_fee_paid(payload, rate)
            fee_source = FEE_SOURCE_ESTIMATED_RATE
            fee_quality = FEE_QUALITY_ESTIMATED
        else:
            fee_paid = _fallback_fee_paid(payload, fallback_fee_fraction)
            fee_source = FEE_SOURCE_FALLBACK_PCT
            fee_quality = FEE_QUALITY_FALLBACK
            if unresolved_non_quote:
                fallback_reason = FEE_FALLBACK_REASON_UNRESOLVED_NON_QUOTE
            elif not entries:
                fallback_reason = FEE_FALLBACK_REASON_NO_FEE
            elif notional <= 0.0:
                fallback_reason = FEE_FALLBACK_REASON_NO_NOTIONAL
            elif rate is None:
                fallback_reason = FEE_FALLBACK_REASON_RATE_UNAVAILABLE
            else:
                fallback_reason = FEE_FALLBACK_REASON_RATE_OUT_OF_BOUNDS

    fee_ratio = fee_paid / notional if notional > 0.0 else 0.0
    sanity_max = max(float(max_abs_fee_fraction), 0.0)
    if notional > 0.0 and sanity_max > 0.0 and abs(fee_ratio) > sanity_max:
        original_fee_paid = fee_paid
        original_fee_ratio = fee_ratio
        original_fee_source = fee_source
        original_fee_quality = fee_quality
        fee_paid = _fallback_fee_paid(payload, fallback_fee_fraction)
        fee_ratio = fee_paid / notional if notional > 0.0 else 0.0
        fee_source = FEE_SOURCE_FALLBACK_PCT
        fee_quality = FEE_QUALITY_SANITY_REPLACED

    if fee_quality == FEE_QUALITY_SANITY_REPLACED:
        fallback_reason = FEE_FALLBACK_REASON_SANITY_REPLACED

    meta = {
        "fee_source": fee_source,
        "fee_quality": fee_quality,
        "fee_currency": fee_currency or quote,
        "fee_conversion_source": conversion_source,
        "fee_notional": notional,
        "fee_ratio": fee_ratio,
        "fee_sanity_replaced": fee_quality == FEE_QUALITY_SANITY_REPLACED,
        "fee_unresolved_non_quote": unresolved_non_quote,
        "fee_fallback_reason": fallback_reason,
    }
    if original_fee_paid is not None:
        meta.update(
            {
                "fee_original_paid": original_fee_paid,
                "fee_original_ratio": original_fee_ratio,
                "fee_original_source": original_fee_source,
                "fee_original_quality": original_fee_quality,
            }
        )
    return float(fee_paid), meta


def signed_fee_paid_from_fees(fees: object) -> float:
    """Return canonical signed fee cashflow from CCXT-style fee payloads."""
    # Coalescing keeps unusable entries in the raw fee list. They cannot
    # contribute a numeric amount here; the fee policy resolves the whole list
    # (or applies its documented fallback) before publication.
    return sum(
        _fee_entry_signed_fee_paid(entry)
        for entry in _fee_entries(fees)
        if _fee_entry_has_reported_amount(entry)
    )


def signed_fee_paid_from_payload(payload: Dict[str, object]) -> float:
    """Extract canonical signed fee cashflow from an exchange fill payload."""
    if "fee_paid" in payload:
        return float(payload.get("fee_paid") or 0.0)
    fee_paid = signed_fee_paid_from_fees(payload.get("fees"))
    if fee_paid != 0.0:
        return fee_paid
    fee_paid = signed_fee_paid_from_fees(payload.get("fee"))
    if fee_paid != 0.0:
        return fee_paid

    # KuCoin futures sometimes exposes explicit paid-fee fields in raw info even
    # when the CCXT fee wrapper is absent.
    raw_fee_paid = 0.0
    raw_items = _normalize_raw_field(payload.get("raw"))
    for raw in raw_items:
        data = raw.get("data") if isinstance(raw, dict) else raw
        if not isinstance(data, dict):
            continue
        info = data.get("info")
        info = info if isinstance(info, dict) else {}
        for source in (data, info):
            for key in ("openFeePay", "closeFeePay", "fee"):
                if key not in source:
                    continue
                try:
                    value = float(source.get(key) or 0.0)
                except Exception:
                    continue
                if value != 0.0:
                    raw_fee_paid += abs(value) if value < 0.0 else -abs(value)
    return raw_fee_paid


def fill_event_fee_fields(event: object) -> dict:
    """Expose the signed quote impact and only recognized fee provenance."""
    fields = {}
    fee = getattr(event, "fee_paid", getattr(event, "fee", None))
    if isinstance(fee, (float, int)) and not isinstance(fee, bool) and math.isfinite(fee):
        fields["fee"] = float(fee)
    source = getattr(event, "fee_source", None)
    if source in (FEE_SOURCE_REPORTED_QUOTE, FEE_SOURCE_REPORTED_CONVERTED,
                  FEE_SOURCE_ESTIMATED_RATE, FEE_SOURCE_FALLBACK_PCT,
                  FEE_SOURCE_EXISTING, FEE_SOURCE_NONE):
        fields["fee_source"] = source
    quality = getattr(event, "fee_quality", None)
    if quality in (FEE_QUALITY_EXACT, FEE_QUALITY_CONVERTED, FEE_QUALITY_ESTIMATED,
                   FEE_QUALITY_FALLBACK, FEE_QUALITY_SANITY_REPLACED):
        fields["fee_quality"] = quality
    return fields


def fill_event_net_pnl(event: object) -> float:
    """Return canonical net realized PnL for a FillEvent-like object."""
    pnl = float(getattr(event, "pnl", 0.0) or 0.0)
    fee_paid = float(getattr(event, "fee_paid", 0.0) or 0.0)
    return pnl + fee_paid


def _payload_pnl_source(payload: Dict[str, object]) -> str:
    source = str(payload.get("pnl_source") or "").strip().lower()
    if source:
        return source
    status = _payload_pnl_status(payload)
    return PNL_SOURCE_PENDING if status == "pending" else PNL_SOURCE_AUTHORITATIVE


def _is_synthetic_pnl_source(source: object) -> bool:
    return str(source or "").lower().startswith("synthetic_")


def _raw_quote_value(raw_rows: list[dict[str, object]]) -> float:
    total = 0.0
    for raw in raw_rows:
        if raw.get("source") == "fetch_my_trades" and raw.get("piece") in ("open", "close"):
            # The raw Hyperliquid execution is shared by both legs. Use the
            # canonical component's quantity and price for its own notional.
            continue
        data = raw.get("data")
        if not isinstance(data, dict):
            continue
        info = data.get("info")
        info = info if isinstance(info, dict) else {}
        item_value = 0.0
        for source in (data, info):
            for key in (
                "cost",
                "value",
                "execValue",
                "exec_value",
                "tradeValue",
                "trade_value",
                "notional",
            ):
                try:
                    value = abs(float(source.get(key) or 0.0))
                except Exception:
                    value = 0.0
                if value > 0.0:
                    item_value = value
                    break
            if item_value > 0.0:
                break
        total += item_value
    return total


def _payload_contract_multiplier(
    payload: Dict[str, object], raw_rows: list[dict[str, object]] | None = None
) -> float:
    # Bitget UTA linear execQty is already in base units. Its rounded execValue
    # is fee/notional evidence, not a contract-size measurement. Apply this on
    # cache reads too, overriding multipliers previously inferred from that value.
    if raw_rows is None:
        raw_rows = _normalize_raw_field(payload.get("raw"))
    if raw_rows and all(
        raw.get("source") == "uta_fills"
        and isinstance(raw.get("data"), dict)
        and raw["data"].get("category") in ("USDT-FUTURES", "USDC-FUTURES")
        for raw in raw_rows
    ):
        return 1.0
    try:
        explicit = float(payload.get("c_mult") or payload.get("contract_size") or 0.0)
    except Exception:
        explicit = 0.0
    try:
        qty_abs = abs(float(payload.get("qty") or payload.get("amount") or 0.0))
        price = float(payload.get("price") or 0.0)
    except Exception:
        return explicit if explicit > 0.0 else 1.0
    denominator = qty_abs * price
    if denominator <= 0.0:
        return explicit if explicit > 0.0 else 1.0
    if explicit <= 0.0 or _should_override_explicit_c_mult_from_raw(payload, raw_rows):
        inferred = _raw_quote_value(raw_rows) / denominator
        if inferred > 0.0:
            return inferred
    return explicit if explicit > 0.0 else 1.0


def _should_override_explicit_c_mult_from_raw(
    payload: dict[str, object], raw_rows: list[dict[str, object]]
) -> bool:
    """Repair stale multipliers inferred from the first child of a Bybit grouped fill."""
    if "+" not in str(payload.get("id") or ""):
        return False
    bybit_trade_rows = 0
    for raw in raw_rows:
        if raw.get("source") != "fetch_my_trades":
            continue
        data = raw.get("data")
        if not isinstance(data, dict):
            continue
        info = data.get("info")
        if not isinstance(info, dict):
            continue
        if info.get("execValue") is not None and info.get("execQty") is not None:
            bybit_trade_rows += 1
    return bybit_trade_rows > 1


def _market_contract_size(api: object, *, symbol: str = "", market_id: str = "") -> float:
    """Return CCXT contract size for a symbol/market id when markets are loaded."""
    candidates = [str(symbol or ""), str(market_id or "")]
    markets = getattr(api, "markets", None)
    if isinstance(markets, dict):
        for candidate in candidates:
            if not candidate:
                continue
            market = markets.get(candidate)
            if isinstance(market, dict):
                for key in ("contractSize", "contract_size"):
                    try:
                        value = float(market.get(key) or 0.0)
                    except (TypeError, ValueError):
                        value = 0.0
                    if value > 0.0:
                        return value
        market_id_upper = str(market_id or "").upper()
        if market_id_upper:
            for market in markets.values():
                if not isinstance(market, dict):
                    continue
                if str(market.get("id") or "").upper() != market_id_upper:
                    continue
                for key in ("contractSize", "contract_size"):
                    try:
                        value = float(market.get(key) or 0.0)
                    except (TypeError, ValueError):
                        value = 0.0
                    if value > 0.0:
                        return value
    market_fn = getattr(api, "market", None)
    if callable(market_fn):
        for candidate in candidates:
            if not candidate:
                continue
            try:
                market = market_fn(candidate)
            except Exception:
                continue
            if not isinstance(market, dict):
                continue
            for key in ("contractSize", "contract_size"):
                try:
                    value = float(market.get(key) or 0.0)
                except (TypeError, ValueError):
                    value = 0.0
                if value > 0.0:
                    return value
    return 1.0


def _payload_signed_effective_qty(payload: Dict[str, object]) -> float:
    try:
        qty = float(payload.get("qty") or payload.get("amount") or 0.0)
    except Exception:
        qty = 0.0
    return qty * _payload_contract_multiplier(payload)


def ensure_qty_signage(events: List[Dict[str, object]]) -> None:
    """Normalize qty sign convention: buys positive, sells negative."""
    for ev in events:
        side = str(ev.get("side") or "").lower()
        qty = float(ev.get("qty") or ev.get("amount") or 0.0)
        if qty == 0.0:
            continue
        if side == "buy" and qty < 0:
            ev["qty"] = abs(qty)
        elif side == "sell" and qty > 0:
            ev["qty"] = -abs(qty)


def _fill_position_side(payload: Dict[str, object]) -> str:
    position_side = str(payload.get("position_side") or payload.get("pside") or "").lower()
    if position_side in {"long", "short"}:
        return position_side
    # Binance income can outlive the matching trade endpoint's retention.
    # A standalone accounting row has no position effect or attributable side.
    if (
        position_side == "unknown"
        and _fill_float(payload.get("qty")) == 0.0
        and _fill_float(payload.get("amount") or 0.0) == 0.0
        and _fill_float(payload.get("price")) == 0.0
    ):
        raw = _normalize_raw_field(payload.get("raw"))
        if raw and all(
            row.get("source") in ("binance_income_realized_pnl", "binance_income_commission")
            for row in raw
        ):
            return position_side
    raise FillEventDataError("fill position_side must be long or short")


def _compute_add_reduce(pos_side: str, qty_signed: float) -> Tuple[float, float]:
    """Compute add/reduce amounts based on position side and signed qty.

    Args:
        pos_side: "long" or "short"
        qty_signed: Signed quantity (buy +, sell -)

    Returns:
        (add_amt, reduce_amt) tuple
    """
    if pos_side == "short":
        add_amt = max(-qty_signed, 0.0)  # sells are negative -> add
        reduce_amt = max(qty_signed, 0.0)  # buys positive -> reduce short
    else:
        add_amt = max(qty_signed, 0.0)  # buys add to long
        reduce_amt = max(-qty_signed, 0.0)  # sells reduce long
    return add_amt, reduce_amt


def compute_psize_pprice(
    events: List[Dict[str, object]],
    initial_state: Optional[Dict[Tuple[str, str], Tuple[float, float]]] = None,
) -> Dict[Tuple[str, str], Tuple[float, float]]:
    """
    Annotate each fill with the position after it, carrying full precision between fills.

    Args:
        events: List of fill event dicts (must have: symbol, position_side, side, qty, price)
                Qty sign must be normalized (buy +, sell -).
        initial_state: Optional starting positions {(symbol, pside): (size, price)}

    Returns:
        Final position state after all fills: {(symbol, pside): (size, price)}
    """
    grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for ev in events:
        grouped[str(ev.get("symbol") or ""), _fill_position_side(ev)].append(ev)

    final_state: Dict[Tuple[str, str], Tuple[float, float]] = {}

    for key, evs in grouped.items():
        evs.sort(key=lambda x: x.get("timestamp", 0))

        psize, pprice = initial_state.get(key, (0.0, 0.0)) if initial_state else (0.0, 0.0)
        for ev in evs:
            qty_signed = float(ev.get("qty") or ev.get("amount") or 0.0) * float(
                ev.get("c_mult", 1.0) or 1.0
            )
            price = float(ev.get("price") or 0.0)
            add_amt, reduce_amt = _compute_add_reduce(key[1], qty_signed)

            if add_amt > 0:
                if psize <= 0:
                    pprice = price
                else:
                    pprice = ((psize * pprice) + (add_amt * price)) / (psize + add_amt)
                psize += add_amt
            if reduce_amt > 0:
                psize = max(0.0, psize - reduce_amt)
                if psize <= 1e-12:
                    psize = 0.0
                    pprice = 0.0

            ev["psize"] = round(psize, 12)
            ev["pprice"] = pprice

        final_state[key] = (psize, pprice)

    return final_state


def apply_exchange_raw_position_overrides(
    events: List[Dict[str, object]], *, hyperliquid_flat_replay_start_ms: int = 0
) -> None:
    apply_hyperliquid_raw_psize_overrides(
        events, flat_replay_start_ms=hyperliquid_flat_replay_start_ms
    )
    from exchanges.lighter_fill_events import apply_lighter_raw_position_overrides

    apply_lighter_raw_position_overrides(events)


def _hyperliquid_additive_bounds(
    event: Dict[str, object], component_order: Sequence[int],
) -> Optional[Tuple[Decimal, Decimal]]:
    """Return the exact native size bounds of a complete additive execution chain."""
    raw = _normalize_raw_field(event.get("raw"))
    if len(component_order) != len(raw):
        return None
    is_long = _fill_position_side(event) == "long"
    first = last = None
    for index in component_order:
        item = raw[index]
        trade = item["data"]  # Every raw row produced a parsed component.
        try:
            sizes = _hyperliquid_signed_fill_sizes(trade)
            if sizes is None:
                return None
            before, delta = sizes
            after = before + delta
            if item.get("piece") == "open":
                if before * after >= 0:
                    return None
                before = Decimal(0)
            if before * after < 0 or (after > 0) != is_long or abs(after) <= abs(before):
                return None
            if (delta > 0) != is_long or (last is not None and before != last):
                return None
            price = _hyperliquid_native_size(trade["info"].get("px", trade.get("price")))
            if price <= 0 or (
                trade.get("price") is not None and _hyperliquid_native_size(trade["price"]) != price
            ):
                return None
        except FillEventDataError:
            return None
        if first is None:
            first = before
        last = after
    expected_qty = _hyperliquid_signed_effective_qty(event)
    if expected_qty is None or not math.isclose(
        float(last - first), expected_qty, rel_tol=1e-12, abs_tol=0.0
    ):
        return None
    return first, last


def _hyperliquid_reported_pnl(trade: Dict[str, object]) -> object:
    pnl = (trade.get("info") or {}).get("closedPnl")
    return trade.get("pnl") if pnl in (None, "") else pnl


@dataclass(frozen=True, slots=True)
class _HyperliquidClosedPnlEntry:
    """Entry price implied by one reducing execution's native ``closedPnl``."""

    price: Decimal
    qty: Decimal
    tolerance: Decimal
    can_anchor: bool


@dataclass(frozen=True, slots=True)
class _HyperliquidReductionProof:
    """Exact native size bounds of a complete reducing execution chain."""

    before: Decimal
    after: Decimal
    # One item per component in chain order; None when the component has no
    # explicit realized PnL evidence.
    entries: Tuple[Optional[_HyperliquidClosedPnlEntry], ...]


# Hyperliquid accounts realized PnL in fixed-point quote units. Bound closedPnl
# rounding by that precision, never by how a string spells trailing zeros, and
# allow the same relative slack as position-state matching.
_HYPERLIQUID_CLOSED_PNL_QUANTUM = Decimal("1e-6")
_HYPERLIQUID_ENTRY_RELATIVE_TOLERANCE = Decimal("1e-9")


def _hyperliquid_closed_pnl_entry(
    trade: Dict[str, object], price: Decimal, qty: Decimal, is_long: bool,
) -> Optional[_HyperliquidClosedPnlEntry]:
    """Return the entry interval supported by reported PnL, or None if absent.

    Hyperliquid's ``closedPnl`` is gross of fees and is computed from the
    exchange's exact entry price, so ``entry = px -/+ closedPnl / sz``. The
    reported value is rounded to the exchange's fixed quote precision.
    Missing or zero values do not prove a basis (a normalized default is
    indistinguishable from a real zero). Malformed values raise.
    """
    info = trade.get("info") or {}
    native = info.get("closedPnl") not in (None, "")
    raw_pnl = _hyperliquid_reported_pnl(trade)
    if raw_pnl in (None, ""):
        return None
    pnl = _hyperliquid_native_size(raw_pnl)
    if trade.get("pnl") not in (None, "") and _hyperliquid_native_size(trade["pnl"]) != pnl:
        raise FillEventDataError("Hyperliquid realized PnL disagrees with closedPnl")
    if pnl == 0:
        return _HyperliquidClosedPnlEntry(price, qty, Decimal(0), False)
    entry = price - pnl / qty if is_long else price + pnl / qty
    if entry <= 0:
        raise FillEventDataError("Hyperliquid realized PnL implies a non-positive entry")
    tolerance = (
        _HYPERLIQUID_CLOSED_PNL_QUANTUM / qty
        + abs(entry) * _HYPERLIQUID_ENTRY_RELATIVE_TOLERANCE
    )
    return _HyperliquidClosedPnlEntry(entry, qty, tolerance, native)


def _hyperliquid_reduction_proof(
    event: Dict[str, object], component_order: Sequence[int],
) -> Optional[_HyperliquidReductionProof]:
    """Return exact native bounds of a complete reducing execution chain.

    Every raw row must be a verified reduction of the event's position side
    (or the close leg of a flip), consecutive in native ``startPosition``, and
    the chain must reconcile to the event's signed quantity.
    """
    raw = _normalize_raw_field(event.get("raw"))
    if len(component_order) != len(raw):
        return None
    is_long = _fill_position_side(event) == "long"
    first = last = None
    entries: List[Optional[_HyperliquidClosedPnlEntry]] = []
    for index in component_order:
        item = raw[index]
        trade = item["data"]  # Every raw row produced a parsed component.
        try:
            sizes = _hyperliquid_signed_fill_sizes(trade)
            if sizes is None:
                return None
            before, delta = sizes
            after = before + delta
            piece = item.get("piece")
            if piece == "close":
                if before * after >= 0:
                    return None
                after = Decimal(0)
            elif piece is not None or before * after < 0:
                return None
            if before == 0 or (before > 0) != is_long or (delta > 0) == is_long:
                return None
            if last is not None and before != last:
                return None
            price = _hyperliquid_native_size(trade["info"].get("px", trade.get("price")))
            if price <= 0 or (
                trade.get("price") is not None and _hyperliquid_native_size(trade["price"]) != price
            ):
                return None
            entries.append(
                _hyperliquid_closed_pnl_entry(trade, price, abs(before - after), is_long)
            )
        except FillEventDataError:
            return None
        if first is None:
            first = before
        last = after
    expected_qty = _hyperliquid_signed_effective_qty(event)
    if expected_qty is None or not math.isclose(
        float(last - first), expected_qty, rel_tol=1e-12, abs_tol=0.0
    ):
        return None
    return _HyperliquidReductionProof(first, last, tuple(entries))


def _hyperliquid_reduction_basis(
    proof: _HyperliquidReductionProof, carried: Optional[float], *, same_timestamp_only: bool = False,
) -> Optional[float]:
    """Return the proven entry basis remaining after a partial close.

    A reduction does not change the average entry price, so every component's
    closedPnl-implied entry interval must contain it. A basis carried from a
    proven chain is the exact weighted entry and is kept when it lies in the
    intersection of those intervals. Otherwise the exchange's own closedPnl is
    authoritative, but only when every component reports it and the intervals
    intersect; the quantity-weighted implied entry is clamped into it.
    """
    evidence = [entry for entry in proof.entries if entry is not None]
    low = max((entry.price - entry.tolerance for entry in evidence), default=None)
    high = min((entry.price + entry.tolerance for entry in evidence), default=None)
    if carried is not None and math.isfinite(carried) and carried > 0.0:
        carried_decimal = Decimal(repr(carried))
        if not evidence or low <= carried_decimal <= high:
            return carried
    if (
        not evidence or len(evidence) != len(proof.entries) or low > high
        or (not same_timestamp_only and not all(entry.can_anchor for entry in evidence))
    ):
        return None
    total_qty = sum(entry.qty for entry in evidence)
    weighted = sum(entry.price * entry.qty for entry in evidence) / total_qty
    basis = min(max(weighted, low), high)
    result = float(basis)
    return result if math.isfinite(result) and result > 0 else None


@dataclass(frozen=True, slots=True)
class _HyperliquidReplayState:
    size: float
    basis: Optional[float]
    timestamp: int
    # Signed native size after this event when its basis is proven within the
    # covered suffix; None when the basis is not proven.
    proven_native_size: Optional[Decimal]


def apply_hyperliquid_raw_psize_overrides(
    events: List[Dict[str, object]], *, flat_replay_start_ms: int = 0
) -> None:
    """
    Improve Hyperliquid psize/pprice annotations from raw fill startPosition data.

    The generic annotator reconstructs positions from the locally cached event
    window, which is necessarily best-effort when the cache starts mid-position.
    Hyperliquid raw fills include the position size before each component fill;
    when present, use that exchange-provided state for the after-fill size.
    A caller-proven covered suffix also allows strictly additive chains to
    carry their basis forward from a raw flat opening across timestamps.
    A verified partial close in that suffix keeps a proven basis (or proves
    one from its native closedPnl) and its exact remaining native size, so
    later additive chains can continue from it.
    """
    recovered_state: Dict[Tuple[str, str], _HyperliquidReplayState] = {}
    unproven_order = set()
    if flat_replay_start_ms:
        for indexes, order in _hyperliquid_cohort_orders(events):
            if order != list(range(len(indexes))):
                unproven_order.update(indexes)
    for index, ev in enumerate(events):
        key = (str(ev.get("symbol") or ""), _fill_position_side(ev))
        components = _hyperliquid_raw_position_components(ev)
        candidates = [
            (after_size, qty, entry_price, reducing)
            for (
                _before_size,
                after_size,
                qty,
                _price,
                entry_price,
                reducing,
            ) in components
        ]

        if not candidates:
            recovered_state.pop(key, None)
            continue

        reducing_candidates = [item for item in candidates if item[3]]
        if reducing_candidates:
            after_size = min(item[0] for item in reducing_candidates)
            if after_size <= 1e-12:
                ev["psize"] = 0.0
                ev["pprice"] = 0.0
            else:
                weighted_qty = sum(
                    item[1] for item in reducing_candidates if item[2] > 0.0
                )
                if weighted_qty > 0.0:
                    ev["pprice"] = (
                        sum(
                            item[1] * item[2]
                            for item in reducing_candidates
                            if item[2] > 0.0
                        )
                        / weighted_qty
                    )
                ev["psize"] = round(after_size, 12)
        else:
            after_size = max(item[0] for item in candidates)
            ev["psize"] = round(after_size, 12)
            if after_size <= 1e-12:
                ev["pprice"] = 0.0
            elif all(item[0] - item[1] <= 1e-12 for item in candidates):
                weighted_qty = sum(item[1] for item in candidates if item[2] > 0.0)
                if weighted_qty > 0.0:
                    ev["pprice"] = (
                        sum(
                            item[1] * item[2]
                            for item in candidates
                            if item[2] > 0.0
                        )
                        / weighted_qty
                    )

        component_order = _unique_position_chain_order(
            [(component[0], component[1]) for component in components]
        )
        if component_order is None:
            recovered_state.pop(key, None)
            continue

        ordered_components = [components[index] for index in component_order]
        first_before = ordered_components[0][0]
        previous = recovered_state.get(key)
        event_timestamp = int(ev.get("timestamp") or 0)
        bounds = None
        reduction = None
        covered = index not in unproven_order and 0 < flat_replay_start_ms <= event_timestamp
        if covered:
            if reducing_candidates:
                reduction = _hyperliquid_reduction_proof(ev, component_order)
            else:
                bounds = _hyperliquid_additive_bounds(ev, component_order)
        proof_start = (
            bounds[0] if bounds is not None
            else reduction.before if reduction is not None
            else None
        )
        from_flat = bounds is not None and bounds[0] == 0
        basis: Optional[float] = None
        carries_proven = False
        if (
            previous is not None
            and event_timestamp > 0
            and index not in unproven_order
            and _is_same_position_size(previous.size, first_before)
        ):
            carries_proven = (
                proof_start is not None
                and previous.proven_native_size == proof_start
                and previous.timestamp <= event_timestamp
            )
            if previous.timestamp == event_timestamp or carries_proven:
                basis = previous.basis
            from_flat = from_flat or (carries_proven and bounds is not None)
        proven_reduction_basis = None
        if reduction is not None and reduction.after != 0:
            proven_reduction_basis = _hyperliquid_reduction_basis(
                reduction, previous.basis if carries_proven else None
            )
        position_size = first_before
        for (
            before_size,
            after_size,
            qty,
            price,
            entry_price,
            reducing,
        ) in ordered_components:
            if not _is_same_position_size(position_size, before_size):
                basis = None
                from_flat = False
            if reducing:
                if entry_price > 0.0:
                    basis = entry_price
                position_size = after_size
                if position_size <= 1e-12:
                    position_size = 0.0
                    basis = 0.0
            else:
                if before_size == 0 or (not from_flat and before_size <= 1e-12):
                    basis = price if price > 0.0 else None
                elif basis is not None and basis > 0.0 and after_size > 0.0:
                    basis = ((before_size * basis) + (qty * price)) / after_size
                else:
                    basis = None
                position_size = after_size

        # A verified chain's exact native after-size supersedes float replay,
        # whose cancellation can lose a small remainder of a large reduction.
        if bounds is not None:
            position_size = float(abs(bounds[1]))
        elif reduction is not None:
            position_size = float(abs(reduction.after))
        proven_native_size = None
        if from_flat:
            proven_native_size = bounds[1]
        elif proven_reduction_basis is not None:
            basis = proven_reduction_basis
            proven_native_size = reduction.after
        if basis is None or basis <= 0.0:
            proven_native_size = None

        ev["psize"] = round(position_size, 12)
        if position_size <= 1e-12 and proven_native_size is None:
            ev["pprice"] = 0.0
        elif basis is not None and basis > 0.0:
            ev["pprice"] = basis
        # A reported CCXT PnL can support the rest of this execution cohort.
        # Only native, consistent evidence may seed a later timestamp.
        if covered and reducing_candidates and proven_native_size is None:
            basis = (
                _hyperliquid_reduction_basis(reduction, None, same_timestamp_only=True)
                if reduction is not None and reduction.after and not carries_proven else None
            )
        recovered_state[key] = _HyperliquidReplayState(
            position_size, basis, event_timestamp, proven_native_size
        )


def _is_same_position_size(lhs: float, rhs: float) -> bool:
    if lhs == rhs:
        return True
    if not math.isfinite(lhs) or not math.isfinite(rhs):
        return False
    scale = max(1.0, abs(lhs), abs(rhs))
    return abs(lhs - rhs) <= max(1e-12, 16.0 * math.ulp(scale))


def _unique_position_chain_order(
    chains: Sequence[Tuple[float, float]],
) -> Optional[List[int]]:
    if not chains:
        return None
    if len(chains) == 1:
        return [0]
    heads = [
        index
        for index, chain in enumerate(chains)
        if not any(
            other_index != index and _is_same_position_size(chain[0], other[1])
            for other_index, other in enumerate(chains)
        )
    ]
    if len(heads) != 1:
        return None
    ordered = [heads[0]]
    while len(ordered) < len(chains):
        current_end = chains[ordered[-1]][1]
        successors = [
            index
            for index, chain in enumerate(chains)
            if index not in ordered and _is_same_position_size(chain[0], current_end)
        ]
        if len(successors) != 1:
            return None
        ordered.append(successors[0])
    return ordered


def _hyperliquid_native_size(value: object) -> Decimal:
    try:
        size = Decimal(str(value))
    except InvalidOperation as exc:
        raise FillEventDataError("invalid Hyperliquid position or execution size") from exc
    if not size.is_finite() or not math.isfinite(float(size)):
        raise FillEventDataError("invalid Hyperliquid position or execution size")
    return size


def _hyperliquid_trade_side(trade: Dict[str, object]) -> str:
    info = trade.get("info") or {}
    sides = {"b": "buy", "buy": "buy", "a": "sell", "sell": "sell"}
    raw_side = info.get("side")
    normalized = trade.get("side")
    native = sides.get(str(raw_side).lower())
    side = sides.get(str(normalized).lower())
    if (raw_side is not None and native is None) or (
        normalized is not None and side is None
    ) or (native and side and native != side):
        raise FillEventDataError("invalid Hyperliquid execution side")
    if native or side:
        return native or side
    raise FillEventDataError("missing Hyperliquid execution side")


def _hyperliquid_signed_fill_sizes(
    trade: Dict[str, object],
) -> tuple[Decimal, Decimal] | None:
    info = trade.get("info") or {}
    if "startPosition" not in info:
        return None
    before = _hyperliquid_native_size(info["startPosition"])
    size = _hyperliquid_native_size(info.get("sz", trade.get("amount")))
    if size <= 0:
        raise FillEventDataError("Hyperliquid execution size must be positive")
    if trade.get("amount") is not None and not math.isclose(
        float(size), _fill_float(trade["amount"]), rel_tol=1e-12, abs_tol=0.0
    ):
        raise FillEventDataError("Hyperliquid raw execution size disagrees with CCXT")
    return before, size if _hyperliquid_trade_side(trade) == "buy" else -size


def _hyperliquid_is_spot_fill(trade: Dict[str, object]) -> bool:
    coin = str((trade.get("info") or {}).get("coin") or "")
    symbol = str(trade.get("symbol") or "")
    return coin.startswith("@") or "/" in coin or ("/" in symbol and ":" not in symbol)


def _hyperliquid_raw_position_components(
    ev: Dict[str, object],
) -> List[Tuple[float, float, float, float, float, bool]]:
    """Return raw Hyperliquid (before, after, qty, price, basis, reducing) rows."""
    components: List[Tuple[float, float, float, float, float, bool]] = []
    raw_items = _normalize_raw_field(ev.get("raw"))
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        data = item.get("data")
        if not isinstance(data, dict):
            continue
        info = data.get("info")
        if not isinstance(info, dict) or "startPosition" not in info:
            continue
        try:
            signed_start = float(info.get("startPosition") or 0.0)
            start_position = abs(signed_start)
            # Native sz takes precedence over CCXT's rounded amount, as in
            # _hyperliquid_signed_fill_sizes.
            raw_qty = info.get("sz")
            if raw_qty in (None, ""):
                raw_qty = data.get("amount")
            qty = abs(float(raw_qty or 0.0))
            price = float(data.get("price") or info.get("px") or 0.0)
            pnl_value = _hyperliquid_reported_pnl(data)
            explicit_pnl = pnl_value not in (None, "")
            pnl = float(pnl_value) if explicit_pnl else 0.0
            if isinstance(pnl_value, bool) or not math.isfinite(pnl):
                continue
        except (TypeError, ValueError):
            continue
        if qty <= 0.0:
            continue
        piece = item.get("piece")
        if piece is not None:
            try:
                sizes = _hyperliquid_signed_fill_sizes(data)
                if sizes is None:
                    continue
                before, delta = sizes
                after = before + delta
            except FillEventDataError:
                continue
            if piece == "close":
                close_qty = float(abs(before))
                components.append((close_qty, 0.0, close_qty, price, 0.0, True))
            elif piece == "open":
                open_qty = float(abs(after))
                components.append((0.0, open_qty, open_qty, price, price, False))
            continue
        try:
            side = _hyperliquid_trade_side(data)
        except FillEventDataError:
            continue
        position_side = str(ev.get("position_side") or ev.get("pside") or "").lower()
        if not position_side:
            direction = str(info.get("dir") or "").lower()
            if "short" in direction:
                position_side = "short"
            elif "long" in direction:
                position_side = "long"
        if position_side == "short":
            if signed_start > 0:
                continue
            reducing = side == "buy"
        elif position_side == "long":
            if signed_start < 0:
                continue
            reducing = side == "sell"
        else:
            continue
        try:
            # Exact native arithmetic: float cancellation in a large reduction
            # must not break the chain link to the next component's start.
            native_start = abs(_hyperliquid_native_size(info.get("startPosition") or 0))
            native_qty = abs(_hyperliquid_native_size(raw_qty or 0))
        except FillEventDataError:
            continue
        after_size = float(
            max(Decimal(0), native_start - native_qty)
            if reducing
            else native_start + native_qty
        )
        entry_price = 0.0
        if reducing and price > 0.0 and explicit_pnl:
            entry_price = (
                price + (pnl / qty)
                if position_side == "short"
                else price - (pnl / qty)
            )
        elif start_position <= 1e-12:
            entry_price = price
        if not math.isfinite(entry_price):
            entry_price = 0.0
        components.append(
            (start_position, after_size, qty, price, entry_price, reducing)
        )
    return components


def _hyperliquid_fill_position_chain(
    ev: Dict[str, object]
) -> Optional[Tuple[float, float]]:
    """Return (before, after) position magnitudes from raw Hyperliquid fills.

    Hyperliquid reports the position size preceding every component fill, which
    is the only ordering evidence available for fills sharing a millisecond.
    """
    components = _hyperliquid_raw_position_components(ev)
    component_order = _unique_position_chain_order(
        [(component[0], component[1]) for component in components]
    )
    if component_order is None:
        return None
    ordered = [components[index] for index in component_order]
    return ordered[0][0], ordered[-1][1]


def _hyperliquid_signed_effective_qty(
    payload: Dict[str, object],
) -> Optional[float]:
    side = str(payload.get("side") or "").lower()
    if side not in {"buy", "sell"}:
        return None
    try:
        qty = abs(float(payload.get("qty") or payload.get("amount") or 0.0))
        qty *= _payload_contract_multiplier(payload)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(qty):
        return None
    return qty if side == "buy" else -qty


def _hyperliquid_component_validation_failure(
    event: Dict[str, object],
    child: Dict[str, object],
) -> Optional[str]:
    """Return why a normalized legacy aggregate component is unsafe."""
    try:
        parent_timestamp = int(event.get("timestamp") or 0)
        child_timestamp = int(child.get("timestamp") or 0)
        qty = float(child["qty"])
        price = float(child["price"])
        pnl = float(child["pnl"])
        parent_c_mult = float(event.get("c_mult", 1.0))
        child_c_mult = float(child.get("c_mult", 1.0))
    except (KeyError, TypeError, ValueError, OverflowError):
        return "component_fields"

    if child_timestamp <= 0 or child_timestamp != parent_timestamp:
        return "component_timestamp"
    child_symbol = str(child.get("symbol") or "")
    if not child_symbol or child_symbol != str(event.get("symbol") or ""):
        return "component_symbol"
    child_side = str(child.get("side") or "").lower()
    if child_side not in {"buy", "sell"} or child_side != str(
        event.get("side") or ""
    ).lower():
        return "component_side"
    child_position_side = str(child.get("position_side") or "").lower()
    if child_position_side not in {"long", "short"} or child_position_side != str(
        event.get("position_side") or event.get("pside") or ""
    ).lower():
        return "component_position_side"
    if not math.isfinite(qty) or qty <= 0.0:
        return "component_qty"
    if not math.isfinite(price) or price <= 0.0:
        return "component_price"
    if not math.isfinite(pnl):
        return "component_pnl"
    if (
        not math.isfinite(parent_c_mult)
        or parent_c_mult <= 0.0
        or not math.isfinite(child_c_mult)
        or child_c_mult <= 0.0
        or not math.isclose(parent_c_mult, child_c_mult, rel_tol=1e-12, abs_tol=1e-12)
    ):
        return "component_c_mult"

    position_components = _hyperliquid_raw_position_components(child)
    if len(position_components) != 1:
        return "component_position_chain"
    before_size, after_size, raw_qty, raw_price, entry_price, _reducing = (
        position_components[0]
    )
    if not all(
        math.isfinite(value)
        for value in (before_size, after_size, raw_qty, raw_price, entry_price)
    ):
        return "component_position_chain"
    if not math.isclose(raw_qty, qty, rel_tol=1e-12, abs_tol=1e-12):
        return "component_qty"
    if not math.isclose(raw_price, price, rel_tol=1e-12, abs_tol=1e-12):
        return "component_price"
    return None


def _hyperliquid_coalesced_reconciliation_failure(
    event: Dict[str, object],
    children: Sequence[Dict[str, object]],
) -> Optional[str]:
    """Return the aggregate field that prevents safe component expansion."""
    parent_ids = [part for part in str(event.get("id") or "").split("+") if part]
    child_ids = [str(child.get("id") or "") for child in children]
    if (
        len(parent_ids) != len(children)
        or len(set(parent_ids)) != len(parent_ids)
        or set(parent_ids) != set(child_ids)
    ):
        return "component_ids"
    source_ids = [str(value) for value in event.get("source_ids") or [] if value]
    if source_ids and (
        len(source_ids) != len(children)
        or len(set(source_ids)) != len(source_ids)
        or set(source_ids) != set(child_ids)
    ):
        return "source_ids"

    for child in children:
        failure = _hyperliquid_component_validation_failure(event, child)
        if failure is not None:
            return failure

    parent_qty = _hyperliquid_signed_effective_qty(event)
    child_qtys = [_hyperliquid_signed_effective_qty(child) for child in children]
    if parent_qty is None or any(qty is None for qty in child_qtys):
        return "signed_qty"

    estimated_parent = _fee_is_estimate(event)
    parent_entries, child_entries = [], []
    for component in (event, *children):
        entries = _fee_entries(component.get("fees")) + _fee_entries(component.get("fee"))
        if not entries and (estimated_parent or not _fee_entry_has_reported_amount(component)):
            return "accounting"
        if component is event:
            parent_entries = entries
        else:
            child_entries.extend(entries)

    # An estimate cannot prove the reported fee sum. Both sides must resolve
    # without a ticker. A zero net amount in another currency needs no price.
    quote = _quote_currency_from_symbol(event.get("symbol"))
    for entries in (parent_entries, child_entries):
        amounts, unresolved = _reported_fee_amounts_by_currency(entries)
        if unresolved:
            return "accounting"
        if estimated_parent and any(
            amount != 0.0 and currency not in ("", quote) for currency, amount in amounts.items()
        ):
            return "accounting"

    try:
        parent_pnl = float(event.get("pnl") or 0.0)
        child_pnl = sum(float(child.get("pnl") or 0.0) for child in children)
        parent_fee = (
            signed_fee_paid_from_fees(parent_entries)
            if estimated_parent else signed_fee_paid_from_payload(event)
        )
        child_fee = sum(signed_fee_paid_from_payload(child) for child in children)
    except (TypeError, ValueError, OverflowError):
        return "accounting"
    values = (parent_qty, *child_qtys, parent_pnl, child_pnl, parent_fee, child_fee)
    if not all(math.isfinite(float(value)) for value in values):
        return "accounting"

    def _reconciles(lhs: float, rhs: float) -> bool:
        return math.isclose(lhs, rhs, rel_tol=1e-12, abs_tol=1e-12)

    if not _reconciles(parent_qty, sum(qty for qty in child_qtys if qty is not None)):
        return "signed_qty"
    try:
        parent_price = float(event["price"])
        child_prices = [float(child["price"]) for child in children]
    except (KeyError, TypeError, ValueError, OverflowError):
        return "price_notional"
    if (
        not math.isfinite(parent_price)
        or parent_price <= 0.0
        or not _reconciles(
            abs(parent_qty) * parent_price,
            sum(
                abs(qty) * price
                for qty, price in zip(child_qtys, child_prices)
                if qty is not None
            ),
        )
    ):
        return "price_notional"
    if not _reconciles(parent_pnl, child_pnl):
        return "pnl"
    if not _reconciles(parent_fee, child_fee):
        return "fees"
    return None


def _restore_hyperliquid_singleton(
    event: Dict[str, object], trade: Dict[str, object],
) -> List[Dict[str, object]]:
    """Repair only cached side/fee changes or flips proven by a retained raw execution."""
    info = trade.get("info") or {}
    if _hyperliquid_is_spot_fill(trade):
        return []
    trade_id = str(trade.get("id") or info.get("tid") or "")
    event_id = str(event["id"])
    try:
        pieces = HyperliquidFetcher._normalize_trade_components(trade)
        if event_id != trade_id:
            matching = next((piece for piece in pieces if piece["id"] == event_id), None)
            if (
                matching is None or len(pieces) != 2
                or event.get("source_ids") != [event_id]
                or not _same_nested_fill_evidence(event["raw"], matching["raw"])
                or event["position_side"] != matching["position_side"]
                or event["symbol"] != matching["symbol"]
                or event["side"] != matching["side"]
                or event["timestamp"] != matching["timestamp"]
                or event["price"] != matching["price"]
                or event["pnl"] != matching["pnl"]
                or event["c_mult"] != matching["c_mult"]
                or abs(event["qty"]) != matching["qty"]
            ):
                raise FillEventDataError("cached Hyperliquid split leg disagrees with its source")
            if _same_nested_fill_evidence(event["fees"], matching["fees"]):
                return [event]

            # Two normalized legs prove native sizes are available. Reproduce
            # the old proportional allocation exactly from those sizes.
            [execution] = HyperliquidFetcher._normalize_trade_components(trade, split_flips=False)
            before, delta = _hyperliquid_signed_fill_sizes(trade)
            piece_size = abs(before if matching["raw"][0]["piece"] == "close" else before + delta)
            ratio = float(piece_size / abs(delta))
            legacy_fees = []
            for fee in _fee_entries(execution["fees"]):
                entry = dict(fee)
                if _fee_entry_has_reported_amount(entry):
                    entry = {
                        "currency": _fee_entry_currency(entry),
                        "fee_paid": _fee_entry_signed_fee_paid(entry) * ratio,
                        "rate": entry.get("rate"),
                    }
                legacy_fees.append(entry)
            if _same_nested_fill_evidence(event["fees"], legacy_fees):
                return [{**event, "fees": matching["fees"]}]
            raise FillEventDataError("cached Hyperliquid split leg disagrees with its source")

        if (
            event["symbol"] != pieces[0]["symbol"]
            or event["side"] != pieces[0]["side"]
            or event["timestamp"] != pieces[0]["timestamp"]
            or event["price"] != pieces[0]["price"]
            or event["pnl"] != sum(piece["pnl"] for piece in pieces)
            or _payload_contract_multiplier(event) != pieces[0]["c_mult"]
            or not math.isclose(
                abs(event["qty"]), sum(piece["qty"] for piece in pieces),
                rel_tol=1e-12, abs_tol=0.0,
            )
        ):
            raise FillEventDataError("cached Hyperliquid fill disagrees with its execution")

        native_builder_fee = info.get("builderFee") is not None and info.get("fee") is not None
        fee_changed = native_builder_fee and not _same_nested_fill_evidence(
            event.get("fees"), pieces[0]["fees"]
        )
        if len(pieces) == 1 and not fee_changed:
            return [{**event, "position_side": pieces[0]["position_side"]}]

        # Derived fee and position metadata must be recomputed from the leg
        # amounts. Preserve ownership labels and existing attribution only.
        for piece in pieces:
            for key in ("client_order_id", "pb_order_type", "provenance"):
                if key in event:
                    piece[key] = deepcopy(event[key])
        return pieces
    except FillEventDataError as exc:
        raise FillEventCacheContractError(
            "cached Hyperliquid fill cannot be reconciled to its execution; "
            "quarantine and rebuild the cache"
        ) from exc


def _expand_hyperliquid_coalesced_events(
    events: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    """Restore per-execution events from older Hyperliquid cache rows."""
    expanded: List[Dict[str, object]] = []
    for event in events:
        parent_ids = [part for part in str(event.get("id") or "").split("+") if part]
        source_ids = {str(value) for value in event.get("source_ids") or [] if value}
        is_legacy_aggregate = len(parent_ids) > 1 or len(source_ids) > 1
        raw_trades = [
            item.get("data")
            for item in _normalize_raw_field(event.get("raw"))
            if isinstance(item, dict)
            and item.get("source") == "fetch_my_trades"
            and isinstance(item.get("data"), dict)
        ]
        unique_trades: List[Tuple[str, Dict[str, object]]] = []
        seen_ids: set[str] = set()
        for trade in raw_trades:
            info = trade.get("info")
            if not isinstance(info, dict):
                info = {}
            trade_id = str(
                trade.get("id")
                or info.get("tid")
                or info.get("hash")
                or ""
            )
            if not trade_id or trade_id in seen_ids:
                continue
            seen_ids.add(trade_id)
            unique_trades.append((trade_id, trade))
        if len(unique_trades) <= 1 and not is_legacy_aggregate:
            if unique_trades:
                expanded.extend(_restore_hyperliquid_singleton(event, unique_trades[0][1]))
            elif raw_trades or any(
                str(item.get("source") or "") == "fetch_my_trades"
                for item in _normalize_raw_field(event.get("raw"))
            ):
                raise FillEventCacheContractError(
                    "cached Hyperliquid fill lacks an identifiable raw execution; "
                    "quarantine and rebuild the cache"
                )
            else:
                expanded.append(event)
            continue

        children: List[Dict[str, object]] = []
        for trade_id, trade in unique_trades:
            try:
                [child] = HyperliquidFetcher._normalize_trade_components(trade, split_flips=False)
            except (AttributeError, TypeError, ValueError, OverflowError) as exc:
                raise FillEventCacheContractError(
                    "malformed Hyperliquid cache aggregate component cannot be "
                    "normalized; "
                    f"id={str(event.get('id') or '')!r} component_id={trade_id!r} "
                    f"reason=malformed_component "
                    f"error_type={bounded_exception_type(exc)}"
                ) from exc
            client_order_id = str(child.get("client_order_id") or "")
            child["pb_order_type"] = (
                custom_id_to_snake(client_order_id)
                if client_order_id
                else str(event.get("pb_order_type") or "unknown")
            )
            if not child["pb_order_type"]:
                child["pb_order_type"] = "unknown"
            if event.get("provenance"):
                child["provenance"] = deepcopy(event["provenance"])
            children.append(child)
        failure = _hyperliquid_coalesced_reconciliation_failure(event, children)
        if failure is not None:
            raise FillEventCacheContractError(
                "unreconciled Hyperliquid cache aggregate cannot be mixed with "
                "individually fetched components; quarantine and rebuild the cache "
                f"from exchange fills; id={str(event.get('id') or '')!r} "
                f"components={len(children)} reason={failure}"
            )
        for child, (_, trade) in zip(children, unique_trades):
            expanded.extend(_restore_hyperliquid_singleton(child, trade))
    # A legacy unsplit row and already-split rows, or one surviving leg from
    # a malformed cache, cannot safely certify the full execution.
    split_parents: Dict[str, Dict[str, object]] = defaultdict(dict)
    split_ids: set[str] = set()
    for event in expanded:
        for item in _normalize_raw_field(event.get("raw")):
            if item.get("source") != "fetch_my_trades" or not item.get("piece"):
                continue
            event_id = str(event["id"])
            if event_id in split_ids:
                raise FillEventCacheContractError(
                    "duplicate cached Hyperliquid flip leg; quarantine and rebuild the cache"
                )
            split_ids.add(event_id)
            split_parents[event_id.rsplit(":", 1)[0]][str(item["piece"])] = item["data"]
    for legs in split_parents.values():
        if legs.keys() != {"close", "open"} or not _same_nested_fill_evidence(
            legs["close"], legs["open"]
        ):
            raise FillEventCacheContractError(
                "incomplete or contradictory cached Hyperliquid position flip; "
                "quarantine and rebuild the cache"
            )
    return expanded


def _hyperliquid_cohort_orders(
    events: List[Dict[str, object]],
) -> Iterable[Tuple[List[int], Optional[List[int]]]]:
    grouped: Dict[Tuple[str, str, int], List[int]] = defaultdict(list)
    for index, ev in enumerate(events):
        key = (
            str(ev.get("symbol") or ""),
            _fill_position_side(ev),
            int(ev.get("timestamp") or 0),
        )
        grouped[key].append(index)

    for indexes in grouped.values():
        if len(indexes) < 2:
            continue
        chains = [_hyperliquid_fill_position_chain(events[index]) for index in indexes]
        yield indexes, None if None in chains else _unique_position_chain_order(chains)


def order_same_timestamp_fills(events: List[Dict[str, object]]) -> None:
    """Order fills sharing a millisecond by the exchange's position chain.

    Position reconstruction replays fills in list order, but exchange responses
    and caches keep no intra-millisecond ordering.  When the exchange reports
    the position size preceding each fill, the cohort forms a chain whose order
    is unambiguous; ambiguous cohorts are left untouched.
    """
    for indexes, chain_order in _hyperliquid_cohort_orders(events):
        if chain_order is None:
            continue
        reordered = [events[indexes[chain_index]] for chain_index in chain_order]
        for slot, ev in zip(indexes, reordered):
            events[slot] = ev


def annotate_positions_inplace(
    events: List[Dict[str, object]],
    state: Optional[Dict[Tuple[str, str], Tuple[float, float]]] = None,
    *,
    recompute_pnl: bool = False,
) -> Dict[Tuple[str, str], Tuple[float, float]]:
    """
    Legacy wrapper around compute_psize_pprice for backward compatibility.

    Note: recompute_pnl is no longer supported in the simplified algorithm.
    Fetchers are responsible for computing correct PnL values during fetch.
    """
    if recompute_pnl:
        logger.warning("annotate_positions_inplace: recompute_pnl=True is deprecated and ignored")
    return compute_psize_pprice(events, state)


def compute_realized_pnls_from_trades(
    trades: List[Dict[str, object]],
) -> Tuple[Dict[str, float], Dict[Tuple[str, str], Tuple[float, float]]]:
    """
    Compute realized PnL per trade by reconstructing positions from fills.

    Tracks positions separately per (symbol, position_side) so hedged longs/shorts
    do not interfere. Position_size is always kept as a positive magnitude for the
    given side; reductions trigger realized PnL.

    Returns:
        per_trade_pnl: mapping trade_id -> realized pnl (gross, without fees)
        final_positions: mapping (symbol, position_side) -> (pos_size, vwap)
    """
    per_trade: Dict[str, float] = {}
    positions: Dict[Tuple[str, str], Tuple[float, float]] = {}

    for trade in sorted(trades, key=lambda x: x.get("timestamp", 0)):
        trade_id = str(trade.get("id") or "")
        if not trade_id:
            continue
        symbol = str(trade.get("symbol") or "")
        side = str(trade.get("side") or "").lower()
        pos_side = _fill_position_side(trade)
        qty = abs(float(trade.get("qty") or trade.get("amount") or 0.0)) * (
            _payload_contract_multiplier(trade)
        )
        price = float(trade.get("price") or 0.0)
        if qty <= 0 or price <= 0 or not symbol:
            per_trade[trade_id] = 0.0
            continue

        key = (symbol, pos_side)
        pos_size, vwap = positions.get(key, (0.0, 0.0))

        # Determine whether this trade adds or reduces for this side
        if pos_side == "short":
            adds = side == "sell"
        else:  # long
            adds = side == "buy"

        realized = 0.0
        if not adds:
            # reducing position
            if pos_size > 0:
                closing_qty = min(pos_size, qty)
                if pos_side == "short":
                    realized += (vwap - price) * closing_qty
                else:
                    realized += (price - vwap) * closing_qty
                pos_size -= closing_qty
                if pos_size < 1e-12:
                    pos_size = 0.0
                    vwap = 0.0
                leftover = qty - closing_qty
                if leftover > 0:
                    # trade overshoots and becomes a new position in trade direction
                    pos_size = leftover
                    vwap = price
        else:
            # adding to position
            new_size = pos_size + qty
            if pos_size == 0.0:
                vwap = price
            else:
                vwap = ((pos_size * vwap) + (qty * price)) / (pos_size + qty)
            pos_size = new_size

        positions[key] = (pos_size, vwap)
        per_trade[trade_id] = realized

    return per_trade, positions


def _coalesce_events(events: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Group only executions of the same order sharing time, type and side."""
    groups = []
    previous_key = None

    def _event_source_ids(ev: Dict[str, object]) -> List[str]:
        ids = ev.get("source_ids")
        if ids:
            return [str(x) for x in ids if x]
        return []

    for ev in events:
        key = (
            ev.get("timestamp"),
            ev.get("symbol"),
            ev.get("pb_order_type"),
            ev.get("side"),
            ev.get("position_side"),
            ev.get("order_id"),
        )
        if key != previous_key:
            previous_key = key
            agg = dict(ev)
            agg["id"] = str(ev.get("id", ""))
            src_ids = _event_source_ids(ev)
            if src_ids:
                agg["source_ids"] = src_ids
            agg["qty"] = float(ev.get("qty", 0.0))
            agg["pnl"] = float(ev.get("pnl", 0.0))
            agg["fee_paid"] = signed_fee_paid_from_payload(ev)
            agg["pnl_status"] = _payload_pnl_status(ev)
            agg["pnl_source"] = _payload_pnl_source(ev)
            agg["pnl_synthetic_reason"] = str(ev.get("pnl_synthetic_reason") or "")
            agg["fees"] = _merge_fee_lists(
                _fee_entries(ev.get("fees")) or [{"cost": None}], None
            )
            agg["raw"] = _normalize_raw_field(ev.get("raw"))
            agg["_price_numerator"] = float(ev.get("price", 0.0)) * float(
                ev.get("qty", 0.0)
            )
            groups.append(agg)
        else:
            agg = groups[-1]
            agg["id"] = f"{agg['id']}+{ev.get('id', '')}".strip("+")
            src_ids = _event_source_ids(ev)
            if src_ids:
                merged_ids = set(agg.get("source_ids") or [])
                merged_ids.update(src_ids)
                agg["source_ids"] = sorted(merged_ids)
            agg["qty"] = float(agg.get("qty", 0.0)) + float(ev.get("qty", 0.0))
            agg["pnl"] = float(agg.get("pnl", 0.0)) + float(ev.get("pnl", 0.0))
            agg["fee_paid"] = float(agg.get("fee_paid", 0.0)) + signed_fee_paid_from_payload(ev)
            if _payload_pnl_status(ev) == "pending":
                agg["pnl_status"] = "pending"
                agg["pnl_source"] = PNL_SOURCE_PENDING
            if _is_synthetic_pnl_source(_payload_pnl_source(ev)):
                agg["pnl_source"] = _payload_pnl_source(ev)
                if ev.get("pnl_synthetic_reason"):
                    agg["pnl_synthetic_reason"] = str(ev.get("pnl_synthetic_reason"))
            agg["fees"] = _merge_fee_lists(
                agg.get("fees"), _fee_entries(ev.get("fees")) or [{"cost": None}]
            )
            agg["raw"] = _normalize_raw_field(agg.get("raw")) + _normalize_raw_field(ev.get("raw"))
            agg["_price_numerator"] = float(agg.get("_price_numerator", 0.0)) + float(
                ev.get("price", 0.0)
            ) * float(ev.get("qty", 0.0))
            if not agg.get("client_order_id") and ev.get("client_order_id"):
                agg["client_order_id"] = ev.get("client_order_id")
            if not agg.get("pb_order_type"):
                agg["pb_order_type"] = ev.get("pb_order_type")
    coalesced: List[Dict[str, object]] = []
    for agg in groups:
        qty = float(agg.get("qty", 0.0))
        price_numerator = float(agg.get("_price_numerator", 0.0))
        if qty > 0:
            agg["price"] = price_numerator / qty
        agg.pop("_price_numerator", None)
        fees = agg.get("fees")
        if isinstance(fees, list) and len(fees) == 1:
            agg["fees"] = fees[0]
        coalesced.append(agg)
    return coalesced


def _check_pagination_progress(
    previous: Optional[Tuple[Tuple[str, object], ...]],
    params: Dict[str, object],
    context: str,
) -> Optional[Tuple[Tuple[str, object], ...]]:
    params_key = tuple(sorted(params.items()))
    if previous == params_key:
        logger.warning(
            "%s: repeated params detected; aborting pagination (%s)",
            context,
            dict(params),
        )
        return None
    logger.debug("%s: fetching with params %s", context, dict(params))
    return params_key


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


def _normalize_raw_field(raw: object) -> List[Dict[str, object]]:
    """Normalize raw field to List[Dict] format.

    Handles migration from old Dict format to new List[Dict] format.
    """
    if raw is None:
        return []
    if isinstance(raw, list):
        # Already in new format - validate and return
        return [dict(item) if isinstance(item, dict) else {"data": item} for item in raw]
    if isinstance(raw, dict):
        # Old format: single dict -> wrap in list with "legacy" source
        return [{"source": "legacy", "data": raw}]
    # Unknown format
    return [{"source": "unknown", "data": str(raw)}]


def _extract_source_ids(raw: object, fallback_id: Optional[object]) -> List[str]:
    """Extract stable source IDs from raw payloads, with fallback to event id."""
    ids: set[str] = set()
    raw_items = _normalize_raw_field(raw)
    for item in raw_items:
        data = item.get("data") if isinstance(item, dict) else item
        if isinstance(data, dict):
            # Prefer canonical trade ids if present
            for key in ("id", "tradeId", "trade_id", "execId"):
                val = data.get(key)
                if val:
                    ids.add(str(val))
            info = data.get("info")
            if isinstance(info, dict):
                for key in ("tid", "id", "tradeId", "trade_id", "execId"):
                    val = info.get(key)
                    if val:
                        ids.add(str(val))
    if not ids and fallback_id:
        ids.add(str(fallback_id))
    return sorted(ids)


def _bybit_trade_dedupe_key(trade: Dict[str, object]) -> Optional[Tuple[object, ...]]:
    """Build a stable dedupe key for Bybit fetch_my_trades rows."""
    info = trade.get("info")
    info = info if isinstance(info, dict) else {}
    exec_id = trade.get("id") or info.get("execId")
    if exec_id:
        return ("exec_id", str(exec_id))
    # Fallback for malformed rows missing explicit exec ids.
    timestamp = int(trade.get("timestamp") or info.get("execTime") or 0)
    symbol = str(trade.get("symbol") or info.get("symbol") or "")
    side = str(trade.get("side") or info.get("side") or "").lower()
    order_id = str(trade.get("order") or info.get("orderId") or "")
    amount = float(trade.get("amount") or info.get("execQty") or 0.0)
    price = float(trade.get("price") or info.get("execPrice") or 0.0)
    if timestamp <= 0 or not symbol or not side or not order_id or amount <= 0.0 or price <= 0.0:
        return None
    return ("fallback", timestamp, symbol, side, order_id, amount, price)


def _bybit_trade_qty_abs(trade: Dict[str, object]) -> float:
    info = trade.get("info")
    info = info if isinstance(info, dict) else {}
    return abs(float(trade.get("amount") or info.get("execQty") or 0.0))


def _bybit_trade_qty_signed(trade: Dict[str, object]) -> float:
    info = trade.get("info")
    info = info if isinstance(info, dict) else {}
    side = str(trade.get("side") or info.get("side") or "").lower()
    qty = _bybit_trade_qty_abs(trade)
    if side == "sell":
        return -qty
    return qty


def _bybit_event_group_key(event: FillEvent) -> Tuple[int, str, str, str, str]:
    return (
        int(event.timestamp),
        str(event.symbol),
        str(event.pb_order_type),
        str(event.side).lower(),
        str(event.position_side).lower(),
    )


@dataclass(frozen=True)
class PnlObservation:
    """Exchange-provided realized PnL record with explicit scope."""

    scope: str
    source: str
    symbol: str
    position_side: str
    realized_pnl: float
    source_id: str = ""
    update_time: Optional[int] = None
    open_time: Optional[int] = None
    close_time: Optional[int] = None
    close_size: Optional[float] = None
    raw: Dict[str, object] = field(default_factory=dict)


_FILL_PROVENANCE_KEYS = frozenset(
    ("schema_version", "attribution", "first_ingested_at_ms", "runtime")
)
_RUNTIME_VERSION_KEYS = frozenset(
    (
        "passivbot_version",
        "python_git_commit",
        "rust_crate_version",
        "rust_source_sha256",
    )
)


def _is_provenance_scalar(value: object) -> bool:
    value_type = type(value)
    return (
        value_type is str
        or value_type is bool
        or value_type is int
        or value_type is float
        or value is None
    )


@dataclass(frozen=True, slots=True)
class _FillRuntimeSnapshot:
    items: tuple[tuple[str, object], ...]
    digest: bytes = field(default=b"", repr=False, compare=False)

    def __deepcopy__(self, memo):
        return self


@lru_cache(maxsize=256)
def _intern_runtime_snapshot(encoded: bytes) -> _FillRuntimeSnapshot:
    return _FillRuntimeSnapshot(
        tuple(
            (
                key,
                (
                    sys.intern(value)
                    if key in _RUNTIME_VERSION_KEYS and type(value) is str
                    else value
                ),
            )
            for key, value in marshal.loads(encoded).items()
        ),
        hashlib.sha256(encoded).digest(),
    )


def _runtime_snapshot(runtime: object) -> _FillRuntimeSnapshot | None:
    # Runtime identities are small, flat mappings. Leave other evidence on the
    # ordinary copy path, including dict subclasses and non-finite floats.
    if type(runtime) is not dict or len(runtime) > 32:
        return None
    for key, value in runtime.items():
        if type(key) is not str or len(key) > 128:
            return None
        value_type = type(value)
        if (
            not _is_provenance_scalar(value)
            or (value_type is str and len(value) > 512)
            or (value_type is int and value.bit_length() > 64)
            or (value_type is float and not math.isfinite(value))
        ):
            return None
    # Keep insertion order, exact scalar types, and the sign of floating zero.
    return _intern_runtime_snapshot(marshal.dumps(runtime, 2))


def _copy_fill_provenance(provenance: object) -> object:
    if type(provenance) is dict:
        if not provenance:
            return {}
        runtime = provenance.get("runtime")
        if (type(runtime) is dict or type(runtime) is _FillRuntimeSnapshot) and all(
            type(key) is str and (key == "runtime" or _is_provenance_scalar(value))
            for key, value in provenance.items()
        ):
            snapshot = (
                runtime
                if type(runtime) is _FillRuntimeSnapshot
                else _runtime_snapshot(runtime)
            )
            if snapshot is not None:
                owned = {
                    sys.intern(key) if key in _FILL_PROVENANCE_KEYS else key: value
                    for key, value in provenance.items()
                }
                attribution = owned.get("attribution")
                if type(attribution) is str and len(attribution) <= 128:
                    owned["attribution"] = sys.intern(attribution)
                owned["runtime"] = snapshot
                return owned
    return deepcopy(provenance)


@dataclass(frozen=True, slots=True, init=False)
class _CompactFillRaw:
    """Process-local compressed marshal v2, built only from Python values."""

    _compressed: bytes
    _digest: bytes

    def __init__(self, raw: list):
        encoded = marshal.dumps(raw, 2)
        object.__setattr__(self, "_compressed", zlib.compress(encoded, 1))
        object.__setattr__(self, "_digest", hashlib.sha256(encoded).digest())

    def expand(self) -> list:
        return marshal.loads(zlib.decompress(self._compressed))

    def __reduce_ex__(self, protocol):
        raise TypeError("compact fill evidence cannot be pickled")

    def __setstate__(self, state):
        raise TypeError("compact fill evidence cannot be unpickled")


_EMPTY_FILL_RAW = _CompactFillRaw([])


def _compact_fill_raw(
    raw: list, fees: object, previous: FillEvent | None = None
) -> list | _CompactFillRaw:
    if not raw:
        return _EMPTY_FILL_RAW
    try:
        seen: set[int] = set()
        # A normalized trade may also supply the event's fee containers.
        if not _encodable_fill_evidence(raw, seen=seen) or not _encodable_fill_evidence(
            fees, seen=seen
        ):
            return raw
        # An ID only identifies a candidate. Recheck the normalized content
        # after replay, including scalar types, signed zero and key order.
        stored = _stored_fill_raw(previous) if previous is not None else None
        if type(stored) is _CompactFillRaw:
            if hashlib.sha256(marshal.dumps(raw, 2)).digest() == stored._digest:
                return stored
        return _CompactFillRaw(raw)
    except (TypeError, ValueError, OverflowError, RecursionError, zlib.error):
        # Compaction is optional. Retain the original evidence on codec failure.
        return raw


@dataclass(frozen=True, slots=True)
class FillEvent:
    """Canonical representation of a single fill event."""

    id: str
    timestamp: int
    datetime: str
    symbol: str
    side: str
    qty: float
    price: float
    pnl: float
    fee_paid: float
    pnl_status: str
    fees: Optional[Sequence]
    pb_order_type: str
    position_side: str
    client_order_id: str
    source_ids: List[str] = field(default_factory=list)
    psize: float = 0.0
    pprice: float = 0.0
    c_mult: float = 1.0
    raw: List[Dict[str, object]] = None  # List of raw payloads from multiple sources
    pnl_source: str = PNL_SOURCE_AUTHORITATIVE
    pnl_synthetic_reason: str = ""
    pnl_contract: str = PNL_CONTRACT_CURRENT
    fee_source: str = FEE_SOURCE_NONE
    fee_quality: str = FEE_QUALITY_FALLBACK
    fee_currency: str = ""
    fee_conversion_source: str = "none"
    fee_notional: float = 0.0
    fee_ratio: float = 0.0
    provenance: Dict[str, object] = field(default_factory=dict)
    # Missing on legacy rows, null when supplied evidence contradicted itself.
    order_id: str | None = ""

    @property
    def key(self) -> str:
        return self.id

    def __eq__(self, other):
        if other.__class__ is self.__class__:
            return _fill_event_values(self) == _fill_event_values(other)
        return NotImplemented

    def __getstate__(self):
        # Pickle and deepcopy see plain raw values without materializing the source slot.
        return _fill_event_fields(self), _stored_fill_provenance(self)

    def __setstate__(self, state):
        values, provenance = state
        if type(values[_FILL_RAW_INDEX]) is _CompactFillRaw:
            raise TypeError("fill event state must contain expanded raw evidence")
        object.__setattr__(self, "order_id", "")  # Pickles predating order attribution.
        for name, value in zip(_fill_event_field_names, values):
            object.__setattr__(self, name, value)
        _fill_provenance_slot.__set__(self, provenance)

    def to_dict(self) -> Dict[str, object]:
        return self._to_dict()

    def _to_dict(self, *, for_replay: bool = False) -> Dict[str, object]:
        raw = _expand_fill_raw(_stored_fill_raw(self))
        payload = {
            "id": self.id,
            "source_ids": list(self.source_ids) if self.source_ids is not None else [],
            "timestamp": self.timestamp,
            "datetime": self.datetime,
            "symbol": self.symbol,
            "side": self.side,
            "qty": self.qty,
            "price": self.price,
            "pnl": self.pnl,
            "fee_paid": self.fee_paid,
            "pnl_contract": self.pnl_contract or PNL_CONTRACT_CURRENT,
            "fee_source": self.fee_source,
            "fee_quality": self.fee_quality,
            "fee_currency": self.fee_currency,
            "fee_conversion_source": self.fee_conversion_source,
            "fee_notional": self.fee_notional,
            "fee_ratio": self.fee_ratio,
            "pnl_status": self.pnl_status,
            "pnl_source": self.pnl_source,
            "pnl_synthetic_reason": self.pnl_synthetic_reason,
            "fees": self.fees,
            "pb_order_type": self.pb_order_type,
            "position_side": self.position_side,
            "client_order_id": self.client_order_id,
            "psize": self.psize,
            "pprice": self.pprice,
            "c_mult": self.c_mult,
            "raw": raw if raw is not None else [],
        }
        if self.order_id != "":
            payload["order_id"] = self.order_id
        provenance = _stored_fill_provenance(self)
        if provenance:
            if for_replay:
                # The in-memory replay only changes accounting fields.
                payload["provenance"] = _copy_fill_provenance(provenance)
            else:
                expanded = _expand_fill_provenance(provenance)
                payload["provenance"] = (
                    deepcopy(provenance) if expanded is provenance else expanded
                )
        return payload

    @classmethod
    def from_dict(
        cls, data: Dict[str, object], *, previous: FillEvent | None = None
    ) -> FillEvent:
        required = [
            "id",
            "timestamp",
            "symbol",
            "side",
            "qty",
            "price",
            "pnl",
            "pb_order_type",
            "client_order_id",
        ]
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"Fill event missing required keys: {missing}")
        position_side = _fill_position_side(data)
        # Current records carry the manager's decision. Only the manager can
        # recheck retained evidence under the configured policy during replay.
        if (
            data.get("pnl_contract") == PNL_CONTRACT_CURRENT
            and "fee_paid" in data
            and data.get("fee_source") not in (None, "", FEE_SOURCE_NONE)
        ):
            fee_paid, fee_meta = _fill_float(data["fee_paid"]), data
        else:
            fee_paid, fee_meta = _normalize_fee_paid_from_payload(
                data, max_abs_fee_fraction=float("inf")
            )
        pnl_status = sys.intern(str(data.get("pnl_status") or "complete").lower())
        provenance = data.get("provenance")
        fees = data.get("fees")
        raw = _normalize_raw_field(data.get("raw"))
        return cls(
            id=str(data["id"]),
            source_ids=(
                _extract_source_ids(data.get("raw"), data.get("id"))
                if not data.get("source_ids")
                else [str(x) for x in data.get("source_ids") if x]
            ),
            timestamp=_fill_int(data["timestamp"]),
            datetime=str(
                data.get("datetime") or _fill_datetime(_fill_int(data["timestamp"]))
            ),
            symbol=sys.intern(str(data["symbol"])),
            side=sys.intern(str(data["side"]).lower()),
            qty=_fill_float(data["qty"]),
            price=_fill_float(data["price"]),
            pnl=_fill_float(data["pnl"]),
            fee_paid=fee_paid,
            pnl_status=pnl_status,
            pnl_source=sys.intern(
                str(data.get("pnl_source") or "").lower()
                or (
                    PNL_SOURCE_PENDING
                    if pnl_status == "pending"
                    else PNL_SOURCE_AUTHORITATIVE
                )
            ),
            pnl_synthetic_reason=sys.intern(
                str(data.get("pnl_synthetic_reason") or "")
            ),
            pnl_contract=sys.intern(
                str(data.get("pnl_contract") or "")
                or ("legacy" if data.get("__legacy_contract") else PNL_CONTRACT_CURRENT)
            ),
            fee_source=sys.intern(str(fee_meta.get("fee_source") or FEE_SOURCE_NONE)),
            fee_quality=sys.intern(
                str(fee_meta.get("fee_quality") or FEE_QUALITY_FALLBACK)
            ),
            fee_currency=sys.intern(str(fee_meta.get("fee_currency") or "")),
            fee_conversion_source=sys.intern(
                str(fee_meta.get("fee_conversion_source") or "none")
            ),
            fee_notional=_fill_float(fee_meta.get("fee_notional") or 0.0),
            fee_ratio=_fill_float(fee_meta.get("fee_ratio") or 0.0),
            fees=fees,
            pb_order_type=sys.intern(str(data["pb_order_type"])),
            position_side=sys.intern(position_side),
            client_order_id=str(data["client_order_id"]),
            order_id=fill_order_id(data) or (None if data.get("order_id", "") != "" else ""),
            psize=_fill_float(data.get("psize", 0.0)),
            pprice=_fill_float(data.get("pprice", 0.0)),
            c_mult=_payload_contract_multiplier(data, raw),
            raw=_compact_fill_raw(raw, fees, previous),
            provenance=provenance if isinstance(provenance, dict) else {},
        )

    @property
    def pnl_pending(self) -> bool:
        return str(self.pnl_status).lower() == "pending"


# Keep provenance as a dataclass field and a plain, mutable dict on public
# access. Only the private slot can contain a shared immutable snapshot.
_fill_provenance_slot = FillEvent.provenance
_stored_fill_provenance = _fill_provenance_slot.__get__


def _expand_fill_provenance(provenance: object) -> object:
    if type(provenance) is dict:
        runtime = provenance.get("runtime")
        if type(runtime) is _FillRuntimeSnapshot:
            return {**provenance, "runtime": dict(runtime.items)}
    return provenance


def _get_fill_provenance(event: FillEvent) -> object:
    stored = _stored_fill_provenance(event)
    public = _expand_fill_provenance(stored)
    if public is not stored:
        _fill_provenance_slot.__set__(event, public)
    return public


def _set_fill_provenance(event: FillEvent, provenance: object) -> None:
    _fill_provenance_slot.__set__(event, _copy_fill_provenance(provenance))


FillEvent.provenance = property(_get_fill_provenance, _set_fill_provenance)


_fill_raw_slot = FillEvent.raw
_stored_fill_raw = _fill_raw_slot.__get__
_fill_raw_expansion_lock = Lock()


def _expand_fill_raw(raw):
    return raw.expand() if type(raw) is _CompactFillRaw else raw


def _read_fill_raw(event):
    """Read evidence without materializing it on a published event."""
    if type(event) is FillEvent:
        return _expand_fill_raw(_stored_fill_raw(event))
    return getattr(event, "raw", None)


def _get_fill_raw(event: FillEvent):
    stored = _stored_fill_raw(event)
    if type(stored) is not _CompactFillRaw:
        return stored
    with _fill_raw_expansion_lock:
        stored = _stored_fill_raw(event)
        if type(stored) is _CompactFillRaw:
            stored = stored.expand()
            _fill_raw_slot.__set__(event, stored)
        return stored


# Direct construction and dataclasses.replace keep their supplied list. Only
# ingestion of normalized evidence opts into compaction.
FillEvent.raw = property(_get_fill_raw, _fill_raw_slot.__set__)


_fill_event_field_names = tuple(
    member.name for member in fields(FillEvent) if member.name != "provenance"
)
_FILL_RAW_INDEX = _fill_event_field_names.index("raw")
_fill_event_other_fields = attrgetter(
    *(name for name in _fill_event_field_names if name != "raw")
)


def _fill_event_fields(event: FillEvent, *, expand_raw: bool = True) -> tuple:
    values = _fill_event_other_fields(event)
    raw = _stored_fill_raw(event)
    if expand_raw:
        raw = _expand_fill_raw(raw)
    return (*values[:_FILL_RAW_INDEX], raw, *values[_FILL_RAW_INDEX:])


def _fill_event_values(event: FillEvent, *, expand_raw: bool = True) -> tuple:
    return (
        *_fill_event_fields(event, expand_raw=expand_raw),
        _expand_fill_provenance(_stored_fill_provenance(event)),
    )


def _same_nested_fill_evidence(left: object, right: object) -> bool:
    """Compare retained evidence without coercing scalar types."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            type(key) is str and _same_nested_fill_evidence(value, right[key])
            for key, value in left.items()
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same_nested_fill_evidence(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, float) and left == right == 0.0:
        return math.copysign(1.0, left) == math.copysign(1.0, right)
    return type(left) in (str, bool, int, float, type(None)) and left == right


def _same_fill_payload(left: FillEvent, right: FillEvent) -> bool:
    return (
        _same_nested_fill_evidence(_read_fill_raw(left), _read_fill_raw(right))
        and _same_nested_fill_evidence(left.fees, right.fees)
        and _same_nested_fill_evidence(
            _expand_fill_provenance(_stored_fill_provenance(left)),
            _expand_fill_provenance(_stored_fill_provenance(right)),
        )
    )


def _same_fill_tape(left: list[FillEvent], right: list[FillEvent]) -> bool:
    # Check scalar types and signed zero, and reject NaN even if both rows
    # reference the same float object.
    return left == right and all(
        _same_nested_fill_evidence(_fill_event_values(a), _fill_event_values(b))
        for a, b in zip(left, right)
    )


def _encodable_fill_evidence(
    value: object, seen: set[int] | None = None, depth: int = 0
) -> bool:
    value_type = type(value)
    if seen is not None:
        # Marshal v2 encodes trees. A repeated mutable container must retain
        # its aliasing behavior, including cycles. Bound compaction depth.
        if depth > 64:
            return False
        if value_type is dict or value_type is list:
            if id(value) in seen:
                return False
            seen.add(id(value))
    if value_type is dict:
        return all(
            type(key) is str and _encodable_fill_evidence(item, seen, depth + 1)
            for key, item in value.items()
        )
    if value_type is list or value_type is tuple:
        return all(_encodable_fill_evidence(item, seen, depth + 1) for item in value)
    if value_type is float:
        return not math.isnan(value)
    return value_type is str or value_type is bool or value_type is int or value is None


_STDLIB_MARSHAL_DUMPS = marshal.dumps


def _encodable_fill_scalar(value: object) -> bool:
    value_type = type(value)
    if value_type is str or value_type is int or value_type is bool or value is None:
        return True
    if value_type is float:
        return value == value
    return False


def _replay_row_bytes(row: dict) -> bytes | None:
    """Snapshot a validated replay input, including mutable evidence, before annotation."""
    try:
        if "provenance" in row:
            row = {**row, "provenance": _expand_fill_provenance(row["provenance"])}
        return marshal.dumps(row, 2)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


def _fill_tape_digest(tape: list[FillEvent], *, validate: bool = True) -> bytes | None:
    return _extend_fill_digest(hashlib.sha256(), tape, count=len(tape), validate=validate)


def _extend_fill_digest(
    digest, tape: list[FillEvent], *, count: int, validate: bool = True
) -> bytes | None:
    """Frame the count last so a validated prefix can continue hashing new rows."""
    sha256 = hashlib.sha256
    mdumps = marshal.dumps
    other_fields = _fill_event_other_fields
    stored_raw = _stored_fill_raw
    stored_provenance = _stored_fill_provenance
    compact_raw_type = _CompactFillRaw
    runtime_snapshot_type = _FillRuntimeSnapshot
    fill_event_type = FillEvent
    raw_index = _FILL_RAW_INDEX
    try:
        for event in tape:
            if type(event) is not fill_event_type:
                return None
            other = other_fields(event)
            if validate:
                for item in other:
                    item_type = type(item)
                    if (
                        item_type is str
                        or item_type is int
                        or item_type is bool
                        or item is None
                    ):
                        continue
                    if item_type is float:
                        if item != item:
                            return None
                        continue
                    if item_type is list and len(item) == 1 and type(item[0]) is str:
                        continue
                    if not _encodable_fill_evidence(item):
                        return None
            raw = stored_raw(event)
            if type(raw) is compact_raw_type:
                raw_digest = raw._digest
            elif type(raw) is list and not raw:
                raw_digest = _EMPTY_FILL_RAW._digest
            else:
                if validate and not _encodable_fill_evidence(raw):
                    return None
                raw_digest = sha256(_STDLIB_MARSHAL_DUMPS(raw, 2)).digest()
            provenance = stored_provenance(event)
            if type(provenance) is dict:
                if not provenance:
                    prov_val: object = (0, provenance)
                elif "runtime" in provenance:
                    rt = provenance["runtime"]
                    rt_type = type(rt)
                    if rt_type is runtime_snapshot_type:
                        rt_digest: bytes | None = rt.digest
                    elif rt_type is dict:
                        if validate and not _encodable_fill_evidence(rt):
                            return None
                        rt_digest = sha256(_STDLIB_MARSHAL_DUMPS(rt, 2)).digest()
                    else:
                        rt_digest = None
                    if rt_digest is not None:
                        prov_items = []
                        for key, value in provenance.items():
                            if type(key) is not str:
                                return None
                            if key == "runtime":
                                prov_items.append((key, rt_digest))
                            elif (
                                not validate
                                or _encodable_fill_scalar(value)
                                or _encodable_fill_evidence(value)
                            ):
                                prov_items.append((key, value))
                            else:
                                return None
                        prov_val = (1, tuple(prov_items))
                    else:
                        if validate and not _encodable_fill_evidence(provenance):
                            return None
                        prov_val = (0, provenance)
                else:
                    if validate and not _encodable_fill_evidence(provenance):
                        return None
                    prov_val = (0, provenance)
            else:
                if validate and not _encodable_fill_evidence(provenance):
                    return None
                prov_val = (0, provenance)
            # Format 2 preserves scalar types and signed zero without encoding
            # object sharing. Each frame contains exactly one event.
            encoded = mdumps(
                (*other[:raw_index], raw_digest, *other[raw_index:], prov_val),
                2,
            )
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None
    framed = digest.copy()
    framed.update(count.to_bytes(8, "big"))
    return framed.digest()


@dataclass(frozen=True)
class _FillReplayProof:
    fee_policy: tuple[float, float]
    flat_replay_start_ms: int
    digest: bytes | None
    fallback_tape: list[FillEvent] | None

    def matches(
        self, tape: list[FillEvent], fee_policy: tuple[float, float], flat_replay_start_ms: int
    ) -> bool:
        if fee_policy != self.fee_policy or flat_replay_start_ms != self.flat_replay_start_ms:
            return False
        if self.digest is not None:
            return _fill_tape_digest(tape, validate=True) == self.digest
        return self.fallback_tape is not None and _same_fill_tape(tape, self.fallback_tape)


def fill_event_pnl_status(event: object) -> str:
    """Return normalized realized-PnL completeness status for a fill event."""
    return str(getattr(event, "pnl_status", "complete") or "complete").lower()


def fill_event_pnl_pending(event: object) -> bool:
    return fill_event_pnl_status(event) == "pending"


def _payload_pnl_status(payload: Dict[str, object]) -> str:
    return str(payload.get("pnl_status") or "complete").lower()


def _is_close_payload(payload: Dict[str, object]) -> bool:
    order_type = str(payload.get("pb_order_type") or "").lower()
    if "close" in order_type:
        return True
    try:
        closed_size = float(payload.get("closed_size") or 0.0)
    except Exception:
        closed_size = 0.0
    return closed_size > 0.0


def _is_kucoin_close(payload: Dict[str, object]) -> bool:
    # Order labels arrive after trade normalization and may be absent on manual fills.
    return (payload.get("side"), payload.get("position_side")) in {
        ("sell", "long"),
        ("buy", "short"),
    }


def _kucoin_trade_pnl_needs_repair(payload: Dict[str, object]) -> bool:
    # KuCoin trades contain no authoritative realized PnL. Older fetchers stamped
    # batch-local estimates (including nonzero ones) authoritative before order
    # enrichment identified the close. Cycle-reconciled and synthetic rows already
    # carry explicit sources and must retain their accounting.
    return (
        payload.get("pnl_contract") == PNL_CONTRACT_CURRENT
        and _is_kucoin_close(payload)
        and _payload_pnl_status(payload) == "complete"
        and _payload_pnl_source(payload) == PNL_SOURCE_AUTHORITATIVE
        and any(
            row.get("source") == "fetch_my_trades"
            for row in _normalize_raw_field(payload.get("raw"))
            if isinstance(row, dict)
        )
    )


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

# Legacy cache metadata may explicitly mark a range as proven legitimate.
GAP_CONFIDENCE_CONFIRMED = 1.0

GAP_REASON_FETCH_FAILED = "fetch_failed"
GAP_REASON_CONFIRMED = "confirmed_legitimate"
PENDING_PNL_REFRESH_MARGIN_MS = 5 * 60 * 1000
KUCOIN_POSITION_HISTORY_LOOKAHEAD_MS = 10 * 60 * 1000
DEGRADED_PNL_REPAIR_MAX_INTERVALS_PER_CYCLE = 4
DEGRADED_PNL_REPAIR_MAX_INTERVAL_SPAN_MS = 24 * 60 * 60 * 1000


class KnownGap(TypedDict, total=False):
    """Unproven bounded fetch range stored in metadata.json."""

    start_ts: int  # Gap start timestamp (ms)
    end_ts: int  # Gap end timestamp (ms)
    retry_count: int  # Diagnostic count; orchestration owns retry timing
    reason: str  # fetch_failed or legacy confirmed_legitimate
    added_at: int  # Timestamp when gap was first detected
    confidence: float  # Legacy compatibility; 1.0 means confirmed legitimate


class CacheMetadata(TypedDict, total=False):
    """Cache metadata stored in metadata.json."""

    last_refresh_ms: int  # Timestamp of last successful refresh
    oldest_event_ts: int  # Oldest event timestamp in cache
    newest_event_ts: int  # Newest event timestamp in cache
    covered_start_ms: int  # Earliest open-ended lookback start confirmed against exchange
    covered_through_ms: int  # Last exchange observation contiguous with the UTA covered start
    known_gaps: List[KnownGap]  # List of known gaps
    history_scope: str  # unknown, window, all
    coverage_contract: str  # exchange-specific traversal that certified the window
    pnl_contract: str  # gross_pnl_quote_fee_best_effort_v2


BITGET_FILL_COVERAGE_CONTRACT = "bitget_fill_cursor_v1"
BITGET_UTA_COVERAGE_CONTRACT = "bitget_uta_fill_cursor_v1"


class FillEventCache:
    """JSON cache storing fills split by UTC day."""

    def __init__(
        self,
        root: Path,
        *,
        coverage_contract: str | None = None,
        history_exchange: str | None = None,
    ) -> None:
        self._coverage_contract = coverage_contract
        self._history_exchange = history_exchange
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._metadata: Optional[CacheMetadata] = None

    def _data_files(self) -> List[Path]:
        return sorted(path for path in self.root.glob("*.json") if path.name != "metadata.json")

    def _metadata_has_current_pnl_contract(self) -> bool:
        if not self.metadata_path.exists():
            return False
        try:
            with self.metadata_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            return False
        return (
            isinstance(data, dict)
            and str(data.get("pnl_contract") or "") == PNL_CONTRACT_CURRENT
        )

    def _assert_cache_contract(self, files: Sequence[Path]) -> None:
        if not files:
            return
        if not self._metadata_has_current_pnl_contract():
            raise FillEventCacheContractError(
                f"fill-event cache {self.root} uses a legacy or missing pnl_contract; "
                "startup will try to repair or quarantine/rebuild it automatically; "
                "`passivbot tool fill-events-doctor --exchange EXCHANGE --user USER --repair` "
                "can be used for manual inspection"
            )

    def load(self, *, allow_legacy_contract: bool = False) -> List[FillEvent]:
        files = self._data_files()
        if not allow_legacy_contract:
            self._assert_cache_contract(files)
        events: List[FillEvent] = []
        for path in files:
            try:
                with path.open("r", encoding="utf-8") as fh:
                    payload = json.load(fh) or []
            except Exception as exc:
                error_type = bounded_exception_type(exc)
                logger.warning(
                    "[fills] cache load: failed to read %s | error_type=%s",
                    path,
                    error_type,
                )
                if not allow_legacy_contract:
                    raise FillEventCacheContractError(
                        f"fill-event cache file {path} is unreadable and cannot be used for "
                        f"trading-critical accounting; error_type={error_type}"
                    ) from exc
                continue
            for raw in payload:
                if (
                    not allow_legacy_contract
                    and isinstance(raw, dict)
                    and raw.get("pnl_contract") != PNL_CONTRACT_CURRENT
                ):
                    raise FillEventCacheContractError(
                        f"fill-event cache record {path} uses a legacy or missing pnl_contract; "
                        "startup will try to repair or quarantine/rebuild it automatically; "
                        "`passivbot tool fill-events-doctor --exchange EXCHANGE --user USER --repair` "
                        "can be used for manual inspection"
                    )
                if (
                    allow_legacy_contract
                    and isinstance(raw, dict)
                    and raw.get("pnl_contract") != PNL_CONTRACT_CURRENT
                ):
                    raw = dict(raw)
                    raw["__legacy_contract"] = True
                try:
                    events.append(FillEvent.from_dict(raw))
                except Exception as exc:
                    raise FillEventCacheContractError(
                        f"fill-event cache record {path} is malformed and cannot be used for "
                        "trading-critical accounting; "
                        f"error_type={bounded_exception_type(exc)}"
                    ) from exc
        events.sort(key=lambda ev: ev.timestamp)
        logger.debug(
            "[fills] cache loaded: %d events from %d files in %s",
            len(events),
            len(files),
            self.root,
        )
        return events

    def quarantine_for_rebuild(self, *, reason: str = "legacy_contract") -> Optional[str]:
        """Move the current cache aside so a fresh canonical cache can be rebuilt."""
        if not self.root.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            self._metadata = None
            return None
        try:
            has_payload = any(self.root.iterdir())
        except FileNotFoundError:
            self.root.mkdir(parents=True, exist_ok=True)
            self._metadata = None
            return None
        if not has_payload:
            self._metadata = None
            return None
        safe_reason = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(reason or "legacy")
        ).strip("_") or "legacy"
        stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        quarantine_path = self.root.with_name(f"{self.root.name}.{safe_reason}.{stamp}")
        counter = 1
        while quarantine_path.exists():
            quarantine_path = self.root.with_name(
                f"{self.root.name}.{safe_reason}.{stamp}.{counter}"
            )
            counter += 1
        shutil.move(str(self.root), str(quarantine_path))
        self.root.mkdir(parents=True, exist_ok=True)
        self._metadata = None
        return str(quarantine_path)

    def quarantine_legacy_record_files(
        self, *, reason: str = "legacy_pnl_contract"
    ) -> Dict[str, object]:
        """Move only daily files containing legacy-contract records aside."""
        legacy_files: List[Path] = []
        for path in self._data_files():
            try:
                with path.open("r", encoding="utf-8") as fh:
                    payload = json.load(fh) or []
            except Exception as exc:
                logger.warning(
                    "[fills-doctor] could not inspect fill cache file for legacy contract repair | "
                    "path=%s error_type=%s",
                    path,
                    bounded_exception_type(exc),
                )
                continue
            if not isinstance(payload, list):
                continue
            if any(
                isinstance(raw, dict)
                and str(raw.get("pnl_contract") or "") != PNL_CONTRACT_CURRENT
                for raw in payload
            ):
                legacy_files.append(path)

        if not legacy_files:
            return {"backup_path": None, "moved_files": []}

        safe_reason = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(reason or "legacy")
        ).strip("_") or "legacy"
        stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        quarantine_path = self.root.with_name(f"{self.root.name}.{safe_reason}.{stamp}")
        counter = 1
        while quarantine_path.exists():
            quarantine_path = self.root.with_name(
                f"{self.root.name}.{safe_reason}.{stamp}.{counter}"
            )
            counter += 1
        quarantine_path.mkdir(parents=True, exist_ok=False)
        moved: List[str] = []
        for path in legacy_files:
            target = quarantine_path / path.name
            shutil.move(str(path), str(target))
            moved.append(path.name)
        self._metadata = None
        return {"backup_path": str(quarantine_path), "moved_files": moved}

    def save(self, events: Sequence[FillEvent]) -> None:
        day_map: Dict[str, List[FillEvent]] = defaultdict(list)
        for event in events:
            day_map[_day_key(event.timestamp)].append(event)
        for day in day_map:
            day_map[day].sort(key=lambda ev: ev.timestamp)
        self.save_days(day_map)
        metadata = self.load_metadata()
        metadata["pnl_contract"] = PNL_CONTRACT_CURRENT
        self.save_metadata(metadata)

    def save_days(self, day_events: Dict[str, Sequence[FillEvent]]) -> None:
        self._publish_day_writes(self._stage_day_writes(day_events))

    def _stage_day_writes(
        self, day_events: Dict[str, Sequence[FillEvent]]
    ) -> list[tuple[Path, Path, int]]:
        """Write private staging files. Only the refresh owner may publish them."""
        staged = []
        try:
            for day, events in day_events.items():
                path = self.root / f"{day}.json"
                payload = [event.to_dict() for event in sorted(events, key=lambda ev: ev.timestamp)]
                encoded = json.dumps(payload)
                if path.exists():
                    try:
                        existing_text = path.read_text(encoding="utf-8")
                    except Exception:
                        existing_text = None
                    if existing_text == encoded:
                        logger.debug("FillEventCache.save_days: %s unchanged", path.name)
                        continue
                    try:
                        current = json.loads(existing_text) if existing_text is not None else None
                    except Exception:
                        current = None
                    if current == payload and _same_nested_fill_evidence(current, payload):
                        logger.debug("FillEventCache.save_days: %s unchanged", path.name)
                        continue
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.root,
                    prefix=f".{path.stem}.", suffix=".tmp", delete=False,
                ) as fh:
                    staged.append((Path(fh.name), path, len(payload)))
                    fh.write(encoded)
        except BaseException as exc:
            self._discard_day_writes(staged)
            if _is_disk_full_error(exc):
                raise FillEventCacheDiskFullError(
                    f"fill event cache write failed: disk full while writing {path}"
                ) from exc
            raise
        return staged

    @staticmethod
    def _discard_day_writes(staged: list[tuple[Path, Path, int]]) -> None:
        for temporary, _path, _count in staged:
            temporary.unlink(missing_ok=True)

    def _publish_day_writes(self, staged: list[tuple[Path, Path, int]]) -> None:
        try:
            for temporary, path, count in staged:
                os.replace(temporary, path)
                logger.debug("[fills] cache wrote %d events to %s", count, path.name)
        except Exception as exc:
            if _is_disk_full_error(exc):
                raise FillEventCacheDiskFullError(
                    f"fill event cache write failed: disk full while writing {path}"
                ) from exc
            raise
        finally:
            self._discard_day_writes(staged)

    @property
    def metadata_path(self) -> Path:
        return self.root / "metadata.json"

    def load_metadata(self) -> CacheMetadata:
        """Load cache metadata from disk."""
        if self._metadata is not None:
            return self._metadata

        default: CacheMetadata = {
            "last_refresh_ms": 0,
            "oldest_event_ts": 0,
            "newest_event_ts": 0,
            "covered_start_ms": 0,
            "known_gaps": [],
            "history_scope": "unknown",
            "pnl_contract": PNL_CONTRACT_CURRENT,
        }

        if self._coverage_contract is not None:
            default["coverage_contract"] = self._coverage_contract

        if not self.metadata_path.exists():
            self._metadata = default
            return self._metadata

        try:
            with self.metadata_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                data = default
            if self._coverage_contract is not None and data.get("coverage_contract") != self._coverage_contract:
                # Historical pagination did not prove every fill at page boundaries.
                # Keep factual rows and retryable gaps. The normal lookback owner
                # must rebuild the certificate before it may admit dependent actions.
                data.update(covered_start_ms=0, covered_through_ms=0, history_scope="unknown", last_refresh_ms=0,
                            coverage_contract=self._coverage_contract)
            # Ensure all keys exist
            for key in default:
                data.setdefault(key, default[key])
            self._metadata = data
        except Exception as exc:
            logger.warning(
                "[fills] cache metadata: failed to read %s | error_type=%s",
                self.metadata_path,
                bounded_exception_type(exc),
            )
            self._metadata = default

        return self._metadata

    def save_metadata(self, metadata: Optional[CacheMetadata] = None) -> None:
        """Save cache metadata to disk atomically."""
        if metadata is not None:
            self._metadata = metadata

        if self._metadata is None:
            return

        self._metadata["pnl_contract"] = PNL_CONTRACT_CURRENT
        tmp_path = self.metadata_path.with_suffix(".tmp")
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                json.dump(self._metadata, fh, indent=2)
            os.replace(tmp_path, self.metadata_path)
            logger.debug("FillEventCache.save_metadata: wrote to %s", self.metadata_path)
        except Exception as exc:
            if _is_disk_full_error(exc):
                raise FillEventCacheDiskFullError(
                    f"fill event cache metadata write failed: disk full while writing {self.metadata_path}"
                ) from exc
            raise

    def update_metadata_from_events(
        self,
        events: Sequence[FillEvent],
        *,
        mark_refreshed: bool = True,
    ) -> None:
        """Update cached event bounds and optionally record a remote refresh.

        Loading and normalizing local cache files is not an exchange refresh.
        Callers doing local-only maintenance must leave ``last_refresh_ms``
        unchanged so the next incremental fetch still covers bot downtime.
        """
        if not events:
            return

        metadata = self.load_metadata()
        timestamps = [ev.timestamp for ev in events]
        oldest = min(timestamps)
        newest = max(timestamps)

        current_oldest = _cache_metadata_timestamp(metadata, "oldest_event_ts")
        current_newest = _cache_metadata_timestamp(metadata, "newest_event_ts")

        if current_oldest == 0 or oldest < current_oldest:
            metadata["oldest_event_ts"] = oldest
        if newest > current_newest:
            metadata["newest_event_ts"] = newest

        if mark_refreshed:
            metadata["last_refresh_ms"] = int(
                datetime.now(tz=timezone.utc).timestamp() * 1000
            )
        metadata["pnl_contract"] = PNL_CONTRACT_CURRENT
        self.save_metadata(metadata)

    def mark_refreshed(self, *, reset_event_bounds: bool = False) -> None:
        """Persist a successful refresh timestamp even if no events exist."""
        metadata = self.load_metadata()
        if reset_event_bounds:
            metadata["oldest_event_ts"] = 0
            metadata["newest_event_ts"] = 0
        metadata["last_refresh_ms"] = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
        metadata["pnl_contract"] = PNL_CONTRACT_CURRENT
        self.save_metadata(metadata)

    def get_known_gaps(self) -> List[KnownGap]:
        """Return list of known gaps."""
        return self.load_metadata().get("known_gaps", [])

    def get_covered_start_ms(self) -> int:
        """Return earliest open-ended lookback start confirmed against exchange."""
        metadata = self.load_metadata()
        return _cache_metadata_timestamp(metadata, "covered_start_ms")

    def mark_covered_start(self, start_ts: int) -> None:
        """Persist earliest open-ended lookback start confirmed against exchange."""
        metadata = self.load_metadata()
        start_ts = int(start_ts)
        current = _cache_metadata_timestamp(metadata, "covered_start_ms")
        if self._coverage_contract == BITGET_UTA_COVERAGE_CONTRACT:
            through = _cache_metadata_timestamp(metadata, "covered_through_ms")
            if not 0 < current <= start_ts <= through:
                raise AuthoritativeSurfaceUnavailable("fills", "Bitget UTA lookback is unproven")
            return
        if current == 0 or start_ts < current:
            metadata["covered_start_ms"] = start_ts
        metadata["last_refresh_ms"] = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
        metadata["pnl_contract"] = PNL_CONTRACT_CURRENT
        self.save_metadata(metadata)

    def get_history_scope(self) -> str:
        """Return the cached history coverage contract.

        Bounded venues cannot prove ``all``. A stored ``all`` stays in
        ``metadata.json`` and is reported as ``unknown`` here.
        """
        scope = str(self.load_metadata().get("history_scope", "unknown") or "unknown").lower()
        if scope not in {"unknown", "window", "all"}:
            return "unknown"
        if scope == "all" and _bounded_fill_history_exchange(self._history_exchange):
            return "unknown"
        return scope

    def set_history_scope(self, scope: str) -> None:
        """Persist the cache history coverage contract."""
        normalized = str(scope or "unknown").lower()
        if normalized not in {"unknown", "window", "all"}:
            raise ValueError(f"invalid history scope {scope!r}")
        metadata = self.load_metadata()
        if metadata.get("history_scope") == normalized:
            return
        metadata["history_scope"] = normalized
        self.save_metadata(metadata)

    def add_known_gap(
        self,
        start_ts: int,
        end_ts: int,
        *,
        reason: str = GAP_REASON_FETCH_FAILED,
    ) -> None:
        """Record a bounded range whose exchange fetch failed."""
        metadata = self.load_metadata()
        gaps = metadata.get("known_gaps", [])
        now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)

        # Check for overlapping gap to update
        for gap in gaps:
            if gap["start_ts"] <= end_ts and gap["end_ts"] >= start_ts:
                # Overlapping - merge
                gap["start_ts"] = min(gap["start_ts"], start_ts)
                gap["end_ts"] = max(gap["end_ts"], end_ts)
                gap["retry_count"] = gap.get("retry_count", 0) + 1
                # A current failed traversal is stronger evidence than a
                # legacy operator classification. Conservatively retry the
                # merged range instead of letting confirmed metadata hide a
                # newly unproven extension.
                gap["reason"] = reason
                gap.pop("confidence", None)
                logger.info(
                    "FillEventCache.add_known_gap: updated gap %s → %s (retry_count=%d)",
                    _format_ms(gap["start_ts"]),
                    _format_ms(gap["end_ts"]),
                    gap["retry_count"],
                )
                self.save_metadata(metadata)
                return

        # New gap
        new_gap: KnownGap = {
            "start_ts": start_ts,
            "end_ts": end_ts,
            "retry_count": 0,
            "reason": reason,
            "added_at": now_ms,
        }
        gaps.append(new_gap)
        metadata["known_gaps"] = gaps
        logger.info(
            "FillEventCache.add_known_gap: added new gap %s → %s (reason=%s)",
            _format_ms(start_ts),
            _format_ms(end_ts),
            reason,
        )
        self.save_metadata(metadata)

    def clear_gap(self, start_ts: int, end_ts: int) -> bool:
        """Remove a filled interval from known gaps and persist any mutation."""
        metadata = self.load_metadata().copy()
        gaps = metadata.get("known_gaps", [])
        remaining = self._gaps_after_clear(gaps, start_ts, end_ts, log_changes=True)
        if remaining == gaps:
            return False
        metadata["known_gaps"] = remaining
        self.save_metadata(metadata)
        return True

    @staticmethod
    def _gaps_after_clear(
        gaps: List[KnownGap], start_ts: int, end_ts: int, *, log_changes: bool = False
    ) -> List[KnownGap]:
        remaining: List[KnownGap] = []
        for gap in gaps:
            gap_start = int(gap["start_ts"])
            gap_end = int(gap["end_ts"])
            if gap_end <= start_ts or gap_start >= end_ts:
                remaining.append(gap)
                continue
            if gap_start >= start_ts and gap_end <= end_ts:
                if log_changes:
                    logger.info(
                        "FillEventCache.clear_gap: removed gap %s → %s",
                        _format_ms(gap_start),
                        _format_ms(gap_end),
                    )
                continue

            if gap_start < start_ts:
                left = dict(gap)
                left["end_ts"] = start_ts
                if int(left["start_ts"]) < int(left["end_ts"]):
                    remaining.append(left)
            if end_ts < gap_end:
                right = dict(gap)
                right["start_ts"] = end_ts
                if int(right["start_ts"]) < int(right["end_ts"]):
                    remaining.append(right)
            if log_changes:
                logger.info(
                    "FillEventCache.clear_gap: trimmed gap %s → %s by filled range %s → %s",
                    _format_ms(gap_start),
                    _format_ms(gap_end),
                    _format_ms(start_ts),
                    _format_ms(end_ts),
                )
        return remaining

    def get_coverage_summary(self) -> Dict[str, object]:
        """Return a summary of cache coverage for debugging."""
        metadata = self.load_metadata()
        gaps = metadata.get("known_gaps", [])

        def is_confirmed_legacy_gap(gap: object) -> bool:
            if not isinstance(gap, dict):
                return False
            try:
                confidence = float(gap.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
            return (
                str(gap.get("reason", "") or "").lower() == GAP_REASON_CONFIRMED
                or confidence >= GAP_CONFIDENCE_CONFIRMED
            )

        retryable_gaps = [
            gap for gap in gaps if not is_confirmed_legacy_gap(gap)
        ]

        total_gap_ms = sum(g["end_ts"] - g["start_ts"] for g in gaps)

        return {
            "oldest_event_ts": metadata.get("oldest_event_ts", 0),
            "newest_event_ts": metadata.get("newest_event_ts", 0),
            "covered_start_ms": metadata.get("covered_start_ms", 0),
            "last_refresh_ms": metadata.get("last_refresh_ms", 0),
            "history_scope": self.get_history_scope(),
            "total_gaps": len(gaps),
            # Compatibility fields retained for the fill dashboard. Unproven
            # ranges no longer become terminal merely because a retry count is
            # exhausted; orchestration owns indefinitely backed-off retries.
            "persistent_gaps": 0,
            "retryable_gaps": len(retryable_gaps),
            "total_gap_hours": total_gap_ms / (1000 * 60 * 60) if total_gap_ms > 0 else 0,
            "gaps": [
                {
                    "start": _format_ms(g["start_ts"]),
                    "end": _format_ms(g["end_ts"]),
                    "retry_count": g.get("retry_count", 0),
                    "reason": g.get("reason", "unknown"),
                    "confidence": g.get("confidence", 0),
                }
                for g in gaps
            ],
        }


# ---------------------------------------------------------------------------
# Fetcher infrastructure
# ---------------------------------------------------------------------------


class BaseFetcher:
    """Abstract interface for exchange-specific fill fetchers."""

    pnl_observations: List[PnlObservation] = []

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        raise NotImplementedError


@dataclass(frozen=True)
class FillRefreshWork:
    """Operation counts for a completed refresh, without exchange payloads."""

    received_rows: int
    duplicate_rows: int
    changed_overlap_rows: int
    ignored_overlap_rows: int
    pnl_observations: int
    duplicate_days_checked: int
    day_replacements: int
    replay_reused: bool


@dataclass
class FillFetchRequestStats:
    """Best-effort remote-call timing collected by wrapping fetcher API clients."""

    calls: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def record(self, endpoint: str, elapsed_ms: int, ok: bool) -> None:
        data = self.calls.setdefault(
            endpoint,
            {
                "count": 0,
                "ok": 0,
                "error": 0,
                "total_ms": 0,
                "max_ms": 0,
                "last_error_type": "",
            },
        )
        data["count"] += 1
        data["ok" if ok else "error"] += 1
        data["total_ms"] += max(0, int(elapsed_ms))
        data["max_ms"] = max(data["max_ms"], max(0, int(elapsed_ms)))

    def record_error_detail(self, endpoint: str, exc: BaseException) -> None:
        data = self.calls.setdefault(
            endpoint,
            {
                "count": 0,
                "ok": 0,
                "error": 0,
                "total_ms": 0,
                "max_ms": 0,
                "last_error_type": "",
            },
        )
        data["last_error_type"] = bounded_exception_type(exc)

    @property
    def count(self) -> int:
        return int(sum(data["count"] for data in self.calls.values()))

    @property
    def total_ms(self) -> int:
        return int(sum(data["total_ms"] for data in self.calls.values()))

    @property
    def error_count(self) -> int:
        return int(sum(data["error"] for data in self.calls.values()))

    def format_endpoints(self, *, limit: int = 8) -> str:
        if not self.calls:
            return "-"
        parts = []
        for name, data in sorted(
            self.calls.items(),
            key=lambda item: (-item[1]["total_ms"], item[0]),
        )[:limit]:
            count = int(data["count"])
            total_ms = int(data["total_ms"])
            max_ms = int(data["max_ms"])
            errors = int(data["error"])
            suffix = ""
            if errors:
                suffix = f",err={errors}"
                error_type = str(data.get("last_error_type") or "")
                if error_type:
                    suffix += f",err_type={error_type}"
            parts.append(f"{name}:n={count},sum={total_ms}ms,max={max_ms}ms{suffix}")
        if len(self.calls) > limit:
            parts.append(f"+{len(self.calls) - limit} endpoints")
        return ";".join(parts)


class _TimedApiProxy:
    """Proxy async CCXT/API calls so fill refresh logs include request counts."""

    def __init__(self, api, stats: FillFetchRequestStats) -> None:
        self._api = api
        self._stats = stats

    def __getattr__(self, name: str):
        attr = getattr(self._api, name)
        if not callable(attr):
            return attr

        async def _wrapped(*args, **kwargs):
            started = time.monotonic()
            ok = False
            caught_exc: Optional[BaseException] = None
            try:
                result = attr(*args, **kwargs)
                if inspect.isawaitable(result):
                    result = await result
                ok = True
                return result
            except BaseException as exc:
                caught_exc = exc
                raise
            finally:
                elapsed_ms = int(max(0.0, (time.monotonic() - started) * 1000.0))
                self._stats.record(name, elapsed_ms, ok)
                if caught_exc is not None:
                    self._stats.record_error_detail(name, caught_exc)

        return _wrapped


class FakeFetcher(BaseFetcher):
    """Fetch canonical fill events from the fake exchange ledger."""

    def __init__(self, api) -> None:
        self.api = api

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        result = self.api.get_fill_events(since_ms, until_ms)
        if inspect.isawaitable(result):
            result = await result
        events = list(result)
        for event in events:
            cache_entry = detail_cache.get(event["id"])
            if cache_entry:
                event["client_order_id"], event["pb_order_type"] = cache_entry
            elif event["client_order_id"]:
                event["pb_order_type"] = custom_id_to_snake(event["client_order_id"])
            if not event["pb_order_type"]:
                event["pb_order_type"] = "unknown"
        if on_batch and events:
            on_batch(events)
        return events


def _restore_cached_bitget_fill_sides(events: List[Dict[str, object]]) -> None:
    """Recover Classic execution sides before replaying the position ledger."""
    for event in events:
        rows = _normalize_raw_field(event.get("raw"))
        if len(rows) != 1 or not isinstance(rows[0].get("data"), dict):
            raise FillEventCacheContractError("cached Bitget fill needs one source execution")
        row = rows[0]["data"]
        source = rows[0].get("source")
        if source in {"uta_fills", "legacy"} and str(row.get("execId") or "") == event["id"]:
            continue
        if source not in {"fill_history", "legacy"} or str(row.get("tradeId") or "") != event["id"]:
            raise FillEventCacheContractError("cached Bitget fill has no matching Classic execution")
        try:
            event["side"], event["position_side"] = deduce_side_pside(row)
        except ValueError as exc:
            raise FillEventCacheContractError("cached Bitget Classic fill has ambiguous sides") from exc


class BitgetFetcher(BaseFetcher):
    """Fetches and enriches fill events from Bitget."""

    def __init__(
        self,
        api,
        *,
        product_type: str = "USDT-FUTURES",
        history_limit: int = 100,
        detail_calls_per_minute: int = 120,
        detail_concurrency: int = 10,
        now_func: Optional[Callable[[], int]] = None,
        symbol_resolver: Optional[Callable[[Optional[str]], str]] = None,
    ) -> None:
        self.api = api
        self.product_type = product_type
        self.history_limit = history_limit
        self.detail_calls_per_minute = max(1, detail_calls_per_minute)
        self._detail_call_timestamps: deque[int] = deque()
        self.detail_concurrency = max(1, detail_concurrency)
        self._rate_lock = asyncio.Lock()
        self._now_func = now_func or (lambda: int(datetime.now(tz=timezone.utc).timestamp() * 1000))
        if symbol_resolver is None:
            raise ValueError("BitgetFetcher requires a symbol_resolver callable")
        self._symbol_resolver = symbol_resolver

    @property
    def is_uta(self) -> bool:
        return bool(getattr(self.api, "options", {}).get("uta"))

    def observation_ms(self) -> int:
        return int(self._now_func())

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
        *,
        observed_at_ms: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        uta = self.is_uta
        observed_at_ms = self.observation_ms() if observed_at_ms is None else observed_at_ms
        normalize = self._normalize_fill_uta if uta else self._normalize_fill
        events = {}
        async for rows in bitget_fill_pages(
            self.api, uta=uta, product_type=self.product_type, since_ms=since_ms,
            until_ms=int(until_ms) if until_ms is not None else observed_at_ms,
            observed_at_ms=observed_at_ms,
            limit=self.history_limit, max_fetches=400,
        ):
            batch = [normalize(row) for row in rows]
            pending = []
            for event in batch:
                event_id = event["id"]
                if uta:
                    if event.get("client_order_id"):
                        detail_cache[event_id] = (event["client_order_id"], event.get("pb_order_type", ""))
                elif event_id in detail_cache:
                    event["client_order_id"], event["pb_order_type"] = detail_cache[event_id]
                if not uta and not event.get("client_order_id"):
                    pending.append(asyncio.create_task(self._enrich_with_details(event, detail_cache)))
                    if len(pending) >= self.detail_concurrency:
                        await self._flush_detail_tasks(pending)
                events[event_id] = event
            await self._flush_detail_tasks(pending)
            if on_batch:
                on_batch([dict(event) for event in batch])
        return sorted(
            (event for event in events.values()
             if (since_ms is None or event["timestamp"] >= since_ms)
             and (until_ms is None or event["timestamp"] <= until_ms)),
            key=lambda event: event["timestamp"],
        )

    async def _enrich_with_details(
        self,
        event: Dict[str, object],
        cache: Dict[str, Tuple[str, str]],
    ) -> int:
        if not event.get("order_id"):
            return 0
        logger.debug(
            "BitgetFetcher._enrich_with_details: fetching detail for order %s %s",
            event["order_id"],
            event.get("datetime"),
        )
        await self._respect_rate_limit()
        order_details = await self.api.private_mix_get_v2_mix_order_detail(
            {
                "productType": self.product_type,
                "orderId": event["order_id"],
                "symbol": event["symbol_external"],
            }
        )
        client_oid = (
            order_details.get("data", {}).get("clientOid")
            if isinstance(order_details, dict)
            else None
        )
        if client_oid:
            pb_type = custom_id_to_snake(client_oid)
            event["client_order_id"] = client_oid
            event["pb_order_type"] = pb_type
            cache[event["id"]] = (client_oid, pb_type)
            logger.debug(
                "BitgetFetcher._enrich_with_details: cached clientOid=%s for trade %s, pb_order_type %s",
                client_oid,
                event["id"],
                pb_type,
            )
            return 1
        else:
            logger.debug(
                "BitgetFetcher._enrich_with_details: no clientOid returned for order %s",
                event["order_id"],
            )
            return 1

    async def _respect_rate_limit(self) -> None:
        window_ms = 60_000
        max_calls = self.detail_calls_per_minute
        q = self._detail_call_timestamps
        while True:
            async with self._rate_lock:
                now = self._now_func()
                window_start = now - window_ms
                while q and q[0] <= window_start:
                    q.popleft()
                if len(q) < max_calls:
                    q.append(now)
                    return
                wait_ms = q[0] + window_ms - now
            if wait_ms > 0:
                logger.debug(
                    "BitgetFetcher._respect_rate_limit: sleeping %.3fs to respect %d calls/min",
                    wait_ms / 1000,
                    max_calls,
                )
                await asyncio.sleep(wait_ms / 1000)
            else:
                await asyncio.sleep(0)

    async def _flush_detail_tasks(self, tasks: List[asyncio.Task[int]]) -> int:
        if not tasks:
            return 0
        results = await asyncio.gather(*tasks, return_exceptions=True)
        tasks.clear()
        total = 0
        for res in results:
            if isinstance(res, Exception):
                logger.error(
                    "BitgetFetcher._flush_detail_tasks: detail fetch failed error_type=%s",
                    bounded_exception_type(res),
                )
                continue
            total += res or 0
        return total

    @staticmethod
    def _normalize_fee_detail(fee_detail: object) -> object:
        """Normalize Bitget feeDetail rows into canonical signed fee entries."""
        return normalize_bitget_fee_detail(fee_detail)

    @staticmethod
    def _deduce_uta_side_pside(raw: Dict[str, object]) -> Tuple[str, str]:
        return deduce_uta_side_pside(raw)

    def _normalize_fill_uta(self, raw: Dict[str, object]) -> Dict[str, object]:
        event = normalize_uta_fill_payload(raw, self._resolve_symbol)
        event["raw"] = [{"source": "uta_fills", "data": dict(raw)}]
        return event

    def _normalize_fill(self, raw: Dict[str, object]) -> Dict[str, object]:
        timestamp = _fill_int(raw["cTime"])
        side, position_side = deduce_side_pside(raw)
        return {
            "id": raw.get("tradeId"),
            "order_id": raw.get("orderId"),
            "timestamp": timestamp,
            "datetime": _fill_datetime(timestamp),
            "symbol": self._resolve_symbol(raw.get("symbol")),
            "symbol_external": raw.get("symbol"),
            "side": side,
            "qty": _fill_float(raw.get("baseVolume", 0.0)),
            "price": _fill_float(raw.get("price", 0.0)),
            "pnl": _fill_float(raw.get("profit", 0.0)),
            "fees": self._normalize_fee_detail(raw.get("feeDetail")),
            "pb_order_type": raw.get("pb_order_type", ""),
            "position_side": position_side,
            "client_order_id": raw.get("client_order_id"),
            "raw": [{"source": "fill_history", "data": dict(raw)}],
        }

    def _resolve_symbol(self, market_symbol: Optional[str]) -> str:
        if not market_symbol:
            return ""
        try:
            resolved = self._symbol_resolver(market_symbol)
        except UnknownMarketIdentifier:
            logger.warning(
                "BitgetFetcher._resolve_symbol: historical symbol '%s' is absent from "
                "current markets; preserving raw value",
                market_symbol,
            )
            return str(market_symbol)
        except (AmbiguousMarketIdentifier, MarketIdentifierExchangeMismatch):
            raise
        except Exception as exc:
            logger.warning(
                "BitgetFetcher._resolve_symbol: resolver failed for %s error_type=%s; using fallback",
                market_symbol,
                bounded_exception_type(exc),
            )
            resolved = None
        if resolved:
            return resolved
        logger.warning(
            "BitgetFetcher._resolve_symbol: unresolved symbol '%s'; falling back to raw value",
            market_symbol,
        )
        return str(market_symbol)


# Binance income and user trades omit start/end as "the last 7 days", capped at `limit`.
# A full omitted page does not say whether that cap kept the oldest or newest rows.
_BINANCE_DEFAULT_LOOKBACK_MS = 7 * 24 * 60 * 60 * 1000
_BINANCE_OPEN_ENDED_MARGIN_MS = 60 * 60 * 1000


def _binance_income_timestamp(row: Dict[str, object]) -> object:
    raw_ts = row.get("time")
    if raw_ts in (None, ""):
        raw_ts = row.get("timestamp")
    return raw_ts


def _binance_trade_timestamp(trade: Dict[str, object]) -> object:
    raw_ts = trade.get("timestamp")
    if raw_ts in (None, ""):
        info = trade.get("info")
        raw_ts = info.get("time") if isinstance(info, dict) else None
    return raw_ts


def _binance_trade_id(trade: Dict[str, object]) -> str:
    return str(
        trade.get("id")
        or (trade.get("info") or {}).get("id")
        or f"{trade.get('order')}-{trade.get('timestamp')}"
    )


class BinanceFetcher(BaseFetcher):
    """Fetch realised PnL events for Binance by combining income and trade history."""

    def __init__(
        self,
        api,
        *,
        symbol_resolver: Callable[[str], str],
        now_func: Optional[Callable[[], int]] = None,
        positions_provider: Optional[Callable[[], Iterable[str]]] = None,
        open_orders_provider: Optional[Callable[[], Iterable[str]]] = None,
        staged_symbols_provider: Optional[Callable[[], Awaitable[set[str]]]] = None,
        stop_requested: Optional[Callable[[], bool]] = None,
        fallback_symbols: Optional[Iterable[str]] = None,
        allow_fallback_symbols: bool = False,
        income_limit: int = 1000,
        trade_limit: int = 1000,
        portfolio_margin: bool = False,
    ) -> None:
        self.api = api
        self.portfolio_margin = portfolio_margin
        if symbol_resolver is None:
            raise ValueError("BinanceFetcher requires a symbol_resolver callable")
        self._symbol_resolver = symbol_resolver
        self._positions_provider = positions_provider or (lambda: ())
        self._open_orders_provider = open_orders_provider or (lambda: ())
        self._staged_symbols_provider = staged_symbols_provider
        self._stop_requested = stop_requested or (lambda: False)
        self._fallback_symbols = list(fallback_symbols or [])
        self._allow_fallback_symbols = bool(allow_fallback_symbols)
        self.income_limit = min(1000, max(1, income_limit))  # cap to max 1000
        self._now_func = now_func or (lambda: int(datetime.now(tz=timezone.utc).timestamp() * 1000))
        self.trade_limit = max(1, trade_limit)
        self._unsupported_symbols: set[str] = set()
        self._market_symbols: Optional[set[str]] = None
        self._markets_loaded = False

    async def _get_market_symbols(self) -> Optional[set[str]]:
        if self._market_symbols is not None:
            return self._market_symbols
        symbols = getattr(self.api, "symbols", None)
        markets = getattr(self.api, "markets", None)
        if (not symbols and not markets) and not self._markets_loaded:
            try:
                await self.api.load_markets()
                self._markets_loaded = True
            except Exception:
                return None
            symbols = getattr(self.api, "symbols", None)
            markets = getattr(self.api, "markets", None)
        if symbols:
            self._market_symbols = set(symbols)
        elif markets:
            self._market_symbols = set(markets.keys())
        else:
            self._market_symbols = None
        return self._market_symbols

    def _note_unsupported_symbol(self, symbol: str) -> None:
        if symbol in self._unsupported_symbols:
            return
        self._unsupported_symbols.add(symbol)
        logger.debug("[fills] BinanceFetcher skipping unsupported symbol %s", symbol)

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        logger.debug(
            "BinanceFetcher.fetch: start since=%s until=%s",
            _format_ms(since_ms),
            _format_ms(until_ms),
        )
        if self._stop_requested():
            raise asyncio.CancelledError("shutdown requested before Binance fill refresh")
        income_events = await self._fetch_income(since_ms, until_ms)
        if self._stop_requested():
            raise asyncio.CancelledError("shutdown requested during Binance income refresh")
        symbol_pool = set(self._collect_symbols(self._positions_provider))
        symbol_pool.update(self._collect_symbols(self._open_orders_provider))
        symbol_pool.update(ev["symbol"] for ev in income_events if ev.get("symbol"))
        if detail_cache is None:
            detail_cache = {}

        supported_symbols = await self._get_market_symbols()
        fetched_symbols = set()

        async def fetch_symbol_trades(symbol):
            try:
                return await self._fetch_symbol_trades(symbol, since_ms, until_ms)
            except Exception as exc:
                logger.error(
                    "BinanceFetcher.fetch: error fetching trades for %s error_type=%s",
                    symbol,
                    bounded_exception_type(exc),
                )
                raise

        async def fetch_trades(symbols):
            tasks = []
            for symbol in sorted(symbols):
                if supported_symbols and symbol not in supported_symbols:
                    self._note_unsupported_symbol(symbol)
                    continue
                fetched_symbols.add(symbol)
                tasks.append(asyncio.create_task(fetch_symbol_trades(symbol)))
            async with cancel_tasks_on_error(tasks):
                batches = await asyncio.gather(*tasks)
            return [trade for batch in batches for trade in batch]

        async def fetch_additional_trades():
            staged_symbols = (
                await self._staged_symbols_provider()
                if self._staged_symbols_provider is not None
                else set()
            )
            additional = set(self._collect_symbols(lambda: staged_symbols))
            if not symbol_pool and not additional and self._allow_fallback_symbols:
                additional = set(self._collect_symbols(lambda: self._fallback_symbols))
            return await fetch_trades(additional - symbol_pool)

        # Both batches cover the original interval. Publish only after the
        # staged account scope is complete and all its trade reads succeed.
        trade_tasks = [
            asyncio.create_task(fetch_trades(symbol_pool)),
            asyncio.create_task(fetch_additional_trades()),
        ]
        async with cancel_tasks_on_error(trade_tasks):
            known_trades, additional_trades = await asyncio.gather(*trade_tasks)
        if self._stop_requested():
            raise asyncio.CancelledError("shutdown requested during Binance trade refresh")

        trade_events: Dict[str, Dict[str, object]] = {}
        for trade in known_trades + additional_trades:
            event = self._normalize_trade(trade)
            cached = detail_cache.get(event["id"])
            if cached:
                event.setdefault("client_order_id", cached[0])
                if cached[1]:
                    event.setdefault("pb_order_type", cached[1])
            trade_events[event["id"]] = event

        merged: Dict[str, Dict[str, object]] = {}

        def _merge_income_into_event(event: Dict[str, object], incoming: Dict[str, object]) -> None:
            if float(event.get("pnl") or 0.0) == 0.0 and incoming.get("pnl") is not None:
                event["pnl"] = float(incoming.get("pnl") or 0.0)
            if not event.get("symbol") and incoming.get("symbol"):
                event["symbol"] = incoming["symbol"]
            if not event.get("position_side") and incoming.get("position_side"):
                event["position_side"] = incoming["position_side"]
            incoming_fees = incoming.get("fees")
            if incoming_fees:
                current_fees = _fee_entries(event.get("fees"))
                event["fees"] = current_fees + _fee_entries(incoming_fees)
            if incoming.get("raw"):
                event.setdefault("raw", [])
                event["raw"].extend(_normalize_raw_field(incoming.get("raw")))

        for ev in income_events:
            event_id = str(ev["id"])
            if event_id in merged:
                _merge_income_into_event(merged[event_id], ev)
            else:
                merged[event_id] = ev

        def _event_from_trade(trade: Dict[str, object]) -> Dict[str, object]:
            symbol = trade.get("symbol") or self._resolve_symbol(trade.get("info", {}).get("symbol"))
            timestamp = int(trade.get("timestamp") or 0)
            client_oid = trade.get("client_order_id") or ""
            event: Dict[str, object] = {
                "id": str(trade.get("id")),
                "timestamp": timestamp,
                "datetime": ts_to_date(timestamp) if timestamp else "",
                "symbol": symbol or "",
                "side": trade.get("side") or "",
                "qty": float(trade.get("qty") or 0.0),
                "price": float(trade.get("price") or 0.0),
                "pnl": float(trade.get("pnl") or 0.0),
                "fees": trade.get("fees"),
                "pb_order_type": trade.get("pb_order_type") or "",
                "position_side": trade.get("position_side") or "unknown",
                "client_order_id": client_oid,
                "order_id": trade.get("order_id") or "",
                "info": trade.get("info"),
            }
            return event

        def _merge_trade_into_event(event: Dict[str, object], trade: Dict[str, object]) -> None:
            if not event.get("symbol") and trade.get("symbol"):
                event["symbol"] = trade["symbol"]
            if not event.get("side") and trade.get("side"):
                event["side"] = trade["side"]
            if float(event.get("qty", 0.0)) == 0.0 and trade.get("qty") is not None:
                event["qty"] = float(trade.get("qty", 0.0))
            if float(event.get("price", 0.0)) == 0.0 and trade.get("price") is not None:
                event["price"] = float(trade.get("price", 0.0))
            if not event.get("fees") and trade.get("fees"):
                event["fees"] = trade["fees"]
            if (event.get("position_side") in (None, "", "unknown")) and trade.get("position_side"):
                event["position_side"] = trade["position_side"]
            if trade.get("client_order_id"):
                event["client_order_id"] = trade["client_order_id"]
            if trade.get("order_id"):
                event["order_id"] = trade["order_id"]
            if trade.get("info"):
                event["info"] = trade["info"]
            if trade.get("pb_order_type"):
                event["pb_order_type"] = trade["pb_order_type"]

        if trade_events:
            for event_id, trade in trade_events.items():
                if event_id not in merged:
                    merged[event_id] = _event_from_trade(trade)
                event = merged[event_id]
                _merge_trade_into_event(event, trade)

        for event_id, event in merged.items():
            cached = detail_cache.get(event_id)
            if cached:
                client_oid, pb_type = cached
                if client_oid:
                    event["client_order_id"] = client_oid
                if pb_type and pb_type != "unknown":
                    event["pb_order_type"] = pb_type

        enrichment_tasks: List[asyncio.Task[Optional[Tuple[str, str]]]] = []

        async def _enrich_event_order_details(
            event: Dict[str, object],
            event_id: str,
            order_id: str,
            symbol: str,
        ) -> Tuple[Dict[str, object], str, Optional[Tuple[str, str]]]:
            return (
                event,
                event_id,
                await self._enrich_with_order_details(
                    str(order_id),
                    str(symbol),
                ),
            )

        if merged:
            for event_id, event in merged.items():
                has_client = bool(event.get("client_order_id"))
                has_type = bool(event.get("pb_order_type")) and event["pb_order_type"] != "unknown"
                if has_client and has_type:
                    continue
                trade = trade_events.get(event_id)
                order_id = None
                symbol = None
                if trade:
                    order_id = trade.get("order_id")
                    symbol = trade.get("symbol") or event.get("symbol")
                else:
                    order_id = event.get("order_id")
                    symbol = event.get("symbol")
                if not order_id or not symbol:
                    continue
                enrichment_tasks.append(
                    asyncio.create_task(
                        _enrich_event_order_details(event, event_id, str(order_id), str(symbol))
                    )
                )
        if enrichment_tasks:
            total_enrichments = len(enrichment_tasks)
            started = time.time()
            last_progress_log = started
            if total_enrichments >= 50:
                logger.info(
                    "BinanceFetcher.fetch: enriching %d fills with order details",
                    total_enrichments,
                )
            completed = 0
            async with cancel_tasks_on_error(enrichment_tasks):
                for task in asyncio.as_completed(enrichment_tasks):
                    if self._stop_requested():
                        raise asyncio.CancelledError(
                            "shutdown requested during Binance fill enrichment"
                        )
                    completed += 1
                    try:
                        event, event_id, res = await task
                    except Exception as exc:
                        logger.debug(
                            "BinanceFetcher.fetch: order-detail enrichment failed error_type=%s",
                            bounded_exception_type(exc),
                        )
                        continue
                    if res:
                        client_oid, pb_type = res
                        event["client_order_id"] = client_oid
                        if pb_type:
                            event["pb_order_type"] = pb_type
                        if event_id:
                            detail_cache[event_id] = (client_oid, pb_type or "")
                    if total_enrichments >= 50:
                        now = time.time()
                        if completed == total_enrichments or now - last_progress_log >= 30.0:
                            last_progress_log = now
                            logger.info(
                                "BinanceFetcher.fetch: order-detail enrichment progress %d/%d elapsed=%.0fs",
                                completed,
                                total_enrichments,
                                now - started,
                            )

        for event_id, ev in merged.items():
            client_oid = ev.get("client_order_id")
            if client_oid and not ev.get("pb_order_type"):
                ev["pb_order_type"] = custom_id_to_snake(str(client_oid))
            if not ev.get("pb_order_type"):
                ev["pb_order_type"] = ""
            ev["client_order_id"] = str(client_oid) if client_oid is not None else ""
            if event_id and ev.get("client_order_id"):
                detail_cache[event_id] = (ev["client_order_id"], ev["pb_order_type"])

        ordered = sorted(merged.values(), key=lambda ev: ev["timestamp"])
        if since_ms is not None:
            ordered = [ev for ev in ordered if ev["timestamp"] >= since_ms]
        if until_ms is not None:
            ordered = [ev for ev in ordered if ev["timestamp"] <= until_ms]

        if on_batch and ordered:
            on_batch(ordered)

        logger.debug(
            "BinanceFetcher.fetch: done events=%d (symbols=%d)",
            len(ordered),
            len(fetched_symbols),
        )
        return ordered

    async def _enrich_with_order_details(
        self,
        order_id: Optional[str],
        symbol: Optional[str],
    ) -> Optional[Tuple[str, str]]:
        if not order_id or not symbol:
            return None
        try:
            detail = await self.api.fetch_order(order_id, symbol)
        except Exception as exc:  # pragma: no cover - live API dependent
            logger.debug(
                "BinanceFetcher._enrich_with_order_details: fetch_order failed for %s error_type=%s",
                order_id,
                bounded_exception_type(exc),
            )
            return None
        info = detail.get("info") if isinstance(detail, dict) else detail
        if not isinstance(info, dict):
            return None
        client_oid = info.get("clientOrderId") or info.get("clientOrderID")
        if not client_oid:
            return None
        client_oid = str(client_oid)
        return client_oid, custom_id_to_snake(client_oid)

    async def _fetch_income(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
    ) -> List[Dict[str, object]]:
        realized = await self._fetch_income_by_type("REALIZED_PNL", since_ms, until_ms)
        commission = await self._fetch_income_by_type("COMMISSION", since_ms, until_ms)
        return sorted(realized + commission, key=lambda x: x["timestamp"])

    @staticmethod
    def _income_pagination_identity(
        raw: Dict[str, object], event: Dict[str, object]
    ) -> Tuple[object, ...]:
        tran_id = raw.get("tranId")
        if tran_id not in (None, ""):
            return ("tran", str(tran_id))
        return (
            "row",
            str(event.get("id")),
            int(event.get("timestamp") or 0),
            str(raw.get("income")),
            str(raw.get("asset")),
            str(raw.get("symbol")),
        )

    @staticmethod
    def _binance_full_page_cursor(
        *,
        surface: str,
        cursor: int,
        max_ts: int,
        boundary_count: int,
        limit: int,
    ) -> int:
        """Overlap the newest millisecond of a full page to retain tied rows."""
        if max_ts <= cursor or boundary_count >= limit:
            raise AuthoritativeSurfaceUnavailable(
                "fills",
                f"Binance {surface} full page cannot prove the boundary millisecond",
            )
        return max_ts

    def _explicit_window_for_full_omitted_page(
        self,
        payload: object,
        *,
        surface: str,
        limit: int,
        timestamp_of: Callable[[Dict[str, object]], object],
    ) -> Tuple[int, int]:
        """Return the explicit window that proves a full omitted-range page.

        Continuing from that page's maximum would drop older rows when Binance
        returned the newest `limit` rows. Re-read `[now - 7d, now + 1h]`
        instead. A saturated millisecond, a missing timestamp, or a row outside
        that window still cannot prove the omitted range. The window is not
        `history_scope=all`.
        """
        message = f"Binance {surface} history returned a full page without a time bound"
        if not isinstance(payload, list):
            raise AuthoritativeSurfaceUnavailable("fills", message)
        timestamps: List[int] = []
        for row in payload:
            if not isinstance(row, dict):
                raise AuthoritativeSurfaceUnavailable("fills", message)
            raw_ts = timestamp_of(row)
            if isinstance(raw_ts, bool) or raw_ts in (None, ""):
                raise AuthoritativeSurfaceUnavailable("fills", message)
            try:
                timestamps.append(int(raw_ts))
            except (TypeError, ValueError) as exc:
                raise AuthoritativeSurfaceUnavailable("fills", message) from exc
        max_ts = max(timestamps)
        if sum(ts == max_ts for ts in timestamps) >= limit:
            raise AuthoritativeSurfaceUnavailable("fills", message)
        now_ms = int(self._now_func())
        since_ms = max(0, now_ms - _BINANCE_DEFAULT_LOOKBACK_MS)
        until_ms = now_ms + _BINANCE_OPEN_ENDED_MARGIN_MS
        if min(timestamps) < since_ms or max_ts > until_ms:
            raise AuthoritativeSurfaceUnavailable("fills", message)
        return since_ms, until_ms

    @staticmethod
    def _validate_binance_page_timestamps(
        rows: object,
        *,
        surface: str,
        timestamp_of: Callable[[Dict[str, object]], object],
    ) -> List[int]:
        if not isinstance(rows, list):
            raise AuthoritativeSurfaceUnavailable("fills", f"Binance {surface} page is not a list")
        timestamps: List[int] = []
        for row in rows:
            if not isinstance(row, dict):
                raise AuthoritativeSurfaceUnavailable(
                    "fills", f"Binance {surface} row is not an object"
                )
            raw_ts = timestamp_of(row)
            if isinstance(raw_ts, bool) or raw_ts in (None, ""):
                raise AuthoritativeSurfaceUnavailable(
                    "fills", f"Binance {surface} page lacks a valid timestamp"
                )
            try:
                ts_val = int(raw_ts)
            except (TypeError, ValueError, OverflowError) as exc:
                raise AuthoritativeSurfaceUnavailable(
                    "fills", f"Binance {surface} page lacks a valid timestamp"
                ) from exc
            if ts_val <= 0:
                raise AuthoritativeSurfaceUnavailable(
                    "fills", f"Binance {surface} page lacks a valid timestamp"
                )
            timestamps.append(ts_val)
        return timestamps

    async def _fetch_income_by_type(
        self,
        income_type: str,
        since_ms: Optional[int],
        until_ms: Optional[int],
    ) -> List[Dict[str, object]]:
        income_method = (
            self.api.papiGetUmIncome if self.portfolio_margin
            else self.api.fapiprivate_get_income
        )
        omitted_payload: Optional[List[Dict[str, object]]] = None
        if since_ms is None and until_ms is None:
            params = {"incomeType": income_type, "limit": self.income_limit}
            logger.debug(
                "BinanceFetcher._fetch_income account_type=%s income_type=%s",
                "portfolio_margin" if self.portfolio_margin else "futures",
                income_type,
            )
            payload = await income_method(params=params)
            self._validate_binance_page_timestamps(
                payload, surface="income", timestamp_of=_binance_income_timestamp
            )
            if len(payload) < self.income_limit:
                return sorted(
                    [self._normalize_income(x, income_type=income_type) for x in payload],
                    key=lambda x: x["timestamp"],
                )
            since_ms, until_ms = self._explicit_window_for_full_omitted_page(
                payload,
                surface="income",
                limit=self.income_limit,
                timestamp_of=_binance_income_timestamp,
            )
            omitted_payload = [row for row in payload if isinstance(row, dict)]
        elif since_ms is None:
            until_ms = int(until_ms)
            since_ms = max(0, until_ms - _BINANCE_DEFAULT_LOOKBACK_MS)
        elif until_ms is None:
            until_ms = int(self._now_func()) + _BINANCE_OPEN_ENDED_MARGIN_MS
        week_buffer_ms = int(1000 * 60 * 60 * 24 * 6.95)
        cursor = int(since_ms)
        end_bound = int(until_ms)
        events: List[Dict[str, object]] = []
        seen_ids: set[Tuple[object, ...]] = set()
        for raw in omitted_payload or []:
            event = self._normalize_income(raw, income_type=income_type)
            identity = self._income_pagination_identity(raw, event)
            if identity in seen_ids:
                continue
            seen_ids.add(identity)
            events.append(event)
        previous_key: Optional[Tuple[Tuple[str, object], ...]] = None
        fetch_count = 0
        while cursor <= end_bound:
            if self._stop_requested():
                raise asyncio.CancelledError("shutdown requested during Binance income fetch")
            window_end = min(end_bound, cursor + week_buffer_ms)
            params = {
                "incomeType": income_type,
                "limit": self.income_limit,
                "startTime": cursor,
                "endTime": window_end,
            }
            key = _check_pagination_progress(
                previous_key,
                params,
                "BinanceFetcher._fetch_income",
            )
            if key is None:
                raise AuthoritativeSurfaceUnavailable(
                    "fills",
                    "Binance income pagination repeated the same parameters",
                )
            previous_key = key
            fetch_count += 1
            payload = await income_method(params=params)
            self._validate_binance_page_timestamps(
                payload, surface="income", timestamp_of=_binance_income_timestamp
            )
            if fetch_count > 1:
                payload_size = len(payload) if payload else 0
                # Only log at INFO when there's actual data; DEBUG otherwise
                log_fn = logger.info if payload_size > 0 else logger.debug
                log_fn(
                    "BinanceFetcher._fetch_income: fetch #%d startTime=%s endTime=%s size=%d",
                    fetch_count,
                    _format_ms(params.get("startTime")),
                    _format_ms(params.get("endTime")),
                    payload_size,
                )
            page = sorted(
                (
                    (raw, self._normalize_income(raw, income_type=income_type))
                    for raw in payload
                ),
                key=lambda item: int(item[1]["timestamp"]),
            )
            for raw, event in page:
                identity = self._income_pagination_identity(raw, event)
                if identity in seen_ids:
                    continue
                seen_ids.add(identity)
                events.append(event)
            if len(payload) < self.income_limit:
                cursor = window_end + 1
                continue
            max_ts = int(page[-1][1]["timestamp"])
            cursor = self._binance_full_page_cursor(
                surface="income",
                cursor=cursor,
                max_ts=max_ts,
                boundary_count=sum(1 for _, event in page if int(event["timestamp"]) == max_ts),
                limit=self.income_limit,
            )
        return sorted(events, key=lambda event: int(event["timestamp"]))

    async def _fetch_symbol_trades(
        self,
        ccxt_symbol: str,
        since_ms: Optional[int],
        until_ms: Optional[int],
    ) -> List[Dict[str, object]]:
        limit = min(1000, max(1, self.trade_limit))
        try:
            omitted_batch: Optional[List[Dict[str, object]]] = None
            if since_ms is None and until_ms is None:
                batch = await self.api.fetch_my_trades(ccxt_symbol, limit=limit)
                self._validate_binance_page_timestamps(
                    batch, surface="trade", timestamp_of=_binance_trade_timestamp
                )
                if len(batch) < limit:
                    return batch
                since_ms, until_ms = self._explicit_window_for_full_omitted_page(
                    batch,
                    surface="trade",
                    limit=limit,
                    timestamp_of=_binance_trade_timestamp,
                )
                omitted_batch = [row for row in batch if isinstance(row, dict)]

            end_bound = int(until_ms) if until_ms is not None else int(self._now_func())
            start_bound = (
                int(since_ms)
                if since_ms is not None
                else max(0, end_bound - _BINANCE_DEFAULT_LOOKBACK_MS)
            )
            week_span = int(7 * 24 * 60 * 60 * 1000 * 0.99)
            params: Dict[str, object] = {}
            fetched: Dict[str, Dict[str, object]] = {
                _binance_trade_id(trade): trade for trade in (omitted_batch or [])
            }
            previous_key: Optional[Tuple[Tuple[str, object], ...]] = None
            fetch_count = 0

            cursor = int(start_bound)
            while cursor <= end_bound:
                if self._stop_requested():
                    raise asyncio.CancelledError(
                        f"shutdown requested during Binance trade fetch for {ccxt_symbol}"
                    )
                window_end = int(min(end_bound, cursor + week_span))
                params["startTime"] = cursor
                params["endTime"] = window_end
                param_key = _check_pagination_progress(
                    previous_key,
                    params,
                    f"BinanceFetcher._fetch_symbol_trades({ccxt_symbol})",
                )
                if param_key is None:
                    raise AuthoritativeSurfaceUnavailable(
                        "fills",
                        "Binance trade pagination repeated the same parameters",
                    )
                previous_key = param_key
                fetch_count += 1
                batch = await self.api.fetch_my_trades(
                    ccxt_symbol,
                    limit=limit,
                    params=dict(params),
                )
                timestamps = self._validate_binance_page_timestamps(
                    batch, surface="trade", timestamp_of=_binance_trade_timestamp
                )
                if fetch_count > 1:
                    batch_size = len(batch) if batch else 0
                    # Only log at INFO when there's actual data; DEBUG otherwise
                    log_fn = logger.info if batch_size > 0 else logger.debug
                    log_fn(
                        "BinanceFetcher._fetch_symbol_trades: fetch #%d symbol=%s start=%s end=%s size=%d",
                        fetch_count,
                        ccxt_symbol,
                        _format_ms(params["startTime"]),
                        _format_ms(params["endTime"]),
                        batch_size,
                    )
                for trade in batch:
                    fetched[_binance_trade_id(trade)] = trade
                if len(batch) < limit:
                    cursor = window_end + 1
                    continue
                max_ts = max(timestamps)
                cursor = self._binance_full_page_cursor(
                    surface="trade",
                    cursor=cursor,
                    max_ts=max_ts,
                    boundary_count=sum(1 for ts in timestamps if ts == max_ts),
                    limit=limit,
                )

            ordered = sorted(
                fetched.values(),
                key=lambda tr: int(tr.get("timestamp") or (tr.get("info") or {}).get("time") or 0),
            )
            return ordered
        except AuthoritativeSurfaceUnavailable:
            raise
        except Exception as exc:  # pragma: no cover - depends on live API
            if self._stop_requested():
                logger.debug(
                    "BinanceFetcher._fetch_symbol_trades: stopped during shutdown for %s error_type=%s",
                    ccxt_symbol,
                    bounded_exception_type(exc),
                )
                raise
            if exception_text_contains(
                exc, ("does not have market symbol", "market symbol")
            ):
                self._note_unsupported_symbol(ccxt_symbol)
                return []
            logger.error(
                "BinanceFetcher._fetch_symbol_trades: error %s error_type=%s",
                ccxt_symbol,
                bounded_exception_type(exc),
            )
            raise RuntimeError(
                "Binance trade-history fetch failed for "
                f"{ccxt_symbol} error_type={bounded_exception_type(exc)}"
            ) from exc

    def _normalize_income(
        self, entry: Dict[str, object], *, income_type: str = "REALIZED_PNL"
    ) -> Dict[str, object]:
        trade_id = entry.get("tradeId") or entry.get("id") or f"income-{entry.get('time')}"
        timestamp = _fill_int(entry.get("time") or entry.get("timestamp") or 0)
        raw_symbol = entry.get("symbol")
        ccxt_symbol = self._resolve_symbol(raw_symbol)
        income = _fill_float(entry.get("income") or entry.get("pnl") or 0.0)
        pnl = income if income_type == "REALIZED_PNL" else 0.0
        position_side = str(entry.get("positionSide") or entry.get("pside") or "unknown").lower()
        asset = str(entry.get("asset") or _quote_currency_from_symbol(ccxt_symbol) or "")
        fees = None
        if income_type == "COMMISSION":
            fees = {"currency": asset, "fee_paid": income}
        return {
            "id": str(trade_id),
            "timestamp": timestamp,
            "datetime": _fill_datetime(timestamp),
            "symbol": ccxt_symbol,
            "side": entry.get("side") or "",
            "qty": 0.0,
            "price": 0.0,
            "pnl": pnl,
            "fees": fees,
            "pb_order_type": "",
            "position_side": position_side or "unknown",
            "client_order_id": entry.get("clientOrderId") or "",
            "raw": [{"source": f"binance_income_{income_type.lower()}", "data": dict(entry)}],
        }

    def _normalize_trade(self, trade: Dict[str, object]) -> Dict[str, object]:
        info = trade.get("info") or {}
        trade_id = trade.get("id") or info.get("id")
        timestamp = _fill_int(trade.get("timestamp") or info.get("time") or info.get("T") or 0)
        pnl = _fill_float(info.get("realizedPnl") or trade.get("pnl") or 0.0)
        position_side = str(
            info.get("positionSide") or trade.get("position_side") or "unknown"
        ).lower()
        fees = trade.get("fees") or trade.get("fee")
        client_order_id = (
            trade.get("clientOrderId")
            or info.get("clientOrderId")
            or info.get("origClientOrderId")
            or info.get("clientOrderID")
            or ""
        )
        symbol = trade.get("symbol")
        if symbol and "/" not in symbol:
            symbol = self._resolve_symbol(symbol)
        order_id = (
            trade.get("order")
            or info.get("orderId")
            or info.get("origClientOrderId")
            or info.get("orderID")
        )
        return {
            "id": str(trade_id),
            "timestamp": timestamp,
            "datetime": _fill_datetime(timestamp),
            "symbol": symbol or "",
            "side": trade.get("side") or "",
            "qty": _fill_float(trade.get("amount") or trade.get("qty") or 0.0),
            "price": _fill_float(trade.get("price") or 0.0),
            "pnl": pnl,
            "fees": fees,
            "pb_order_type": "",
            "position_side": position_side or "unknown",
            "client_order_id": client_order_id,
            "order_id": str(order_id) if order_id else "",
            "info": info,
            "raw": [{"source": "fetch_my_trades", "data": dict(trade)}],
        }

    def _collect_symbols(self, provider: Callable[[], Iterable[str]]) -> List[str]:
        try:
            items = provider() or []
        except Exception as exc:
            raise AuthoritativeSurfaceUnavailable(
                "fills",
                "Binance symbol provider failed "
                f"error_type={bounded_exception_type(exc)}",
            ) from exc
        symbols: List[str] = []
        for raw in items:
            normalized = self._resolve_symbol(raw)
            if normalized:
                symbols.append(normalized)
        return symbols

    def _resolve_symbol(self, value: Optional[str]) -> str:
        if not value:
            return ""
        try:
            resolved = self._symbol_resolver(value)
            if resolved:
                return resolved
        except UnknownMarketIdentifier:
            logger.warning(
                "BinanceFetcher._resolve_symbol: historical symbol '%s' is absent from "
                "current markets; preserving raw value",
                value,
            )
            return str(value)
        except (AmbiguousMarketIdentifier, MarketIdentifierExchangeMismatch):
            raise
        except Exception as exc:
            logger.warning(
                "BinanceFetcher._resolve_symbol: resolver failed for %s error_type=%s",
                value,
                bounded_exception_type(exc),
            )
        return str(value)


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


def _canonical_fill_exchange_name(exchange: object) -> str:
    """Return the canonical fill-cache venue id, or a stripped lowercase fallback."""
    raw = str(exchange or "").strip()
    normalizer = globals().get("to_standard_exchange_name")
    if not callable(normalizer):
        return raw.lower()
    try:
        normalized = normalizer(raw)
    except Exception:
        return raw.lower()
    return str(normalized or "").strip().lower() or raw.lower()


def _bounded_fill_history_exchange(exchange: object) -> bool:
    return _canonical_fill_exchange_name(exchange) in _BOUNDED_FILL_HISTORY_SCOPE_EXCHANGES


# An omitted `since_ms` cannot certify full account history for these venues.
# Binance uses the last seven days. Bitget uses the endpoint default window.
# Bybit uses `overlap_days` (three days unless overridden). Gate.io uses thirty
# days. Hyperliquid starts at the recent `userFills` cap and pages forward only.
# KuCoin uses the last twenty-four hours. OKX queries `/fills` (three days) and
# skips `fills-history`. WEEX uses the last seven days. `fake` returns the
# requested ledger range. Bitunix pages by `skip` to the reported trade total
# with no default start. Lighter pages by cursor and fails closed when a full
# page has no continuation.
_BOUNDED_FILL_HISTORY_SCOPE_EXCHANGES = frozenset(
    {
        "binance",
        "bitget",
        "bybit",
        "gateio",
        "hyperliquid",
        "kucoin",
        "okx",
        "weex",
    }
)


async def _run_fill_worker(function, *args, **kwargs):
    """Keep the caller's lock held until a cancelled load or replay stops."""
    worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        # A concurrent worker failure must not mask cancellation.
        if not worker.cancelled():
            worker.exception()
        raise


class FillEventsManager:
    """High-level interface around cached/fetched fill events."""

    def __init__(
        self,
        *,
        exchange: str,
        user: str,
        fetcher: BaseFetcher,
        cache_path: Path,
        fallback_fee_fraction: float = DEFAULT_FALLBACK_FEE_FRACTION,
        max_abs_fee_fraction: float = DEFAULT_MAX_ABS_FEE_FRACTION,
        fee_conversion_max_age_ms: int = DEFAULT_FEE_CONVERSION_MAX_AGE_MS,
        runtime_identity: Optional[Dict[str, object]] = None,
    ) -> None:
        self.exchange = exchange
        self.user = user
        self.fetcher = fetcher
        self.bitget_uta_history = isinstance(fetcher, BitgetFetcher) and fetcher.is_uta
        coverage_contract = None
        if exchange.lower() == "bitget":
            coverage_contract = BITGET_UTA_COVERAGE_CONTRACT if self.bitget_uta_history else BITGET_FILL_COVERAGE_CONTRACT
        elif exchange.lower() in {"bybit", "okx", "kucoin"}:
            coverage_contract = f"{exchange.lower()}_execution_pages_v1"
        self.cache = FillEventCache(
            cache_path,
            coverage_contract=coverage_contract,
            history_exchange=exchange,
        )
        self.fallback_fee_fraction = float(fallback_fee_fraction)
        self.max_abs_fee_fraction = float(max_abs_fee_fraction)
        self.fee_conversion_max_age_ms = int(fee_conversion_max_age_ms)
        self.runtime_identity = deepcopy(runtime_identity) if runtime_identity else {}
        self._fill_provenance = (
            _copy_fill_provenance(
                {
                    "schema_version": 1,
                    "attribution": "first_ingested_by_runtime",
                    "runtime": self.runtime_identity,
                }
            )
            if self.runtime_identity
            else {}
        )
        # Pair -> (rate or failed lookup, fetch time, quote timestamp).
        self._fee_conversion_cache: Dict[Tuple[str, str], Tuple[Optional[float], int, int]] = {}
        self._fee_warning_reported_ids: set[str] = set()
        self._events: List[FillEvent] = []
        # A disposable proof that replay left this exact history unchanged.
        # Own nested data too: frozen FillEvents still contain mutable raw/fee data.
        self._empty_refresh_proof: _FillReplayProof | None = None
        self._loaded = False
        self._lock = asyncio.Lock()
        self._refresh_lock = asyncio.Lock()
        self._degraded_pnl_repair_attempted_keys: set[str] = set()
        self._degraded_pnl_repair_aux_cursor_ms: dict[str, int] = {}
        self._degraded_pnl_repair_aux_completed_keys: set[str] = set()

    def _apply_fee_policy(
        self,
        payload: Dict[str, object],
        *,
        conversion_rates: Optional[Dict[str, float]] = None,
    ) -> Dict[str, object]:
        fee_paid, fee_meta = _normalize_fee_paid_from_payload(
            payload,
            fallback_fee_fraction=self.fallback_fee_fraction,
            max_abs_fee_fraction=self.max_abs_fee_fraction,
            conversion_rates=conversion_rates,
        )
        payload["fee_paid"] = fee_paid
        payload["pnl_contract"] = PNL_CONTRACT_CURRENT
        payload.update(fee_meta)
        return fee_meta

    async def _fee_conversion_rate(
        self,
        fee_currency: str,
        quote_currency: str,
        fill_ts: int,
    ) -> Optional[float]:
        fee_currency = str(fee_currency or "").upper()
        quote_currency = str(quote_currency or "").upper()
        if not fee_currency or not quote_currency or fee_currency == quote_currency:
            return 1.0 if fee_currency == quote_currency else None
        now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
        if fill_ts > 0 and abs(now_ms - int(fill_ts)) > self.fee_conversion_max_age_ms:
            return None
        cache_key = (fee_currency, quote_currency)
        if cache_key in self._fee_conversion_cache:
            rate, fetched_at_ms, quote_ts = self._fee_conversion_cache[cache_key]
            age_ms = now_ms - fetched_at_ms
            if rate is None:
                # Failed lookups should recover promptly without retrying every fill.
                retry_ms = min(self.fee_conversion_max_age_ms, 60_000)
                if 0 <= age_ms < retry_ms:
                    return None
                self._fee_conversion_cache.pop(cache_key, None)
            elif (
                0 <= age_ms <= self.fee_conversion_max_age_ms
                and abs(now_ms - quote_ts) <= self.fee_conversion_max_age_ms
            ):
                if fill_ts <= 0 or abs(quote_ts - int(fill_ts)) <= self.fee_conversion_max_age_ms:
                    return rate
                # This quote is still useful for other fills. A failed attempt
                # to find one suitable for this timestamp must not evict it.
            else:
                self._fee_conversion_cache.pop(cache_key, None)
        api = getattr(self.fetcher, "api", None)
        fetch_ticker = getattr(api, "fetch_ticker", None)
        if fetch_ticker is None:
            self._fee_conversion_cache.setdefault(cache_key, (None, now_ms, 0))
            return None
        symbols = [
            f"{fee_currency}/{quote_currency}",
            f"{fee_currency}/{quote_currency}:{quote_currency}",
        ]
        markets = getattr(api, "markets", None)
        if isinstance(markets, dict):
            market_symbols = list(markets.keys())
            symbols = [sym for sym in symbols if sym in markets] + [
                sym
                for sym in market_symbols
                if sym.partition(":")[0].upper() == f"{fee_currency}/{quote_currency}"
            ]
        seen: set[str] = set()
        for symbol in symbols:
            if not symbol or symbol in seen:
                continue
            seen.add(symbol)
            market = markets.get(symbol) if isinstance(markets, dict) else None
            if isinstance(market, dict) and (
                market.get("base", fee_currency) != fee_currency
                or market.get("quote", quote_currency) != quote_currency
            ):
                continue
            try:
                ticker = await fetch_ticker(symbol)
            except Exception as exc:
                logger.debug(
                    "[fills] fee conversion ticker unavailable | exchange=%s user=%s pair=%s/%s symbol=%s error_type=%s",
                    self.exchange,
                    self.user,
                    fee_currency,
                    quote_currency,
                    symbol,
                    bounded_exception_type(exc),
                )
                continue
            if not isinstance(ticker, dict) or ticker.get("symbol", symbol) != symbol:
                continue
            ticker_ts = int(ticker.get("timestamp") or 0)
            quote_ts = ticker_ts if ticker_ts > 0 else now_ms
            if abs(now_ms - quote_ts) > self.fee_conversion_max_age_ms:
                continue
            for key in ("last", "close", "mark", "bid", "ask"):
                try:
                    rate = float(ticker.get(key) or 0.0)
                except Exception:
                    rate = 0.0
                if math.isfinite(rate) and rate > 0.0:
                    # Quote freshness is pair-wide; suitability for this fill
                    # is not. Retain a usable quote even when this fill is too
                    # distant, so it cannot poison later fills' conversion.
                    self._fee_conversion_cache[cache_key] = (rate, now_ms, quote_ts)
                    if (
                        fill_ts <= 0
                        or abs(quote_ts - int(fill_ts)) <= self.fee_conversion_max_age_ms
                    ):
                        return rate
                    break
        if cache_key not in self._fee_conversion_cache:
            self._fee_conversion_cache[cache_key] = (None, now_ms, 0)
        return None

    async def _apply_fee_policy_to_batch(self, batch: List[Dict[str, object]]) -> None:
        stats = {
            FEE_SOURCE_REPORTED_QUOTE: 0,
            FEE_SOURCE_REPORTED_CONVERTED: 0,
            FEE_SOURCE_ESTIMATED_RATE: 0,
            FEE_SOURCE_FALLBACK_PCT: 0,
            FEE_QUALITY_SANITY_REPLACED: 0,
        }
        symbol_counts: Dict[str, int] = defaultdict(int)
        reason_counts: Dict[str, int] = defaultdict(int)
        examples = []
        batch_rates: Dict[Tuple[str, str, int], Optional[float]] = {}
        for raw in batch:
            quote = _quote_currency_from_symbol(raw.get("symbol"))
            conversion_rates: Dict[str, float] = {}
            amounts, _ = _reported_fee_amounts_by_currency(
                _fee_entries(raw.get("fees")) + _fee_entries(raw.get("fee"))
            )
            for currency, signed in amounts.items():
                if not currency or currency == quote or signed == 0.0:
                    continue
                key = (currency, quote, int(raw.get("timestamp") or 0))
                if key not in batch_rates:
                    batch_rates[key] = await self._fee_conversion_rate(*key)
                rate = batch_rates[key]
                if rate is not None:
                    conversion_rates[currency] = rate
            meta = self._apply_fee_policy(raw, conversion_rates=conversion_rates)
            source = str(meta.get("fee_source") or "")
            quality = str(meta.get("fee_quality") or "")
            if source in stats:
                stats[source] += 1
            if quality == FEE_QUALITY_SANITY_REPLACED:
                stats[FEE_QUALITY_SANITY_REPLACED] += 1
            if (
                source in {FEE_SOURCE_ESTIMATED_RATE, FEE_SOURCE_FALLBACK_PCT}
                or quality == FEE_QUALITY_SANITY_REPLACED
            ):
                event_id = str(raw.get("id") or "")
                source_ids = _extract_source_ids(raw.get("raw"), event_id)
                warning_key = (
                    "|".join(source_ids)
                    or event_id
                    or f"{raw.get('symbol')}:{raw.get('timestamp')}"
                )
                if warning_key in self._fee_warning_reported_ids:
                    continue
                self._fee_warning_reported_ids.add(warning_key)
                symbol_counts[str(raw.get("symbol") or "")] += 1
                reason = str(meta.get("fee_fallback_reason") or FEE_FALLBACK_REASON_NONE)
                if source == FEE_SOURCE_ESTIMATED_RATE and reason == FEE_FALLBACK_REASON_NONE:
                    reason = FEE_SOURCE_ESTIMATED_RATE
                reason_counts[reason] += 1
                if len(examples) < 5:
                    display_id = event_id or warning_key
                    detail = (
                        f"id={display_id}:symbol={raw.get('symbol')}:source={source}:"
                        f"quality={quality}:reason={reason}:"
                        f"notional={float(meta.get('fee_notional') or 0.0):.8f}:"
                        f"ratio={float(meta.get('fee_ratio') or 0.0):.8f}"
                    )
                    if "fee_original_paid" in meta:
                        detail += (
                            f":orig_source={meta.get('fee_original_source')}"
                            f":orig_ratio={float(meta.get('fee_original_ratio') or 0.0):.8f}"
                            f":orig_paid={float(meta.get('fee_original_paid') or 0.0):.8f}"
                        )
                    examples.append(detail)
        new_degraded = sum(symbol_counts.values())
        top_symbols = ",".join(
            f"{symbol}:{count}"
            for symbol, count in sorted(
                symbol_counts.items(), key=lambda item: (-item[1], item[0])
            )[:5]
            if symbol
        )
        top_reasons = ",".join(
            f"{reason}:{count}"
            for reason, count in sorted(
                reason_counts.items(), key=lambda item: (-item[1], item[0])
            )[:5]
            if reason
        )
        if new_degraded:
            logger.warning(
                "[fills] fee policy used non-exact fee accounting | exchange=%s user=%s "
                "fallback_fee_fraction=%.8f max_abs_fee_fraction=%.8f estimated=%d fallback=%d "
                "sanity_replaced=%d new_degraded=%d symbols=%s reasons=%s examples=%s",
                self.exchange,
                self.user,
                self.fallback_fee_fraction,
                self.max_abs_fee_fraction,
                stats[FEE_SOURCE_ESTIMATED_RATE],
                stats[FEE_SOURCE_FALLBACK_PCT],
                stats[FEE_QUALITY_SANITY_REPLACED],
                new_degraded,
                top_symbols or "-",
                top_reasons or "-",
                ",".join(examples),
            )
        degraded = (
            stats[FEE_SOURCE_ESTIMATED_RATE]
            + stats[FEE_SOURCE_FALLBACK_PCT]
            + stats[FEE_QUALITY_SANITY_REPLACED]
        )
        if degraded and not new_degraded:
            logger.debug(
                "[fills] fee policy non-exact accounting already reported | exchange=%s user=%s "
                "estimated=%d fallback=%d sanity_replaced=%d",
                self.exchange,
                self.user,
                stats[FEE_SOURCE_ESTIMATED_RATE],
                stats[FEE_SOURCE_FALLBACK_PCT],
                stats[FEE_QUALITY_SANITY_REPLACED],
            )

    def _load_fill_tape(
        self, *, allow_legacy_contract: bool
    ) -> tuple[list[FillEvent], int]:
        cached = self.cache.load(allow_legacy_contract=allow_legacy_contract)
        events = sorted(
            (ev for ev in cached if _stored_fill_raw(ev) is not None),
            key=lambda ev: ev.timestamp,
        )
        return events, len(cached) - len(events)

    def _replay_fill_payload(
        self,
        payload: list[dict[str, object]],
        previous: dict[str, FillEvent],
        *,
        flat_replay_start_ms: int,
        pnl_observations: Sequence[PnlObservation] = (),
        stable_prefix: Sequence[FillEvent] = (),
    ) -> tuple[list[FillEvent], set[str], bool]:
        # A proven prefix has already resolved its fees under this policy.
        # Still replay positions over every row, including raw overrides and
        # timestamp cohorts. Never seed the suffix from a rounded annotation.
        prefix_size = len(stable_prefix)
        before = [_replay_row_bytes(row) for row in payload[:prefix_size]]
        fee_rows = payload[prefix_size:] if prefix_size else payload
        for raw in fee_rows:
            self._apply_fee_policy(raw)
        ensure_qty_signage(payload)
        order_same_timestamp_fills(payload)
        compute_psize_pprice(payload)
        apply_exchange_raw_position_overrides(
            payload, hyperliquid_flat_replay_start_ms=flat_replay_start_ms
        )

        days = set()
        if any(_payload_pnl_status(row) == "pending" for row in payload):
            days = self._synthesize_missing_pnls(payload)
        days.update(self._reconcile_pnl_observations(payload, pnl_observations))
        if prefix_size and any(
            original is None or original != _replay_row_bytes(payload[index])
            for index, original in enumerate(before)
        ):
            # A change in order, accounting or nested evidence invalidates
            # prefix reuse. Keep the replayed values and rebuild every row.
            for row in payload[:prefix_size]:
                self._apply_fee_policy(row)
            prefix_size = 0
        remaining = payload[prefix_size:] if prefix_size else payload
        events = [FillEvent.from_dict(row, previous=previous.get(row["id"])) for row in remaining]
        if prefix_size:
            events = [*stable_prefix, *events]
        return events, days, bool(prefix_size)

    def _normalize_loaded_fill_tape(
        self, events: list[FillEvent], *, flat_replay_start_ms: int
    ) -> tuple[list[FillEvent], set[str]]:
        # These events are local to the load. Readers only see the last published tape.
        by_id = {ev.id: ev for ev in events}
        payload = [ev._to_dict(for_replay=True) for ev in events]
        exchange = self.exchange.lower()
        if exchange == "hyperliquid":
            payload = _expand_hyperliquid_coalesced_events(payload)
        elif exchange == "bybit":
            payload = BybitFetcher.expand_cached_executions(payload)
        elif exchange == "bitget":
            _restore_cached_bitget_fill_sides(payload)
        elif exchange == "okx":
            _restore_cached_okx_net_position_sides(payload)
        replayed, days, _ = self._replay_fill_payload(
            payload, by_id, flat_replay_start_ms=flat_replay_start_ms
        )
        return replayed, days

    async def ensure_loaded(self, *, allow_legacy_contract: bool = False) -> None:
        if self._loaded:
            return
        async with self._lock:
            if self._loaded:
                return
            events, dropped = await _run_fill_worker(
                self._load_fill_tape, allow_legacy_contract=allow_legacy_contract
            )

            # Doctor mode loads legacy caches read-only first so backup/repair can
            # operate on the original files.
            if events and not allow_legacy_contract:
                normalized_days = {_day_key(ev.timestamp) for ev in events}
                if self.exchange.lower() == "kucoin":
                    for index, ev in enumerate(events):
                        for item in _read_fill_raw(ev):
                            if item.get("source") != "fetch_my_trades":
                                continue
                            trade = item.get("data") or {}
                            side, _ = KucoinFetcher._explicit_position_side(trade, ev.side)
                            if side in {"long", "short"} and side != ev.position_side:
                                close = (ev.side, side) in {("buy", "short"), ("sell", "long")}
                                events[index] = replace(
                                    ev,
                                    raw=_stored_fill_raw(ev),
                                    provenance=_stored_fill_provenance(ev),
                                    position_side=side,
                                    pnl=0.0,
                                    pnl_status="pending" if close else "complete",
                                    pnl_source=PNL_SOURCE_PENDING if close else PNL_SOURCE_AUTHORITATIVE,
                                )
                    events = self._run_kucoin_doctor({}, events, auto_repair=True)
                events, synthesized_days = await _run_fill_worker(
                    self._normalize_loaded_fill_tape,
                    events,
                    flat_replay_start_ms=(
                        self._hyperliquid_flat_replay_start_ms() if not dropped else 0
                    ),
                )
                if normalized_days:
                    await self._save_refresh_days(self._events_for_days(events, normalized_days))
                if self.exchange.lower() == "hyperliquid" and not events:
                    # A spot-only legacy day was removed without making a
                    # remote observation or moving the refresh checkpoint.
                    metadata = self.cache.load_metadata()
                    metadata["oldest_event_ts"] = metadata["newest_event_ts"] = 0
                    self.cache.save_metadata(metadata)
                elif synthesized_days or normalized_days:
                    self.cache.update_metadata_from_events(
                        events, mark_refreshed=False
                    )

            self._events = events
            logger.debug(
                "[fills] ensure_loaded: %d cached events (dropped %d without raw)",
                len(self._events),
                dropped,
            )
            self._loaded = True

    def _synthesize_missing_pnls(self, payload: List[Dict[str, object]]) -> set[str]:
        if not payload:
            return set()

        grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
        for ev in payload:
            key = (
                str(ev.get("symbol") or ""),
                _fill_position_side(ev),
            )
            grouped[key].append(ev)

        synthesized: List[Dict[str, object]] = []
        days_touched: set[str] = set()

        for key, evs in grouped.items():
            evs.sort(key=lambda ev: ev.get("timestamp", 0))
            psize = 0.0
            pprice = 0.0
            basis_complete = True

            for ev in evs:
                signed_qty = _payload_signed_effective_qty(ev)
                price = float(ev.get("price") or 0.0)
                add_amt, reduce_amt = _compute_add_reduce(key[1], signed_qty)
                status = _payload_pnl_status(ev)

                if status == "pending":
                    reason = ""
                    source = PNL_SOURCE_SYNTHETIC_EXACT
                    synthetic_pnl = float(ev.get("pnl") or 0.0)

                    if reduce_amt > 0.0 and price > 0.0 and psize > 0.0 and pprice > 0.0:
                        closing_qty = min(reduce_amt, psize)
                        if key[1] == "short":
                            gross = (pprice - price) * closing_qty
                        else:
                            gross = (price - pprice) * closing_qty
                        synthetic_pnl = gross
                        if not basis_complete:
                            source = PNL_SOURCE_SYNTHETIC_DEGRADED
                            reason = "prior_position_basis_incomplete"
                        elif reduce_amt > psize + 1e-12:
                            source = PNL_SOURCE_SYNTHETIC_DEGRADED
                            reason = "close_exceeds_known_position"
                    elif reduce_amt > 0.0:
                        source = PNL_SOURCE_SYNTHETIC_DEGRADED
                        reason = "incomplete_position_basis"
                        basis_complete = False
                    else:
                        source = PNL_SOURCE_SYNTHETIC_DEGRADED
                        reason = "non_reducing_pending_pnl"

                    ev["pnl"] = float(synthetic_pnl)
                    ev["pnl_status"] = "complete"
                    ev["pnl_source"] = source
                    ev["pnl_synthetic_reason"] = reason
                    synthesized.append(ev)
                    try:
                        days_touched.add(_day_key(int(ev["timestamp"])))
                    except Exception:
                        pass

                if add_amt > 0.0 and price > 0.0:
                    if psize <= 0.0:
                        pprice = price
                        basis_complete = True
                    else:
                        pprice = ((psize * pprice) + (add_amt * price)) / (psize + add_amt)
                    psize += add_amt

                if reduce_amt > 0.0:
                    if psize <= 0.0:
                        basis_complete = False
                    elif reduce_amt > psize + 1e-12:
                        psize = 0.0
                        pprice = 0.0
                        basis_complete = False
                    else:
                        psize = max(0.0, psize - reduce_amt)
                        if psize <= 1e-12:
                            psize = 0.0
                            pprice = 0.0
                            basis_complete = True

        if synthesized:
            exact_count = sum(
                1 for ev in synthesized if ev.get("pnl_source") == PNL_SOURCE_SYNTHETIC_EXACT
            )
            degraded_count = len(synthesized) - exact_count
            examples = ", ".join(
                f"{str(ev.get('id'))[:12]}:{ev.get('symbol')}:{ev.get('position_side')}:"
                f"{ev.get('pnl_source')}:{ev.get('pnl_synthetic_reason') or 'basis_complete'}"
                for ev in synthesized[:5]
            )
            suffix = f", +{len(synthesized) - 5} more" if len(synthesized) > 5 else ""
            degraded_note = (
                "cache_may_start_mid_position_accurate_pprice_psize_not_computable"
                if degraded_count
                else "none"
            )
            logger.warning(
                "[fills] synthesized missing realized PnL from fill events | exchange=%s user=%s "
                "events=%d exact=%d degraded=%d action=continue_with_synthetic_pnl "
                "replacement=authoritative_pnl_will_overwrite_if_later_available "
                "degraded_note=%s examples=%s%s",
                self.exchange,
                self.user,
                len(synthesized),
                exact_count,
                degraded_count,
                degraded_note,
                examples,
                suffix,
            )

        return days_touched

    def _closed_position_lifecycles(
        self, payload: List[Dict[str, object]]
    ) -> List[Dict[str, object]]:
        grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
        for ev in payload:
            key = (
                str(ev.get("symbol") or ""),
                _fill_position_side(ev),
            )
            grouped[key].append(ev)

        lifecycles: List[Dict[str, object]] = []
        for (symbol, pos_side), evs in grouped.items():
            current: Optional[Dict[str, object]] = None
            for ev in sorted(evs, key=lambda item: item.get("timestamp", 0)):
                signed_qty = _payload_signed_effective_qty(ev)
                add_amt, reduce_amt = _compute_add_reduce(pos_side, signed_qty)
                if current is None:
                    if add_amt <= 0.0:
                        continue
                    current = {
                        "symbol": symbol,
                        "position_side": pos_side,
                        "start_ts": int(ev.get("timestamp") or 0),
                        "end_ts": 0,
                        "events": [],
                        "close_fills": [],
                        "close_size": 0.0,
                    }
                current["events"].append(ev)
                if reduce_amt > 0.0:
                    current["close_fills"].append(ev)
                    current["close_size"] = float(current["close_size"]) + reduce_amt
                try:
                    psize = abs(float(ev.get("psize") or 0.0))
                except (TypeError, ValueError):
                    psize = 0.0
                if psize <= 1e-12 and current["close_fills"]:
                    current["end_ts"] = int(ev.get("timestamp") or 0)
                    lifecycles.append(current)
                    current = None
        return lifecycles

    @staticmethod
    def _observation_matches_lifecycle(
        observation: PnlObservation,
        lifecycle: Dict[str, object],
    ) -> bool:
        if observation.close_time is None:
            return False
        if abs(int(lifecycle["end_ts"]) - int(observation.close_time)) > 5_000:
            return False
        if observation.open_time is not None:
            if abs(int(lifecycle["start_ts"]) - int(observation.open_time)) > 5_000:
                return False
        if observation.close_size is not None and observation.close_size > 0.0:
            lifecycle_close_size = float(lifecycle.get("close_size") or 0.0)
            if abs(lifecycle_close_size - observation.close_size) > max(
                1e-12, abs(observation.close_size) * 1e-9
            ):
                return False
        return True

    def _apply_cycle_observation(
        self,
        lifecycle: Dict[str, object],
        observation: PnlObservation,
    ) -> Tuple[set[str], float, int, bool]:
        close_fills = list(lifecycle["close_fills"])
        lifecycle_events = list(lifecycle.get("events") or [])
        lifecycle_fee_paid = sum(signed_fee_paid_from_payload(ev) for ev in lifecycle_events)
        gross_target = float(observation.realized_pnl) - lifecycle_fee_paid
        synthetic_total = sum(float(ev.get("pnl") or 0.0) for ev in close_fills)
        delta = gross_target - synthetic_total
        pnl_changed = not math.isclose(
            delta,
            0.0,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        weights = []
        for close in close_fills:
            signed_qty = _payload_signed_effective_qty(close)
            _add_amt, reduce_amt = _compute_add_reduce(
                str(lifecycle["position_side"]),
                signed_qty,
            )
            weights.append(max(reduce_amt, 0.0))
        total_weight = sum(weights)
        if total_weight <= 0.0:
            weights = [1.0 for _ in close_fills]
            total_weight = float(len(close_fills))
        for close, weight in zip(close_fills, weights):
            if pnl_changed:
                close["pnl"] = float(close.get("pnl") or 0.0) + delta * (
                    weight / total_weight
                )
        days_touched: set[str] = set()
        metadata_changed = False
        for close in close_fills:
            close_metadata_changed = bool(
                close.get("pnl_status") != "complete"
                or close.get("pnl_source")
                != PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED
                or close.get("pnl_synthetic_reason")
            )
            if close_metadata_changed:
                metadata_changed = True
            close["pnl_status"] = "complete"
            close["pnl_source"] = PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED
            close["pnl_synthetic_reason"] = ""
            if pnl_changed or close_metadata_changed:
                try:
                    days_touched.add(_day_key(int(close["timestamp"])))
                except (KeyError, TypeError, ValueError, OverflowError):
                    pass
        changed = pnl_changed or metadata_changed
        return days_touched, delta if pnl_changed else 0.0, len(close_fills), changed

    def _reconcile_pnl_observations(
        self,
        payload: List[Dict[str, object]],
        observations: Sequence[PnlObservation],
    ) -> set[str]:
        cycle_observations = [
            obs for obs in observations if obs.scope == "position_cycle" and obs.symbol
        ]
        if not payload or not cycle_observations:
            return set()

        lifecycles = self._closed_position_lifecycles(payload)
        lifecycles_by_key: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
        for lifecycle in lifecycles:
            lifecycles_by_key[
                (str(lifecycle["symbol"]), str(lifecycle["position_side"]))
            ].append(lifecycle)

        days_touched: set[str] = set()
        used_lifecycle_ids: set[int] = set()
        matched_observation_ids: set[int] = set()
        reconciled_cycles = 0
        reconciled_fills = 0
        total_delta = 0.0
        examples: List[str] = []

        def unused_lifecycles(obs: PnlObservation) -> List[Dict[str, object]]:
            return [
                lifecycle
                for lifecycle in lifecycles_by_key.get((obs.symbol, obs.position_side), [])
                if id(lifecycle) not in used_lifecycle_ids
            ]

        for obs in cycle_observations:
            if obs.close_time is None:
                continue
            candidates = [
                lifecycle
                for lifecycle in unused_lifecycles(obs)
                if self._observation_matches_lifecycle(obs, lifecycle)
            ]
            if len(candidates) != 1:
                continue
            lifecycle = candidates[0]
            touched, delta, fill_count, changed = self._apply_cycle_observation(
                lifecycle, obs
            )
            used_lifecycle_ids.add(id(lifecycle))
            matched_observation_ids.add(id(obs))
            if not changed:
                continue
            days_touched.update(touched)
            reconciled_cycles += 1
            reconciled_fills += fill_count
            total_delta += delta
            if len(examples) < 5:
                examples.append(
                    f"{obs.source_id[:12] or '-'}:{obs.symbol}:{obs.position_side}:"
                    f"fills={fill_count} delta={delta:.8f}"
                )

        if reconciled_cycles:
            suffix = f", +{reconciled_cycles - 5} more" if reconciled_cycles > 5 else ""
            logger.warning(
                "[fills] reconciled aggregate realized PnL to fill lifecycle | "
                "exchange=%s user=%s cycles=%d fills=%d total_delta=%.8f "
                "source=%s examples=%s%s",
                self.exchange,
                self.user,
                reconciled_cycles,
                reconciled_fills,
                total_delta,
                PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED,
                ", ".join(examples),
                suffix,
            )

        unresolved = [
            obs for obs in cycle_observations if id(obs) not in matched_observation_ids
        ]
        if unresolved:
            preview = ", ".join(
                f"{obs.source_id[:12] or '-'}:{obs.symbol}:{obs.position_side}:"
                f"close_time={_format_ms(obs.close_time)}"
                for obs in unresolved[:5]
            )
            suffix = f", +{len(unresolved) - 5} more" if len(unresolved) > 5 else ""
            logger.warning(
                "[fills] deferred aggregate realized PnL observation matching | "
                "exchange=%s user=%s observations=%d reason=ambiguous_or_incomplete_lifecycle "
                "action=continue_with_synthetic_pnl examples=%s%s",
                self.exchange,
                self.user,
                len(unresolved),
                preview,
                suffix,
            )

        return days_touched

    @staticmethod
    def _bybit_event_trade_rows(event: FillEvent) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        for item in _normalize_raw_field(_read_fill_raw(event)):
            if not isinstance(item, dict):
                continue
            if item.get("source") != "fetch_my_trades":
                continue
            data = item.get("data")
            if isinstance(data, dict):
                rows.append(data)
        return rows

    @staticmethod
    def _bybit_event_non_trade_raw(event: FillEvent) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        for item in _normalize_raw_field(_read_fill_raw(event)):
            if not isinstance(item, dict):
                continue
            if item.get("source") == "fetch_my_trades":
                continue
            rows.append(item)
        return rows

    @staticmethod
    def _bybit_group_stats(events: Sequence[FillEvent]) -> Dict[str, object]:
        unique_rows: Dict[Tuple[object, ...], Dict[str, object]] = {}
        fallback_idx = 0
        duplicate_rows = 0
        for ev in events:
            for row in FillEventsManager._bybit_event_trade_rows(ev):
                key = _bybit_trade_dedupe_key(row)
                if key is None:
                    key = ("__fallback__", fallback_idx)
                    fallback_idx += 1
                if key in unique_rows:
                    duplicate_rows += 1
                    continue
                unique_rows[key] = row

        unique_qty_abs = sum(_bybit_trade_qty_abs(row) for row in unique_rows.values())
        side = str(events[0].side).lower() if events else "buy"
        unique_qty_signed = -unique_qty_abs if side == "sell" else unique_qty_abs
        group_qty = sum(float(ev.qty) for ev in events)
        return {
            "duplicate_rows": duplicate_rows,
            "group_size": len(events),
            "group_qty": group_qty,
            "unique_qty_signed": unique_qty_signed,
            "unique_row_count": len(unique_rows),
        }

    @staticmethod
    def _scan_bybit_qty_inflation(events: Sequence[FillEvent]) -> List[Dict[str, object]]:
        anomalies: List[Dict[str, object]] = []
        tolerance = 1e-9

        grouped: Dict[Tuple[int, str, str, str, str], List[FillEvent]] = defaultdict(list)
        for ev in events:
            grouped[_bybit_event_group_key(ev)].append(ev)

        for key, group in grouped.items():
            stats = FillEventsManager._bybit_group_stats(group)
            group_size = int(stats["group_size"])
            duplicate_rows = int(stats["duplicate_rows"])
            group_qty = float(stats["group_qty"])
            unique_qty_signed = float(stats["unique_qty_signed"])
            if group_size <= 1 and duplicate_rows <= 0:
                continue
            if abs(group_qty - unique_qty_signed) <= tolerance and group_size == 1:
                continue
            anomalies.append(
                {
                    "key": key,
                    "event_ids": [ev.id for ev in group],
                    "group_size": group_size,
                    "duplicate_rows": duplicate_rows,
                    "group_qty": group_qty,
                    "expected_qty": unique_qty_signed,
                    "unique_trade_rows": int(stats["unique_row_count"]),
                }
            )
        return anomalies

    @staticmethod
    def _normalize_fee_dict(fee: Optional[Dict[str, object]]) -> Optional[Dict[str, object]]:
        if not isinstance(fee, dict):
            return None
        out: Dict[str, object] = {}
        currency = fee.get("currency") or fee.get("code")
        if currency:
            out["currency"] = str(currency)
        raw_cost = fee.get("cost")
        try:
            cost = float(raw_cost)
        except (TypeError, ValueError, OverflowError):
            cost = None
        out["cost"] = (
            cost
            if cost is not None and math.isfinite(cost) and not isinstance(raw_cost, bool)
            else None
        )
        if fee.get("rate") is not None:
            try:
                out["rate"] = float(fee.get("rate"))
            except Exception:
                pass
        return out

    @staticmethod
    def _extract_bybit_fee_from_trade_row(row: Dict[str, object]) -> Optional[Dict[str, object]]:
        fee = FillEventsManager._normalize_fee_dict(row.get("fee"))
        if fee is not None:
            return fee
        info = row.get("info")
        info = info if isinstance(info, dict) else {}
        fee_cost_raw = info.get("execFee")
        fee_ccy = info.get("feeCurrency")
        if fee_cost_raw is None:
            return None
        try:
            fee_cost = float(fee_cost_raw)
        except Exception:
            return None
        out: Dict[str, object] = {"cost": fee_cost}
        if fee_ccy:
            out["currency"] = str(fee_ccy)
        fee_rate_raw = info.get("feeRate")
        if fee_rate_raw is not None:
            try:
                out["rate"] = float(fee_rate_raw)
            except Exception:
                pass
        return out

    @staticmethod
    def _dedupe_raw_payloads(items: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
        deduped: List[Dict[str, object]] = []
        seen: set[str] = set()
        for item in items:
            try:
                marker = json.dumps(item, sort_keys=True, separators=(",", ":"))
            except Exception:
                marker = str(item)
            if marker in seen:
                continue
            seen.add(marker)
            deduped.append(item)
        return deduped

    @staticmethod
    def _build_consolidated_bybit_event(group: Sequence[FillEvent]) -> FillEvent:
        # Pick best baseline event (prefer internally deduped, then largest unique coverage).
        best_event = group[0]
        best_rank: Tuple[int, int, float] = (-1, -1, float("-inf"))
        mt_unique_by_key: Dict[Tuple[object, ...], Dict[str, object]] = {}
        non_mt_rows: List[Dict[str, object]] = []
        fallback_idx = 0

        for ev in group:
            mt_rows = FillEventsManager._bybit_event_trade_rows(ev)
            keys_seen: set[Tuple[object, ...]] = set()
            duplicates = 0
            unique_count = 0
            signed_qty_sum = 0.0
            for row in mt_rows:
                key = _bybit_trade_dedupe_key(row)
                if key is None:
                    key = ("__fallback__", fallback_idx)
                    fallback_idx += 1
                if key in keys_seen:
                    duplicates += 1
                    continue
                keys_seen.add(key)
                unique_count += 1
                signed_qty_sum += _bybit_trade_qty_signed(row)
                if key not in mt_unique_by_key:
                    mt_unique_by_key[key] = row
            qty_delta = -abs(float(ev.qty) - signed_qty_sum)
            rank = (1 if duplicates == 0 else 0, unique_count, qty_delta)
            if rank > best_rank:
                best_rank = rank
                best_event = ev
            non_mt_rows.extend(FillEventsManager._bybit_event_non_trade_raw(ev))

        mt_rows_unique = list(mt_unique_by_key.values())
        side = str(best_event.side).lower()
        qty_abs_sum = sum(_bybit_trade_qty_abs(row) for row in mt_rows_unique)
        qty_signed_sum = -qty_abs_sum if side == "sell" else qty_abs_sum

        price_num = 0.0
        for row in mt_rows_unique:
            info = row.get("info")
            info = info if isinstance(info, dict) else {}
            price = float(row.get("price") or info.get("execPrice") or 0.0)
            price_num += price * _bybit_trade_qty_abs(row)
        price = float(best_event.price)
        if qty_abs_sum > 0.0:
            price = price_num / qty_abs_sum

        fees_merged = None
        for row in mt_rows_unique:
            fee = FillEventsManager._extract_bybit_fee_from_trade_row(row)
            fees_merged = _merge_fee_lists(fees_merged, fee)
        fees_out: Optional[Sequence]
        if isinstance(fees_merged, list) and len(fees_merged) == 1:
            fees_out = fees_merged[0]
        else:
            fees_out = fees_merged

        source_ids: set[str] = set(best_event.source_ids or [])
        for row in mt_rows_unique:
            info = row.get("info")
            info = info if isinstance(info, dict) else {}
            trade_id = row.get("id") or info.get("execId")
            if trade_id:
                source_ids.add(str(trade_id))
        source_ids_sorted = sorted(source_ids)
        event_id = "+".join(source_ids_sorted) if source_ids_sorted else best_event.id

        # Recompute close PnL when possible from positions_history + unique fills.
        pnl: Optional[float] = None
        positions_items = [
            row
            for row in non_mt_rows
            if isinstance(row, dict) and str(row.get("source")) == "positions_history"
        ]
        for pos_item in positions_items:
            data = pos_item.get("data")
            if not isinstance(data, dict):
                continue
            info = data.get("info")
            info = info if isinstance(info, dict) else {}
            avg_entry = float(info.get("avgEntryPrice") or data.get("entryPrice") or 0.0)
            total_closed = float(info.get("closedSize") or data.get("contracts") or 0.0)
            if avg_entry <= 0.0 or total_closed <= 0.0:
                continue
            recomputed = 0.0
            used = False
            for row in mt_rows_unique:
                info_row = row.get("info")
                info_row = info_row if isinstance(info_row, dict) else {}
                closed_size = float(info_row.get("closedSize") or info_row.get("closeSize") or 0.0)
                if closed_size <= 0.0:
                    continue
                exit_price = float(row.get("price") or info_row.get("execPrice") or 0.0)
                if exit_price <= 0.0:
                    continue
                c_mult = float(best_event.c_mult or 1.0)
                if str(best_event.position_side).lower() == "long":
                    gross = (exit_price - avg_entry) * closed_size * c_mult
                else:
                    gross = (avg_entry - exit_price) * closed_size * c_mult
                recomputed += gross
                used = True
            if used:
                pnl = recomputed
                break
        if pnl is None:
            if abs(float(best_event.qty)) > 1e-12:
                pnl = float(best_event.pnl) * (qty_signed_sum / float(best_event.qty))
            else:
                pnl = float(best_event.pnl)
        pnl_status = (
            "pending"
            if any(fill_event_pnl_pending(ev) for ev in group)
            and not any(
                isinstance(row, dict) and str(row.get("source")) == "positions_history"
                for row in non_mt_rows
            )
            else "complete"
        )

        raw_payload = [
            {"source": "fetch_my_trades", "data": dict(row)} for row in mt_rows_unique
        ] + FillEventsManager._dedupe_raw_payloads(non_mt_rows)

        return FillEvent(
            id=event_id,
            source_ids=source_ids_sorted,
            timestamp=int(best_event.timestamp),
            datetime=str(best_event.datetime),
            symbol=str(best_event.symbol),
            side=str(best_event.side).lower(),
            qty=float(qty_signed_sum),
            price=float(price),
            pnl=float(pnl),
            fee_paid=signed_fee_paid_from_fees(fees_out),
            pnl_status=pnl_status,
            fees=fees_out,
            pb_order_type=str(best_event.pb_order_type),
            position_side=str(best_event.position_side).lower(),
            client_order_id=str(best_event.client_order_id),
            order_id=fill_order_id({"raw": raw_payload}) or "",
            psize=float(best_event.psize),
            pprice=float(best_event.pprice),
            c_mult=float(best_event.c_mult),
            raw=_compact_fill_raw(raw_payload, fees_out),
            provenance=_stored_fill_provenance(best_event),
        )

    async def run_doctor(self, *, auto_repair: bool = False) -> Dict[str, object]:
        """Detect and optionally auto-repair known fill-event cache anomalies."""
        exchange = self.exchange.lower()
        await self.ensure_loaded(allow_legacy_contract=True)
        report: Dict[str, object] = {
            "exchange": self.exchange,
            "user": self.user,
            "events_scanned": len(self._events),
            "anomaly_events": 0,
            "anomaly_examples": [],
            "auto_repair": bool(auto_repair),
            "repaired": False,
        }
        metadata_legacy = not self.cache._metadata_has_current_pnl_contract() and bool(
            self.cache._data_files()
        )
        record_legacy = any(
            ev.pnl_contract != PNL_CONTRACT_CURRENT for ev in self._events
        )
        legacy_contract = metadata_legacy or record_legacy
        report["legacy_contract"] = legacy_contract
        if metadata_legacy and not record_legacy and auto_repair:
            self.cache.update_metadata_from_events(
                self._events, mark_refreshed=False
            )
            self._loaded = False
            self._events = []
            try:
                await self.ensure_loaded()
            except FillEventCacheContractError as exc:
                self._loaded = False
                self._events = []
                report.update(
                    {
                        "action": "rebuild_cache",
                        "message": (
                            "fill cache metadata was repaired, but current-contract "
                            "normalization failed; quarantine and rebuild the cache"
                        ),
                        "normalization_error_type": bounded_exception_type(exc),
                        "anomaly_events_after": max(1, len(self.cache._data_files())),
                    }
                )
                logger.warning(
                    "[fills-doctor] metadata repair exposed a cache normalization "
                    "failure; rebuild required | exchange=%s user=%s error_type=%s",
                    self.exchange,
                    self.user,
                    report["normalization_error_type"],
                )
                return report
            report["repaired"] = True
            report["anomaly_events_after"] = 0
            report["anomaly_examples_after"] = []
            logger.info("[fills-doctor] repaired fill cache metadata contract")
            return report
        if exchange not in {"bybit", "kucoin"} and legacy_contract:
            legacy_events = [
                ev for ev in self._events if ev.pnl_contract != PNL_CONTRACT_CURRENT
            ]
            anomaly_events = len(legacy_events)
            if metadata_legacy:
                anomaly_events = max(anomaly_events, len(self.cache._data_files()))
            examples = [ev.id for ev in legacy_events[:5]]
            if not examples and metadata_legacy:
                examples = [path.name for path in self.cache._data_files()[:5]]
            report.update(
                {
                    "anomaly_events": anomaly_events,
                    "anomaly_examples": examples,
                    "unsupported_legacy_contract": True,
                    "action": "rebuild_cache",
                    "message": (
                        "fill-event cache uses a legacy or missing pnl_contract; "
                        "startup auto-migration will quarantine and rebuild unsupported legacy "
                        "caches from exchange fills; run fill-events-doctor for manual inspection"
                    ),
                }
            )
            if auto_repair:
                quarantine = self.cache.quarantine_legacy_record_files(
                    reason="legacy_pnl_contract"
                )
                moved_files = list(quarantine.get("moved_files") or [])
                if moved_files:
                    self._loaded = False
                    self._events = []
                    await self.ensure_loaded()
                    report.update(
                        {
                            "repaired": True,
                            "unsupported_legacy_contract": False,
                            "action": "quarantine_legacy_files",
                            "backup_path": quarantine.get("backup_path"),
                            "legacy_files_quarantined": len(moved_files),
                            "legacy_file_examples": moved_files[:5],
                            "anomaly_events_after": 0,
                            "anomaly_examples_after": [],
                            "message": (
                                "legacy fill-event cache files were quarantined; current "
                                "contract files were preserved and startup can rebuild the "
                                "configured lookback from exchange fills"
                            ),
                        }
                    )
                    logger.warning(
                        "[fills-doctor] quarantined %d legacy fill cache file(s) | backup=%s examples=%s",
                        len(moved_files),
                        quarantine.get("backup_path"),
                        ",".join(moved_files[:5]),
                    )
                    return report
                report["anomaly_events_after"] = anomaly_events
                report["anomaly_examples_after"] = examples
            logger.warning("[fills-doctor] %s", report["message"])
            return report
        if exchange == "kucoin":
            self._events = self._run_kucoin_doctor(report, self._events, auto_repair=auto_repair)
            return report
        if exchange != "bybit":
            return report

        anomalies = self._scan_bybit_qty_inflation(self._events)
        report["anomaly_events"] = len(anomalies)
        report["anomaly_examples"] = anomalies[:5]
        if not anomalies or not auto_repair:
            if legacy_contract and auto_repair and not record_legacy:
                self.cache.update_metadata_from_events(
                    self._events, mark_refreshed=False
                )
                report["repaired"] = True
                report["anomaly_events_after"] = 0
                report["anomaly_examples_after"] = []
                logger.info("[fills-doctor] repaired Bybit fill cache metadata contract")
                return report
            if legacy_contract and not anomalies:
                logger.warning(
                    "[fills-doctor] Bybit cache uses a legacy pnl_contract but has no "
                    "known auto-repairable duplicate-fill anomaly; rebuild the cache"
                )
            return report

        grouped: Dict[Tuple[int, str, str, str, str], List[FillEvent]] = defaultdict(list)
        for ev in self._events:
            grouped[_bybit_event_group_key(ev)].append(ev)

        if legacy_contract:
            unrepairable = []
            for key, group in grouped.items():
                if not any(ev.pnl_contract != PNL_CONTRACT_CURRENT for ev in group):
                    continue
                stats = self._bybit_group_stats(group)
                has_duplicate_rows = int(stats["duplicate_rows"]) > 0
                has_positions_history = any(
                    isinstance(row, dict) and str(row.get("source")) == "positions_history"
                    for ev in group
                    for row in _normalize_raw_field(_read_fill_raw(ev))
                )
                if not has_duplicate_rows or not has_positions_history:
                    unrepairable.extend(ev.id for ev in group)
            if unrepairable:
                report["legacy_unrepairable_events"] = len(unrepairable)
                report["legacy_unrepairable_examples"] = unrepairable[:5]
                logger.warning(
                    "[fills-doctor] Bybit legacy cache has rows whose gross-PnL contract "
                    "cannot be proven by auto-repair; rebuild the cache | examples=%s",
                    ",".join(unrepairable[:5]),
                )
                return report

        repaired_events: List[FillEvent] = []
        for key in sorted(grouped.keys()):
            group = grouped[key]
            if len(group) == 1:
                stats = self._bybit_group_stats(group)
                if int(stats["duplicate_rows"]) <= 0:
                    repaired_events.extend(group)
                    continue
            repaired_events.append(self._build_consolidated_bybit_event(group))

        repaired_events.sort(key=lambda ev: ev.timestamp)
        payload = [ev.to_dict() for ev in repaired_events]
        for ev in payload:
            ev["pnl_contract"] = PNL_CONTRACT_CURRENT
        ensure_qty_signage(payload)
        order_same_timestamp_fills(payload)
        compute_psize_pprice(payload)
        apply_exchange_raw_position_overrides(payload)
        self._events = [FillEvent.from_dict(ev) for ev in payload]
        self.cache.save(self._events)
        self.cache.update_metadata_from_events(
            self._events, mark_refreshed=False
        )

        remaining = self._scan_bybit_qty_inflation(self._events)
        report["anomaly_events_after"] = len(remaining)
        report["anomaly_examples_after"] = remaining[:5]
        report["repaired"] = len(remaining) == 0
        if remaining:
            logger.warning(
                "[fills-doctor] repair incomplete: %d anomalies remain (continuing)",
                len(remaining),
            )
        else:
            logger.info("[fills-doctor] repair complete; no remaining Bybit anomalies")
        return report

    def _backup_cache_for_repair(self) -> Optional[str]:
        files = self.cache._data_files()
        if not files and not self.cache.metadata_path.exists():
            return None
        stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = self.cache.root.with_name(f"{self.cache.root.name}.backup.{stamp}")
        counter = 1
        while backup_path.exists():
            backup_path = self.cache.root.with_name(
                f"{self.cache.root.name}.backup.{stamp}.{counter}"
            )
            counter += 1
        shutil.copytree(self.cache.root, backup_path)
        return str(backup_path)

    def quarantine_cache_for_rebuild(self, *, reason: str = "legacy_contract") -> Optional[str]:
        """Move the current cache aside and reset in-memory fill state."""
        quarantine_path = self.cache.quarantine_for_rebuild(reason=reason)
        self._events = []
        self._loaded = False
        return quarantine_path

    def _repair_kucoin_payload_contract(
        self, payload: List[Dict[str, object]]
    ) -> Tuple[List[Dict[str, object]], int]:
        grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
        for ev in payload:
            key = (
                str(ev.get("symbol") or ""),
                _fill_position_side(ev),
            )
            grouped[key].append(ev)

        degraded = 0
        for (_symbol, pos_side), evs in grouped.items():
            psize = 0.0
            pprice = 0.0
            basis_complete = True
            for ev in sorted(evs, key=lambda item: item.get("timestamp", 0)):
                self._apply_fee_policy(ev)
                ev["pnl_contract"] = PNL_CONTRACT_CURRENT
                signed_qty = _payload_signed_effective_qty(ev)
                price = float(ev.get("price") or 0.0)
                add_amt, reduce_amt = _compute_add_reduce(pos_side, signed_qty)

                if add_amt > 0.0:
                    ev["pnl"] = 0.0
                    ev["pnl_status"] = "complete"
                    ev["pnl_source"] = PNL_SOURCE_AUTHORITATIVE
                    ev["pnl_synthetic_reason"] = ""
                    if price > 0.0:
                        if psize <= 0.0:
                            pprice = price
                            basis_complete = True
                        else:
                            pprice = ((psize * pprice) + (add_amt * price)) / (psize + add_amt)
                        psize += add_amt
                    else:
                        basis_complete = False
                    continue

                if reduce_amt <= 0.0:
                    continue

                if basis_complete and price > 0.0 and psize > 0.0 and pprice > 0.0:
                    closing_qty = min(reduce_amt, psize)
                    if pos_side == "short":
                        ev["pnl"] = (pprice - price) * closing_qty
                    else:
                        ev["pnl"] = (price - pprice) * closing_qty
                    ev["pnl_status"] = "complete"
                    ev["pnl_source"] = PNL_SOURCE_SYNTHETIC_EXACT
                    ev["pnl_synthetic_reason"] = "legacy_contract_repaired_from_fill_basis"
                else:
                    degraded += 1
                    ev["pnl_status"] = "pending"
                    ev["pnl_source"] = PNL_SOURCE_SYNTHETIC_DEGRADED
                    ev["pnl_synthetic_reason"] = "legacy_repair_incomplete_position_basis"

                if psize <= 0.0:
                    basis_complete = False
                elif reduce_amt > psize + 1e-12:
                    psize = 0.0
                    pprice = 0.0
                    basis_complete = False
                else:
                    psize = max(0.0, psize - reduce_amt)
                    if psize <= 1e-12:
                        psize = 0.0
                        pprice = 0.0
                        basis_complete = True

        payload.sort(key=lambda ev: int(ev.get("timestamp") or 0))
        return payload, degraded

    def _run_kucoin_doctor(
        self, report: Dict[str, object], events: list[FillEvent], *, auto_repair: bool
    ) -> list[FillEvent]:
        legacy_events = [
            ev
            for ev in events
            if ev.to_dict().get("pnl_contract") != PNL_CONTRACT_CURRENT
        ]
        legacy_contract = not self.cache._metadata_has_current_pnl_contract() and bool(
            self.cache._data_files()
        )
        missing_fee_paid = [ev for ev in events if "fee_paid" not in ev.to_dict()]
        trade_pnl_events = [
            ev for ev in events if _kucoin_trade_pnl_needs_repair(ev.to_dict())
        ]
        contract_repair = bool(legacy_contract or legacy_events or missing_fee_paid)
        anomaly_count = (
            len(events)
            if legacy_contract
            else len({ev.id for ev in legacy_events + missing_fee_paid + trade_pnl_events})
        )
        report["legacy_contract"] = bool(legacy_contract or legacy_events)
        report["anomaly_events"] = anomaly_count
        if not anomaly_count:
            return events
        report["anomaly_examples"] = [
            {
                "id": ev.id,
                "symbol": ev.symbol,
                "timestamp": ev.timestamp,
                "reason": (
                    "legacy_or_missing_pnl_contract"
                    if contract_repair
                    else "trade_pnl_mislabeled_authoritative"
                ),
            }
            for ev in (events if contract_repair else trade_pnl_events)[:5]
        ]
        if not auto_repair:
            return events

        backup_path = self._backup_cache_for_repair()
        payload = [ev.to_dict() for ev in events]
        ensure_qty_signage(payload)
        order_same_timestamp_fills(payload)
        if contract_repair:
            repaired_payload, degraded_count = self._repair_kucoin_payload_contract(payload)
        else:
            for ev in payload:
                self._apply_fee_policy(ev)
                if _kucoin_trade_pnl_needs_repair(ev):
                    ev["pnl_status"] = "pending"
                    ev["pnl_source"] = PNL_SOURCE_PENDING
            self._synthesize_missing_pnls(payload)
            repaired_payload = payload
            degraded_count = sum(
                ev.get("pnl_source") == PNL_SOURCE_SYNTHETIC_DEGRADED
                for ev in repaired_payload
            )
        compute_psize_pprice(repaired_payload)
        events = [FillEvent.from_dict(ev) for ev in repaired_payload]
        self.cache.save(events)
        self.cache.update_metadata_from_events(
            events, mark_refreshed=False
        )
        report["backup_path"] = backup_path
        report["degraded_events_after"] = degraded_count
        report["anomaly_events_after"] = degraded_count
        report["repaired"] = degraded_count == 0
        if degraded_count:
            logger.warning(
                "[fills-doctor] KuCoin repair degraded %d close fill(s); cache backed up at %s",
                degraded_count,
                backup_path,
            )
        else:
            logger.info("[fills-doctor] KuCoin repair complete; cache backed up at %s", backup_path)
        return events

    async def _save_refresh_days(self, day_payload) -> int:
        """Drain staging even on repeated cancellation. Only this task can publish."""
        write = asyncio.create_task(asyncio.to_thread(self.cache._stage_day_writes, day_payload))
        try:
            staged = await asyncio.shield(write)
        except asyncio.CancelledError:
            while not write.done():
                try:
                    await asyncio.shield(write)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            # A failed staging worker already removed its temporary files.
            if not write.cancelled() and write.exception() is None:
                self.cache._discard_day_writes(write.result())
            raise
        self.cache._publish_day_writes(staged)
        return len(staged)

    def _replay_refresh_tape(
        self,
        updated_map: dict[str, FillEvent],
        pnl_observations: list[PnlObservation],
        *,
        replay_candidate: bool,
        append_count: int = 0,
        proof: _FillReplayProof | None,
        flat_replay_start_ms: int,
    ) -> tuple[list[FillEvent], set[str], _FillReplayProof | None, bool]:
        events = sorted(updated_map.values(), key=lambda ev: ev.timestamp)
        # Read policy only. The batch path owns fee conversion and warning state.
        fee_policy = (self.fallback_fee_fraction, self.max_abs_fee_fraction)
        if replay_candidate and proof is not None and proof.matches(
            events, fee_policy, flat_replay_start_ms
        ):
            return events, set(), proof, True
        if not events:
            return events, set(), None, False

        prefix = []
        prefix_hash = tail_digest = None
        if (
            0 < append_count < len(events)
            and not pnl_observations
            and proof is not None
            and proof.digest is not None
            and proof.fee_policy == fee_policy
            and proof.flat_replay_start_ms == flat_replay_start_ms
            and events[-append_count].timestamp > events[-append_count - 1].timestamp
            and not any(ev.pnl_pending for ev in events)
        ):
            # Compare the actual sorted prefix, including any in-place edits.
            # Continue this same hash after checking the new rows.
            prefix_hash = hashlib.sha256()
            history = events[:-append_count]
            if _extend_fill_digest(prefix_hash, history, count=len(history)) == proof.digest:
                prefix = history

        before_digest = before_replay = None
        if replay_candidate:
            before_digest = _fill_tape_digest(events, validate=True)
            if before_digest is None:
                before_replay = deepcopy(events)

        # Replay changes only the new accounting dictionaries; fees remains
        # shared read-only with concurrent readers of the published tape, while
        # raw and provenance are read without materializing either on the
        # published event.
        payload = [event._to_dict(for_replay=True) for event in events]
        if prefix:
            # The strict timestamp boundary keeps each new cohort entirely in
            # the suffix. Order a slice for proof only, hashing the original
            # events before replay can change fees, annotations or evidence.
            tail = payload[-append_count:]
            if append_count > 1:
                order_same_timestamp_fills(tail)
            tail_digest = _fill_tape_digest([updated_map[row["id"]] for row in tail])
            if tail_digest is None:
                prefix = []

        events, replay_days, prefix_reused = self._replay_fill_payload(
            payload,
            updated_map,
            flat_replay_start_ms=flat_replay_start_ms,
            pnl_observations=pnl_observations,
            stable_prefix=prefix,
        )
        # A policy change can repair a fee even on an empty fetch.
        hyperliquid = self.exchange.lower() == "hyperliquid"
        for event in events:
            previous = updated_map[event.id]
            if (
                event.fee_paid != previous.fee_paid
                or event.fee_quality != previous.fee_quality
                or event.fee_source != previous.fee_source
                or (hyperliquid and event is not previous and event != previous)
            ):
                replay_days.add(_day_key(event.timestamp))

        next_proof = None
        if prefix_reused:
            # An annotation can itself require a day write. Compare all
            # other fields in order, then hash the actual annotated rows.
            appended = events[len(prefix) :]
            unannotated = [
                replace(
                    ev, raw=_stored_fill_raw(ev), provenance=_stored_fill_provenance(ev),
                    psize=0.0, pprice=0.0,
                )
                for ev in appended
            ]
            if _fill_tape_digest(unannotated) == tail_digest:
                digest = _extend_fill_digest(prefix_hash, appended, count=len(events))
                if digest is not None:
                    next_proof = _FillReplayProof(fee_policy, flat_replay_start_ms, digest, None)
        elif not replay_days:
            if before_digest is not None and before_digest == _fill_tape_digest(events):
                next_proof = _FillReplayProof(fee_policy, flat_replay_start_ms, before_digest, None)
            elif before_replay is not None and _same_fill_tape(events, before_replay):
                next_proof = _FillReplayProof(fee_policy, flat_replay_start_ms, None, before_replay)
        return events, replay_days, next_proof, False

    async def refresh(
        self,
        *,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        mark_refreshed: bool = True,
        prove_lookback: bool = False,
        observed_at_ms: Optional[int] = None,
        degraded_pnl_aux_range: Optional[Tuple[int, int]] = None,
    ) -> FillRefreshWork:
        async with self._refresh_lock:
            return await self._refresh(
                start_ms=start_ms,
                end_ms=end_ms,
                mark_refreshed=mark_refreshed,
                prove_lookback=prove_lookback,
                observed_at_ms=observed_at_ms,
                degraded_pnl_aux_range=degraded_pnl_aux_range,
            )

    async def _refresh(
        self,
        *,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        mark_refreshed: bool = True,
        prove_lookback: bool = False,
        observed_at_ms: Optional[int] = None,
        degraded_pnl_aux_range: Optional[Tuple[int, int]] = None,
    ) -> FillRefreshWork:
        if prove_lookback and (
            start_ms is None or end_ms is not None or degraded_pnl_aux_range is not None
        ):
            raise ValueError("lookback proof requires a structural open-ended traversal with a start")
        await self.ensure_loaded()
        uta_observation = None
        uta_start = start_ms
        uta_prefix = None
        if self.bitget_uta_history:
            uta_observation = self.fetcher.observation_ms() if observed_at_ms is None else int(observed_at_ms)
            if end_ms is None:
                metadata = self.cache.load_metadata()
                covered = self.cache.get_covered_start_ms()
                through = _cache_metadata_timestamp(metadata, "covered_through_ms")
                floor = uta_observation - BITGET_UTA_RETENTION_MS
                # Bridge downtime even when recent executions or a separate request
                # have advanced the ordinary overlap checkpoint beyond the proof.
                if covered > 0 and self.get_coverage_status(start_ms=covered, end_ms=through)["ready"]:
                    uta_prefix = (covered, through)
                    if through >= floor - 1 and (start_ms is None or start_ms >= covered):
                        if start_ms is None or start_ms < floor:
                            uta_start = max(floor, through)
                        else:
                            uta_start = min(start_ms, max(floor, through + 1))
        proof, self._empty_refresh_proof = self._empty_refresh_proof, None
        logger.debug(
            "[fills] refresh: start=%s end=%s current_cache=%d",
            _format_ms(start_ms),
            _format_ms(end_ms),
            len(self._events),
        )
        detail_cache = {
            ev.id: (ev.client_order_id, ev.pb_order_type) for ev in self._events if ev.client_order_id
        }
        updated_map: Dict[str, FillEvent] = {ev.id: ev for ev in self._events}
        source_id_index: Dict[str, set[str]] = defaultdict(set)
        for ev in self._events:
            if ev.source_ids:
                for source_id in ev.source_ids:
                    source_id_index[str(source_id)].add(ev.id)
        added_ids: set[str] = set()
        explicit_annotations = False
        all_days_persisted: set[str] = set()
        duplicate_days: set[str] = set()
        received_rows = duplicate_rows = changed_overlap_rows = ignored_overlap_rows = 0
        day_replacements = 0

        def _drop_indexed_event(event_id: str) -> FillEvent | None:
            existing = updated_map.pop(event_id, None)
            if existing is None:
                return None
            for source_id in existing.source_ids or []:
                indexed = source_id_index.get(str(source_id))
                if indexed is not None:
                    indexed.discard(event_id)
                    if not indexed:
                        source_id_index.pop(str(source_id), None)
            return existing

        async def handle_batch(batch: List[Dict[str, object]]) -> None:
            nonlocal received_rows, duplicate_rows, changed_overlap_rows, ignored_overlap_rows
            nonlocal day_replacements, explicit_annotations
            received_rows += len(batch)
            ensure_qty_signage(batch)
            days_touched: set[str] = set()
            parsed_events: List[Tuple[Dict[str, object], FillEvent]] = []
            malformed_events: List[Tuple[Dict[str, object], ValueError]] = []
            for raw in batch:
                raw.setdefault("raw", [])
                try:
                    event = FillEvent.from_dict(raw)
                except FillEventDataError:
                    # The history owner handles known input defects as unavailable.
                    raise
                except ValueError as exc:
                    malformed_events.append((raw, exc))
                    continue
                parsed_events.append((raw, event))
            if malformed_events:
                preview = ", ".join(
                    "id="
                    f"{raw.get('id')!r} error_type={bounded_exception_type(exc)}"
                    for raw, exc in malformed_events[:3]
                )
                extra = "" if len(malformed_events) <= 3 else f", +{len(malformed_events) - 3} more"
                raise ValueError(
                    f"malformed fill event(s) fetched from {self.exchange}: {preview}{extra}"
                ) from malformed_events[0][1]
            split_parents: Dict[str, FillEvent] = {}
            if self.exchange.lower() == "bybit":
                singles = {ev.id for _, ev in parsed_events if ev.source_ids == [ev.id]}
                candidates = {eid for sid in singles for eid in source_id_index.get(sid, ())}
                for eid in sorted(candidates):
                    old = updated_map[eid]
                    if len(old.source_ids) > 1 and singles.issuperset(old.source_ids):
                        for source_id in old.source_ids:
                            split_parents.setdefault(source_id, old)
                        _drop_indexed_event(eid)
                        days_touched.add(_day_key(old.timestamp))
            for raw, event in parsed_events:
                source_ids = {str(source_id) for source_id in event.source_ids or [] if source_id}
                replaced_ids: set[str] = set()
                existing_events: List[FillEvent] = []
                same_id_event = updated_map.get(event.id)
                if same_id_event is not None:
                    existing_events.append(same_id_event)
                if event.id in split_parents:
                    existing_events.append(split_parents[event.id])
                if source_ids:
                    overlapping_ids: set[str] = set()
                    for source_id in source_ids:
                        overlapping_ids.update(source_id_index.get(source_id, set()))
                    overlapping_ids.discard(event.id)
                    existing_source_ids: set[str] = set()
                    for existing_id in overlapping_ids:
                        existing = updated_map.get(existing_id)
                        if existing is not None:
                            existing_source_ids.update(str(x) for x in existing.source_ids or [] if x)
                    if overlapping_ids and not existing_source_ids <= source_ids:
                        ignored_overlap_rows += 1
                        continue
                    replaced_ids = overlapping_ids
                    existing_events.extend(
                        updated_map[existing_id]
                        for existing_id in sorted(replaced_ids)
                        if existing_id in updated_map
                    )
                    for replaced_id in replaced_ids:
                        replaced = _drop_indexed_event(replaced_id)
                        if replaced is not None:
                            days_touched.add(_day_key(replaced.timestamp))
                prev = updated_map.get(event.id)
                if prev is not None and event.timestamp < prev.timestamp:
                    if replaced_ids:
                        changed_overlap_rows += 1
                    else:
                        ignored_overlap_rows += 1
                    continue
                if (
                    prev is not None
                    and event.pnl_pending
                    and not prev.pnl_pending
                    and (
                        _is_synthetic_pnl_source(prev.pnl_source)
                        or prev.pnl_source
                        == PNL_SOURCE_AUTHORITATIVE_CYCLE_RECONCILED
                    )
                ):
                    merged = event._to_dict(for_replay=True)
                    merged["pnl"] = prev.pnl
                    merged["pnl_status"] = prev.pnl_status
                    merged["pnl_source"] = prev.pnl_source
                    merged["pnl_synthetic_reason"] = prev.pnl_synthetic_reason
                    event = FillEvent.from_dict(merged, previous=event)
                preserved_provenance = next(
                    (
                        _stored_fill_provenance(existing)
                        for existing in existing_events
                        if _stored_fill_provenance(existing)
                    ),
                    {},
                )
                if existing_events:
                    # A sparse repeat of the very same execution must not
                    # erase a previously observed venue order ID. Never copy
                    # attribution across regrouped trades or instruments.
                    order_id = event.order_id
                    if (
                        prev is not None
                        and not replaced_ids
                        and prev.source_ids == event.source_ids
                        and prev.timestamp == event.timestamp
                        and prev.symbol == event.symbol
                        and prev.position_side == event.position_side
                        and prev.side == event.side
                        and prev.qty == event.qty
                        and prev.price == event.price
                    ):
                        if order_id == "" and not raw.get("raw"):
                            order_id = prev.order_id
                        elif prev.order_id != "" and order_id != prev.order_id:
                            order_id = None
                    event = replace(
                        event, raw=_stored_fill_raw(event), provenance=preserved_provenance,
                        order_id=order_id,
                    )
                elif self._fill_provenance:
                    first_ingested = dict(self._fill_provenance)
                    first_ingested["first_ingested_at_ms"] = int(
                        datetime.now(tz=timezone.utc).timestamp() * 1000
                    )
                    event = replace(
                        event, raw=_stored_fill_raw(event), provenance=first_ingested
                    )
                if prev is not None and not replaced_ids:
                    # These optional annotations are derived again by a full
                    # replay. Explicitly supplied values and all factual fields,
                    # including raw after-state data, still have to match.
                    candidate = replace(
                        event,
                        raw=_stored_fill_raw(event),
                        provenance=_stored_fill_provenance(event),
                        psize=event.psize if "psize" in raw else prev.psize,
                        pprice=event.pprice if "pprice" in raw else prev.pprice,
                    )
                    # A repeated execution can lack a fresh conversion price.
                    # Compare using the prior decision only for duplicate
                    # detection. Any change in execution or fee evidence still
                    # publishes the newly resolved event.
                    if raw.get("fee_unresolved_non_quote") and event.fees:
                        candidate = replace(
                            candidate,
                            raw=_stored_fill_raw(candidate),
                            provenance=_stored_fill_provenance(candidate),
                            fee_paid=prev.fee_paid,
                            fee_source=prev.fee_source,
                            fee_quality=prev.fee_quality,
                            fee_ratio=prev.fee_ratio,
                            fee_conversion_source=prev.fee_conversion_source,
                        )
                    if candidate == prev and _same_fill_payload(candidate, prev):
                        duplicate_rows += 1
                        duplicate_days.add(_day_key(prev.timestamp))
                        continue
                if existing_events:
                    changed_overlap_rows += 1
                if prev is not None:
                    for source_id in prev.source_ids or []:
                        indexed = source_id_index.get(str(source_id))
                        if indexed is not None:
                            indexed.discard(event.id)
                            if not indexed:
                                source_id_index.pop(str(source_id), None)
                    days_touched.add(_day_key(prev.timestamp))
                updated_map[event.id] = event
                if source_ids:
                    for source_id in source_ids:
                        source_id_index[source_id].add(event.id)
                if prev is None and not replaced_ids:
                    added_ids.add(event.id)
                    if "psize" in raw or "pprice" in raw:
                        explicit_annotations = True
                day = _day_key(event.timestamp)
                days_touched.add(day)
            if not days_touched:
                return
            day_payload = self._events_for_days(updated_map.values(), days_touched)
            day_replacements += await self._save_refresh_days(day_payload)
            all_days_persisted.update(days_touched)

        fetch_started = time.monotonic()
        request_stats = FillFetchRequestStats()
        original_api = getattr(self.fetcher, "api", None)
        wrapped_api = original_api is not None
        if wrapped_api:
            self.fetcher.api = _TimedApiProxy(original_api, request_stats)
        self.fetcher.pnl_observations = []
        fetched_batches: List[List[Dict[str, object]]] = []

        def in_requested_range(raw: Dict[str, object]) -> bool:
            try:
                timestamp = int(raw.get("timestamp") or 0)
            except (TypeError, ValueError):
                return True
            if uta_start is not None and timestamp < uta_start:
                return False
            if end_ms is not None and timestamp > end_ms:
                return False
            return True

        def collect_batch(batch: List[Dict[str, object]]) -> None:
            if batch:
                bounded = [dict(ev) for ev in batch if in_requested_range(ev)]
                if bounded:
                    fetched_batches.append(bounded)

        try:
            repair_fetch = getattr(
                self.fetcher, "fetch_degraded_pnl_repair", None
            )
            if degraded_pnl_aux_range is not None and callable(repair_fetch):
                fetched_events = await repair_fetch(
                    start_ms,
                    end_ms,
                    int(degraded_pnl_aux_range[0]),
                    int(degraded_pnl_aux_range[1]),
                    detail_cache,
                    on_batch=collect_batch,
                )
            elif uta_observation is not None:
                fetched_events = await self.fetcher.fetch(
                    uta_start, end_ms, detail_cache, on_batch=collect_batch,
                    observed_at_ms=uta_observation,
                )
            else:
                fetched_events = await self.fetcher.fetch(
                    start_ms, end_ms, detail_cache, on_batch=collect_batch
                )
        except Exception:
            # Preserve failed bounded fill traversals as unproven ranges so
            # coverage retry can revisit them. PnL-only enrichment does not
            # invalidate already-proven structural fill coverage. Re-raise so
            # the caller still owns failure policy.
            if (
                degraded_pnl_aux_range is None
                and start_ms is not None
                and end_ms is not None
            ):
                self.cache.add_known_gap(
                    start_ms,
                    end_ms,
                    reason=GAP_REASON_FETCH_FAILED,
                )
            raise
        finally:
            if wrapped_api:
                self.fetcher.api = original_api
            fetch_elapsed_ms = int(max(0.0, (time.monotonic() - fetch_started) * 1000.0))
            if request_stats.count or fetch_elapsed_ms >= 5_000:
                level = logging.INFO if request_stats.error_count else logging.DEBUG
                logger.log(
                    level,
                    "[fills] fetcher request timing | exchange=%s user=%s fetcher=%s "
                    "elapsed=%dms requests=%d remote_ms=%d errors=%d range=%s..%s endpoints=%s",
                    self.exchange,
                    self.user,
                    type(self.fetcher).__name__,
                    fetch_elapsed_ms,
                    request_stats.count,
                    request_stats.total_ms,
                    request_stats.error_count,
                    _format_ms(start_ms),
                    _format_ms(end_ms),
                    request_stats.format_endpoints(),
                )

        try:
            if fetched_batches:
                for batch in fetched_batches:
                    await self._apply_fee_policy_to_batch(batch)
                    await handle_batch(batch)
            elif fetched_events:
                batch = [dict(ev) for ev in fetched_events if in_requested_range(ev)]
                await self._apply_fee_policy_to_batch(batch)
                await handle_batch(batch)

            pnl_observations = list(getattr(self.fetcher, "pnl_observations", []) or [])

            # Reuse only after the complete normalized tape reached a replay fixed
            # point. A same-ID correction, source replacement or new observation
            # still requires the full path.
            replay_candidate = not pnl_observations and (
                (not fetched_batches and not fetched_events)
                or (received_rows > 0 and received_rows == duplicate_rows)
            )
            clean_append = (
                not explicit_annotations
                and not changed_overlap_rows
                and not ignored_overlap_rows
                and received_rows == duplicate_rows + len(added_ids)
                and len(updated_map) == len(self._events) + len(added_ids)
            )
            bounded_repair = (
                start_ms is not None and end_ms is not None and degraded_pnl_aux_range is None
            )
            flat_replay_start_ms = self._hyperliquid_flat_replay_start_ms(
                covered_by_lookback=start_ms if prove_lookback else None,
                repaired_range=(start_ms, end_ms) if bounded_repair else None,
            )
            new_events, replay_days, next_proof, unchanged = await _run_fill_worker(
                self._replay_refresh_tape,
                updated_map,
                pnl_observations,
                replay_candidate=replay_candidate,
                append_count=len(added_ids) if clean_append else 0,
                proof=proof,
                flat_replay_start_ms=flat_replay_start_ms,
            )
            all_days_persisted.update(replay_days)

            # Check duplicate days once against the final canonical rows. This
            # repairs missing files or a partial previous publication without
            # writing unannotated duplicates and then writing their replay again.
            final_days = all_days_persisted | duplicate_days
            if final_days:
                day_payload = self._events_for_days(new_events, final_days)
                day_replacements += await self._save_refresh_days(day_payload)

            if new_events:
                self.cache.update_metadata_from_events(
                    new_events, mark_refreshed=mark_refreshed
                )
            elif mark_refreshed:
                # A successful empty fetch proves that metadata-only event bounds
                # are stale. Keeping them would leave coverage permanently blocked
                # by a cache_metadata_event_mismatch verdict.
                self.cache.mark_refreshed(reset_event_bounds=True)
            if uta_observation is not None and end_ms is None and uta_start is not None:
                cached = self.cache.load_metadata()
                if uta_prefix is not None:
                    covered, through = uta_prefix
                    if uta_start <= through + 1 and covered <= uta_observation + 1:
                        uta_start = min(uta_start, covered)
                        uta_observation = max(uta_observation, through)
                cached.update(covered_start_ms=uta_start, covered_through_ms=uta_observation)
                self.cache.save_metadata(cached)
            if bounded_repair:
                # A successful bounded fetch proves the retried range even when the
                # exchange returns no new fills or only duplicates.
                self.cache.clear_gap(start_ms, end_ms)

            if prove_lookback:
                self.cache.mark_covered_start(start_ms)
        except (Exception, asyncio.CancelledError):
            # Some day replacements may already be durable. Keep the previous
            # published tape visible and rebuild from committed state on retry.
            if self.exchange.lower() == "hyperliquid":
                self._loaded = False
            self.cache._metadata = None
            raise

        self._events = new_events
        # Publish the proof only after persistence and checkpoint work succeeds.
        self._empty_refresh_proof = next_proof

        # Consolidated refresh summary log
        # Only log at INFO when there are actually new fills; routine refreshes go to DEBUG
        if added_ids:
            days_list = sorted(all_days_persisted)
            days_preview = ", ".join(days_list[:5])
            if len(days_list) > 5:
                days_preview += f", ... ({len(days_list)} total)"
            logger.info(
                "[fills] refresh: events=%d (+%d) | persisted %d days (%s)",
                len(self._events),
                len(added_ids),
                len(all_days_persisted),
                days_preview,
            )
        else:
            logger.debug("[fills] refresh: events=%d (no new fills)", len(self._events))
        return FillRefreshWork(
            received_rows=received_rows,
            duplicate_rows=duplicate_rows,
            changed_overlap_rows=changed_overlap_rows,
            ignored_overlap_rows=ignored_overlap_rows,
            pnl_observations=len(pnl_observations),
            duplicate_days_checked=len(duplicate_days),
            day_replacements=day_replacements,
            replay_reused=unchanged,
        )

    async def refresh_latest(
        self,
        *,
        overlap: int = 20,
        last_refresh_overlap_ms: Optional[int] = None,
    ) -> FillRefreshWork:
        """Fetch recent fills, overlapping Hyperliquid by timestamp cohort."""
        await self.ensure_loaded()
        if not self._events:
            logger.debug("[fills] refresh_latest: cache empty, falling back to full refresh")
        start_ms = None
        is_hyperliquid = self.exchange.lower() == "hyperliquid"
        if self._events:
            overlap = max(1, int(overlap))
            if is_hyperliquid:
                # Hyperliquid may emit many executions in one millisecond. Count
                # timestamp cohorts so retaining raw component boundaries does
                # not shrink the effective recent-fill overlap.
                cohort_count = 0
                previous_timestamp = None
                for event in reversed(self._events):
                    timestamp = int(event.timestamp)
                    if previous_timestamp is None or timestamp != previous_timestamp:
                        cohort_count += 1
                        previous_timestamp = timestamp
                    start_ms = timestamp
                    if cohort_count >= overlap:
                        break
            elif self.bitget_uta_history:
                # Retained executions outside the certified suffix do not
                # widen an incidental overlap. With no eligible row the
                # contiguous through timestamp still bridges downtime.
                covered = self.cache.get_covered_start_ms()
                start_ms = next(
                    (event.timestamp for event in self._events[-overlap:] if event.timestamp >= covered),
                    None,
                )
            else:
                idx = max(0, len(self._events) - overlap)
                start_ms = self._events[idx].timestamp
        if last_refresh_overlap_ms is not None:
            metadata = self.cache.load_metadata()
            last_refresh_ms = _cache_metadata_timestamp(metadata, "last_refresh_ms")
            if last_refresh_ms > 0:
                metadata_start_ms = max(0, last_refresh_ms - int(last_refresh_overlap_ms))
                if self.bitget_uta_history:
                    metadata_start_ms = max(metadata_start_ms, self.cache.get_covered_start_ms())
                if start_ms is None:
                    start_ms = metadata_start_ms
                elif is_hyperliquid:
                    # Preserve both overlap guarantees. Clamping the cohort
                    # anchor forward can permanently strand a late-arriving
                    # execution from an older same-millisecond cohort.
                    start_ms = min(start_ms, metadata_start_ms)
                else:
                    start_ms = max(start_ms, metadata_start_ms)
        pending_pnl_events = self.pending_pnl_events(self._events)
        synthetic_pnl_events = self.synthetic_pnl_events(self._events)
        now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
        synthetic_refresh_margin_ms = (
            KUCOIN_POSITION_HISTORY_LOOKAHEAD_MS + PENDING_PNL_REFRESH_MARGIN_MS
        )
        recent_synthetic_pnl_events = [
            ev
            for ev in synthetic_pnl_events
            if int(getattr(ev, "timestamp", 0) or 0) >= now_ms - synthetic_refresh_margin_ms
        ]
        old_synthetic_count = len(synthetic_pnl_events) - len(recent_synthetic_pnl_events)
        pnl_refresh_events = pending_pnl_events + recent_synthetic_pnl_events
        if pnl_refresh_events:
            oldest_pnl_refresh_ts = min(int(ev.timestamp) for ev in pnl_refresh_events)
            pnl_refresh_start_ms = max(
                0, oldest_pnl_refresh_ts - PENDING_PNL_REFRESH_MARGIN_MS
            )
            if start_ms is None or pnl_refresh_start_ms < start_ms:
                logger.debug(
                    "[fills] realized PnL enrichment extends refresh window | pending=%d synthetic=%d oldest=%s previous_start=%s adjusted_start=%s",
                    len(pending_pnl_events),
                    len(synthetic_pnl_events),
                    _format_ms(oldest_pnl_refresh_ts),
                    _format_ms(start_ms),
                    _format_ms(pnl_refresh_start_ms),
                )
                start_ms = pnl_refresh_start_ms
        elif old_synthetic_count:
            logger.debug(
                "[fills] refresh_latest: keeping old synthetic PnL out of routine refresh "
                "window | exchange=%s user=%s skipped=%d max_age_minutes=%.1f",
                self.exchange,
                self.user,
                old_synthetic_count,
                synthetic_refresh_margin_ms / 60_000,
            )
        return await self.refresh(start_ms=start_ms, end_ms=None)

    async def refresh_degraded_pnl_events(
        self,
        *,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
    ) -> Dict[str, object]:
        """Refetch bounded windows around risk-blocking synthetic PnL events.

        A cache may already prove the configured history lookback while still
        containing an old degraded PnL reconstruction.  Ordinary recent-fill
        overlap intentionally excludes old synthetic rows, so those events
        need a separate targeted path to acquire authoritative exchange data.
        """
        await self.ensure_loaded()
        lower_bound = max(0, int(start_ms or 0))
        upper_bound = int(
            end_ms
            if end_ms is not None
            else datetime.now(tz=timezone.utc).timestamp() * 1000
        )
        degraded_before = [
            ev
            for ev in self.degraded_pnl_events(self._events)
            if int(ev.timestamp) >= lower_bound and int(ev.timestamp) <= upper_bound
        ]
        if not degraded_before:
            self._degraded_pnl_repair_attempted_keys = set()
            self._degraded_pnl_repair_aux_cursor_ms = {}
            self._degraded_pnl_repair_aux_completed_keys = set()
            return {
                "attempted": False,
                "before_count": 0,
                "repaired_count": 0,
                "remaining_count": 0,
                "range_count": 0,
                "total_range_count": 0,
                "deferred_range_count": 0,
            }

        def repair_key(event: FillEvent) -> str:
            source_ids = sorted(
                str(value)
                for value in getattr(event, "source_ids", None) or ()
                if value
            )
            if source_ids:
                return f"source:{source_ids[0]}"
            event_id = str(getattr(event, "id", "") or "")
            if event_id:
                return f"id:{event_id}"
            return (
                f"event:{getattr(event, 'symbol', '')}:"
                f"{getattr(event, 'position_side', '')}:{int(event.timestamp)}:"
                f"{getattr(event, 'side', '')}:{getattr(event, 'qty', '')}"
            )

        keyed_events = [(repair_key(event), event) for event in degraded_before]
        current_keys = {key for key, _event in keyed_events}
        attempted_keys = set(self._degraded_pnl_repair_attempted_keys)
        attempted_keys.intersection_update(current_keys)
        self._degraded_pnl_repair_aux_cursor_ms = {
            key: cursor
            for key, cursor in self._degraded_pnl_repair_aux_cursor_ms.items()
            if key in current_keys
        }
        self._degraded_pnl_repair_aux_completed_keys.intersection_update(
            current_keys
        )
        unattempted_events = [
            (key, event)
            for key, event in keyed_events
            if key not in attempted_keys
        ]
        if not unattempted_events:
            attempted_keys.clear()
            unattempted_events = list(keyed_events)
        selected_count = min(
            len(unattempted_events),
            DEGRADED_PNL_REPAIR_MAX_INTERVALS_PER_CYCLE,
        )
        selected_events = unattempted_events[:selected_count]
        logger.info(
            "[fills] refetching authoritative PnL for degraded cached fills | "
            "exchange=%s user=%s events=%d ranges=%d/%d oldest=%s newest=%s",
            self.exchange,
            self.user,
            len(degraded_before),
            len(selected_events),
            len(keyed_events),
            _format_ms(min(ev.timestamp for ev in degraded_before)),
            _format_ms(max(ev.timestamp for ev in degraded_before)),
        )
        repair_fetch = getattr(self.fetcher, "fetch_degraded_pnl_repair", None)
        for key, event in selected_events:
            event_timestamp = int(event.timestamp)
            interval_start = max(
                lower_bound,
                event_timestamp - PENDING_PNL_REFRESH_MARGIN_MS,
            )
            interval_end = min(
                upper_bound,
                event_timestamp + KUCOIN_POSITION_HISTORY_LOOKAHEAD_MS,
            )
            aux_range = None
            if callable(repair_fetch):
                cursor = max(
                    interval_start,
                    int(
                        self._degraded_pnl_repair_aux_cursor_ms.get(
                            key, interval_start
                        )
                    ),
                )
                if key in self._degraded_pnl_repair_aux_completed_keys:
                    # The prior scan reached the moving upper bound. Start a
                    # fresh bounded pass so an eventually consistent record
                    # cannot remain stranded in an already visited window.
                    cursor = interval_start
                    self._degraded_pnl_repair_aux_completed_keys.discard(key)
                aux_end = min(
                    upper_bound,
                    cursor + DEGRADED_PNL_REPAIR_MAX_INTERVAL_SPAN_MS,
                )
                aux_range = (cursor, aux_end)
            attempted_keys.add(key)
            self._degraded_pnl_repair_attempted_keys = attempted_keys
            await self.refresh(
                start_ms=interval_start,
                end_ms=interval_end,
                mark_refreshed=False,
                degraded_pnl_aux_range=aux_range,
            )
            if aux_range is not None:
                self._degraded_pnl_repair_aux_cursor_ms[key] = aux_range[1]
                if aux_range[1] >= upper_bound:
                    self._degraded_pnl_repair_aux_completed_keys.add(key)

        degraded_after = [
            ev
            for ev in self.degraded_pnl_events(self._events)
            if int(ev.timestamp) >= lower_bound and int(ev.timestamp) <= upper_bound
        ]
        repaired_count = max(0, len(degraded_before) - len(degraded_after))
        if degraded_after:
            logger.warning(
                "[fills] authoritative PnL remains unavailable after bounded repair | "
                "exchange=%s user=%s repaired=%d remaining=%d action=defer_risk_planning",
                self.exchange,
                self.user,
                repaired_count,
                len(degraded_after),
            )
        else:
            logger.info(
                "[fills] authoritative PnL repair complete | exchange=%s user=%s repaired=%d",
                self.exchange,
                self.user,
                repaired_count,
            )
        return {
            "attempted": True,
            "before_count": len(degraded_before),
            "repaired_count": repaired_count,
            "remaining_count": len(degraded_after),
            "range_count": len(selected_events),
            "total_range_count": len(keyed_events),
            "deferred_range_count": len(unattempted_events) - len(selected_events),
        }

    async def refresh_for_lookback(
        self,
        start_ms: int,
        *,
        end_ms: Optional[int] = None,
        overlap: int = 20,
        observed_at_ms: Optional[int] = None,
        last_refresh_overlap_ms: Optional[int] = None,
    ) -> bool:
        """Prove a requested fill lookback through exchange traversal.

        Open-ended lookbacks are tracked in cache metadata so bots can avoid
        re-running the same expensive history bootstrap after restart when the
        early portion of the lookback legitimately contains no fills. Fill
        density is not coverage evidence: only a completed exchange fetch may
        prove an interval, and only a failed bounded fetch creates a known gap.

        Returns True only after at least one exchange fill fetch completes.
        """
        await self.ensure_loaded()
        start_ms = int(start_ms)
        if end_ms is not None:
            await self.refresh(
                start_ms=start_ms,
                end_ms=int(end_ms),
                mark_refreshed=False,
                **(
                    {"observed_at_ms": observed_at_ms}
                    if self.bitget_uta_history and observed_at_ms is not None
                    else {}
                ),
            )
            return True

        if self.bitget_uta_history:
            observed_at_ms = self.fetcher.observation_ms() if observed_at_ms is None else observed_at_ms
        coverage_end_ms = observed_at_ms if observed_at_ms is not None else int(datetime.now(tz=timezone.utc).timestamp() * 1000)
        latest_refreshed = False

        blocking_gaps = self._blocking_known_gaps(
            start_ms=start_ms,
            end_ms=coverage_end_ms,
        )
        if blocking_gaps:
            retried_ranges: List[Tuple[int, int]] = []
            for gap in blocking_gaps:
                bounds = self._known_gap_bounds(gap)
                if bounds is None:
                    continue
                gap_start, gap_end = bounds
                retry_start = max(start_ms, gap_start)
                retry_end = min(coverage_end_ms, gap_end)
                if retry_start < retry_end:
                    retried_ranges.append((retry_start, retry_end))
            for retry_start, retry_end in self._merge_intervals(retried_ranges):
                logger.info(
                    "[fills] retrying known fill-history gap before lookback coverage proof | range=%s..%s",
                    _format_ms(retry_start),
                    _format_ms(retry_end),
                )
                await self.refresh(
                    start_ms=retry_start,
                    end_ms=retry_end,
                    # A bounded historical retry does not prove the recent
                    # tail. Let the subsequent tail refresh advance the
                    # incremental checkpoint only after it succeeds.
                    mark_refreshed=False,
                    **(
                        {"observed_at_ms": observed_at_ms}
                        if self.bitget_uta_history
                        else {}
                    ),
                )
            if retried_ranges:
                await self.refresh_latest(
                    overlap=overlap,
                    last_refresh_overlap_ms=last_refresh_overlap_ms,
                )
                latest_refreshed = True
                blocking_gaps = self._blocking_known_gaps(
                    start_ms=start_ms,
                    end_ms=coverage_end_ms,
                )
            if blocking_gaps:
                if not retried_ranges:
                    # Malformed legacy evidence cannot identify a bounded retry
                    # range. Keep recent structural confirmation current while
                    # the coverage verdict remains fail-closed.
                    await self.refresh_latest(
                        overlap=overlap,
                        last_refresh_overlap_ms=last_refresh_overlap_ms,
                    )
                    latest_refreshed = True
                gap = blocking_gaps[0]
                bounds = self._known_gap_bounds(gap)
                range_label = (
                    f"{_format_ms(bounds[0])}..{_format_ms(bounds[1])}"
                    if bounds is not None
                    else "unknown"
                )
                gap_info = gap if isinstance(gap, dict) else {}
                logger.warning(
                    "[fills] lookback coverage remains unproven because failed fetch range overlaps requested window | start=%s gap=%s reason=%s retry_count=%s",
                    _format_ms(start_ms),
                    range_label,
                    str(gap_info.get("reason", "malformed")),
                    str(gap_info.get("retry_count", "unknown")),
                )
                return True

        coverage_status = self.get_coverage_status(
            start_ms=start_ms,
            end_ms=coverage_end_ms,
        )
        oldest_event_ts = int(self._events[0].timestamp) if self._events else 0
        covered_start_ms = int(coverage_status.get("covered_start_ms", 0) or 0)
        if bool(coverage_status.get("ready", False)):
            logger.debug(
                "[fills] lookback already covered from %s (covered_start=%s oldest_event=%s); refreshing latest",
                _format_ms(start_ms),
                _format_ms(covered_start_ms) if covered_start_ms else "None",
                _format_ms(oldest_event_ts) if oldest_event_ts else "None",
            )
            if not latest_refreshed:
                await self.refresh_latest(
                    overlap=overlap,
                    last_refresh_overlap_ms=last_refresh_overlap_ms,
                )
            return True

        if coverage_status.get("reason") == "cache_metadata_event_mismatch":
            logger.warning(
                "[fills] cache metadata claims lookback coverage from %s, but no cached events were loaded; rebuilding from requested lookback",
                _format_ms(covered_start_ms),
            )

        logger.info(
            "[fills] lookback coverage unproven from %s; traversing the full requested window",
            _format_ms(start_ms),
        )
        if self.bitget_uta_history:
            await self.refresh(start_ms=start_ms, observed_at_ms=observed_at_ms, prove_lookback=True)
        else:
            await self.refresh(start_ms=start_ms, prove_lookback=True)
        return True

    @staticmethod
    def _known_gap_bounds(gap: object) -> Optional[Tuple[int, int]]:
        if not isinstance(gap, dict):
            return None
        try:
            gap_start = int(gap["start_ts"])
            gap_end = int(gap["end_ts"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if gap_end <= gap_start:
            return None
        return gap_start, gap_end

    @staticmethod
    def _known_gap_confirmed_legitimate(gap: object) -> bool:
        if not isinstance(gap, dict):
            return False
        reason = str(gap.get("reason", "") or "").lower()
        try:
            confidence = float(gap.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        return reason == GAP_REASON_CONFIRMED or confidence >= GAP_CONFIDENCE_CONFIRMED

    def _blocking_known_gaps(
        self,
        *,
        start_ms: Optional[int],
        end_ms: Optional[int],
    ) -> List[object]:
        window_start = 0 if start_ms is None else int(start_ms)
        window_end = (2**63 - 1) if end_ms is None else int(end_ms)
        known_gaps = self.cache.get_known_gaps()
        if not isinstance(known_gaps, list):
            return [None]
        blocking: List[object] = []
        for gap in known_gaps:
            bounds = FillEventsManager._known_gap_bounds(gap)
            if bounds is None:
                blocking.append(gap)
                continue
            if FillEventsManager._known_gap_confirmed_legitimate(gap):
                continue
            gap_start, gap_end = bounds
            if gap_start < window_end and gap_end > window_start:
                blocking.append(gap)
        return blocking

    def _hyperliquid_flat_replay_start_ms(
        self,
        *,
        covered_by_lookback: Optional[int] = None,
        repaired_range: Optional[Tuple[int, int]] = None,
    ) -> int:
        """Earliest usable start in the covered suffix after unresolved gaps."""
        if self.exchange.lower() != "hyperliquid":
            return 0
        metadata = self.cache.load_metadata()
        try:
            covered_start = _cache_metadata_timestamp(metadata, "covered_start_ms")
        except FillEventCacheContractError:
            return 0
        if covered_by_lookback is not None and (
            covered_start == 0 or covered_by_lookback < covered_start
        ):
            covered_start = covered_by_lookback
        gaps = metadata.get("known_gaps", [])
        if covered_start <= 0 or not isinstance(gaps, list):
            return 0
        if any(self._known_gap_bounds(gap) is None for gap in gaps):
            return 0
        if repaired_range is not None:
            gaps = FillEventCache._gaps_after_clear(gaps, *repaired_range)
        for gap in gaps:
            if not self._known_gap_confirmed_legitimate(gap):
                covered_start = max(covered_start, int(gap["end_ts"]))
        return covered_start

    def get_coverage_status(
        self,
        *,
        start_ms: Optional[int],
        end_ms: Optional[int] = None,
    ) -> Dict[str, object]:
        """Return the canonical fill-history coverage verdict.

        Callers must load the manager before asking it to judge coverage.
        """
        metadata = self.cache.load_metadata()
        history_scope = self.get_history_scope()
        try:
            covered_start_ms = _cache_metadata_timestamp(metadata, "covered_start_ms")
            metadata_oldest = _cache_metadata_timestamp(metadata, "oldest_event_ts")
            metadata_newest = _cache_metadata_timestamp(metadata, "newest_event_ts")
            through = _cache_metadata_timestamp(metadata, "covered_through_ms") if getattr(self, "bitget_uta_history", False) is True else None
        except FillEventCacheContractError:
            # These bounds are cache evidence, not caller configuration. An
            # unusable bound cannot prove coverage; zeroes below are diagnostic
            # placeholders in an explicitly unavailable verdict only.
            return {
                "ready": False,
                "reason": "malformed_cache_metadata",
                "history_scope": history_scope,
                "covered_start_ms": 0,
                "oldest_event_ts": 0,
            }
        status: Dict[str, object] = {
            "ready": False,
            "reason": "cache_not_loaded",
            "history_scope": history_scope,
            "covered_start_ms": covered_start_ms,
            "oldest_event_ts": metadata_oldest,
        }
        if getattr(self, "_loaded", True) is False:
            return status

        blocking_gaps = FillEventsManager._blocking_known_gaps(
            self,
            start_ms=start_ms,
            end_ms=end_ms,
        )
        if blocking_gaps:
            gap = blocking_gaps[0]
            bounds = FillEventsManager._known_gap_bounds(gap)
            status.update(
                {
                    "reason": (
                        "malformed_known_gap"
                        if bounds is None
                        else "known_gap_overlaps_lookback"
                    ),
                    "gap_start_ts": bounds[0] if bounds is not None else 0,
                    "gap_end_ts": bounds[1] if bounds is not None else 0,
                    "gap_reason": (
                        str(gap.get("reason", "unknown"))
                        if isinstance(gap, dict)
                        else "malformed"
                    ),
                }
            )
            return status

        if not self._events and (metadata_oldest > 0 or metadata_newest > 0):
            status["reason"] = "cache_metadata_event_mismatch"
            return status

        if history_scope == "all":
            status.update({"ready": True, "reason": "full_history"})
            return status

        if start_ms is None:
            status["reason"] = "full_history_scope_not_proven"
            return status

        if through is not None and covered_start_ms > 0:
            horizon_end = self.fetcher.observation_ms() if end_ms is None else int(end_ms)
            if through < covered_start_ms or through + 1 < horizon_end - BITGET_UTA_RETENTION_MS:
                status["reason"] = "uta_retention_gap"
                return status
        if covered_start_ms > 0 and covered_start_ms <= int(start_ms):
            status.update({"ready": True, "reason": "window_covered"})
            return status

        status["reason"] = "window_coverage_not_proven"
        return status

    async def refresh_range(
        self,
        start_ms: int,
        end_ms: Optional[int],
    ) -> None:
        """Refresh the exact requested interval.

        Fill timestamps are irregular, so spacing between cached events is not
        evidence of missing history. The exchange fetcher owns complete
        traversal of this interval.
        """
        await self.ensure_loaded()
        await self.refresh(
            start_ms=int(start_ms),
            end_ms=None if end_ms is None else int(end_ms),
            # A bounded historical repair does not prove the recent tail and
            # must not advance the incremental refresh checkpoint.
            mark_refreshed=end_ms is None,
        )

    def iter_symbol_fills_newest_first(self, symbol: str) -> Iterable[FillEvent]:
        """Read a suffix lazily from one published, chronological ledger."""
        return (event for event in reversed(self._events) if event.symbol == symbol)

    def get_events(
        self,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        symbol: Optional[str] = None,
    ) -> List[FillEvent]:
        """Get fill events with optional filtering.

        Events are returned with pre-computed psize/pprice values based on full
        history (computed during ensure_loaded/refresh). The values reflect
        position state after each fill in chronological order. Treat returned
        records and their nested evidence as read-only during load or refresh.
        """
        events = self._events
        if start_ms is not None:
            events = [ev for ev in events if ev.timestamp >= start_ms]
        if end_ms is not None:
            events = [ev for ev in events if ev.timestamp <= end_ms]
        if symbol:
            events = [ev for ev in events if ev.symbol == symbol]
        return list(events)

    @staticmethod
    def pending_pnl_events(events: Iterable[FillEvent]) -> List[FillEvent]:
        return [ev for ev in events if fill_event_pnl_pending(ev)]

    @staticmethod
    def synthetic_pnl_events(events: Iterable[FillEvent]) -> List[FillEvent]:
        return [
            ev
            for ev in events
            if _is_synthetic_pnl_source(getattr(ev, "pnl_source", ""))
        ]

    @staticmethod
    def degraded_pnl_events(events: Iterable[FillEvent]) -> List[FillEvent]:
        return [
            ev
            for ev in events
            if str(getattr(ev, "pnl_source", "") or "").lower()
            == PNL_SOURCE_SYNTHETIC_DEGRADED
        ]

    @staticmethod
    def assert_no_pending_pnl(events: Iterable[FillEvent], *, context: str) -> None:
        pending = FillEventsManager.pending_pnl_events(events)
        if not pending:
            return
        preview = ",".join(
            f"{ev.id[:12]}:{ev.symbol}:{ev.position_side}:{ev.pb_order_type}"
            for ev in pending[:5]
        )
        suffix = f", +{len(pending) - 5} more" if len(pending) > 5 else ""
        raise RuntimeError(
            f"{context}: realized PnL pending for {len(pending)} close fill(s): "
            f"{preview}{suffix}"
        )

    def get_pnl_sum(
        self,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        symbol: Optional[str] = None,
    ) -> float:
        events = self.get_events(start_ms, end_ms, symbol)
        self.assert_no_pending_pnl(events, context="FillEventsManager.get_pnl_sum")
        return float(sum(fill_event_net_pnl(ev) for ev in events))

    def get_pnl_cumsum(
        self,
        start_ms: Optional[int] = None,
        end_ms: Optional[int] = None,
        symbol: Optional[str] = None,
    ) -> List[Tuple[int, float]]:
        events = self.get_events(start_ms, end_ms, symbol)
        self.assert_no_pending_pnl(events, context="FillEventsManager.get_pnl_cumsum")
        total = 0.0
        result = []
        for ev in events:
            total += fill_event_net_pnl(ev)
            result.append((ev.timestamp, total))
        return result

    def get_last_timestamp(self, symbol: Optional[str] = None) -> Optional[int]:
        events = self._events
        if symbol:
            events = [ev for ev in events if ev.symbol == symbol]
        if not events:
            return None
        return max(ev.timestamp for ev in events)

    def reconstruct_positions(
        self, current_positions: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        positions: Dict[str, float] = dict(current_positions or {})
        for ev in self._events:
            key = f"{ev.symbol}:{ev.position_side}"
            positions[key] = positions.get(key, 0.0) + ev.qty
        return positions

    def reconstruct_equity_curve(self, starting_equity: float = 0.0) -> List[Tuple[int, float]]:
        self.assert_no_pending_pnl(
            self._events, context="FillEventsManager.reconstruct_equity_curve"
        )
        total = starting_equity
        points: List[Tuple[int, float]] = []
        for ev in self._events:
            total += fill_event_net_pnl(ev)
            points.append((ev.timestamp, total))
        return points

    def get_coverage_summary(self) -> Dict[str, object]:
        """Return a summary of cache coverage and known gaps."""
        summary = self.cache.get_coverage_summary()
        summary["events_count"] = len(self._events)
        summary["exchange"] = self.exchange
        summary["user"] = self.user
        # Cache summary reads the effective scope. Set it again so a raw
        # metadata ``all`` cannot leak through this manager view.
        summary["history_scope"] = self.get_history_scope()
        if self._events:
            summary["first_event"] = _format_ms(self._events[0].timestamp)
            summary["last_event"] = _format_ms(self._events[-1].timestamp)
            # Count unique symbols
            symbols = set(ev.symbol for ev in self._events)
            summary["symbols_count"] = len(symbols)
            summary["symbols"] = sorted(symbols)
        return summary

    def get_history_scope(self) -> str:
        """Return the effective scope. Persisted ``all`` is ``unknown`` on a bounded venue."""
        scope = self.cache.get_history_scope()
        if scope == "all" and _bounded_fill_history_exchange(self.exchange):
            return "unknown"
        return scope

    def set_history_scope(self, scope: str) -> None:
        # Match cache persistence, and also strip, so " ALL " cannot skip the guard.
        normalized = str(scope or "unknown").strip().lower()
        if normalized == "all" and _bounded_fill_history_exchange(self.exchange):
            # A request without a lower bound uses the endpoint's own time
            # window. Its exhaustion cannot prove older requested intervals.
            raise AuthoritativeSurfaceUnavailable(
                "fills",
                f"{self.exchange} fill history requires a bounded lookback to certify coverage",
            )
        self.cache.set_history_scope(normalized or scope)

    @staticmethod
    def _events_for_days(
        events: Iterable[FillEvent], days: Iterable[str]
    ) -> Dict[str, List[FillEvent]]:
        target = {day: [] for day in days}
        for event in events:
            day = _day_key(event.timestamp)
            if day in target:
                target[day].append(event)
        for day_events in target.values():
            day_events.sort(key=lambda ev: ev.timestamp)
        return target

    @staticmethod
    def _merge_intervals(intervals: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        cleaned = [(int(start), int(end)) for start, end in intervals if end > start]
        if not cleaned:
            return []
        cleaned.sort(key=lambda x: x[0])
        merged: List[Tuple[int, int]] = []
        cur_start, cur_end = cleaned[0]
        for start, end in cleaned[1:]:
            if start <= cur_end:
                cur_end = max(cur_end, end)
            else:
                merged.append((cur_start, cur_end))
                cur_start, cur_end = start, end
        merged.append((cur_start, cur_end))
        return merged


class BybitFetcher(BaseFetcher):
    """Fetches fill events from Bybit using trades + positions history."""

    def __init__(
        self,
        api,
        *,
        category: str = "linear",
        trade_limit: int = 100,
        position_limit: int = 100,
        overlap_days: float = 3.0,
        max_span_days: float = 6.5,
    ) -> None:
        self.api = api
        self.category = category
        self.trade_limit = max(1, min(trade_limit, 100))
        self.position_limit = max(1, min(position_limit, 100))
        self._default_span_ms = int(overlap_days * 24 * 60 * 60 * 1000)
        self._max_span_ms = int(max_span_days * 24 * 60 * 60 * 1000)

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        end_ms = until_ms or (self._now_ms() + 60 * 60 * 1000)
        start_ms = since_ms or max(0, end_ms - self._default_span_ms)
        return await self._fetch_ranges(
            trade_start_ms=start_ms,
            trade_end_ms=end_ms,
            pnl_start_ms=start_ms,
            pnl_end_ms=end_ms,
            detail_cache=detail_cache,
            on_batch=on_batch,
        )

    async def fetch_degraded_pnl_repair(
        self,
        trade_start_ms: int,
        trade_end_ms: int,
        pnl_start_ms: int,
        pnl_end_ms: int,
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        """Refetch executions while independently searching closed-PnL update time."""
        return await self._fetch_ranges(
            trade_start_ms=int(trade_start_ms),
            trade_end_ms=int(trade_end_ms),
            pnl_start_ms=int(pnl_start_ms),
            pnl_end_ms=int(pnl_end_ms),
            detail_cache=detail_cache,
            on_batch=on_batch,
        )

    async def _fetch_ranges(
        self,
        *,
        trade_start_ms: int,
        trade_end_ms: int,
        pnl_start_ms: int,
        pnl_end_ms: int,
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        trades = await self._fetch_my_trades(trade_start_ms, trade_end_ms)
        positions = await self._fetch_positions_history(pnl_start_ms, pnl_end_ms)

        events = self._combine(trades, positions, detail_cache)
        events = [
            ev
            for ev in events
            if ev["timestamp"] >= trade_start_ms
            and ev["timestamp"] <= trade_end_ms
        ]
        events.sort(key=lambda ev: ev["timestamp"])

        if on_batch and events:
            day_map = defaultdict(list)
            for ev in events:
                day_map[_day_key(ev["timestamp"])].append(ev)
            for day in sorted(day_map):
                on_batch(day_map[day])

        logger.debug(
            "BybitFetcher.fetch: done (events=%d, trades=%d, positions=%d, "
            "trade_range=%s..%s, pnl_range=%s..%s)",
            len(events),
            len(trades),
            len(positions),
            _format_ms(trade_start_ms),
            _format_ms(trade_end_ms),
            _format_ms(pnl_start_ms),
            _format_ms(pnl_end_ms),
        )
        return events

    async def _fetch_my_trades(self, start_ms: int, end_ms: int) -> List[Dict[str, object]]:
        params = {
            "type": "swap",
            "subType": self.category,
            "limit": self.trade_limit,
            "endTime": int(end_ms),
        }
        results: List[Dict[str, object]] = []
        max_fetches = 200
        fetch_count = 0
        seen_cursors = set()
        prev_params = None
        while True:
            if fetch_count >= max_fetches:
                raise AuthoritativeSurfaceUnavailable(
                    "fills",
                    "BybitFetcher._fetch_my_trades: incomplete history after "
                    f"pagination cap ({max_fetches})"
                )
            new_key = _check_pagination_progress(
                prev_params,
                params,
                "BybitFetcher._fetch_my_trades",
            )
            if new_key is None:
                break
            prev_params = new_key
            fetch_count += 1
            params["startTime"] = max(start_ms, params["endTime"] - self._max_span_ms)
            batch = await self.api.fetch_my_trades(params=dict(params))
            if not isinstance(batch, list):
                raise AuthoritativeSurfaceUnavailable("fills", "Bybit execution page unavailable")
            if fetch_count > 1:
                logger.debug(
                    "BybitFetcher._fetch_my_trades: fetch #%d endTime=%s size=%d",
                    fetch_count,
                    _format_ms(params.get("endTime")),
                    len(batch) if batch else 0,
                )
            cursors = {
                tr["info"]["nextPageCursor"] for tr in batch or []
                if (tr.get("info") or {}).get("nextPageCursor")
            }
            if cursors:
                if len(cursors) != 1 or cursors & seen_cursors:
                    raise AuthoritativeSurfaceUnavailable("fills", "Bybit cursor did not progress")
                seen_cursors.update(cursors)
                params["cursor"] = cursors.pop()
                results.extend(batch)
                continue
            params.pop("cursor", None)
            if batch and any(
                (tr.get("info") or {}).get("nextPageCursor") == "" for tr in batch
            ):
                results.extend(batch)
                if params["endTime"] - start_ms < self._max_span_ms:
                    break
                params["endTime"] -= self._max_span_ms
                continue
            if not batch:
                if params["endTime"] - start_ms < self._max_span_ms:
                    break
                params["endTime"] = max(
                    start_ms, params["endTime"] - self._max_span_ms
                )
                continue
            batch.sort(key=lambda x: x["timestamp"])
            results.extend(batch)
            first_ts = batch[0]["timestamp"]
            if first_ts < start_ms or (first_ts == start_ms and len(batch) < self.trade_limit):
                break
            if len(batch) < self.trade_limit:
                if params["endTime"] - start_ms < self._max_span_ms:
                    break
                params["endTime"] = max(start_ms, params["endTime"] - self._max_span_ms)
                continue
            if params["endTime"] == first_ts:
                raise AuthoritativeSurfaceUnavailable("fills", "Bybit execution millisecond saturated")
            params["endTime"] = int(first_ts)
        ordered = sorted(
            results,
            key=lambda x: int(x.get("info", {}).get("updatedTime") or x.get("timestamp") or 0),
        )
        deduped: List[Dict[str, object]] = []
        seen_keys: set[Tuple[object, ...]] = set()
        duplicate_rows = 0
        for trade in ordered:
            key = _bybit_trade_dedupe_key(trade)
            if key is None:
                deduped.append(trade)
                continue
            if key in seen_keys:
                duplicate_rows += 1
                continue
            seen_keys.add(key)
            deduped.append(trade)
        if duplicate_rows:
            logger.debug(
                "BybitFetcher._fetch_my_trades: dropped %d duplicate fill rows before canonicalization",
                duplicate_rows,
            )
        return deduped

    async def _fetch_positions_history(self, start_ms: int, end_ms: int) -> List[Dict[str, object]]:
        """Fetch closed-PnL records in explicit contiguous time windows.

        Bybit implicitly searches only ``endTime - 7 days`` when ``endTime`` is
        supplied without ``startTime``.  Each explicit window is therefore
        bounded below the seven-day limit and fully cursor-paginated before the
        next older window begins.
        """
        results: Dict[str, Dict[str, object]] = {}  # Dedupe by orderId
        max_fetches = 500
        fetch_count = 0
        current_end = int(end_ms)
        while current_end >= start_ms:
            window_start = max(int(start_ms), current_end - self._max_span_ms)
            cursor: str | None = None
            seen_cursors: set[str] = set()
            while True:
                if fetch_count >= max_fetches:
                    raise RuntimeError(
                        "BybitFetcher._fetch_positions_history: "
                        f"max fetches reached ({max_fetches})"
                    )
                params: Dict[str, object] = {
                    "category": "linear",
                    "limit": self.position_limit,
                    "startTime": int(window_start),
                    "endTime": int(current_end),
                }
                if cursor is not None:
                    params["cursor"] = cursor
                fetch_count += 1
                response = await self.api.private_get_v5_position_closed_pnl(params)
                result = response.get("result", {})
                batch = result.get("list", [])
                if batch:
                    self._process_closed_pnl_batch(batch, start_ms, results)

                next_cursor = str(result.get("nextPageCursor") or "")
                if not next_cursor:
                    break
                if next_cursor in seen_cursors:
                    raise RuntimeError(
                        "BybitFetcher._fetch_positions_history: "
                        f"repeated cursor in window {_format_ms(window_start)}.."
                        f"{_format_ms(current_end)}"
                    )
                seen_cursors.add(next_cursor)
                cursor = next_cursor

            if window_start <= start_ms:
                break
            current_end = window_start - 1

        logger.debug(
            "BybitFetcher._fetch_positions_history: fetched %d records in %d requests",
            len(results),
            fetch_count,
        )
        return list(results.values())

    def _process_closed_pnl_batch(
        self,
        batch: List[Dict[str, object]],
        start_ms: int,
        results: Dict[str, Dict[str, object]],
    ) -> None:
        """Process a batch of closed-pnl records and add to results dict."""
        for record in batch:
            updated_ts = int(record.get("updatedTime", 0))
            created_ts = int(record.get("createdTime", 0))
            order_id = record.get("orderId", "")

            # Skip records outside our time range or already processed
            if updated_ts < start_ms or order_id in results:
                continue

            # Convert Bybit symbol to CCXT format
            raw_symbol = record.get("symbol", "")
            ccxt_symbol = raw_symbol
            if hasattr(self.api, "markets") and self.api.markets:
                for market_symbol, market in self.api.markets.items():
                    if market.get("id") == raw_symbol:
                        ccxt_symbol = market_symbol
                        break

            results[order_id] = {
                "info": record,
                "symbol": ccxt_symbol,
                "timestamp": created_ts,
                "datetime": datetime.fromtimestamp(created_ts / 1000, tz=timezone.utc).isoformat(),
                "lastUpdateTimestamp": updated_ts,
                "realizedPnl": float(record.get("closedPnl", 0)),
                "contracts": float(record.get("closedSize", 0)),
                "entryPrice": float(record.get("avgEntryPrice", 0)),
                "lastPrice": float(record.get("avgExitPrice", 0)),
                "leverage": float(record.get("leverage", 1)),
                "side": "long" if record.get("side", "").lower() == "sell" else "short",
            }

    def _combine(
        self,
        trades: List[Dict[str, object]],
        positions: List[Dict[str, object]],
        detail_cache: Dict[str, Tuple[str, str]],
    ) -> List[Dict[str, object]]:
        """Combine trades with positions_history to compute per-fill PnL.

        Strategy: For each close fill, use avgEntryPrice from its closed-pnl record
        to compute accurate PnL as: (exitPrice - avgEntryPrice) * closedSize * direction.

        This ensures each fill gets its correct PnL rather than distributing the
        total order PnL proportionally (which is incorrect when fills have different
        exit prices).
        """
        # Index closed-pnl records by orderId for fast lookup
        # Each close fill has its own closed-pnl record with avgEntryPrice
        pnl_by_order: Dict[str, Dict] = {}
        raw_pnl_by_order: Dict[str, Dict] = {}  # Keep original data for raw field
        for entry in positions:
            info = entry.get("info", {})
            order_id = str(info.get("orderId", entry.get("orderId", "")))
            if not order_id:
                continue
            pnl_by_order[order_id] = {
                "closedPnl": float(entry.get("realizedPnl") or info.get("closedPnl") or 0.0),
                "avgEntryPrice": float(info.get("avgEntryPrice") or 0.0),
                "avgExitPrice": float(info.get("avgExitPrice") or 0.0),
                "closedSize": float(info.get("closedSize") or entry.get("contracts") or 0.0),
                "closeFee": float(info.get("closeFee") or 0.0),
                "openFee": float(info.get("openFee") or 0.0),
                "side": str(info.get("side") or "").lower(),
                "symbol": entry.get("symbol") or info.get("symbol"),
            }
            raw_pnl_by_order[order_id] = dict(entry)

        events: List[Dict[str, object]] = []
        matched_count = 0
        computed_count = 0

        for trade in trades:
            event = self._normalize_trade(trade)
            order_id = event.get("order_id")
            cache_entry = detail_cache.get(event["id"])

            # Set pb_order_type from cache or client_order_id
            if cache_entry:
                event["client_order_id"], event["pb_order_type"] = cache_entry
                if not event["pb_order_type"]:
                    event["pb_order_type"] = "unknown"
            elif event["client_order_id"]:
                pb_type = custom_id_to_snake(event["client_order_id"])
                event["pb_order_type"] = pb_type or "unknown"
            else:
                event["pb_order_type"] = "unknown"

            # Compute PnL for close fills using avgEntryPrice
            closed_size = float(event.get("closed_size", 0))
            if closed_size > 0 and order_id and order_id in pnl_by_order:
                pnl_record = pnl_by_order[order_id]
                avg_entry = pnl_record["avgEntryPrice"]
                exit_price = event["price"]
                position_side = event["position_side"]

                if avg_entry > 0 and exit_price > 0:
                    # Compute gross PnL based on position direction
                    # Long close (sell): profit if exit > entry
                    # Short close (buy): profit if entry > exit
                    if position_side == "long":
                        gross_pnl = (exit_price - avg_entry) * closed_size
                    else:
                        gross_pnl = (avg_entry - exit_price) * closed_size

                    event["pnl"] = gross_pnl
                    computed_count += 1
                else:
                    # Bybit closedPnl is net. Without entry/exit basis we cannot
                    # convert it to the canonical gross-PnL contract.
                    event["pnl"] = 0.0
                    event["pnl_status"] = "pending"
                    event["pnl_source"] = PNL_SOURCE_PENDING
                    if order_id in raw_pnl_by_order:
                        event["raw"].append(
                            {
                                "source": "positions_history",
                                "data": raw_pnl_by_order[order_id],
                            }
                        )
                    events.append(event)
                    continue

                matched_count += 1
                event["pnl_status"] = "complete"

                # Append positions_history (closed-pnl) data to raw field
                if order_id in raw_pnl_by_order:
                    event["raw"].append(
                        {
                            "source": "positions_history",
                            "data": raw_pnl_by_order[order_id],
                        }
                    )
            elif closed_size > 0:
                event["pnl_status"] = "pending"

            events.append(event)

        if matched_count > 0:
            logger.debug(
                "[fills] PnL computed for %d/%d close fills using avgEntryPrice",
                computed_count,
                matched_count,
            )

        return events

    @classmethod
    def expand_cached_executions(cls, events):
        """Recover individual fills when retained executions identify every child."""
        counts = defaultdict(int)
        for event in events:
            for identity in event["source_ids"]:
                counts[identity] += 1
        expanded = []
        decoder = cls(None)
        for event in events:
            identities = set(event["source_ids"])
            if len(identities) < 2 or any(counts[key] > 1 for key in identities):
                expanded.append(event)
                continue
            raw = _normalize_raw_field(event.get("raw"))
            trades = [r["data"] for r in raw if r.get("source") == "fetch_my_trades"]
            positions = [r["data"] for r in raw if r.get("source") == "positions_history"]
            trade_ids = {str(t.get("id") or (t.get("info") or {}).get("execId")) for t in trades}
            if trade_ids != identities or len(trades) != len(identities):
                expanded.append(event)
                continue
            for child in decoder._combine(trades, positions, {}):
                child["c_mult"] = event["c_mult"]
                child["provenance"] = event.get("provenance")
                expanded.append(child)
        return expanded

    @staticmethod
    def _normalize_trade(trade: Dict[str, object]) -> Dict[str, object]:
        info = trade.get("info", {})
        order_id = str(info.get("orderId", trade.get("order")))
        trade_id = str(trade.get("id") or info.get("execId") or order_id)
        timestamp = _fill_int(trade.get("timestamp") or info.get("execTime", 0))
        qty = _fill_float(trade.get("amount") or info.get("execQty", 0.0))
        side = str(trade.get("side") or info.get("side", "")).lower()
        price = _fill_float(trade.get("price") or info.get("execPrice", 0.0))
        closed_size = _fill_float(info.get("closedSize") or info.get("closeSize") or 0.0)
        position_side = BybitFetcher._determine_position_side(side, closed_size)
        pnl = _fill_float(trade.get("pnl") or 0.0)
        client_order_id = info.get("orderLinkId") or trade.get("clientOrderId")
        fee = trade.get("fees") or trade.get("fee")
        symbol = trade.get("symbol") or info.get("symbol")

        # CCXT attaches a page cursor to one execution. Pagination has already
        # consumed it, and changing page boundaries must leave fill evidence intact.
        raw_trade = dict(trade)
        if "nextPageCursor" in info:
            raw_trade["info"] = {k: v for k, v in info.items() if k != "nextPageCursor"}

        return {
            "id": trade_id,
            "source_ids": [trade_id],
            "order_id": order_id,
            "timestamp": timestamp,
            "datetime": _fill_datetime(timestamp),
            "symbol": symbol,
            "side": side,
            "qty": abs(qty),
            "price": price,
            "pnl": pnl,
            "pnl_status": "pending" if closed_size > 0 else "complete",
            "fees": fee,
            "pb_order_type": "",
            "position_side": position_side,
            "client_order_id": client_order_id or "",
            "closed_size": closed_size,  # For PnL computation
            "raw": [{"source": "fetch_my_trades", "data": raw_trade}],
        }

    @staticmethod
    def _determine_position_side(side: str, closed_size: float) -> str:
        if side == "buy":
            return "short" if closed_size else "long"
        if side == "sell":
            return "long" if closed_size else "short"
        return "long"

    @staticmethod
    def _now_ms() -> int:
        return int(datetime.now(tz=timezone.utc).timestamp() * 1000)


class HyperliquidFetcher(BaseFetcher):
    """Fetches fill events via ccxt.fetch_my_trades for Hyperliquid."""

    def __init__(
        self,
        api,
        *,
        trade_limit: int = 500,
        symbol_resolver: Optional[Callable[[Optional[str]], str]] = None,
    ) -> None:
        self.api = api
        self.trade_limit = max(1, trade_limit)
        self._symbol_resolver = symbol_resolver

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        params: Dict[str, object] = {"limit": self.trade_limit}
        if since_ms is not None:
            params["since"] = int(since_ms)

        collected: Dict[str, Dict[str, object]] = {}
        max_fetches = 200
        fetch_count = 0

        prev_params = None
        rate_limit_retries = 0
        max_rate_limit_retries = 5
        while True:
            check_params = dict(params)
            check_params["_page"] = fetch_count
            new_key = _check_pagination_progress(
                prev_params,
                check_params,
                "HyperliquidFetcher.fetch",
            )
            if new_key is None:
                break
            prev_params = new_key
            try:
                trades = await self.api.fetch_my_trades(
                    since=params.get("since"),
                    limit=self.trade_limit,
                    params={},
                )
            except RateLimitExceeded as exc:
                if float(getattr(exc, "retry_after_seconds", 0.0) or 0.0) > 0.0:
                    # Honor explicit exchange Retry-After at the owner/backoff boundary
                    # instead of burning internal retries and dropping the header.
                    raise
                rate_limit_retries += 1
                if rate_limit_retries >= max_rate_limit_retries:
                    msg = (
                        "HyperliquidFetcher.fetch: too many consecutive rate-limit retries "
                        f"({rate_limit_retries}/{max_rate_limit_retries}); aborting fetch"
                    )
                    logger.warning("%s", msg)
                    raise RateLimitExceeded(msg) from exc
                logger.debug(
                    "HyperliquidFetcher.fetch: rate limit exceeded (retry %d/%d), sleeping error_type=%s",
                    rate_limit_retries,
                    max_rate_limit_retries,
                    bounded_exception_type(exc),
                )
                await asyncio.sleep(min(30.0, 2.0 ** rate_limit_retries))
                # Reset prev_params so the retry is not flagged as repeated
                prev_params = None
                continue
            rate_limit_retries = 0
            fetch_count += 1
            if fetch_count > 1:
                logger.debug(
                    "HyperliquidFetcher.fetch: fetch #%d since=%s size=%d",
                    fetch_count,
                    _format_ms(params.get("since")),
                    len(trades) if trades else 0,
                )
            if not trades:
                break
            for trade in trades:
                ts = self._trade_timestamp(trade)
                if (since_ms is not None and ts < since_ms) or (
                    until_ms is not None and ts > until_ms
                ) or _hyperliquid_is_spot_fill(trade):
                    continue
                for event in self._normalize_trade_components(trade):
                    previous = collected.get(event["id"])
                    if previous is not None and not _same_nested_fill_evidence(previous, event):
                        raise FillEventDataError("conflicting Hyperliquid execution identity")
                    collected[event["id"]] = event
            if len(trades) < self.trade_limit:
                break
            last_ts = self._trade_timestamp(trades[-1])
            if until_ms is not None and last_ts > until_ms:
                break
            if params.get("since") is not None and last_ts <= params["since"]:
                raise AuthoritativeSurfaceUnavailable(
                    "fills", "Hyperliquid full fill page made no timestamp progress"
                )
            params["since"] = last_ts
            if fetch_count >= max_fetches:
                raise AuthoritativeSurfaceUnavailable(
                    "fills",
                    "HyperliquidFetcher.fetch: incomplete history after "
                    f"pagination cap ({max_fetches})"
                )

        # Hyperliquid's startPosition is per execution. Preserve those component
        # boundaries: coalescing same-side fills can merge disjoint links from an
        # alternating same-millisecond position chain.
        events = sorted(collected.values(), key=lambda ev: ev["timestamp"])
        # Note: psize/pprice annotation is done centrally in FillEventsManager.refresh()

        for event in events:
            cache_entry = detail_cache.get(event["id"])
            if cache_entry:
                event["client_order_id"], event["pb_order_type"] = cache_entry
            elif event["client_order_id"]:
                event["pb_order_type"] = custom_id_to_snake(event["client_order_id"])
            else:
                event["pb_order_type"] = "unknown"
            if not event["pb_order_type"]:
                event["pb_order_type"] = "unknown"

        if on_batch and events:
            on_batch(events)

        return events

    @staticmethod
    def _trade_timestamp(trade: Dict[str, object]) -> int:
        info = trade.get("info") or {}
        timestamp = _fill_int(
            trade.get("timestamp")
            or info.get("time")
            or info.get("tradeTime")
            or info.get("updatedTime")
        )
        if timestamp <= 0:
            raise FillEventDataError("Hyperliquid fill timestamp must be positive")
        return timestamp

    @staticmethod
    def _normalize_trade(trade: Dict[str, object]) -> Dict[str, object]:
        """Normalize a singleton fill for legacy aggregate reconciliation."""
        events = HyperliquidFetcher._normalize_trade_components(trade)
        if len(events) != 1:
            raise FillEventDataError("Hyperliquid position flip requires both legs")
        return events[0]

    @staticmethod
    def _normalize_trade_components(
        trade: Dict[str, object], *, split_flips: bool = True,
    ) -> List[Dict[str, object]]:
        info = trade.get("info") or {}
        trade_id = str(trade.get("id") or info.get("tid") or "")
        if not trade_id:
            raise FillEventDataError("Hyperliquid fill lacks an execution ID")
        if info.get("tid") is not None and str(info["tid"]) != trade_id:
            raise FillEventDataError("Hyperliquid raw execution ID disagrees with CCXT")
        order_id = str(trade.get("order") or info.get("oid") or "")
        timestamp = HyperliquidFetcher._trade_timestamp(trade)
        symbol = str(trade.get("symbol") or info.get("symbol") or info.get("coin") or "")
        if not symbol:
            raise FillEventDataError("Hyperliquid fill lacks a market symbol")
        side = _hyperliquid_trade_side(trade)
        price = _fill_float(info.get("px", trade.get("price")))
        if not math.isfinite(price) or price <= 0.0:
            raise FillEventDataError("invalid Hyperliquid fill price")
        if trade.get("price") is not None and not math.isclose(
            price, _fill_float(trade["price"]), rel_tol=1e-12, abs_tol=0.0
        ):
            raise FillEventDataError("Hyperliquid raw fill price disagrees with CCXT")
        pnl_raw = _hyperliquid_reported_pnl(trade)
        if isinstance(pnl_raw, bool):
            raise FillEventDataError("invalid Hyperliquid realized PnL")
        pnl = _fill_float(pnl_raw) if pnl_raw not in (None, "") else None
        if pnl is not None and not math.isfinite(pnl):
            raise FillEventDataError("invalid Hyperliquid realized PnL")

        fee = trade.get("fee")
        if info.get("builderFee") is not None and info.get("fee") is not None:
            # The native total already includes the builder fee. CCXT versions
            # that add it again must not double charge the execution.
            fee = {"currency": info.get("feeToken"), "cost": info["fee"]}
        elif fee is None or (isinstance(fee, (dict, list, tuple)) and not fee):
            fee = {"currency": info.get("feeToken"), "cost": info.get("fee")}

        event = {
            "id": trade_id,
            "order_id": order_id,
            "timestamp": timestamp,
            "datetime": _fill_datetime(timestamp),
            "symbol": symbol,
            "side": side,
            "price": price,
            "fees": fee,
            "pb_order_type": "",
            "client_order_id": str(
                trade.get("clientOrderId") or info.get("cloid") or info.get("clOrdId") or ""
            ),
            "raw": [{"source": "fetch_my_trades", "data": trade}],
            "c_mult": _fill_float(info.get("contractMultiplier") or info.get("multiplier") or 1.0),
        }

        sizes = _hyperliquid_signed_fill_sizes(trade)
        if sizes is None:
            # Older retained rows can carry an explicit direction without a
            # signed startPosition. Verify the complete action tuple.
            direction = str(info.get("dir") or "").lower()
            directions = {
                "open long": ("buy", "long", False),
                "open short": ("sell", "short", False),
                "close long": ("sell", "long", True),
                "close short": ("buy", "short", True),
            }
            evidence = directions.get(direction)
            if evidence is None or evidence[0] != side:
                raise FillEventDataError("Hyperliquid fill lacks position-side evidence")
            _, position_side, reducing = evidence
            qty = float(_hyperliquid_native_size(info.get("sz", trade.get("amount"))))
            if qty <= 0.0:
                raise FillEventDataError("Hyperliquid execution size must be positive")
            after = None
        else:
            before, delta = sizes
            after = before + delta
            qty = float(abs(delta))
            reducing = (before > 0 > delta) or (before < 0 < delta)
            position_side = (
                ("long" if before > 0 else "short") if reducing
                else ("long" if delta > 0 else "short")
            )
        if reducing and pnl is None:
            raise FillEventDataError("Hyperliquid reducing fill lacks realized PnL")
        if not reducing and pnl not in (None, 0.0):
            raise FillEventDataError("Hyperliquid opening fill has nonzero realized PnL")
        if not split_flips or sizes is None or not ((before > 0 > after) or (before < 0 < after)):
            return [{**event, "qty": qty, "pnl": pnl or 0.0, "position_side": position_side}]

        close_fees, open_fees = [], []
        close_ratio = float(abs(before / delta))
        for fee in _fee_entries(event["fees"]):
            if _fee_entry_has_reported_amount(fee):
                total = _fee_entry_signed_fee_paid(fee)
                close_fee = total * close_ratio
                fields = {"currency": _fee_entry_currency(fee), "rate": fee.get("rate")}
                close_fees.append({**fields, "fee_paid": close_fee})
                open_fees.append({**fields, "fee_paid": total - close_fee})
            else:
                close_fees.append(dict(fee))
                open_fees.append(dict(fee))
        events = []
        for piece, piece_size, piece_side, piece_pnl, entries in (
            ("close", abs(before), position_side, pnl, close_fees),
            ("open", abs(after), "long" if after > 0 else "short", 0.0, open_fees),
        ):
            event_id = f"{trade_id}:{piece}"
            events.append({
                **event,
                "id": event_id,
                "source_ids": [event_id],
                "qty": float(piece_size),
                "pnl": piece_pnl,
                "fees": entries,
                "position_side": piece_side,
                "raw": [{"source": "fetch_my_trades", "data": trade, "piece": piece}],
            })
        return events


class BitunixFetcher(BaseFetcher):
    """Fetch canonical Bitunix futures fills from its native trade history."""

    def __init__(self, api, *, trade_limit: int = 100) -> None:
        self.api = api
        self.trade_limit = max(1, min(100, int(trade_limit)))

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        params = {}
        if until_ms is not None:
            params["until"] = int(until_ms)
        trades = await self.api.fetch_my_trades(
            symbol=None,
            since=int(since_ms) if since_ms is not None else None,
            limit=self.trade_limit,
            params=params,
        )
        events = [self._normalize_trade(trade) for trade in trades]
        events.sort(key=lambda event: event["timestamp"])
        await self._enrich_client_order_ids(events, detail_cache)
        if on_batch and events:
            on_batch(events)
        for event in events:
            detail_cache[str(event["id"])] = (
                str(event.get("client_order_id") or ""),
                str(event.get("pb_order_type") or "unknown"),
            )
        return events

    async def _enrich_client_order_ids(
        self,
        events: List[Dict[str, object]],
        detail_cache: Dict[str, Tuple[str, str]],
    ) -> None:
        missing_by_order: Dict[
            Tuple[str, str], List[Dict[str, object]]
        ] = defaultdict(list)
        for event in events:
            cached = detail_cache.get(str(event["id"]))
            if cached:
                event["client_order_id"], event["pb_order_type"] = cached
            elif not event.get("client_order_id"):
                missing_by_order[
                    (str(event["order_id"]), str(event["symbol"]))
                ].append(event)

        semaphore = asyncio.Semaphore(4)

        async def fetch_detail(key: Tuple[str, str]):
            order_id, symbol = key
            try:
                async with semaphore:
                    order = await self.api.fetch_order(order_id, symbol)
            except OrderNotFound:
                return key, ""
            info = order.get("info") if isinstance(order, dict) else {}
            client_order_id = (
                str(order.get("clientOrderId") or "")
                if isinstance(order, dict)
                else ""
            )
            if not client_order_id and isinstance(info, dict):
                client_order_id = str(info.get("clientId") or "")
            return key, client_order_id

        if missing_by_order:
            results = await asyncio.gather(
                *(fetch_detail(key) for key in missing_by_order)
            )
            for key, client_order_id in results:
                pb_order_type = (
                    custom_id_to_snake(client_order_id)
                    if client_order_id
                    else "unknown"
                )
                for event in missing_by_order[key]:
                    event["client_order_id"] = client_order_id
                    event["pb_order_type"] = pb_order_type

        for event in events:
            if not event.get("pb_order_type"):
                event["pb_order_type"] = "unknown"

    @staticmethod
    def _normalize_trade(trade: Dict[str, object]) -> Dict[str, object]:
        info = trade.get("info") or {}
        trade_id = str(trade.get("id") or info.get("tradeId") or "")
        order_id = str(trade.get("order") or info.get("orderId") or "")
        timestamp = _fill_int(trade.get("timestamp") or info.get("ctime") or 0)
        symbol = str(trade.get("symbol") or "")
        side = str(trade.get("side") or "").lower()
        position_side = str(info.get("positionSide") or "").lower()
        if not trade_id or not order_id or timestamp <= 0 or not symbol:
            raise ValueError(
                "Bitunix fill is missing id, order id, timestamp, or symbol"
            )
        if side not in {"buy", "sell"}:
            raise ValueError(f"Bitunix fill has invalid side: {side!r}")
        if position_side not in {"long", "short"}:
            raise ValueError(
                f"Bitunix fill has invalid positionSide: {position_side!r}"
            )
        qty = abs(_fill_float(trade.get("amount") or info.get("qty") or 0.0))
        price = _fill_float(trade.get("price") or info.get("price") or 0.0)
        if "realizedPNL" not in info:
            raise ValueError("Bitunix fill is missing realizedPNL")
        pnl = _fill_float(info["realizedPNL"])
        if not all(math.isfinite(value) for value in (qty, price, pnl)):
            raise ValueError("Bitunix fill has non-finite qty, price, or realizedPNL")
        if qty <= 0.0 or price <= 0.0:
            raise ValueError("Bitunix fill has non-positive qty or price")
        client_order_id = str(
            trade.get("clientOrderId") or info.get("clientId") or ""
        )
        pb_order_type = (
            custom_id_to_snake(client_order_id) if client_order_id else "unknown"
        )
        return {
            "id": trade_id,
            "order_id": order_id,
            "timestamp": timestamp,
            "datetime": _fill_datetime(timestamp),
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "price": price,
            "pnl": pnl,
            "fees": trade.get("fees") or trade.get("fee"),
            "pb_order_type": pb_order_type,
            "position_side": position_side,
            "client_order_id": client_order_id,
            "raw": [{"source": "fetch_my_trades", "data": dict(trade)}],
            "c_mult": 1.0,
        }


class WeexFetcher(BaseFetcher):
    """Fetch canonical WEEX V3 futures fills through CCXT.

    WEEX limits fill queries to seven-day windows and 100 rows per request.
    Client order ids are not included in fill rows, so they are enriched from
    order details on a best-effort basis without discarding exchange-truth fills.
    """

    WINDOW_MS = 7 * 24 * 60 * 60 * 1000

    def __init__(
        self,
        api,
        *,
        trade_limit: int = 100,
        now_func: Optional[Callable[[], int]] = None,
    ) -> None:
        self.api = api
        self.trade_limit = max(1, min(100, int(trade_limit)))
        self._now_func = now_func or (
            lambda: int(datetime.now(tz=timezone.utc).timestamp() * 1000)
        )

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        end_ms = int(until_ms) if until_ms is not None else self._now_func()
        start_ms = (
            int(since_ms)
            if since_ms is not None
            else max(0, end_ms - self.WINDOW_MS + 1)
        )
        if start_ms > end_ms:
            return []

        collected: Dict[str, Dict[str, object]] = {}
        window_start = start_ms
        while window_start <= end_ms:
            window_end = min(end_ms, window_start + self.WINDOW_MS - 1)
            pending_windows = [(window_start, window_end)]
            while pending_windows:
                query_start, query_end = pending_windows.pop()
                trades = await self.api.fetch_my_trades(
                    symbol=None,
                    since=query_start,
                    limit=self.trade_limit,
                    params={"type": "swap", "until": query_end},
                )
                if not trades:
                    continue
                for trade in trades:
                    event = self._normalize_trade(trade)
                    if (
                        event["timestamp"] < query_start
                        or event["timestamp"] > query_end
                    ):
                        raise RuntimeError(
                            "WEEX fill endpoint returned a trade outside the requested window"
                        )
                    collected[event["id"]] = event
                if len(trades) < self.trade_limit:
                    continue
                if query_start >= query_end:
                    raise RuntimeError(
                        "WEEX fill history is saturated within one millisecond; "
                        "completeness cannot be proven"
                    )
                midpoint = query_start + (query_end - query_start) // 2
                # LIFO order keeps requests chronological while every split is
                # disjoint, so response ordering cannot create skipped fills.
                pending_windows.append((midpoint + 1, query_end))
                pending_windows.append((query_start, midpoint))
            window_start = window_end + 1

        events = sorted(collected.values(), key=lambda event: event["timestamp"])
        await self._enrich_client_order_ids(events, detail_cache)
        if on_batch and events:
            on_batch(events)
        return events

    @staticmethod
    def _normalize_trade(trade: Dict[str, object]) -> Dict[str, object]:
        info = trade.get("info") or {}
        trade_id = str(trade.get("id") or info.get("id") or "")
        order_id = str(trade.get("order") or info.get("orderId") or "")
        timestamp = _fill_int(trade.get("timestamp") or info.get("time") or 0)
        symbol = str(trade.get("symbol") or "")
        side = str(trade.get("side") or info.get("side") or "").lower()
        position_side = str(info.get("positionSide") or "").lower()
        if not trade_id or not order_id or timestamp <= 0 or not symbol:
            raise ValueError("WEEX fill is missing id, order id, timestamp, or symbol")
        if side not in {"buy", "sell"}:
            raise ValueError(f"WEEX fill has invalid side: {side!r}")
        if position_side not in {"long", "short"}:
            raise ValueError(
                f"WEEX fill has invalid positionSide: {position_side!r}"
            )
        client_order_id = str(
            trade.get("clientOrderId") or info.get("clientOrderId") or ""
        )
        qty = abs(_fill_float(trade.get("amount") or info.get("qty") or 0.0))
        price = _fill_float(trade.get("price") or info.get("price") or 0.0)
        if "realizedPnl" not in info:
            raise ValueError("WEEX fill is missing realizedPnl")
        pnl = _fill_float(info["realizedPnl"])
        if not all(math.isfinite(value) for value in (qty, price, pnl)):
            raise ValueError("WEEX fill has non-finite qty, price, or realizedPnl")
        if qty <= 0.0 or price <= 0.0:
            raise ValueError("WEEX fill has non-positive qty or price")
        return {
            "id": trade_id,
            "order_id": order_id,
            "timestamp": timestamp,
            "datetime": _fill_datetime(timestamp),
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "price": price,
            "pnl": pnl,
            "fees": trade.get("fees") or trade.get("fee"),
            "pb_order_type": (
                custom_id_to_snake(client_order_id) if client_order_id else ""
            ),
            "position_side": position_side,
            "client_order_id": client_order_id,
            "raw": [{"source": "fetch_my_trades", "data": dict(trade)}],
            "c_mult": 1.0,
        }

    async def _enrich_client_order_ids(
        self,
        events: List[Dict[str, object]],
        detail_cache: Dict[str, Tuple[str, str]],
    ) -> None:
        missing_by_order: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
        for event in events:
            cached = detail_cache.get(str(event["id"]))
            if cached:
                event["client_order_id"], event["pb_order_type"] = cached
            elif event.get("client_order_id"):
                event["pb_order_type"] = custom_id_to_snake(
                    str(event["client_order_id"])
                )
            else:
                missing_by_order[(str(event["order_id"]), str(event["symbol"]))].append(
                    event
                )

        semaphore = asyncio.Semaphore(4)

        async def fetch_detail(key: Tuple[str, str]):
            order_id, symbol = key
            async with semaphore:
                try:
                    order = await self.api.fetch_order(order_id, symbol)
                except Exception as exc:  # pragma: no cover - live endpoint dependent
                    logger.debug(
                        "WeexFetcher: fetch_order failed order=%s error_type=%s",
                        order_id,
                        bounded_exception_type(exc),
                    )
                    return key, ""
                info = order.get("info") if isinstance(order, dict) else {}
                client_order_id = ""
                if isinstance(order, dict):
                    client_order_id = str(order.get("clientOrderId") or "")
                if not client_order_id and isinstance(info, dict):
                    client_order_id = str(
                        info.get("clientOrderId") or info.get("origClientOrderId") or ""
                    )
                return key, client_order_id

        if missing_by_order:
            results = await asyncio.gather(
                *(fetch_detail(key) for key in missing_by_order),
                return_exceptions=False,
            )
            for key, client_order_id in results:
                pb_order_type = (
                    custom_id_to_snake(client_order_id)
                    if client_order_id
                    else "unknown"
                )
                for event in missing_by_order[key]:
                    event["client_order_id"] = client_order_id
                    event["pb_order_type"] = pb_order_type
                    detail_cache[str(event["id"])] = (
                        client_order_id,
                        pb_order_type,
                    )

        for event in events:
            if not event.get("pb_order_type"):
                event["pb_order_type"] = "unknown"
            detail_cache[str(event["id"])] = (
                str(event.get("client_order_id") or ""),
                str(event["pb_order_type"]),
            )


def _gateio_explicit_finite_pnl(value: object) -> Optional[float]:
    """Return a Gate.io finished-order pnl when the payload states a finite amount.

    Explicit zero is authoritative. Missing, blank, boolean, malformed, and
    non-finite values are not.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = float(text)
        except (TypeError, ValueError, OverflowError):
            return None
    elif isinstance(value, (int, float)):
        parsed = float(value)
    else:
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _gateio_trade_info(trade: Dict[str, object]) -> Dict[str, object]:
    info = trade.get("info")
    return info if isinstance(info, dict) else {}


def _gateio_reducing_order_id(trade: Dict[str, object]) -> Optional[str]:
    """Return the finished-order id for a reducing trade, else None.

    An empty string means the trade reduces a position but names no order.
    Gate.io ``close_size`` is negative when closing a long and positive when
    closing a short. Either nonzero value is reducing. Raw trade rows have no
    ``is_reduce_only``.
    """
    info = _gateio_trade_info(trade)
    close_size = _fill_float(info.get("close_size", 0))
    reduce_only = bool(
        trade.get("reduceOnly")
        or info.get("is_reduce_only")
        or info.get("reduce_only")
        or info.get("reduceOnly")
    )
    if not (abs(close_size) > 0 or reduce_only):
        return None
    return str(trade.get("order") or info.get("order_id") or "")


GATEIO_MAX_WORKING_ORDER_LOOKUPS = 20


def _gateio_order_filled_qty(order_info: Dict[str, object]) -> Optional[float]:
    """Return a Gate.io futures order's filled contracts from raw ``size``/``left``.

    ``left`` is zero or has the sign of ``size``; an opposite sign is contradictory.
    """
    size = _gateio_explicit_finite_pnl(order_info.get("size"))
    left = _gateio_explicit_finite_pnl(order_info.get("left"))
    if size is None or left is None:
        return None
    if left != 0 and (size > 0) != (left > 0):
        return None
    filled = abs(size) - abs(left)
    return filled if filled > 0 else None


def _gateio_order_is_working_partial(order: object, order_id: str, symbol: str) -> bool:
    """Return True when a fetched order is the named open order with a partial fill.

    A resting remainder (nonzero ``left``) is required; an open order with nothing
    left is contradictory.
    """
    if not isinstance(order, dict):
        return False
    info = order.get("info")
    if not isinstance(info, dict):
        return False
    if str(order.get("id") or "") != order_id or str(info.get("id") or "") != order_id:
        return False
    if str(order.get("symbol") or "") != symbol:
        return False
    if str(order.get("status") or "") != "open" or str(info.get("status") or "") != "open":
        return False
    left = _gateio_explicit_finite_pnl(info.get("left"))
    if left is None or left == 0:
        return False
    return _gateio_order_filled_qty(info) is not None


class GateioFetcher(BaseFetcher):
    """Fetches fill events for Gate.io using trades + order PnL.

    Uses the my_trades_timerange endpoint for fill-level data (fees, exact prices)
    since the standard my_trades endpoint has a 7-day hard limit. Uses
    fetch_closed_orders for PnL. Distributes order-level PnL across fills in
    proportion to the order's total filled quantity, so a fetch window holding only
    some of an order's fills never receives the whole order's PnL. A reducing fill
    stays pending unless its finished order states an explicit finite pnl,
    including zero. A reducing order missing from an incomplete closed-order scan
    is unavailable unless a per-order lookup proves it is still open with a
    partial fill; that working partial close stays pending until it finishes.
    """

    def __init__(
        self,
        api,
        *,
        trade_limit: int = 100,
        now_func: Optional[Callable[[], int]] = None,
    ) -> None:
        self.api = api
        self.trade_limit = max(1, min(100, trade_limit))
        self._now_func = now_func or (lambda: int(datetime.now(tz=timezone.utc).timestamp() * 1000))

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        logger.debug(
            "GateioFetcher.fetch: start (since=%s, until=%s)",
            _format_ms(since_ms),
            _format_ms(until_ms),
        )

        # Step 1: Fetch trades (fill-level data with fees)
        trades = await self._fetch_trades(since_ms, until_ms)
        if not trades:
            logger.debug("GateioFetcher.fetch: no trades found")
            return []

        # Step 2: Collect unique order IDs. Only reducing orders must be present
        # before this scan can certify PnL; entry orders may be absent.
        order_ids: set[str] = set()
        reducing_order_ids: set[str] = set()
        reducing_order_symbols: Dict[str, set[str]] = defaultdict(set)
        for t in trades:
            info = _gateio_trade_info(t)
            oid = str(t.get("order") or info.get("order_id") or "")
            if oid:
                order_ids.add(oid)
            reducing_id = _gateio_reducing_order_id(t)
            if reducing_id:
                reducing_order_ids.add(reducing_id)
                reducing_order_symbols[reducing_id].add(str(t.get("symbol") or ""))

        # Step 3: Fetch closed orders for PnL
        orders_by_id = await self._fetch_orders_for_pnl(
            order_ids, reducing_order_ids, reducing_order_symbols
        )

        # Step 4: Merge trades with order PnL
        events = self._merge_trades_with_orders(trades, orders_by_id, detail_cache)

        # Filter by time bounds
        if since_ms is not None:
            events = [ev for ev in events if ev["timestamp"] >= since_ms]
        if until_ms is not None:
            events = [ev for ev in events if ev["timestamp"] <= until_ms]

        ordered = sorted(events, key=lambda ev: ev["timestamp"])

        if on_batch and ordered:
            on_batch(ordered)

        logger.debug(
            "GateioFetcher.fetch: done (events=%d, trades=%d, orders=%d)",
            len(ordered),
            len(trades),
            len(orders_by_id),
        )
        return ordered

    async def _fetch_trades(
        self, since_ms: Optional[int], until_ms: Optional[int]
    ) -> List[Dict[str, object]]:
        """Fetch trades using the my_trades_timerange endpoint.

        The standard my_trades endpoint has a ~7 day hard limit, so we use
        the timerange endpoint which allows fetching historical data by
        specifying from/to timestamps.
        """
        now_ms = self._now_func()
        # Default to 30 days if no since_ms provided
        default_lookback_ms = 30 * 24 * 60 * 60 * 1000
        from_s = int((since_ms or (now_ms - default_lookback_ms)) / 1000)
        to_s = int((until_ms or now_ms) / 1000)

        collected: Dict[str, Dict[str, object]] = {}
        max_fetches = 400
        fetch_count = 0
        offset = 0
        consecutive_rate_limits = 0

        while fetch_count < max_fetches:
            fetch_count += 1
            try:
                # Use the timerange endpoint directly via CCXT's private API
                batch = await self.api.private_futures_get_settle_my_trades_timerange(
                    {
                        "settle": "usdt",
                        "from": from_s,
                        "to": to_s,
                        "limit": self.trade_limit,
                        "offset": offset,
                    }
                )
                consecutive_rate_limits = 0
            except RateLimitExceeded as exc:
                consecutive_rate_limits += 1
                sleep_time = min(2**consecutive_rate_limits, 30)
                logger.debug(
                    "GateioFetcher._fetch_trades: rate-limited error_type=%s; sleeping %.1fs",
                    bounded_exception_type(exc),
                    sleep_time,
                )
                await asyncio.sleep(sleep_time)
                continue
            except Exception as exc:
                # Check if it's a rate limit error in disguise
                if exception_text_contains(
                    exc, ("TOO_MANY_REQUESTS",), case_sensitive=True
                ):
                    consecutive_rate_limits += 1
                    sleep_time = min(2**consecutive_rate_limits, 30)
                    logger.debug(
                        "GateioFetcher._fetch_trades: rate-limited error_type=%s; sleeping %.1fs",
                        bounded_exception_type(exc),
                        sleep_time,
                    )
                    await asyncio.sleep(sleep_time)
                    continue
                raise

            if fetch_count > 1:
                logger.info(
                    "GateioFetcher._fetch_trades: fetch #%d offset=%s size=%d",
                    fetch_count,
                    offset,
                    len(batch) if batch else 0,
                )

            if not batch:
                break

            for raw_trade in batch:
                # Convert raw Gate.io response to CCXT-like format
                trade = self._normalize_raw_trade(raw_trade)
                ts = trade.get("timestamp", 0)
                # Skip trades outside time bounds (safety check)
                if since_ms is not None and ts < since_ms:
                    continue
                if until_ms is not None and ts > until_ms:
                    continue
                trade_id = str(trade.get("id") or "")
                if trade_id:
                    collected[trade_id] = trade

            if len(batch) < self.trade_limit:
                break

            offset += self.trade_limit
            # Small delay to avoid rate limits
            await asyncio.sleep(0.15)

        else:
            raise RuntimeError(
                "GateioFetcher._fetch_trades: incomplete history after "
                f"pagination cap ({max_fetches})"
            )

        return list(collected.values())

    def _normalize_raw_trade(self, raw: Dict[str, object]) -> Dict[str, object]:
        """Convert raw Gate.io my_trades_timerange response to CCXT-like format.

        Raw format from my_trades_timerange:
            price, text, fee, create_time (float seconds), point_fee,
            trade_id, contract, role, order_id, size, close_size, biz_info, amend_text

        CCXT-like format expected by _normalize_trade:
            id, order, timestamp, symbol, side, amount, price, fee, info
        """
        # Parse timestamp from float seconds to ms
        create_time = raw.get("create_time", 0)
        timestamp_ms = _fill_int(_fill_float(create_time) * 1000) if create_time else 0

        # Get contract and convert to CCXT symbol format (e.g., BNB_USDT -> BNB/USDT:USDT)
        contract = str(raw.get("contract") or "")
        symbol = contract.replace("_", "/") + ":USDT" if contract else ""
        c_mult = _market_contract_size(self.api, symbol=symbol, market_id=contract)

        # Determine side from size sign (positive = buy, negative = sell)
        size = _fill_float(raw.get("size") or 0)
        side = "buy" if size >= 0 else "sell"

        # Build fee structure
        fee_cost = _fill_float(raw.get("fee") or 0)
        fee = {"cost": fee_cost, "currency": "USDT"} if fee_cost else None

        return {
            "id": str(raw.get("trade_id") or raw.get("id") or ""),
            "order": str(raw.get("order_id") or ""),
            "timestamp": timestamp_ms,
            "symbol": symbol,
            "side": side,
            "amount": abs(size),
            "price": _fill_float(raw.get("price") or 0),
            "fee": fee,
            "c_mult": c_mult,
            "info": raw,  # Keep raw data for _normalize_trade to access
        }

    async def _fetch_orders_for_pnl(
        self,
        order_ids: set[str],
        reducing_order_ids: Optional[set[str]] = None,
        reducing_order_symbols: Optional[Dict[str, set[str]]] = None,
    ) -> Dict[str, Dict[str, object]]:
        """Fetch closed orders to get PnL data.

        ``order_ids`` stops the scan once every requested order is present.
        ``reducing_order_ids`` must be found before an empty page, a short page,
        or the pagination cap can return. A partial map is not complete history.
        The pinned CCXT scan lists only ``status=finished`` orders, so a reducing
        order still resting with a partial fill is absent. Such an order is
        accepted only when a per-order lookup proves it is open and partially
        filled; it stays out of the returned map, so its fills remain pending.
        """
        orders_by_id: Dict[str, Dict[str, object]] = {}
        max_fetches = 400
        fetch_count = 0
        params: Dict[str, object] = {"status": "finished", "limit": 100, "offset": 0}
        stop_reason = f"hit the pagination cap ({max_fetches})"

        while fetch_count < max_fetches:
            fetch_count += 1
            try:
                batch = await self.api.fetch_closed_orders(params=params)
            except RateLimitExceeded as exc:
                logger.debug(
                    "GateioFetcher._fetch_orders_for_pnl: rate-limited error_type=%s; sleeping",
                    bounded_exception_type(exc),
                )
                await asyncio.sleep(1.0)
                continue

            if not batch:
                stop_reason = "ended on an empty page"
                break

            for order in batch:
                oid = str(order.get("id") or "")
                if oid:
                    orders_by_id[oid] = order

            # Check if we've collected all needed orders
            if order_ids and order_ids.issubset(orders_by_id.keys()):
                stop_reason = ""
                break

            if len(batch) < 100:
                stop_reason = "ended on a short page"
                break

            params["offset"] = int(params.get("offset", 0)) + 100

        missing = sorted(
            oid for oid in (reducing_order_ids or ()) if oid not in orders_by_id
        )
        if missing:
            working = await self._prove_working_reducing_orders(
                missing, reducing_order_symbols or {}
            )
            unproven = [oid for oid in missing if oid not in working]
            if unproven:
                sample = ",".join(oid[:64] for oid in unproven[:3])
                raise AuthoritativeSurfaceUnavailable(
                    "fills",
                    "GateioFetcher._fetch_orders_for_pnl: finished-order scan "
                    f"{stop_reason or 'stopped before every reducing order was found'} "
                    f"left {len(unproven)} reducing order(s) without PnL or "
                    f"working-order proof (sample={sample})",
                )
            logger.debug(
                "GateioFetcher._fetch_orders_for_pnl: %d working partial close order(s) "
                "keep pending PnL",
                len(working),
            )

        return orders_by_id

    async def _prove_working_reducing_orders(
        self,
        missing: List[str],
        reducing_order_symbols: Dict[str, set[str]],
    ) -> set[str]:
        """Return missing reducing order ids proven open with a partial fill.

        Each proof is a per-order lookup of the exact id on its one trade symbol.
        A failed lookup is unavailable. Not-found, finished, cancelled, unfilled,
        mismatched, or unlooked-up orders stay unproven.
        """
        if len(missing) > GATEIO_MAX_WORKING_ORDER_LOOKUPS:
            return set()
        fetch_order = getattr(self.api, "fetch_order", None)
        if not callable(fetch_order):
            return set()
        proven: set[str] = set()
        for oid in missing:
            symbols = reducing_order_symbols.get(oid) or set()
            if len(symbols) != 1:
                continue
            symbol = next(iter(symbols))
            if not symbol:
                continue
            try:
                order = await fetch_order(oid, symbol)
            except OrderNotFound:
                continue
            except Exception as exc:
                raise AuthoritativeSurfaceUnavailable(
                    "fills",
                    "GateioFetcher._prove_working_reducing_orders: working-order "
                    f"lookup failed error_type={bounded_exception_type(exc)}",
                ) from exc
            if _gateio_order_is_working_partial(order, oid, symbol):
                proven.add(oid)
        return proven

    def _merge_trades_with_orders(
        self,
        trades: List[Dict[str, object]],
        orders_by_id: Dict[str, Dict[str, object]],
        detail_cache: Dict[str, Tuple[str, str]],
    ) -> List[Dict[str, object]]:
        """Merge trades with order-level PnL, distributing proportionally."""
        # Group trades by order_id
        trades_by_order: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for t in trades:
            oid = str(t.get("order") or t.get("info", {}).get("order_id") or "")
            trades_by_order[oid].append(t)

        events = []
        for order_id, order_trades in trades_by_order.items():
            order = orders_by_id.get(order_id, {})
            order_info = order.get("info", {}) if order else {}
            if not isinstance(order_info, dict):
                order_info = {}

            # Explicit finite pnl, including zero, is the only authoritative value.
            explicit_pnl = (
                _gateio_explicit_finite_pnl(order_info.get("pnl"))
                if "pnl" in order_info
                else None
            )
            order_pnl = explicit_pnl if explicit_pnl is not None else 0.0

            # Distribute over the order's whole filled quantity. The fetch window
            # may hold only some of its fills, e.g. after a working partial close
            # was published pending and the order finished later.
            window_qty = sum(abs(float(t.get("amount", 0))) for t in order_trades)
            order_filled = _gateio_order_filled_qty(order_info)
            total_qty = max(window_qty, order_filled or 0.0)

            for t in order_trades:
                event = self._normalize_trade(
                    t,
                    order,
                    order_pnl,
                    total_qty,
                    detail_cache,
                    pnl_authoritative=explicit_pnl is not None,
                )
                events.append(event)

        return events

    def _normalize_trade(
        self,
        trade: Dict[str, object],
        order: Dict[str, object],
        order_pnl: float,
        total_qty: float,
        detail_cache: Dict[str, Tuple[str, str]],
        *,
        pnl_authoritative: bool,
    ) -> Dict[str, object]:
        """Normalize a trade to the canonical fill event format."""
        info = trade.get("info", {}) or {}
        order_info = order.get("info", {}) if order else {}
        if not isinstance(order_info, dict):
            order_info = {}

        trade_id = str(trade.get("id") or info.get("trade_id") or "")
        order_id = str(trade.get("order") or info.get("order_id") or "")

        ts_raw = trade.get("timestamp") or info.get("create_time") or 0
        timestamp = _fill_int(_fill_number(_fill_float(ts_raw), ensure_millis))

        symbol = str(trade.get("symbol") or info.get("contract") or "")
        side = str(trade.get("side") or info.get("side") or "").lower()
        qty = abs(_fill_float(trade.get("amount") or info.get("size") or 0.0))
        price = _fill_float(trade.get("price") or info.get("price") or 0.0)
        fee = trade.get("fee")
        c_mult = _fill_float(trade.get("c_mult") or info.get("c_mult") or 1.0)

        # Distribute PnL proportionally
        proportion = qty / total_qty if total_qty > 0 else 0
        pnl = order_pnl * proportion

        # Get client order ID from trade or order
        client_order_id = str(
            info.get("text") or order.get("clientOrderId") or order_info.get("text") or ""
        )

        # Check detail cache first
        if trade_id and trade_id in detail_cache:
            client_order_id, pb_type = detail_cache[trade_id]
        else:
            pb_type = custom_id_to_snake(client_order_id) if client_order_id else "unknown"
            if trade_id and client_order_id:
                detail_cache[trade_id] = (client_order_id, pb_type)

        # Determine position side. Nonzero close_size covers both signs:
        # Gate.io reports a long close as negative and a short close as positive.
        close_size = _fill_float(info.get("close_size", 0))
        is_reducing_close = abs(close_size) > 0
        is_reduce_only = bool(
            order.get("reduceOnly", False)
            or order_info.get("is_reduce_only", False)
            or info.get("is_reduce_only", False)
            or info.get("reduce_only", False)
            or info.get("reduceOnly", False)
            or trade.get("reduceOnly", False)
        )
        is_close = is_reducing_close or is_reduce_only or abs(order_pnl) > 0
        position_side = self._determine_position_side(side, is_close)
        requires_finished_pnl = is_reducing_close or is_reduce_only

        event = {
            "id": trade_id,
            "order_id": order_id,
            "timestamp": timestamp,
            "datetime": _fill_datetime(timestamp) if timestamp else "",
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "price": price,
            "pnl": pnl,
            "fees": fee,
            "pb_order_type": pb_type or "unknown",
            "position_side": position_side,
            "client_order_id": client_order_id,
            "c_mult": c_mult,
            "raw": [{"source": "my_trades_timerange", "data": dict(trade)}],
        }
        if requires_finished_pnl:
            event["pnl_status"] = "complete" if pnl_authoritative else "pending"
            event["pnl_source"] = (
                PNL_SOURCE_AUTHORITATIVE if pnl_authoritative else PNL_SOURCE_PENDING
            )
        return event

    @staticmethod
    def _determine_position_side(side: str, is_close: bool) -> str:
        side = side.lower()
        if is_close:
            if side == "buy":
                return "short"
            if side == "sell":
                return "long"
        else:
            if side == "buy":
                return "long"
            if side == "sell":
                return "short"
        return "long"


class KucoinFetcher(BaseFetcher):
    """Fetches fill events for Kucoin by combining trade and position history."""

    def __init__(
        self, api, *, trade_limit: int = 1000, now_func: Optional[Callable[[], int]] = None
    ) -> None:
        self.api = api
        self.trade_limit = max(1, trade_limit)
        self._symbol_resolver = None
        self._now_func = now_func or (lambda: int(datetime.now(tz=timezone.utc).timestamp() * 1000))
        self.pnl_observations: List[PnlObservation] = []

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        fetch_started = time.time()
        self.pnl_observations = []
        logger.debug(
            "KucoinFetcher: fetching fill history since=%s until=%s",
            _format_ms(since_ms),
            _format_ms(until_ms),
        )
        trades = await self._fetch_trades(since_ms, until_ms)
        trade_elapsed = time.time() - fetch_started
        logger.log(
            logging.INFO if trade_elapsed >= 10.0 else logging.DEBUG,
            "KucoinFetcher: fetched %d trade events in %.1fs",
            len(trades),
            trade_elapsed,
        )
        if not trades:
            return []

        # Compute local realized PnL from trades. This is gross price PnL; fees
        # are stored separately as signed balance cashflow in fee_paid.
        local_pnls, _ = compute_realized_pnls_from_trades(trades)

        closes = [t for t in trades if _is_kucoin_close(t)]
        events: Dict[str, Dict[str, object]] = {}
        for t in trades:
            ev = dict(t)
            ev["fee_paid"] = signed_fee_paid_from_payload(ev)
            ev["pnl"] = local_pnls.get(ev["id"], 0.0)
            ev["pnl_status"] = "pending" if _is_kucoin_close(ev) else "complete"
            if ev["pnl_status"] == "pending":
                ev["pnl_source"] = PNL_SOURCE_PENDING
            events[ev["id"]] = ev

        if closes:
            ph_started = time.time()
            logger.debug(
                "KucoinFetcher: fetching positions history for %d close fills",
                len(closes),
            )
            ph_start_ms, ph_end_ms = self._positions_history_window(closes, self._now_func())
            ph = await self._fetch_positions_history(start_ms=ph_start_ms, end_ms=ph_end_ms)
            ph_elapsed = time.time() - ph_started
            logger.log(
                logging.INFO if ph_elapsed >= 10.0 else logging.DEBUG,
                "KucoinFetcher: fetched %d positions-history rows in %.1fs",
                len(ph), ph_elapsed,
            )
            self.pnl_observations = [
                obs for pos in ph if (obs := self._position_history_observation(pos)) is not None
            ]
            self._log_discrepancies(local_pnls, ph, trades)

        ordered = sorted(events.values(), key=lambda ev: ev["timestamp"])
        await self._enrich_with_order_details_bulk(ordered, detail_cache)
        if on_batch and ordered:
            on_batch(ordered)
        return ordered

    @staticmethod
    def _positions_history_window(
        closes: Sequence[Dict[str, object]], now_ms: int
    ) -> Tuple[int, int]:
        first_close_ts = int(closes[0]["timestamp"])
        last_close_ts = int(closes[-1]["timestamp"])
        start_ms = first_close_ts - 60_000
        minimum_end_ms = last_close_ts + 60_000
        lookahead_end_ms = last_close_ts + KUCOIN_POSITION_HISTORY_LOOKAHEAD_MS
        end_ms = min(max(minimum_end_ms, int(now_ms)), lookahead_end_ms)
        return start_ms, end_ms

    async def _fetch_trades(
        self, since_ms: Optional[int], until_ms: Optional[int]
    ) -> List[Dict[str, object]]:
        now_ms = self._now_func()
        until_ts = int(until_ms) if until_ms is not None else now_ms + 3_600_000
        since_ts = int(since_ms) if since_ms is not None else until_ts - 24 * 60 * 60 * 1000
        buffer_ms = int(24 * 60 * 60 * 1000 * 0.99)
        limit = min(self.trade_limit, 1000)

        collected: Dict[str, Dict[str, object]] = {}
        max_fetches = 400
        page = 1
        start_at = since_ts
        prev_params = None
        fetch_count = 0

        while start_at <= until_ts and fetch_count < max_fetches:
            fetch_count += 1
            end_at = min(start_at + buffer_ms, until_ts)
            params: Dict[str, object] = {
                "startAt": int(start_at),
                "endAt": int(end_at),
                "pageSize": limit,
                "currentPage": page,
            }
            key = _check_pagination_progress(prev_params, dict(params), "KucoinFetcher._fetch_trades")
            if key is None:
                break
            prev_params = key
            batch = await self.api.fetch_my_trades(params=params)
            if fetch_count > 1:
                logger.debug(
                    "KucoinFetcher._fetch_trades: fetch #%d startAt=%s endAt=%s size=%d",
                    fetch_count,
                    _format_ms(params["startAt"]),
                    _format_ms(params["endAt"]),
                    len(batch) if batch else 0,
                )
            if not isinstance(batch, list):
                raise AuthoritativeSurfaceUnavailable("fills", "KuCoin history page unavailable")

            batch_sorted = sorted(batch, key=lambda x: _fill_float(x.get("timestamp", 0)))
            for trade in batch_sorted:
                event = self._normalize_trade(trade)
                ts = event["timestamp"]
                if ts < since_ts or ts > until_ts:
                    continue
                key = (event.get("id") or "", event.get("order_id") or "")
                if not key[0] or key in collected:
                    raise AuthoritativeSurfaceUnavailable("fills", "KuCoin trade pages overlap")
                collected[key] = event

            if len(batch) >= limit:
                page += 1
                continue
            page = 1
            start_at = end_at + 1

        if start_at <= until_ts:
            raise AuthoritativeSurfaceUnavailable(
                "fills", "KucoinFetcher._fetch_trades: incomplete history after "
                f"{fetch_count} fetches"
            )

        return sorted(collected.values(), key=lambda ev: ev["timestamp"])

    async def _fetch_positions_history(self, start_ms: int, end_ms: int) -> List[Dict[str, object]]:
        results: Dict[str, Dict[str, object]] = {}
        max_fetches = 400
        fetch_count = 0
        buffer_ms = int(24 * 60 * 60 * 1000 * 0.99)
        limit = 200
        now_ms = self._now_func()
        until_ts = int(end_ms) if end_ms is not None else now_ms + 3_600_000
        since_ts = int(start_ms) if start_ms is not None else until_ts - 24 * 60 * 60 * 1000

        page = 1
        start_at = since_ts
        prev_params = None
        while start_at <= until_ts and fetch_count < max_fetches:
            end_at = min(start_at + buffer_ms, until_ts)
            params: Dict[str, object] = {"from": int(start_at), "to": int(end_at), "limit": limit, "pageId": page}
            key = _check_pagination_progress(
                prev_params, dict(params), "KucoinFetcher._fetch_positions_history"
            )
            if key is None:
                break
            prev_params = key
            fetch_count += 1
            batch = await self.api.fetch_positions_history(params=params)
            if fetch_count > 1:
                logger.debug(
                    "KucoinFetcher._fetch_positions_history: fetch #%d from=%s to=%s size=%d",
                    fetch_count,
                    _format_ms(params.get("from")),
                    _format_ms(params.get("to")),
                    len(batch) if batch else 0,
                )
            if not isinstance(batch, list):
                raise AuthoritativeSurfaceUnavailable("fills", "KuCoin history page unavailable")
            batch_sorted = sorted(batch, key=lambda x: x.get("lastUpdateTimestamp", 0))
            for pos in batch_sorted:
                close_id = str(pos.get("info", {}).get("closeId") or pos.get("id") or "")
                if not close_id or close_id in results:
                    raise AuthoritativeSurfaceUnavailable("fills", "KuCoin position pages overlap")
                results[close_id] = pos
            if len(batch) >= limit:
                page += 1
                continue
            page = 1
            start_at = end_at + 1

        if start_at <= until_ts:
            raise AuthoritativeSurfaceUnavailable(
                "fills", "KucoinFetcher._fetch_positions_history: incomplete history after "
                f"{fetch_count} fetches"
            )

        return sorted(results.values(), key=lambda x: x.get("lastUpdateTimestamp", 0))

    @staticmethod
    def _kucoin_position_info(position: Dict[str, object]) -> Dict[str, object]:
        info = position.get("info", {})
        return info if isinstance(info, dict) else {}

    @classmethod
    def _kucoin_position_close_id(cls, position: Dict[str, object]) -> Optional[int]:
        info = cls._kucoin_position_info(position)
        raw = info.get("closeId")
        if raw is None and "positionId" not in info:
            raw = position.get("id")
        if raw is None:
            return None
        try:
            return int(str(raw))
        except (TypeError, ValueError):
            return None

    @classmethod
    def _kucoin_position_close_time(cls, position: Dict[str, object]) -> Optional[int]:
        info = cls._kucoin_position_info(position)
        for key in ("closeTime", "closingTime"):
            value = info.get(key)
            if value is None:
                continue
            try:
                return int(ensure_millis(float(value)))
            except (TypeError, ValueError, OverflowError):
                continue
        return None

    @classmethod
    def _kucoin_position_open_time(cls, position: Dict[str, object]) -> Optional[int]:
        info = cls._kucoin_position_info(position)
        for key in ("openTime", "creationTime"):
            value = info.get(key)
            if value is None:
                continue
            try:
                return int(ensure_millis(float(value)))
            except (TypeError, ValueError, OverflowError):
                continue
        return None

    @classmethod
    def _position_history_observation(
        cls, position: Dict[str, object]
    ) -> Optional[PnlObservation]:
        symbol = cls._position_history_symbol(position)
        if not symbol:
            return None
        close_id = cls._kucoin_position_close_id(position)
        source_id = str(close_id) if close_id is not None else ""
        close_time = cls._kucoin_position_close_time(position)
        open_time = cls._kucoin_position_open_time(position)
        try:
            update_time = int(position.get("lastUpdateTimestamp") or 0)
        except (TypeError, ValueError):
            update_time = None
        try:
            close_size_raw = position.get("contracts")
            if close_size_raw is None:
                close_size_raw = cls._kucoin_position_info(position).get("closeSize")
            close_size = float(close_size_raw) if close_size_raw is not None else None
        except (TypeError, ValueError):
            close_size = None
        return PnlObservation(
            scope="position_cycle",
            source="kucoin_positions_history",
            symbol=symbol,
            position_side=cls._position_history_side(position),
            realized_pnl=float(position.get("realizedPnl") or 0.0),
            source_id=source_id,
            update_time=update_time,
            open_time=open_time,
            close_time=close_time,
            close_size=close_size,
            raw=dict(position),
        )

    @staticmethod
    def _position_history_symbol(position: Dict[str, object]) -> str:
        sym = position.get("symbol")
        if sym:
            return str(sym)
        info = position.get("info", {})
        if isinstance(info, dict):
            sym = info.get("symbol") or info.get("contract")
            if sym:
                return str(sym)
        return ""

    @classmethod
    def _position_history_side(cls, position: Dict[str, object]) -> str:
        info = cls._kucoin_position_info(position)
        side = str(position.get("side") or info.get("side") or info.get("type") or "").lower()
        if "short" in side:
            return "short"
        return "long"

    def _log_discrepancies(
        self,
        local_pnls: Dict[str, float],
        positions: List[Dict[str, object]],
        trades: List[Dict[str, object]],
    ) -> None:
        if not positions or not local_pnls:
            return
        local_sum: Dict[str, float] = defaultdict(float)
        local_count: Dict[str, int] = defaultdict(int)
        local_close_count: Dict[str, int] = defaultdict(int)
        for trade in trades:
            trade_id = str(trade.get("id") or "")
            symbol = str(trade.get("symbol") or "")
            if not trade_id or not symbol or trade_id not in local_pnls:
                continue
            local_sum[symbol] += float(local_pnls[trade_id])
            local_count[symbol] += 1
            side = str(trade.get("side") or "").lower()
            position_side = str(trade.get("position_side") or "").lower()
            if (side == "sell" and position_side == "long") or (
                side == "buy" and position_side == "short"
            ):
                local_close_count[symbol] += 1

        remote_sum: Dict[str, float] = defaultdict(float)
        remote_count: Dict[str, int] = defaultdict(int)
        remote_first_ts: Dict[str, int] = {}
        remote_last_ts: Dict[str, int] = {}
        for p in positions:
            sym = self._position_history_symbol(p)
            if not sym:
                continue
            remote_sum[sym] += float(p.get("realizedPnl") or 0.0)
            remote_count[sym] += 1
            ts = int(p.get("lastUpdateTimestamp") or p.get("timestamp") or 0)
            if ts > 0:
                remote_first_ts[sym] = min(remote_first_ts.get(sym, ts), ts)
                remote_last_ts[sym] = max(remote_last_ts.get(sym, ts), ts)
        if not remote_sum:
            return

        local_total = sum(local_sum.values())
        remote_total = sum(remote_sum.values())
        all_symbols = sorted(set(local_sum) | set(remote_sum))
        symbol_rows = []
        for symbol in all_symbols:
            local = float(local_sum.get(symbol, 0.0))
            remote = float(remote_sum.get(symbol, 0.0))
            symbol_rows.append(
                {
                    "symbol": symbol,
                    "delta": local - remote,
                    "local": local,
                    "remote": remote,
                    "local_trades": int(local_count.get(symbol, 0)),
                    "local_closes": int(local_close_count.get(symbol, 0)),
                    "remote_positions": int(remote_count.get(symbol, 0)),
                    "remote_first_ts": int(remote_first_ts.get(symbol, 0)),
                    "remote_last_ts": int(remote_last_ts.get(symbol, 0)),
                }
            )
        symbol_rows.sort(key=lambda row: abs(float(row["delta"])), reverse=True)

        if abs(local_total - remote_total) > max(1e-8, 0.05 * (abs(remote_total) + 1e-8)):
            # Throttle: log once per hour, or immediately if delta changes significantly
            now = time.time()
            throttle_key = f"kucoin:{id(self.api)}"
            last_log = _pnl_discrepancy_last_log.get(throttle_key, 0.0)
            last_delta = _pnl_discrepancy_last_delta.get(throttle_key)
            current_delta = local_total - remote_total
            # Log if: (1) delta changed significantly, or (2) throttle window expired
            delta_changed = last_delta is None or abs(
                current_delta - last_delta
            ) > _PNL_DISCREPANCY_CHANGE_THRESHOLD * (abs(last_delta) + 1.0)
            time_since_last = now - last_log
            should_log = (
                delta_changed and time_since_last >= _PNL_DISCREPANCY_MIN_SECONDS
            ) or time_since_last >= _PNL_DISCREPANCY_THROTTLE_SECONDS
            if should_log:
                _pnl_discrepancy_last_log[throttle_key] = now
                _pnl_discrepancy_last_delta[throttle_key] = current_delta
                top = ", ".join(
                    f"{row['symbol']}:local={float(row['local']):.2f},"
                    f"history={float(row['remote']):.2f},delta={float(row['delta']):.2f}"
                    for row in symbol_rows[:3]
                )
                logger.debug(
                    "[pnl] KucoinFetcher: diagnostic trade-derived local sum %.2f differs from "
                    "authoritative positions_history %.2f (delta=%.2f) top=%s",
                    local_total,
                    remote_total,
                    current_delta,
                    top or "-",
                )
                for row in symbol_rows[:10]:
                    logger.debug(
                        "[pnl] KucoinFetcher reconciliation detail "
                        "symbol=%s local=%.8f positions_history=%.8f delta=%.8f "
                        "trade_events=%d close_fills=%d positions_history_rows=%d "
                        "history_window=%s..%s probable_causes=%s",
                        row["symbol"],
                        float(row["local"]),
                        float(row["remote"]),
                        float(row["delta"]),
                        int(row["local_trades"]),
                        int(row["local_closes"]),
                        int(row["remote_positions"]),
                        _format_ms(int(row["remote_first_ts"]) or None),
                        _format_ms(int(row["remote_last_ts"]) or None),
                        "KuCoin contract multiplier/PnL model mismatch, partial historical "
                        "trade window, unmatched close fills, or positions_history symbol mismatch",
                    )

    @staticmethod
    def _normalize_trade(trade: Dict[str, object]) -> Dict[str, object]:
        info = trade.get("info", {}) or {}
        trade_id = str(trade.get("id") or info.get("tradeId") or info.get("id") or "")
        order_id = str(trade.get("order") or info.get("orderId") or "")
        ts_raw = (
            info.get("tradeTime")
            or trade.get("timestamp")
            or info.get("createdAt")
            or info.get("updatedTime")
            or 0
        )
        timestamp = _fill_int(_fill_number(_fill_float(ts_raw), ensure_millis))
        if timestamp <= 0:
            raise FillEventDataError("KuCoin fill timestamp must be positive")
        symbol = str(trade.get("symbol") or "")
        side = str(trade.get("side") or info.get("side") or "").lower()
        qty = abs(_fill_float(trade.get("amount") or info.get("size") or info.get("amount") or 0.0))
        price = _fill_float(trade.get("price") or info.get("price") or 0.0)
        fee = trade.get("fees") or trade.get("fee")
        position_side, reduce_only = KucoinFetcher._explicit_position_side(trade, side)
        if position_side not in {"long", "short"}:
            close_fee_pay = _fill_float(info.get("closeFeePay") or 0.0)
            position_side = KucoinFetcher._determine_position_side(side, reduce_only, close_fee_pay)
        raw_payload = [{"source": "fetch_my_trades", "data": dict(trade)}]

        event = {
            "id": trade_id,
            "order_id": order_id,
            "timestamp": timestamp,
            "datetime": _fill_datetime(timestamp) if timestamp else "",
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "price": price,
            "pnl": 0.0,
            "fees": fee,
            "fee_paid": signed_fee_paid_from_fees(fee) if fee else 0.0,
            "pb_order_type": "",
            "position_side": position_side,
            "client_order_id": str(trade.get("clientOrderId") or info.get("clientOid") or ""),
            "raw": raw_payload,
        }
        if event["fee_paid"] == 0.0:
            event["fee_paid"] = signed_fee_paid_from_payload(event)
        return event

    @staticmethod
    def _explicit_position_side(trade: Dict[str, object], side: str) -> tuple[str, bool]:
        info = trade.get("info") or {}
        reduce_only = any(
            str(value).lower() == "true"
            for value in (trade.get("reduceOnly"), info.get("closeOrder"))
        )
        position_side = str(info.get("positionSide") or "").lower()
        if reduce_only and (side, position_side) in {("buy", "long"), ("sell", "short")}:
            raise FillEventDataError("KuCoin reduce-only fill contradicts positionSide")
        return position_side, reduce_only

    @staticmethod
    def _determine_position_side(side: str, reduce_only: bool, close_fee_pay: float) -> str:
        side = side.lower()
        if side == "buy":
            return "short" if close_fee_pay != 0.0 or reduce_only else "long"
        if side == "sell":
            return "long" if close_fee_pay != 0.0 or reduce_only else "short"
        return "long"

    async def _enrich_with_order_details_bulk(
        self, events: List[Dict[str, object]], detail_cache: Dict[str, Tuple[str, str]]
    ) -> None:
        """Enrich events with clientOid from order details.

        Optimized to:
        1. Check cache by both tradeId and orderId
        2. Group events by orderId to avoid duplicate fetch_order calls
        3. Share results across events with the same orderId
        """
        if events is None:
            return
        detail_cache = detail_cache or {}

        # Build an orderId -> clientOid lookup from cache (for events already enriched)
        order_id_cache: Dict[str, Tuple[str, str]] = {}

        # First pass: apply cached values and build orderId lookup
        for ev in events:
            ev_id = ev.get("id")
            order_id = ev.get("order_id")

            # Check cache by tradeId
            cached = detail_cache.get(ev_id) if ev_id else None
            if cached:
                ev["client_order_id"], ev["pb_order_type"] = cached
                # Also populate orderId cache for other events with same order
                if order_id:
                    order_id_cache[str(order_id)] = cached
                continue

            # Check if we already know this orderId's clientOid
            if order_id and str(order_id) in order_id_cache:
                client_oid, pb_type = order_id_cache[str(order_id)]
                ev["client_order_id"] = client_oid
                ev["pb_order_type"] = pb_type
                if ev_id:
                    detail_cache[ev_id] = (client_oid, pb_type)

        # Second pass: collect events that still need enrichment, grouped by orderId
        events_by_order: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for ev in events:
            has_client = bool(ev.get("client_order_id"))
            has_type = bool(ev.get("pb_order_type")) and ev["pb_order_type"] != "unknown"
            if has_client and has_type:
                continue
            order_id = ev.get("order_id")
            if not order_id:
                ev.setdefault("pb_order_type", "unknown")
                continue
            # Skip if we already fetched this orderId
            if str(order_id) in order_id_cache:
                client_oid, pb_type = order_id_cache[str(order_id)]
                ev["client_order_id"] = client_oid
                ev["pb_order_type"] = pb_type
                ev_id = ev.get("id")
                if ev_id:
                    detail_cache[ev_id] = (client_oid, pb_type)
                continue
            events_by_order[str(order_id)].append(ev)

        unique_orders = list(events_by_order.keys())
        if unique_orders:
            # Get symbol for each orderId (use first event's symbol)
            order_symbols = {oid: evs[0].get("symbol") for oid, evs in events_by_order.items()}

            # Limit concurrency to avoid overwhelming the API
            sem = asyncio.Semaphore(8)
            total = len(unique_orders)
            completed = 0
            last_log_time = time.time()
            log_interval = 5.0

            async def throttled_fetch(order_id: str) -> Tuple[str, Optional[Tuple[str, str]]]:
                nonlocal completed, last_log_time
                async with sem:
                    symbol = order_symbols.get(order_id)
                    result = await self._enrich_with_order_details(order_id, symbol)
                    completed += 1
                    now = time.time()
                    if total > 50 and (now - last_log_time >= log_interval):
                        last_log_time = now
                        pct = int(100 * completed / total)
                        logger.info(
                            "KucoinFetcher: enriching order details %d/%d (%d%%)",
                            completed,
                            total,
                            pct,
                        )
                    return order_id, result

            total_events = sum(len(evs) for evs in events_by_order.values())
            if total > 50:
                logger.info(
                    "KucoinFetcher: enriching %d events via %d unique orders (concurrency=8)...",
                    total_events,
                    total,
                )

            tasks = [throttled_fetch(oid) for oid in unique_orders]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            if total > 50:
                logger.info(
                    "KucoinFetcher: enrichment complete (%d orders, %d events)", total, total_events
                )

            # Apply results to all events sharing the same orderId
            for res in results:
                if isinstance(res, Exception):
                    continue
                order_id, detail = res
                if detail is None:
                    # Mark all events with this orderId as unknown
                    for ev in events_by_order.get(order_id, []):
                        ev.setdefault("pb_order_type", "unknown")
                    continue

                client_oid, pb_type = detail
                order_id_cache[order_id] = (client_oid, pb_type)

                # Apply to all events with this orderId
                for ev in events_by_order.get(order_id, []):
                    ev["client_order_id"] = client_oid or ev.get("client_order_id") or ""
                    ev["pb_order_type"] = pb_type or "unknown"
                    ev_id = ev.get("id")
                    if ev_id:
                        detail_cache[ev_id] = (ev["client_order_id"], ev["pb_order_type"])

        # Final pass: ensure all events have pb_order_type
        for ev in events:
            if not ev.get("pb_order_type"):
                ev["pb_order_type"] = "unknown"

    async def _enrich_with_order_details(
        self, order_id: Optional[str], symbol: Optional[str]
    ) -> Optional[Tuple[str, str]]:
        if not order_id:
            return None
        try:
            detail = await self.api.fetch_order(order_id, symbol)
        except Exception as exc:  # pragma: no cover - live API dependent
            logger.debug(
                "KucoinFetcher._enrich_with_order_details: fetch_order failed for %s error_type=%s",
                order_id,
                bounded_exception_type(exc),
            )
            return None
        info = detail.get("info") if isinstance(detail, dict) else detail
        if not isinstance(info, dict):
            return None
        client_oid = (
            detail.get("clientOrderId")
            or info.get("clientOrderId")
            or info.get("clientOid")
            or info.get("clientOid")
        )
        if not client_oid:
            return None
        client_oid = str(client_oid)
        return client_oid, custom_id_to_snake(client_oid)


# ---------------------------------------------------------------------------
# Utilities for Bitget integration
# ---------------------------------------------------------------------------


# OKX transaction-detail subtypes that explicitly identify a position side.
_OKX_FILL_SUBTYPE_POSITION_SIDES = {
    "3": ("buy", "long"),
    "4": ("sell", "short"),
    "5": ("sell", "long"),
    "6": ("buy", "short"),
    "100": ("sell", "long"),
    "101": ("buy", "short"),
    "104": ("sell", "long"),
    "105": ("buy", "short"),
    "125": ("sell", "long"),
    "126": ("buy", "short"),
    "206": ("buy", "long"),
    "207": ("sell", "short"),
    "208": ("sell", "long"),
    "209": ("buy", "short"),
    "272": ("buy", "long"),
    "273": ("sell", "short"),
    "274": ("sell", "long"),
    "275": ("buy", "short"),
    "326": ("buy", "long"),
    "327": ("sell", "short"),
    "328": ("sell", "long"),
    "329": ("buy", "short"),
}


def _okx_fill_timestamp(raw: Dict[str, object]) -> int:
    timestamp = _fill_int(raw.get("ts") or raw.get("fillTime"))
    if timestamp <= 0:
        raise FillEventDataError("OKX fill timestamp must be positive")
    return timestamp


def _okx_net_fill_position_side(raw: Dict[str, object], side: str, pnl: float) -> str:
    if side not in {"buy", "sell"}:
        raise FillEventDataError("OKX fill side must be buy or sell")
    opening_side, closing_side = ("long", "short") if side == "buy" else ("short", "long")
    reduce_only = raw.get("reduceOnly")
    if reduce_only not in (None, "") and str(reduce_only).lower() not in {"true", "false"}:
        raise FillEventDataError("OKX net fill has invalid reduceOnly evidence")
    if not math.isfinite(pnl) or raw.get("fillPnl") in (None, ""):
        raise FillEventDataError("OKX net fill requires explicit finite realized PnL")
    proves_close = str(reduce_only).lower() == "true" or pnl != 0.0

    subtype = _OKX_FILL_SUBTYPE_POSITION_SIDES.get(str(raw.get("subType") or ""))
    if subtype is not None:
        expected_side, position_side = subtype
        if expected_side != side or (proves_close and position_side == opening_side):
            raise FillEventDataError("OKX net fill has contradictory position-side evidence")
        return position_side
    if proves_close:
        return closing_side
    raise FillEventDataError("OKX net fill position side is unproven at zero realized PnL")


def _restore_cached_okx_net_position_sides(events: List[Dict[str, object]]) -> None:
    """Recheck cached side and reduction PnL evidence before replay."""
    for event in events:
        raw_fills = [
            item["data"]
            for item in _normalize_raw_field(event.get("raw"))
            if item.get("source") == "okx_fills" and isinstance(item.get("data"), dict)
        ]
        if not raw_fills:
            continue
        sides = set()
        try:
            for raw in raw_fills:
                side = str(raw.get("side") or "").lower()
                if side != event["side"]:
                    raise FillEventDataError("cached OKX fill side differs from its source")
                position_side = str(raw.get("posSide") or "").lower()
                if position_side == "net":
                    position_side = _okx_net_fill_position_side(
                        raw, side, _fill_float(raw.get("fillPnl"))
                    )
                if position_side not in {"long", "short"}:
                    raise FillEventDataError("cached OKX fill has invalid position-side evidence")
                if (side, position_side) in {("sell", "long"), ("buy", "short")}:
                    if isinstance(raw.get("fillPnl"), bool) or not math.isfinite(_fill_float(raw.get("fillPnl"))):
                        raise FillEventDataError("OKX reduction requires finite fillPnl")
                sides.add(position_side)
            if len(sides) != 1:
                raise FillEventDataError("cached OKX fill combines different position sides")
        except FillEventDataError as exc:
            raise FillEventCacheContractError(
                "cached OKX net fill position side cannot be reconstructed; "
                "quarantine and rebuild the cache from exchange fills"
            ) from exc
        event["position_side"] = sides.pop()


class OkxFetcher(BaseFetcher):
    """Fetches fill events from OKX using fills and fills-history endpoints.

    OKX provides all required fields in a single endpoint:
    - tradeId: unique fill identifier
    - fillPnl: realized PnL
    - posSide: position side (long/short/net)
    - clOrdId: client order ID (passivbot order type)
    - fillSz: fill quantity
    - fillPx: fill price

    Endpoints:
    - /api/v5/trade/fills: last 3 days (higher rate limit)
    - /api/v5/trade/fills-history: last 3 months (lower rate limit)

    Pagination: Returns newest first; use 'after' param with billId for backward pagination.
    """

    # 3 days in ms - threshold for choosing between /fills and /fills-history
    _THREE_DAYS_MS = 3 * 24 * 60 * 60 * 1000

    def __init__(
        self,
        api,
        *,
        trade_limit: int = 100,
        inst_type: str = "SWAP",
    ) -> None:
        self.api = api
        self.trade_limit = max(1, min(100, trade_limit))  # OKX max is 100
        self.inst_type = inst_type

    async def fetch(
        self,
        since_ms: Optional[int],
        until_ms: Optional[int],
        detail_cache: Dict[str, Tuple[str, str]],
        on_batch: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> List[Dict[str, object]]:
        now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
        until_ms = until_ms or now_ms

        # Determine which endpoint(s) to use based on time range
        three_days_ago = now_ms - self._THREE_DAYS_MS

        collected: Dict[str, Dict[str, object]] = {}
        max_fetches = 400
        fetch_count = 0

        logger.debug(
            "OkxFetcher.fetch: start (since=%s, until=%s)",
            _format_ms(since_ms),
            _format_ms(until_ms),
        )

        # If we need data older than 3 days, start with fills-history
        if since_ms is not None and since_ms < three_days_ago:
            # Use fills-history for older data
            fetch_count, collected = await self._fetch_from_endpoint(
                endpoint="history",
                since_ms=since_ms,
                until_ms=min(until_ms, three_days_ago),
                collected=collected,
                max_fetches=max_fetches,
                start_fetch_count=fetch_count,
                detail_cache=detail_cache,
            )

        # Use /fills for recent data (last 3 days)
        recent_since = max(since_ms or 0, three_days_ago) if since_ms else three_days_ago
        if until_ms > three_days_ago:
            fetch_count, collected = await self._fetch_from_endpoint(
                endpoint="recent",
                since_ms=recent_since if since_ms else None,
                until_ms=until_ms,
                collected=collected,
                max_fetches=max_fetches,
                start_fetch_count=fetch_count,
                detail_cache=detail_cache,
            )

        # Sort and filter results
        events = sorted(collected.values(), key=lambda ev: ev["timestamp"])

        # Apply time filters
        if since_ms is not None:
            events = [ev for ev in events if ev["timestamp"] >= since_ms]
        if until_ms is not None:
            events = [ev for ev in events if ev["timestamp"] <= until_ms]

        if on_batch and events:
            on_batch(events)

        # Coalesce duplicate events
        events = _coalesce_events(events)
        # Note: psize/pprice annotation is done centrally in FillEventsManager.refresh()

        # Apply pb_order_type from cache or derive from clOrdId
        for event in events:
            cache_entry = detail_cache.get(event["id"])
            if cache_entry:
                event["client_order_id"], event["pb_order_type"] = cache_entry
            elif event["client_order_id"]:
                event["pb_order_type"] = custom_id_to_snake(event["client_order_id"])
            else:
                event["pb_order_type"] = "unknown"
            if not event["pb_order_type"]:
                event["pb_order_type"] = "unknown"

        logger.debug(
            "OkxFetcher.fetch: done (events=%d, fetches=%d)",
            len(events),
            fetch_count,
        )
        return events

    async def _fetch_from_endpoint(
        self,
        endpoint: str,
        since_ms: Optional[int],
        until_ms: int,
        collected: Dict[str, Dict[str, object]],
        max_fetches: int,
        start_fetch_count: int,
        detail_cache: Dict[str, Tuple[str, str]],
    ) -> Tuple[int, Dict[str, Dict[str, object]]]:
        """Fetch fills from either /fills (recent) or /fills-history (history) endpoint."""
        fetch_count = start_fetch_count
        visited_cursors = set()
        retries = 0
        after_cursor: Optional[str] = None

        endpoint_name = "fills" if endpoint == "recent" else "fills-history"
        logger.debug(
            "OkxFetcher: using /%s endpoint (since=%s, until=%s)",
            endpoint_name,
            _format_ms(since_ms),
            _format_ms(until_ms),
        )

        while fetch_count < max_fetches:
            params: Dict[str, object] = {
                "instType": self.inst_type,
                "limit": str(self.trade_limit),
            }

            # Time windowing
            if since_ms is not None:
                params["begin"] = str(since_ms)
            if until_ms is not None:
                params["end"] = str(until_ms)

            # Pagination cursor
            if after_cursor:
                params["after"] = after_cursor

            try:
                if endpoint == "recent":
                    response = await self.api.private_get_trade_fills(params)
                else:
                    response = await self.api.private_get_trade_fills_history(params)
            except RateLimitExceeded as exc:
                logger.debug(
                    "OkxFetcher: rate limit hit, sleeping error_type=%s",
                    bounded_exception_type(exc),
                )
                retries += 1
                if retries >= 3:
                    raise AuthoritativeSurfaceUnavailable("fills", "OKX rate limit persisted") from exc
                await asyncio.sleep(2.0)
                continue

            retries = 0
            fetch_count += 1
            fills = response.get("data") if isinstance(response, dict) else None
            if not isinstance(fills, list):
                raise AuthoritativeSurfaceUnavailable("fills", "OKX fill data must be a list")

            if fetch_count > 1:
                logger.debug(
                    "OkxFetcher.fetch: /%s #%d after=%s size=%d",
                    endpoint_name,
                    fetch_count,
                    after_cursor,
                    len(fills),
                )

            if not fills:
                break

            oldest_ts = None
            for raw in fills:
                if not isinstance(raw, dict):
                    raise FillEventDataError("OKX fill must be an object")
                # An out-of-range row can prove pagination progress without
                # requiring position-side evidence for the unrequested fill.
                ts = _okx_fill_timestamp(raw)
                if oldest_ts is None or ts < oldest_ts:
                    oldest_ts = ts
                if since_ms is not None and ts < since_ms:
                    continue
                if until_ms is not None and ts > until_ms:
                    continue

                identity = raw.get("tradeId")
                if type(identity) not in (int, str) or not str(identity).strip():
                    raise FillEventDataError("OKX fill missing tradeId")
                event = self._normalize_fill(raw)
                event_id = event["id"]
                # Ensure client_order_id/pb_order_type are populated before batch callbacks
                cached = detail_cache.get(event_id)
                if cached:
                    cached_client, cached_pb = cached
                    if cached_client:
                        event["client_order_id"] = cached_client
                    if cached_pb:
                        event["pb_order_type"] = cached_pb
                client_oid = str(event.get("client_order_id") or "")
                pb_type = str(event.get("pb_order_type") or "")
                if not pb_type and client_oid:
                    pb_type = custom_id_to_snake(client_oid)
                if not pb_type:
                    pb_type = "unknown"
                event["client_order_id"] = client_oid
                event["pb_order_type"] = pb_type
                if event_id and client_oid:
                    detail_cache[event_id] = (client_oid, pb_type)

                # Enrich from cache
                if event_id in detail_cache:
                    event["client_order_id"], event["pb_order_type"] = detail_cache[event_id]

                collected[event_id] = event

            # Check if we've reached the start boundary
            if since_ms is not None and oldest_ts is not None and oldest_ts < since_ms:
                logger.debug("OkxFetcher: reached since_ms boundary, stopping")
                break

            # Short batch means no more data
            if len(fills) < self.trade_limit:
                break

            # Get pagination cursor for next batch (use billId from oldest fill)
            last_fill = fills[-1]
            previous_cursor = after_cursor
            after_cursor = str(last_fill.get("billId") or "").strip()
            wrong_direction = (
                previous_cursor is not None
                and previous_cursor.isdecimal()
                and after_cursor.isdecimal()
                and int(after_cursor) >= int(previous_cursor)
            )
            if not after_cursor or after_cursor in visited_cursors or wrong_direction:
                raise AuthoritativeSurfaceUnavailable("fills", "OKX billId cursor unavailable")
            visited_cursors.add(after_cursor)
        else:
            raise AuthoritativeSurfaceUnavailable(
                "fills",
                f"OkxFetcher.fetch: incomplete /{endpoint_name} history after "
                f"pagination cap ({max_fetches})",
            )

        return fetch_count, collected

    def _normalize_fill(self, raw: Dict[str, object]) -> Dict[str, object]:
        """Normalize a raw OKX fill to the canonical fill event format."""
        trade_id = str(raw.get("tradeId") or "")
        order_id = str(raw.get("ordId") or "")
        timestamp = _okx_fill_timestamp(raw)
        inst_id = str(raw.get("instId") or "")

        # Convert instId (e.g., "BTC-USDT-SWAP") to CCXT symbol format
        symbol = inst_id
        if "-SWAP" in inst_id:
            parts = inst_id.replace("-SWAP", "").split("-")
            if len(parts) == 2:
                base, quote = parts
                symbol = f"{base}/{quote}:{quote}"
        elif "-" in inst_id:
            parts = inst_id.split("-")
            if len(parts) >= 2:
                base, quote = parts[0], parts[1]
                symbol = f"{base}/{quote}:{quote}"

        side = str(raw.get("side") or "").lower()
        if side not in {"buy", "sell"}:
            raise FillEventDataError("OKX fill side must be buy or sell")
        qty = abs(_fill_float(raw.get("fillSz") or 0.0))
        price = _fill_float(raw.get("fillPx") or 0.0)
        pnl = _fill_float(raw.get("fillPnl") or 0.0)
        c_mult = _market_contract_size(self.api, symbol=symbol, market_id=inst_id)

        # Position side handling (supports both hedge and net modes)
        pos_side_raw = str(raw.get("posSide") or "").lower()
        if pos_side_raw == "net":
            position_side = _okx_net_fill_position_side(raw, side, pnl)
        elif pos_side_raw in ("long", "short"):
            position_side = pos_side_raw
            if (side, position_side) in {("sell", "long"), ("buy", "short")}:
                pnl = _fill_float(raw.get("fillPnl"))
                if isinstance(raw.get("fillPnl"), bool) or not math.isfinite(pnl):
                    raise FillEventDataError("OKX reduction requires finite fillPnl")
        else:
            raise FillEventDataError("OKX fill posSide must be long, short, or net")

        client_order_id = str(raw.get("clOrdId") or "")
        fee_ccy = str(raw.get("feeCcy") or "")
        raw_fee = raw.get("fee")
        try:
            fee_amt = _fill_float(raw_fee)
        except (TypeError, ValueError, OverflowError):
            fee_amt = None
        if isinstance(raw_fee, bool) or (fee_amt is not None and not math.isfinite(fee_amt)):
            fee_amt = None
        fee = None
        if fee_ccy:
            fee = {
                "currency": fee_ccy,
                "cost": abs(fee_amt) if fee_amt is not None else None,
                "type": "rebate" if fee_amt is not None and fee_amt > 0.0 else "fee",
            }

        return {
            "id": trade_id,
            "order_id": order_id,
            "timestamp": timestamp,
            "datetime": _fill_datetime(timestamp) if timestamp else "",
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "price": price,
            "pnl": pnl,
            "fees": fee,
            "pb_order_type": "",
            "position_side": position_side,
            "client_order_id": client_order_id,
            "raw": [{"source": "okx_fills", "data": raw}],
            "c_mult": c_mult,
        }


def _try_decode_type_id_from_custom_id(client_oid: str) -> int | None:
    custom_id = str(client_oid or "")
    match = _TYPE_MARKER_RE.search(custom_id)
    if match:
        return int(match.group(1), 16)
    match = _LEADING_HEX4_RE.match(custom_id)
    if match:
        return int(match.group(1), 16)
    return None


def custom_id_to_snake(client_oid: str) -> str:
    """Translate a Passivbot custom id marker into a snake_case order type name."""
    type_id = _try_decode_type_id_from_custom_id(client_oid)
    if type_id is None:
        return "unknown"
    try:
        return str(pbr.order_type_id_to_snake(type_id))
    except ValueError:
        return "unknown"


def deduce_uta_side_pside(elm: dict) -> Tuple[str, str]:
    """Use the shared UTA helper so inference cannot diverge."""
    return _deduce_uta_side_pside(elm)


def normalize_bitget_fee_detail(fee_detail: object) -> object:
    """Use the shared Bitget feeDetail normalizer."""
    return _normalize_bitget_fee_detail(fee_detail)


def normalize_uta_fill_payload(
    elm: Dict[str, object], symbol_resolver: Callable[[str], str]
) -> Dict[str, object]:
    """Use the shared Bitget UTA fill normalizer."""
    return _normalize_uta_fill_payload(elm, symbol_resolver, custom_id_to_snake)


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------


EXCHANGE_BOT_CLASSES: Dict[str, Tuple[str, str]] = {
    "binance": ("exchanges.binance", "BinanceBot"),
    "bitget": ("exchanges.bitget", "BitgetBot"),
    "bitunix": ("exchanges.bitunix", "BitunixBot"),
    "bybit": ("exchanges.bybit", "BybitBot"),
    "fake": ("exchanges.fake", "FakeBot"),
    "hyperliquid": ("exchanges.hyperliquid", "HyperliquidBot"),
    "gateio": ("exchanges.gateio", "GateIOBot"),
    "kucoin": ("exchanges.kucoin", "KucoinBot"),
    "okx": ("exchanges.okx", "OKXBot"),
    "weex": ("exchanges.weex", "WeexBot"),
    "lighter": ("exchanges.lighter", "LighterBot"),
}


def _parse_time_arg(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        ts = int(value)
        if ts < 10**11:
            ts *= 1000
        return ts
    except ValueError:
        pass
    try:
        if value.lower() == "now":
            dt = datetime.now(tz=timezone.utc)
        else:
            if value.endswith("Z"):
                value = value[:-1] + "+00:00"
            dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except Exception:
        raise ValueError(f"Unable to parse datetime '{value}'")


def _parse_log_level(value: str) -> int:
    mapping = {"warning": 0, "warn": 0, "info": 1, "debug": 2, "trace": 3}
    if value is None:
        return 1
    value = str(value).strip().lower()
    if value in mapping:
        return mapping[value]
    try:
        lvl = int(float(value))
        return max(0, min(3, lvl))
    except Exception:
        return 1


def _extract_symbol_pool(config: dict, override: Optional[List[str]]) -> List[str]:
    if override:
        return sorted({sym for sym in override if sym})
    from config.universe import get_side_universe_sources
    approved = get_side_universe_sources(config, "approved_coins", {})
    symbols: List[str] = []
    if isinstance(approved, dict):
        for vals in approved.values():
            if isinstance(vals, list):
                symbols.extend(vals)
    elif isinstance(approved, list):
        symbols.extend(approved)
    return sorted({sym for sym in symbols if sym})


def fee_policy_kwargs_from_config(config: dict) -> Dict[str, object]:
    live = config.get("live", {}) if isinstance(config, dict) else {}
    return {
        "fallback_fee_fraction": float(
            live.get("fills", {}).get("fallback_fee_fraction", DEFAULT_FALLBACK_FEE_FRACTION)
        ),
        "max_abs_fee_fraction": float(
            live.get("fills", {}).get(
                "max_abs_fee_fraction", DEFAULT_MAX_ABS_FEE_FRACTION
            )
        ),
        "fee_conversion_max_age_ms": int(
            live.get("fills", {}).get(
                "fee_conversion_max_age_milliseconds", DEFAULT_FEE_CONVERSION_MAX_AGE_MS
            )
        ),
    }


def _symbol_resolver(bot) -> Callable[[Optional[str]], str]:
    def resolver(raw: Optional[str]) -> str:
        if not raw:
            return ""
        if isinstance(raw, str) and "/" in raw:
            return raw
        value = "" if raw is None else str(raw)
        if not value:
            return ""
        # Prefer the bot's coin_to_symbol mapping which handles exchange quirks
        try:
            mapped = bot.coin_to_symbol(value, verbose=False)
            if mapped:
                return mapped
        except MarketIdentifierResolutionError:
            raise
        except Exception:
            pass
        upper = value.upper()
        for quote in ("USDT", "USDC", "USD"):
            if upper.endswith(quote) and len(upper) > len(quote):
                base = upper[: -len(quote)]
                if base:
                    return f"{base}/{quote}:{quote}"
        if ":" in value and "/" not in value:
            base, _, quote = value.partition(":")
            if base and quote:
                return f"{base}/{quote}:{quote}"
        return value

    return resolver


def _build_fetcher_for_bot(bot, symbols: List[str]) -> BaseFetcher:
    exchange = getattr(bot, "exchange", "").lower()
    resolver = _symbol_resolver(bot)
    if exchange == "binance":
        def binance_live_symbol_provider() -> Iterable[str]:
            live_symbols: set[str] = set()
            positions = getattr(bot, "positions", {}) or {}
            for symbol, sides in positions.items():
                if not isinstance(sides, dict):
                    continue
                for pside in ("long", "short"):
                    try:
                        if float(sides.get(pside, {}).get("size", 0.0) or 0.0) != 0.0:
                            live_symbols.add(symbol)
                    except Exception:
                        continue
            open_orders = getattr(bot, "open_orders", {}) or {}
            live_symbols.update(symbol for symbol, orders in open_orders.items() if orders)
            return sorted(live_symbols)

        return BinanceFetcher(
            api=bot.cca,
            portfolio_margin=bool(getattr(bot, "is_portfolio_margin", False)),
            symbol_resolver=resolver,
            positions_provider=binance_live_symbol_provider,
            open_orders_provider=binance_live_symbol_provider,
            staged_symbols_provider=getattr(bot, "_await_staged_fill_symbols", None),
            stop_requested=getattr(bot, "_shutdown_requested", None),
            fallback_symbols=symbols,
            allow_fallback_symbols=bool(
                getattr(bot, "_fill_fetcher_allow_config_symbol_fallback", False)
            ),
        )
    if exchange == "bitget":
        return BitgetFetcher(
            api=bot.cca,
            now_func=getattr(bot, "get_exchange_time", None),
            symbol_resolver=lambda value: resolver(value),
        )
    if exchange == "bitunix":
        return BitunixFetcher(api=bot.cca)
    if exchange == "bybit":
        return BybitFetcher(api=bot.cca)
    if exchange == "fake":
        return FakeFetcher(api=bot.cca)
    if exchange == "hyperliquid":
        return HyperliquidFetcher(
            api=bot.cca,
            symbol_resolver=lambda value: resolver(value),
        )
    if exchange == "gateio":
        return GateioFetcher(
            api=bot.cca,
        )
    if exchange == "kucoin":
        return KucoinFetcher(api=bot.cca)
    if exchange == "okx":
        return OkxFetcher(api=bot.cca)
    if exchange == "lighter":
        from exchanges.lighter_fill_events import LighterFetcher

        return LighterFetcher(api=bot.cca)
    if exchange == "weex":
        return WeexFetcher(api=bot.cca)
    supported = (
        "binance, bitget, bitunix, bybit, fake, gateio, hyperliquid, kucoin, lighter, okx, weex"
    )
    raise ValueError(
        f"Unsupported exchange '{exchange}' for live fill events; realized PnL, "
        f"unstuck accounting, and HSL replay require an exchange-specific fetcher. "
        f"Supported exchanges: {supported}"
    )


def _instantiate_bot(config: dict):
    live = config.get("live", {})
    user = str(live.get("account", {}).get("user") or "").strip()
    if not user:
        raise ValueError("Config missing live.account.user to determine bot exchange")
    user_info = load_user_info(user)
    exchange = str(user_info.get("exchange") or "").lower()
    if not exchange:
        raise ValueError(f"User '{user}' has no exchange configured in api-keys.json")
    bot_cls_info = EXCHANGE_BOT_CLASSES.get(exchange)
    if bot_cls_info is None:
        raise ValueError(f"No bot class registered for exchange '{exchange}'")
    module = import_module(bot_cls_info[0])
    bot_cls = getattr(module, bot_cls_info[1])
    return bot_cls(config)


async def _prepare_cli_fetcher_bot(bot) -> None:
    """Prepare read-only exchange routing needed before building a CLI fetcher."""
    exchange = str(getattr(bot, "exchange", "") or "").lower()
    if exchange == "bitget" and hasattr(bot, "_detect_account_mode"):
        # The standalone fill-events CLI does not run the full live startup
        # exchange-config path. Bitget UTA detection is a read-only v3 account
        # assets probe and is required before BitgetFetcher can choose v3 fills.
        await bot._detect_account_mode()


async def _run_cli(args: argparse.Namespace) -> None:
    source_config, base_config_path, raw_snapshot = load_input_config(args.config)
    config = prepare_config(
        source_config,
        base_config_path=base_config_path,
        verbose=False,
        target="live",
        runtime="live",
        raw_snapshot=raw_snapshot,
    )
    live = config.setdefault("live", {})
    if args.user:
        live["account"]["user"] = args.user
    bot = _instantiate_bot(config)
    try:
        bot._fill_fetcher_allow_config_symbol_fallback = True
        await _prepare_cli_fetcher_bot(bot)
        symbol_pool = _extract_symbol_pool(config, args.symbols)
        fetcher = _build_fetcher_for_bot(bot, symbol_pool)
        cache_root = Path(args.cache_root)
        cache_path = cache_root / bot.exchange / bot.user
        manager = FillEventsManager(
            exchange=bot.exchange,
            user=bot.user,
            fetcher=fetcher,
            cache_path=cache_path,
            **fee_policy_kwargs_from_config(config),
        )
        now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
        start_ms = _parse_time_arg(args.start) or (
            now_ms - int(args.lookback_days * 24 * 60 * 60 * 1000)
        )
        end_ms = _parse_time_arg(args.end) or now_ms
        if start_ms >= end_ms:
            raise ValueError("start time must be earlier than end time")
        logger.info(
            "fill_events_manager CLI | exchange=%s user=%s start=%s end=%s cache=%s",
            bot.exchange,
            bot.user,
            _format_ms(start_ms),
            _format_ms(end_ms),
            cache_path,
        )
        await manager.refresh_range(start_ms, end_ms)
        events = manager.get_events(start_ms, end_ms)
        logger.info("fill_events_manager CLI: events=%d written to %s", len(events), cache_path)
    finally:
        try:
            await bot.close()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill events cache refresher")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=None,
        help="Config path (defaults to in-code schema defaults)",
    )
    parser.add_argument("--user", "-u", type=str, required=True, help="Live user identifier")
    parser.add_argument("--start", "-s", type=str, help="Start datetime (ms or ISO)")
    parser.add_argument("--end", "-e", type=str, help="End datetime (ms or ISO)")
    parser.add_argument(
        "--lookback-days",
        "-d",
        type=float,
        default=30.0,
        help="Default lookback window in days when start is omitted",
    )
    parser.add_argument(
        "--log-level",
        "-l",
        type=str,
        default="info",
        help="Logging verbosity (warning/info/debug/trace or 0-3)",
    )
    parser.add_argument(
        "--cache-root",
        "-r",
        type=str,
        default="caches/fill_events",
        help="Root directory for fill events cache (default: caches/fill_events)",
    )
    parser.add_argument(
        "--symbols",
        "-S",
        nargs="*",
        default=None,
        help="Optional explicit symbol list to fetch",
    )
    args = parser.parse_args()
    configure_logging(debug=_parse_log_level(args.log_level))
    try:
        asyncio.run(_run_cli(args))
    except KeyboardInterrupt:
        logger.info("fill_events_manager CLI interrupted by user")


if __name__ == "__main__":
    main()
