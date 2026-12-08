"""Bounded, connector-proven balance-composition diagnostics.

The helpers in this module are observability-only.  They must never be used
to calculate the trading balance or to decide whether an account is ready.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping


ASSET_BALANCE_MAX_ROWS = 8
ASSET_BALANCE_CONSOLE_SAMPLE_MAX = 2
_ASSET_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _asset_name(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    asset = value.strip().upper()
    return asset if _ASSET_RE.fullmatch(asset) else None


def _collateral_enabled(value: Any) -> bool | None:
    if value is True or value is False:
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1"}:
            return True
        if normalized in {"false", "0"}:
            return False
    return None


def _signature(value: Mapping[str, Any]) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _finalize_snapshot(
    *,
    status: str,
    source: str,
    assets: list[dict[str, Any]],
    reason: str | None = None,
    invalid_row_count: int = 0,
) -> dict[str, Any]:
    ordered_assets = sorted(assets, key=lambda row: row["asset"])
    count = len(ordered_assets)
    retained_assets = ordered_assets[:ASSET_BALANCE_MAX_ROWS]
    snapshot: dict[str, Any] = {
        "status": status,
        "source": source,
        "asset_balances": retained_assets,
        "count": count,
        "retained": len(retained_assets),
        "truncated": max(0, count - len(retained_assets)),
    }
    if reason is not None:
        snapshot["reason"] = reason
    if invalid_row_count:
        snapshot["invalid_row_count"] = int(invalid_row_count)
    signature_payload = dict(snapshot)
    # Wallet amounts and liabilities are account changes. Margin allocation
    # and mark-to-market fields accompany an observation without triggering it.
    signature_payload["asset_balances"] = [
        {
            key: format(value, ".10g") if key in {"amount", "liability"} else value
            for key, value in row.items()
            if key not in {"free_amount", "used_amount", "usd_value", "unrealized_pnl"}
        }
        for row in ordered_assets
    ]
    snapshot["_signature"] = _signature(signature_payload)
    return snapshot


def unavailable_balance_composition(*, reason: str = "unsupported_connector") -> dict[str, Any]:
    """Return one stable explicit state for connectors without a parser."""
    return _finalize_snapshot(
        status="unavailable",
        source="unsupported",
        reason=reason,
        assets=[],
    )


def malformed_balance_composition(*, source: str, reason: str) -> dict[str, Any]:
    """Return a bounded diagnostic failure without exposing response content."""
    return _finalize_snapshot(
        status="malformed",
        source=source,
        reason=reason,
        assets=[],
    )


def normalize_okx_balance_composition(fetched: Any) -> dict[str, Any]:
    """Normalize only documented OKX account-detail fields from one fetched response."""
    source = "okx.info.data[0].details"
    if not isinstance(fetched, Mapping):
        return malformed_balance_composition(source=source, reason="invalid_payload")
    info = fetched.get("info")
    if not isinstance(info, Mapping):
        return malformed_balance_composition(source=source, reason="missing_info")
    data = info.get("data")
    if not isinstance(data, list) or not data:
        return malformed_balance_composition(source=source, reason="missing_data")
    account = data[0]
    if not isinstance(account, Mapping):
        return malformed_balance_composition(source=source, reason="invalid_account")
    details = account.get("details")
    if not isinstance(details, list):
        return malformed_balance_composition(source=source, reason="missing_details")

    assets: list[dict[str, Any]] = []
    invalid_row_count = 0
    for detail in details:
        if not isinstance(detail, Mapping):
            invalid_row_count += 1
            continue
        asset = _asset_name(detail.get("ccy"))
        if asset is None:
            invalid_row_count += 1
            continue
        row: dict[str, Any] = {
            "asset": asset,
            "field_provenance": {"asset": "ccy"},
        }
        for field, payload_key in (
            ("amount", "cashBal"),
            ("usd_value", "eqUsd"),
            ("unrealized_pnl", "upl"),
            ("liability", "liab"),
        ):
            value = _finite_number(detail.get(payload_key))
            if value is not None:
                row[field] = value
                row["field_provenance"][field] = payload_key
        collateral = _collateral_enabled(detail.get("collateralEnabled"))
        if collateral is not None:
            row["collateral_enabled"] = collateral
            row["field_provenance"]["collateral_enabled"] = "collateralEnabled"
        assets.append(row)
    return _finalize_snapshot(
        status="available",
        source=source,
        assets=assets,
        invalid_row_count=invalid_row_count,
    )


def normalize_ccxt_balance_composition(fetched: Any) -> dict[str, Any]:
    """Normalize only CCXT's documented unified per-currency balance maps."""
    source = "ccxt.unified_balance"
    if not isinstance(fetched, Mapping):
        return malformed_balance_composition(source=source, reason="invalid_payload")
    total = fetched.get("total")
    if not isinstance(total, Mapping):
        return malformed_balance_composition(source=source, reason="missing_total")

    balance_maps = {
        field: value
        for field, key in (
            ("amount", "total"),
            ("free_amount", "free"),
            ("used_amount", "used"),
            ("liability", "debt"),
        )
        if isinstance((value := fetched.get(key)), Mapping)
    }
    rows_by_asset: dict[str, dict[str, Any]] = {}
    seen_fields: set[tuple[str, str]] = set()
    invalid_row_count = 0
    for field, balance_map in balance_maps.items():
        provenance = {
            "amount": "total",
            "free_amount": "free",
            "used_amount": "used",
            "liability": "debt",
        }[field]
        for raw_asset, raw_value in balance_map.items():
            asset = _asset_name(raw_asset)
            if asset is None:
                invalid_row_count += 1
                continue
            row = rows_by_asset.setdefault(
                asset,
                {
                    "asset": asset,
                    "field_provenance": {"asset": "currency_map_key"},
                },
            )
            field_key = (field, asset)
            if field_key in seen_fields:
                invalid_row_count += 1
                row.pop(field, None)
                row["field_provenance"].pop(field, None)
                continue
            seen_fields.add(field_key)
            value = _finite_number(raw_value)
            if value is not None:
                row[field] = value
                row["field_provenance"][field] = provenance

    return _finalize_snapshot(
        status="available",
        source=source,
        assets=list(rows_by_asset.values()),
        invalid_row_count=invalid_row_count,
    )


def normalize_hyperliquid_unified_balance_composition(fetched: Any) -> dict[str, Any]:
    """Normalize only proven unified Hyperliquid ``info.balances`` rows."""
    source = "hyperliquid.info.balances"
    if not isinstance(fetched, Mapping):
        return malformed_balance_composition(source=source, reason="invalid_payload")
    info = fetched.get("info")
    if not isinstance(info, Mapping):
        return malformed_balance_composition(source=source, reason="missing_info")
    if "balances" not in info:
        return unavailable_balance_composition(reason="non_unified_payload")
    balances = info.get("balances")
    if not isinstance(balances, list):
        return malformed_balance_composition(source=source, reason="invalid_balances")
    if not balances:
        return malformed_balance_composition(source=source, reason="empty_balances")

    rows_by_asset: dict[str, dict[str, Any]] = {}
    collided_assets: set[str] = set()
    invalid_row_count = 0
    for balance in balances:
        if not isinstance(balance, Mapping):
            invalid_row_count += 1
            continue
        asset = _asset_name(balance.get("coin"))
        amount = _finite_number(balance.get("total"))
        if asset is None or amount is None:
            invalid_row_count += 1
            continue
        if asset in collided_assets:
            invalid_row_count += 1
            continue
        if asset in rows_by_asset:
            # Case-normalized duplicate coins have no deterministic single total.
            rows_by_asset.pop(asset)
            collided_assets.add(asset)
            invalid_row_count += 1
            continue
        rows_by_asset[asset] = {
            "asset": asset,
            "field_provenance": {"asset": "coin", "amount": "total"},
            "amount": amount,
        }

    if not rows_by_asset:
        return malformed_balance_composition(source=source, reason="no_valid_rows")
    return _finalize_snapshot(
        status="available",
        source=source,
        assets=list(rows_by_asset.values()),
        invalid_row_count=invalid_row_count,
    )


def normalize_bitunix_balance_composition(fetched: Any) -> dict[str, Any]:
    """Normalize documented Bitunix futures-account components for diagnostics.

    Bitunix reports disjoint available, order-frozen, and position-margin
    quantities. Their sum is the realized wallet balance; unrealized PnL is a
    separate mark-to-market component and must not be subtracted from that sum.
    """
    source = "bitunix.info.account"
    if not isinstance(fetched, Mapping):
        return malformed_balance_composition(source=source, reason="invalid_payload")
    info = fetched.get("info")
    if not isinstance(info, Mapping):
        return malformed_balance_composition(source=source, reason="missing_info")
    asset = _asset_name(info.get("marginCoin"))
    if asset is None:
        return malformed_balance_composition(source=source, reason="missing_margin_coin")
    available = _finite_number(info.get("available"))
    frozen = _finite_number(info.get("frozen"))
    margin = _finite_number(info.get("margin"))
    cross_upnl = _finite_number(info.get("crossUnrealizedPNL"))
    isolated_upnl = _finite_number(info.get("isolationUnrealizedPNL"))
    if None in (available, frozen, margin, cross_upnl, isolated_upnl):
        return malformed_balance_composition(source=source, reason="missing_account_fields")
    wallet = available + frozen + margin
    used = frozen + margin
    unrealized_pnl = cross_upnl + isolated_upnl
    if not all(math.isfinite(value) for value in (wallet, used, unrealized_pnl)):
        return malformed_balance_composition(source=source, reason="non_finite_account")
    return _finalize_snapshot(
        status="available",
        source=source,
        assets=[
            {
                "asset": asset,
                "amount": wallet,
                "free_amount": available,
                "used_amount": used,
                "unrealized_pnl": unrealized_pnl,
                "field_provenance": {
                    "asset": "marginCoin",
                    "amount": "account_components",
                    "free_amount": "available",
                    "used_amount": "frozen_margin",
                    "unrealized_pnl": "account_unrealized_pnl",
                },
            }
        ],
    )


def _select_gateio_account_row(fetched: Mapping[str, Any], quote: str) -> Mapping[str, Any] | None:
    """Pick the unique Gate futures-account row for the settle currency when possible.

    Prefer an exact currency match to ``quote``. A singleton is accepted only when
    ``currency`` is omitted; an explicit mismatched currency is rejected.
    """
    info = fetched.get("info")
    if not isinstance(info, list) or not info:
        return None
    quote_name = _asset_name(quote)
    currency_matches: list[Mapping[str, Any]] = []
    dict_rows: list[Mapping[str, Any]] = []
    for row in info:
        if not isinstance(row, Mapping):
            continue
        dict_rows.append(row)
        asset = _asset_name(row.get("currency"))
        if quote_name is not None and asset == quote_name:
            currency_matches.append(row)
    if len(currency_matches) == 1:
        return currency_matches[0]
    if len(currency_matches) > 1:
        return None
    if len(dict_rows) == 1 and dict_rows[0].get("currency") is None:
        return dict_rows[0]
    return None


def normalize_gateio_balance_composition(
    fetched: Any, *, quote: str | None = None
) -> dict[str, Any]:
    """Normalize Gate futures-account margin components for observability only.

    Multi-currency accounts expose available margin, position IM, order margin, and
    unrealized PnL on the settle-currency futures-account row. Trading balance continues
    to use the connector's wallet reconstruction; this helper only publishes a bounded
    diagnostic view of those components.
    """
    source = "gateio.info.futures_account"
    if not isinstance(fetched, Mapping):
        return malformed_balance_composition(source=source, reason="invalid_payload")
    primary = _select_gateio_account_row(fetched, quote or "")
    if primary is None:
        return malformed_balance_composition(source=source, reason="missing_account")

    payload_asset = _asset_name(primary.get("currency"))
    quote_asset = _asset_name(quote)
    if payload_asset is not None:
        asset = payload_asset
        asset_provenance = "currency"
    elif quote_asset is not None:
        # Singleton form may omit currency; label asset as config quote, not payload.
        asset = quote_asset
        asset_provenance = "quote"
    else:
        return malformed_balance_composition(source=source, reason="missing_currency")

    margin_mode = primary.get("margin_mode_name")
    if margin_mode == "multi_currency":
        available = _finite_number(primary.get("cross_available"))
        initial_margin = _finite_number(primary.get("cross_initial_margin"))
        order_margin = _finite_number(primary.get("cross_order_margin"))
        unrealized_pnl = _finite_number(primary.get("cross_unrealised_pnl"))
        if None in (available, initial_margin, order_margin, unrealized_pnl):
            return malformed_balance_composition(
                source=source, reason="missing_cross_fields"
            )
        wallet_balance = available + initial_margin + order_margin - unrealized_pnl
        if not math.isfinite(wallet_balance):
            return malformed_balance_composition(
                source=source, reason="non_finite_wallet"
            )
        row = {
            "asset": asset,
            "amount": wallet_balance,
            "free_amount": available,
            "used_amount": initial_margin + order_margin,
            "unrealized_pnl": unrealized_pnl,
            "field_provenance": {
                "asset": asset_provenance,
                "amount": "wallet_balance",
                "free_amount": "cross_available",
                "used_amount": "cross_margin",
                "unrealized_pnl": "cross_unrealised_pnl",
            },
        }
        return _finalize_snapshot(status="available", source=source, assets=[row])

    if margin_mode == "classic":
        total_map = fetched.get("total")
        amount = None
        if isinstance(total_map, Mapping):
            amount = _finite_number(total_map.get(asset))
            if amount is None and quote is not None:
                amount = _finite_number(total_map.get(quote))
        if amount is None:
            amount = _finite_number(primary.get("total"))
        if amount is None:
            return malformed_balance_composition(source=source, reason="missing_total")
        row: dict[str, Any] = {
            "asset": asset,
            "amount": amount,
            "field_provenance": {
                "asset": asset_provenance,
                "amount": "total",
            },
        }
        available = _finite_number(primary.get("available"))
        if available is not None:
            row["free_amount"] = available
            row["field_provenance"]["free_amount"] = "available"
        return _finalize_snapshot(status="available", source=source, assets=[row])

    return malformed_balance_composition(source=source, reason="unknown_margin_mode")


def public_balance_composition(value: Any) -> dict[str, Any] | None:
    """Copy only the bounded event contract; never publish an internal signature."""
    if not isinstance(value, Mapping):
        return None
    status = value.get("status")
    source = value.get("source")
    assets = value.get("asset_balances")
    count = value.get("count")
    retained = value.get("retained")
    truncated = value.get("truncated")
    if (
        status not in {"available", "unavailable", "malformed"}
        or source
        not in {
            "bitunix.info.account",
            "unsupported",
            "normalizer",
            "ccxt.unified_balance",
            "gateio.info.futures_account",
            "hyperliquid.info.balances",
            "okx.info.data[0].details",
        }
        or not isinstance(assets, list)
        or not all(isinstance(item, int) and item >= 0 for item in (count, retained, truncated))
    ):
        return None
    normalized_assets: list[dict[str, Any]] = []
    for item in assets[:ASSET_BALANCE_MAX_ROWS]:
        if not isinstance(item, Mapping):
            return None
        asset = _asset_name(item.get("asset"))
        if asset is None:
            return None
        row: dict[str, Any] = {"asset": asset}
        for key in (
            "amount",
            "free_amount",
            "used_amount",
            "usd_value",
            "unrealized_pnl",
            "liability",
        ):
            number = _finite_number(item.get(key))
            if number is not None:
                row[key] = number
        if isinstance(item.get("collateral_enabled"), bool):
            row["collateral_enabled"] = item["collateral_enabled"]
        provenance = item.get("field_provenance")
        if isinstance(provenance, Mapping):
            allowed_sources = {
                "asset": {
                    "ccy",
                    "coin",
                    "currency",
                    "currency_map_key",
                    "marginCoin",
                    "quote",
                },
                "amount": {"account_components", "cashBal", "total", "wallet_balance"},
                "free_amount": {"free", "available", "cross_available"},
                "used_amount": {"cross_margin", "frozen_margin", "used"},
                "usd_value": "eqUsd",
                "unrealized_pnl": {
                    "account_unrealized_pnl",
                    "cross_unrealised_pnl",
                    "upl",
                },
                "liability": {"debt", "liab"},
                "collateral_enabled": "collateralEnabled",
            }
            clean_provenance = {
                key: provenance.get(key)
                for key, expected in allowed_sources.items()
                if (
                    provenance.get(key) in expected
                    if isinstance(expected, set)
                    else provenance.get(key) == expected
                )
                and (key == "asset" or key in row)
            }
            if clean_provenance:
                row["field_provenance"] = clean_provenance
        normalized_assets.append(row)
    out: dict[str, Any] = {
        "status": status,
        "source": source,
        "asset_balances": normalized_assets,
        "count": count,
        "retained": retained,
        "truncated": truncated,
    }
    reason = value.get("reason")
    if isinstance(reason, str) and re.fullmatch(r"[a-z_]{1,48}", reason):
        out["reason"] = reason
    invalid_row_count = value.get("invalid_row_count")
    if isinstance(invalid_row_count, int) and invalid_row_count >= 0:
        out["invalid_row_count"] = invalid_row_count
    return out


def balance_composition_signature(value: Any) -> str | None:
    if not isinstance(value, Mapping):
        return None
    signature = value.get("_signature")
    return signature if isinstance(signature, str) and len(signature) == 64 else None


def balance_delta_is_material(previous: float, current: float) -> bool:
    if not (math.isfinite(previous) and math.isfinite(current)):
        return previous != current
    if previous != current and min(previous, current) <= 0 <= max(previous, current):
        return True
    return abs(current - previous) >= max(0.01, abs(previous) * 0.0001)


def balance_observation_changed(
    previous: tuple[float, float, str | None], current: tuple[float, float, str | None],
) -> bool:
    return (
        previous[2] != current[2]
        or balance_delta_is_material(previous[0], current[0])
        or balance_delta_is_material(previous[1], current[1])
    )


def format_balance_composition_sample(value: Any) -> str | None:
    """Render at most two sanitized asset rows for an operator-facing balance line."""
    public = public_balance_composition(value)
    if not public or public.get("status") != "available":
        return None
    parts = []
    for row in public["asset_balances"][:ASSET_BALANCE_CONSOLE_SAMPLE_MAX]:
        asset = _asset_name(row.get("asset"))
        if asset is None:
            continue
        amount = _finite_number(row.get("amount"))
        usd_value = _finite_number(row.get("usd_value"))
        liability = _finite_number(row.get("liability"))
        values = []
        if amount is not None:
            values.append(f"a={amount:.6g}")
        if usd_value is not None:
            values.append(f"usd={usd_value:.6g}")
        if liability is not None:
            values.append(f"liab={liability:.6g}")
        if row.get("collateral_enabled") is True:
            values.append("coll=yes")
        elif row.get("collateral_enabled") is False:
            values.append("coll=no")
        if values:
            parts.append(f"{asset}:{','.join(values)}")
    if not parts:
        return None
    omitted = max(0, int(public["count"]) - len(parts))
    suffix = f"+{omitted} more" if omitted else ""
    rendered = ";".join(parts)
    return f"{rendered} {suffix}" if suffix else rendered
