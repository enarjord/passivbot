from __future__ import annotations

import math
from typing import Any, Sequence

from config.access import require_config_value, require_live_value
from config.shared_bot import require_grouped_bot_value
from utils import heuristic_symbol_to_coin, looks_like_exact_market_identifier, to_standard_exchange_name


POSITION_SIDES = ("long", "short")


from config.universe import require_side_universe_sources

def _required_side_value(bot_cfg: dict, pside: str, key: str):
    return require_grouped_bot_value(bot_cfg, pside, key, prefer_flat=True)


def backtest_side_enabled(config: dict, pside: str) -> bool:
    from config.activation import side_enabled

    if not side_enabled(config, pside):
        return False
    bot_cfg = require_config_value(config, f"bot.{pside}")
    total_wallet_exposure_limit_ratio = float(
        _required_side_value(bot_cfg, pside, "total_wallet_exposure_limit_ratio")
    )
    n_positions = int(
        round(float(_required_side_value(bot_cfg, pside, "n_positions")))
    )
    return (
        math.isfinite(total_wallet_exposure_limit_ratio)
        and total_wallet_exposure_limit_ratio > 0.0
        and n_positions > 0
    )


def normalize_backtest_coin(coin: Any) -> str:
    raw = str(coin).strip()
    # Keep explicitly exchange-scoped identities and exact CCXT symbols
    # lossless.  Other unqualified inputs retain the established canonical
    # coin keys used by datasets, overrides, and Rust payloads.
    return raw if looks_like_exact_market_identifier(raw) else heuristic_symbol_to_coin(raw)


def prepared_override_aliases(config, *, target=None):
    """Match normalized dataset columns to pins using only frozen venue facts.

    The legacy normalization identifies candidate pairs. It cannot prove they
    name the same instrument, or displace a separately prepared column.
    """
    from config.universe import ResolvedCoinList, get_side_universe_sources

    approvals = None
    datasets = config.get("backtest", {}).get("coins") or {}
    for key in config.get("coin_overrides", {}):
        column = normalize_backtest_coin(key)
        if key == column or (target is not None and column != target):
            continue
        if approvals is None:
            approvals = get_side_universe_sources(config, "approved_coins", {})
        routes = {}
        for side in approvals.values():
            if type(side) is ResolvedCoinList and side.market_aliases is not None:
                for venue, symbol in side.market_aliases.alias_route_evidence(key, column):
                    routes.setdefault(venue, set()).add(symbol)
        for venue, symbols in routes.items():
            if len(symbols) != 1 or None in symbols:
                continue
            if isinstance(datasets, dict) and any(
                to_standard_exchange_name(name) in (venue, "combined") and key in (columns or ())
                for name, columns in datasets.items()
            ):
                continue
            yield column, key, venue, next(iter(symbols))


def _normalize_coin_list(coins: Any) -> list[str]:
    if not isinstance(coins, (list, tuple, set)):
        raise TypeError("backtest approved coin sides must be explicit list/tuple/set values")
    normalized = []
    seen = set()
    for coin in coins:
        coin_key = normalize_backtest_coin(coin)
        if not coin_key or coin_key in seen:
            continue
        seen.add(coin_key)
        normalized.append(coin_key)
    return sorted(normalized)


def effective_backtest_approved_coins_by_side(config: dict, *, prepared_approvals=None) -> dict[str, list[str]]:
    approved = (require_side_universe_sources(config, "approved_coins")
                if prepared_approvals is None else prepared_approvals)
    if not isinstance(approved, dict):
        raise TypeError("bot.<side>.universe.approved_coins must be normalized for backtest")
    missing = [pside for pside in POSITION_SIDES if pside not in approved]
    if missing:
        missing_paths = ", ".join(f"bot.{pside}.universe.approved_coins" for pside in missing)
        raise KeyError(f"missing required {missing_paths}")
    return {
        pside: (
            _normalize_coin_list(approved[pside])
            if backtest_side_enabled(config, pside)
            else []
        )
        for pside in POSITION_SIDES
    }


def effective_backtest_data_coins(config: dict) -> list[str]:
    approved_by_side = effective_backtest_approved_coins_by_side(config)
    coins = set().union(*(set(approved_by_side[pside]) for pside in POSITION_SIDES))
    if config["backtest"].get("organillo_csv") is not None:
        from organillo import period_coins
        approved = require_side_universe_sources(config, 'approved_coins')
        known = set().union(*(_normalize_coin_list(approved[side]) for side in POSITION_SIDES))
        candidates = period_coins(config, known)
        coins &= candidates
        if not coins:
            raise ValueError("Organillo CSV has no coin identities in the approved backtest universe")
    return sorted(coins)


def reconcile_backtest_coin_identifiers(
    identifiers: Sequence[str],
    available_coins: set[str],
    exchanges: Sequence[str],
    *,
    coin_exchanges: dict[str, str] | None = None,
    prepared_aliases=None,
) -> list[str]:
    """Match exact/alias identifiers to prepared coin keys without file I/O."""
    from utils import (
        coin_to_symbol, MarketIdentifierExchangeMismatch, UnknownMarketIdentifier,
        to_standard_exchange_name,
    )
    reconciled = []
    resolve = prepared_aliases.resolve_identifier if prepared_aliases is not None else coin_to_symbol
    for identifier in identifiers:
        raw = str(identifier)
        if raw in available_coins:
            reconciled.append(raw)
            continue
        matches = set()
        for exchange in exchanges:
            try:
                target_symbol = resolve(raw, exchange) if prepared_aliases is not None else resolve(raw, exchange, verbose=False)
            except (MarketIdentifierExchangeMismatch, UnknownMarketIdentifier):
                continue
            for available_coin in available_coins:
                venue = (coin_exchanges or {}).get(available_coin)
                if venue is not None and to_standard_exchange_name(venue) != to_standard_exchange_name(exchange):
                    continue
                try:
                    if (
                        (resolve(available_coin, exchange) if prepared_aliases is not None else resolve(available_coin, exchange, verbose=False))
                        == target_symbol
                    ):
                        matches.add(available_coin)
                except (MarketIdentifierExchangeMismatch, UnknownMarketIdentifier):
                    continue
        if len(matches) > 1:
            raise ValueError(
                f"suite identifier {raw!r} matches multiple prepared coins: "
                f"{sorted(matches)}"
            )
        reconciled.append(next(iter(matches)) if matches else raw)
    return list(dict.fromkeys(reconciled))
