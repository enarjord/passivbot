"""Selection of Rust-planned orders under a venue-wide open-order cap."""

import math

from passivbot_rust import calc_order_price_gap_fraction


def trim_to_order_cap(ideal_orders, market_prices, active_symbols, limit):
    ranked = []
    for symbol, orders in ideal_orders.items():
        market_price = market_prices.get(symbol)
        for order in orders:
            gap = float("inf")
            if market_price is not None and math.isfinite(market_price) and market_price > 0:
                gap = calc_order_price_gap_fraction(order["side"], order["price"], market_price)
            priority = (
                order.get("execution_priority") != "risk_critical",
                order.get("reduce_only") is not True,
                gap,
            )
            ranked.append((priority, symbol, order))

    ranked.sort(key=lambda item: item[0])
    filtered = {symbol: [] for symbol in (*active_symbols, *ideal_orders)}
    for _, symbol, order in ranked[:limit if limit and limit > 0 else None]:
        filtered[symbol].append({**order, "symbol": symbol})
    return filtered
