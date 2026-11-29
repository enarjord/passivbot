import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import ccxt
import requests

if __package__ in (None, "", "src.tools"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pure_funcs import calc_hash
from utils import symbol_to_coin, to_ccxt_client_id, ts_to_date, utc_ms


EXCHANGE_MAP = {
    venue: (to_ccxt_client_id(venue), quote)
    for venue, quote in {
        "bybit": "USDT",
        "binance": "USDT",
        "bitget": "USDT",
        "kucoin": "USDT",
        "hyperliquid": "USDC",
        "gateio": "USDT",
        "okx": "USDT",
        "weex": "USDT",
    }.items()
}
REQUEST_TIMEOUT_SECONDS = 30


def is_stablecoin(elm):
    if elm["symbol"] in {"tether", "usdb", "usdy", "tusd", "usd0", "usde"}:
        return True
    price_fields = ("high_24h", "low_24h", "current_price")
    return (
        all(elm.get(key) is not None and abs(elm[key] - 1.0) < 0.01 for key in price_fields)
        and elm.get("price_change_24h") is not None
        and abs(elm["price_change_24h"]) < 0.01
    )


def get_top_market_caps(n_coins, minimum_market_cap_millions, exchange=None):
    # Fetch the top N coins by market cap
    markets_url = "https://api.coingecko.com/api/v3/coins/markets"
    per_page = 150
    params = {
        "vs_currency": "usd",
        "order": "market_cap_desc",
        "per_page": per_page,
        "page": 1,
        "sparkline": "false",
    }
    minimum_market_cap = minimum_market_cap_millions * 1e6
    approved_coins = {}
    prev_hash = None
    exchange_approved_coins = None
    if exchange is not None:
        exchange_approved_coins = set()
        for venue in exchange.split(","):
            venue = venue.strip().lower()
            if venue not in EXCHANGE_MAP:
                raise ValueError(f"Unsupported exchange filter: {venue!r}")
            client_id, quote = EXCHANGE_MAP[venue]
            try:
                client = getattr(ccxt, client_id)(
                    {"timeout": REQUEST_TIMEOUT_SECONDS * 1000, "options": {"defaultType": "swap"}}
                )
                markets = client.fetch_markets()
            except (AttributeError, ccxt.BaseError) as exc:
                raise ValueError(f"Could not fetch markets for {venue}: {exc}") from exc
            for market in markets:
                if market["swap"] and market["active"] and market["symbol"].endswith(f":{quote}"):
                    exchange_approved_coins.add(symbol_to_coin(market["symbol"]))
            print(f"Added coin filter for {venue}")
    while len(approved_coins) < n_coins:
        response = requests.get(markets_url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        market_data = response.json()
        if not isinstance(market_data, list):
            raise ValueError("CoinGecko markets response must be a list")
        if not market_data:
            break
        new_hash = calc_hash(market_data)
        if new_hash == prev_hash:
            break
        prev_hash = new_hash
        added = []
        disapproved = {}
        for elm in market_data:
            if not isinstance(elm, dict):
                raise ValueError("CoinGecko market row must be an object")
            market_cap = elm.get("market_cap")
            if (
                not isinstance(market_cap, (int, float))
                or not math.isfinite(market_cap)
                or market_cap <= 0
            ):
                continue
            coin = elm["symbol"].upper()
            if market_cap < minimum_market_cap:
                print("Lowest market cap", coin)
                return approved_coins
            circulating = elm.get("circulating_supply") or 0.0
            total = elm.get("total_supply") or elm.get("max_supply") or 1.0  # Avoid divide-by-zero
            price = elm.get("current_price") or 0.0
            mcap = circulating * price
            supply_ratio = circulating / total if total > 0 else 0.0
            penalized_mcap = mcap * supply_ratio  # downweight based on concentration
            elm["supply_ratio"] = supply_ratio
            elm["penalized_mcap"] = penalized_mcap
            volume = elm.get("total_volume")
            elm["liquidity_ratio"] = volume / market_cap if volume is not None else None

            if is_stablecoin(elm):
                disapproved[coin] = "stablecoin"
                continue
            if exchange_approved_coins is not None and coin not in exchange_approved_coins:
                disapproved[coin] = "not_active"
                continue
            if coin not in approved_coins:
                approved_coins[coin] = elm
                added.append(coin)
                if len(approved_coins) == n_coins:
                    break
        print(f"added approved coins {','.join(added)}")
        if disapproved:
            for key in set(disapproved.values()):
                to_print = [c for c in disapproved if disapproved[c] == key]
                print(f"disapproved {key} {','.join(to_print)}")
        disapproved = {}
        if len(approved_coins) >= n_coins:
            break
        params["page"] += 1
    return approved_coins


def write_outputs(output: Path, market_caps: dict) -> None:
    full_output = output.with_name(f"{output.stem}_full.json")
    for path in (output, full_output):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected a regular output file: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mcap-", dir=output.parent) as directory:
        staged = []
        for path, payload in ((full_output, market_caps), (output, list(market_caps))):
            source = Path(directory) / path.name
            with source.open("w", encoding="utf-8") as stream:
                json.dump(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            staged.append((source, path))
        for source, path in staged:
            os.replace(source, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="mcap generator", description="generate_mcap_list")
    parser.add_argument(
        "--n_coins",
        "-n",
        type=int,
        dest="n_coins",
        required=False,
        default=100,
        help="Maximum number of top market cap coins. Default=100",
    )
    parser.add_argument(
        "--minimum_market_cap_dollars",
        "-m",
        type=float,
        dest="minimum_market_cap_millions",
        required=False,
        default=300.0,
        help="Minimum market cap in millions of USD. Default=300.0",
    )
    parser.add_argument(
        "--exchange",
        "-e",
        type=str,
        dest="exchange",
        required=False,
        default=None,
        help="Optional: filter by coins available on exchange. Comma separated values. Default=None",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        dest="output",
        required=False,
        default=None,
        help="Optional: Output path. Default=configs/approved_coins_{n_coins}_{min_mcap}.json",
    )
    args = parser.parse_args(argv)
    if args.n_coins <= 0:
        parser.error("--n_coins must be greater than zero")

    if args.output is None:
        fname = f"configs/approved_coins_{ts_to_date(utc_ms())[:10]}"
        fname += f"_{args.n_coins}_coins_{int(args.minimum_market_cap_millions)}_min_mcap"
        if args.exchange is not None:
            fname += "_" + "_".join(args.exchange.split(","))
        fname += ".json"
    else:
        fname = args.output
    try:
        market_caps = get_top_market_caps(
            args.n_coins, args.minimum_market_cap_millions, args.exchange
        )
        write_outputs(Path(fname), market_caps)
    except (OSError, ValueError, KeyError, TypeError, requests.RequestException) as exc:
        print(f"Could not generate market cap list: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote market cap list to {fname}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
