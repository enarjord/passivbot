"""Limit orders keep post-only and GTC; market orders omit those fields.

CCXT rejects post-only market orders on Bybit, Bitget, and OKX. Hyperliquid
market orders use IOC unless a caller overrides timeInForce.
"""

from __future__ import annotations

import ccxt
import pytest

from exchanges.bitget import BitgetBot
from exchanges.bybit import BybitBot
from exchanges.hyperliquid import HyperliquidBot
from exchanges.okx import OKXBot


SYMBOL = "BTC/USDT:USDT"
CUSTOM_ID = "0x0007abcdef"
OKX_BROKER_CODE = "0fe0667832d7BCDE"
VAULT_ADDRESS = "0xabc"
TIME_IN_FORCE_VALUES = ("post_only", "good_till_cancelled")
ORDER_TYPES = ("limit", "market")


def _swap_market(**overrides) -> dict:
    market = {
        "id": "BTCUSDT",
        "symbol": SYMBOL,
        "base": "BTC",
        "quote": "USDT",
        "settle": "USDT",
        "settleId": "USDT",
        "baseId": "0",
        "type": "swap",
        "spot": False,
        "swap": True,
        "future": False,
        "option": False,
        "contract": True,
        "linear": True,
        "inverse": False,
        "active": True,
        "precision": {"amount": 0.001, "price": 0.1, "cost": 0.1},
        "limits": {
            "amount": {"min": 0.001, "max": None},
            "price": {"min": None, "max": None},
            "cost": {"min": None, "max": None},
        },
        "info": {},
    }
    market.update(overrides)
    return market


def _install_market(exchange, market: dict):
    exchange.markets = {SYMBOL: market}
    exchange.markets_by_id = {market["id"]: [market]}
    return exchange


def _order(order_type: str) -> dict:
    return {
        "symbol": SYMBOL,
        "type": order_type,
        "position_side": "long",
        "reduce_only": True,
        "side": "sell",
        "qty": 0.01,
        "price": 100.0,
        "custom_id": CUSTOM_ID,
    }


def _bot(cls, time_in_force: str, **attrs):
    bot = cls.__new__(cls)
    bot.config = {"live": {"execution": {"time_in_force": time_in_force}}}
    for name, value in attrs.items():
        setattr(bot, name, value)
    return bot


def _create_order_request(exchange, order_type: str, params: dict, *, uta: bool = False):
    amount = 0.01
    price = 100.0
    call_params = dict(params)
    if exchange.id == "hyperliquid" and order_type == "market":
        # CCXT stringifies price and injects default slippage before this call.
        # Market slippage math requires both to be strings.
        price = exchange.number_to_string(price)
        call_params["slippage"] = exchange.safe_string(exchange.options, "defaultSlippage")
    builder = exchange.create_uta_order_request if uta else exchange.create_order_request
    return builder(SYMBOL, order_type, "sell", amount, price, call_params)


@pytest.mark.parametrize("time_in_force", TIME_IN_FORCE_VALUES)
@pytest.mark.parametrize("order_type", ORDER_TYPES)
def test_bybit_time_in_force_is_limit_only(order_type, time_in_force):
    bot = _bot(BybitBot, time_in_force)
    params = bot._build_order_params(_order(order_type))
    request = _create_order_request(_install_market(ccxt.bybit(), _swap_market()), order_type, params)

    assert params["positionIdx"] == 1
    assert params["orderLinkId"] == CUSTOM_ID
    assert request["positionIdx"] == 1
    assert request["orderLinkId"] == CUSTOM_ID
    assert request["orderType"] == ("Limit" if order_type == "limit" else "Market")
    if order_type == "limit":
        expected = "postOnly" if time_in_force == "post_only" else "GTC"
        assert params["timeInForce"] == expected
        assert request["timeInForce"] == ("PostOnly" if expected == "postOnly" else "GTC")
    else:
        assert "timeInForce" not in params
        assert "postOnly" not in params
        assert "timeInForce" not in request
        assert "postOnly" not in request


@pytest.mark.parametrize("time_in_force", TIME_IN_FORCE_VALUES)
@pytest.mark.parametrize("order_type", ORDER_TYPES)
def test_bitget_classic_time_in_force_is_limit_only(order_type, time_in_force):
    bot = _bot(BitgetBot, time_in_force, is_uta=False)
    params = bot._build_order_params(_order(order_type))
    request = _create_order_request(_install_market(ccxt.bitget(), _swap_market()), order_type, params)

    assert params["holdSide"] == "long"
    assert params["reduceOnly"] is True
    assert params["oneWayMode"] is False
    assert params["clientOid"] == CUSTOM_ID
    assert request["clientOid"] == CUSTOM_ID
    assert request["holdSide"] == "long"
    assert request["orderType"] == order_type
    if order_type == "limit":
        post_only = time_in_force == "post_only"
        assert params["timeInForce"] == ("PO" if post_only else "GTC")
        assert request["force"] == ("post_only" if post_only else "GTC")
    else:
        assert "timeInForce" not in params
        assert "postOnly" not in params
        # CCXT applies its createOrder GTC default when the connector omits timeInForce.
        assert request["force"] == "GTC"
        assert "postOnly" not in request


@pytest.mark.parametrize("time_in_force", TIME_IN_FORCE_VALUES)
@pytest.mark.parametrize("order_type", ORDER_TYPES)
def test_bitget_uta_time_in_force_is_limit_only(order_type, time_in_force):
    bot = _bot(BitgetBot, time_in_force, is_uta=True)
    params = bot._build_order_params(_order(order_type))
    exchange = _install_market(ccxt.bitget(), _swap_market())
    request = _create_order_request(exchange, order_type, params, uta=True)

    assert params["posSide"] == "long"
    assert params["clientOid"] == CUSTOM_ID
    assert "reduceOnly" not in params
    assert request["clientOid"] == CUSTOM_ID
    assert request["posSide"] == "long"
    assert request["orderType"] == order_type
    assert "reduceOnly" not in request
    if order_type == "limit":
        if time_in_force == "post_only":
            assert params["postOnly"] is True
            assert "timeInForce" not in params
            assert request["timeInForce"] == "post_only"
        else:
            assert params["timeInForce"] == "gtc"
            assert "postOnly" not in params
            assert request["timeInForce"] == "gtc"
    else:
        assert "postOnly" not in params
        assert "timeInForce" not in params
        # CCXT applies its createOrder GTC default when the connector omits timeInForce.
        assert request["timeInForce"] == "gtc"
        assert "postOnly" not in request


@pytest.mark.parametrize("time_in_force", TIME_IN_FORCE_VALUES)
@pytest.mark.parametrize("order_type", ORDER_TYPES)
def test_okx_post_only_is_limit_only(order_type, time_in_force):
    bot = _bot(OKXBot, time_in_force, okx_dual_side=True, broker_code=OKX_BROKER_CODE)
    bot._get_margin_mode_for_symbol = lambda symbol: "cross"
    params = bot._build_order_params(_order(order_type))
    market = _swap_market(id="BTC-USDT-SWAP")
    request = _create_order_request(_install_market(ccxt.okx(), market), order_type, params)

    assert params["reduceOnly"] is True
    assert params["hedged"] is True
    assert params["tag"] == OKX_BROKER_CODE
    assert params["clOrdId"] == CUSTOM_ID
    assert params["marginMode"] == "cross"
    assert params["positionSide"] == "long"
    assert request["tag"] == OKX_BROKER_CODE
    assert request["clOrdId"] == CUSTOM_ID
    assert request["posSide"] == "long"
    assert request["tdMode"] == "cross"
    assert request["reduceOnly"] is True
    if order_type == "limit":
        post_only = time_in_force == "post_only"
        assert params["postOnly"] is post_only
        assert request["ordType"] == ("post_only" if post_only else "limit")
        if post_only:
            assert "postOnly" not in request
        else:
            assert request["postOnly"] is False
    else:
        assert "postOnly" not in params
        assert "postOnly" not in request
        assert request["ordType"] == "market"


@pytest.mark.parametrize("time_in_force", TIME_IN_FORCE_VALUES)
@pytest.mark.parametrize("order_type", ORDER_TYPES)
def test_hyperliquid_time_in_force_is_limit_only(order_type, time_in_force):
    bot = _bot(HyperliquidBot, time_in_force, user_info={"is_vault": False})
    params = bot._build_order_params(_order(order_type))
    market = _swap_market(id="BTC", quote="USDC", settle="USDC", settleId="USDC")
    request = _create_order_request(_install_market(ccxt.hyperliquid(), market), order_type, params)

    assert params["reduceOnly"] is True
    assert params["clientOrderId"] == CUSTOM_ID
    assert "vaultAddress" not in params
    assert request["c"] == CUSTOM_ID
    assert request["r"] is True
    if order_type == "limit":
        expected = "Alo" if time_in_force == "post_only" else "Gtc"
        assert params["timeInForce"] == expected
        assert request["t"]["limit"]["tif"] == expected
    else:
        assert "timeInForce" not in params
        assert "postOnly" not in params
        assert request["t"]["limit"]["tif"] == "Ioc"


@pytest.mark.parametrize("time_in_force", TIME_IN_FORCE_VALUES)
@pytest.mark.parametrize("order_type", ORDER_TYPES)
def test_hyperliquid_vault_address_survives_market_and_limit_orders(order_type, time_in_force):
    bot = _bot(
        HyperliquidBot,
        time_in_force,
        user_info={"is_vault": True, "wallet_address": VAULT_ADDRESS},
    )
    params = bot._build_order_params(_order(order_type))

    assert params["clientOrderId"] == CUSTOM_ID
    assert params["vaultAddress"] == VAULT_ADDRESS
    if order_type == "market":
        assert "timeInForce" not in params
    else:
        assert "timeInForce" in params
