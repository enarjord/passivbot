from __future__ import annotations

from collections import deque
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import passivbot_rust as pbr
import pytest

from exchanges.binance import BinanceBot
from exchanges.bitget import BitgetBot
from exchanges.bybit import BybitBot
from exchanges.ccxt_bot import CCXTBot
from exchanges.gateio import GateIOBot
from exchanges.hyperliquid import HyperliquidBot
from exchanges.kucoin import KucoinBot
from exchanges.okx import OKXBot
from exchanges.weex import WeexBot
from live import reconciler
from live.order_churn_gate import OrderChurnGateState


def _client_id(pb_order_type: str) -> str:
    return f"pb-0x{pbr.order_type_snake_to_id(pb_order_type):04x}-test"


@pytest.mark.asyncio
@pytest.mark.parametrize("outside_reconciler", [False, True])
async def test_ordinary_planning_failure_ends_churn_history(outside_reconciler):
    symbol = "BTC/USDT:USDT"
    state = OrderChurnGateState()
    state.history_by_symbol[symbol] = deque()
    emit = Mock()
    bot = SimpleNamespace(
        exchange="okx",
        active_symbols=[symbol],
        _order_churn_gate_state=state,
        _emit_order_churn_evidence_event=emit,
        calc_ideal_orders=AsyncMock(side_effect=RuntimeError("planner unavailable")),
    )

    if outside_reconciler:
        reconciler.record_ordinary_planning_failure(bot)
        bot.calc_ideal_orders.assert_not_awaited()
    else:
        with pytest.raises(RuntimeError, match="planner unavailable"):
            await reconciler.calc_orders_to_cancel_and_create(bot)

    assert state.generation == state.reset_count == 1
    assert not state.history_by_symbol
    emit.assert_called_once_with(
        generation=1,
        reset=True,
        reset_count=1,
        reason_counts={"planning_failed": 1},
        churn_count=0,
        order_count=1,
        symbols=[symbol],
        history_symbol_count=0,
        snapshot_status="skipped",
    )


def test_ordinary_planning_failure_skips_unsupported_churn_connector():
    bot = SimpleNamespace(_order_churn_gate_enabled_for_connector=False)

    reconciler.record_ordinary_planning_failure(bot)

    assert not hasattr(bot, "_order_churn_gate_state")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("connector", "context", "limit"),
    [
        (OKXBot, "okx_order_cap_sort", 100),
        (BitgetBot, "bitget_order_cap_sort", 100),
        (KucoinBot, "kucoin_order_cap_sort", 150),
    ],
)
async def test_supplied_market_prices_preserve_exchange_order_cap(connector, context, limit):
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT"]
    market_prices = {symbol: 100.0 for symbol in symbols}
    ideal_orders = {
        symbol: [
            {"symbol": symbol, "side": "buy", "price": float(price)}
            for price in range(10, 100)
        ]
        for symbol in symbols
    }
    get_prices = AsyncMock(return_value=market_prices)
    bot = SimpleNamespace(active_symbols=symbols, _get_live_last_prices=get_prices)
    finalize = connector._finalize_exchange_ideal_orders

    legacy = await finalize(bot, ideal_orders)
    get_prices.assert_awaited_once_with(
        ideal_orders.keys(),
        max_age_ms=10_000,
        context=context,
        allow_completed_candle_fallback=True,
    )
    get_prices.reset_mock()
    prepared = await finalize(bot, ideal_orders, market_prices=market_prices)

    get_prices.assert_not_awaited()
    assert prepared == legacy
    assert sum(map(len, prepared.values())) == limit
    for orders in prepared.values():
        assert [order["price"] for order in orders] == list(range(99, 99 - limit // 2, -1))


@pytest.mark.asyncio
@pytest.mark.parametrize("connector", [OKXBot, BitgetBot, KucoinBot])
async def test_cap_retains_nonactive_close_without_a_quote(connector):
    entries = [{"side": "buy", "price": 99.0} for _ in range(160)]
    close = {"side": "sell", "price": 500.0, "reduce_only": True}
    bot = SimpleNamespace(active_symbols=["active"])
    result = await connector._finalize_exchange_ideal_orders(
        bot, {"active": entries, "held": [close], "other": entries},
        market_prices={"active": 100.0},
    )
    assert result["held"][0]["reduce_only"]
    assert result["other"] == []
    assert sum(map(len, result.values())) == (150 if connector is KucoinBot else 100)


@pytest.mark.asyncio
async def test_supplied_market_prices_preserve_hyperliquid_price_rounding():
    symbol = "BTC/USDC:USDC"
    ideal_orders = {
        symbol: [
            {"side": "buy", "price": 12_345.6},
            {"side": "sell", "price": 12_345.6},
        ]
    }
    bot = SimpleNamespace(
        n_decimal_places=6, n_significant_figures=5, price_steps={symbol: 0.001}
    )
    finalize = HyperliquidBot._finalize_exchange_ideal_orders

    legacy = await finalize(bot, deepcopy(ideal_orders))
    prepared = await finalize(
        bot, deepcopy(ideal_orders), market_prices={symbol: 12_345.6}
    )

    assert prepared == legacy
    assert [order["price"] for order in prepared[symbol]] == [12_345.0, 12_346.0]
    assert [
        HyperliquidBot._venue_executable_price(bot, symbol, order["side"], order["price"])
        for order in ideal_orders[symbol]
    ] == [12_345.0, 12_346.0]


def test_hyperliquid_native_cloid_is_a_client_order_identity():
    client_id = _client_id("entry_grid_normal_long")

    assert reconciler.extract_order_custom_id({"info": {"cloid": client_id}}) == client_id


@pytest.mark.parametrize(
    ("bot_cls", "extra", "side", "expected_pside", "expected_close"),
    [
        (BinanceBot, {"info": {"ps": "LONG"}}, "buy", "long", False),
        (BinanceBot, {"info": {"ps": "LONG"}}, "sell", "long", True),
        (BybitBot, {"info": {"positionIdx": 2}}, "sell", "short", False),
        (BybitBot, {"info": {"positionIdx": 2}}, "buy", "short", True),
        (HyperliquidBot, {"reduceOnly": False}, "buy", "long", False),
        (HyperliquidBot, {"reduceOnly": True}, "sell", "long", True),
    ],
)
def test_one_way_and_hedge_action_tuples_have_deterministic_pside_and_close_effect(
    bot_cls, extra, side, expected_pside, expected_close
):
    bot = bot_cls.__new__(bot_cls)
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": side,
        "clientOrderId": _client_id(
            ("close_grid_" if expected_close else "entry_grid_normal_")
            + expected_pside
        ),
        **extra,
    }
    assert bot._get_position_side_for_order(order) == expected_pside
    assert bot._canonical_open_order_reduce_only(order) is expected_close


def test_gateio_accepts_native_is_reduce_only_response_field():
    bot = GateIOBot.__new__(GateIOBot)
    close = {
        "side": "sell",
        "info": {"side": "sell", "is_reduce_only": True},
    }

    assert bot._canonical_open_order_reduce_only(close) is True
    assert bot.determine_pos_side(close) == "long"


@pytest.mark.parametrize(
    "bot_cls",
    [BinanceBot, BitgetBot, BybitBot, KucoinBot, OKXBot],
)
def test_supported_hedge_orders_do_not_fabricate_pside_from_client_id(bot_cls):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = True
    bot.hedge_mode = True
    if bot_cls is BitgetBot:
        bot.is_uta = False
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "clientOrderId": _client_id("entry_grid_normal_long"),
        "info": {},
    }

    with pytest.raises(ValueError, match="missing"):
        bot._get_position_side_for_order(order)


def test_bitget_uta_websocket_order_uses_native_hold_side():
    bot = BitgetBot.__new__(BitgetBot)
    bot._config_hedge_mode = True
    bot.hedge_mode = True
    bot.is_uta = True
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "amount": 0.1,
        "info": {
            "holdMode": "hedge_mode",
            "holdSide": "long",
            "side": "sell",
            "tradeSide": "close",
        },
    }

    normalized = bot._normalize_order_update(order)

    assert normalized["side"] == "sell"
    assert normalized["position_side"] == "long"
    assert normalized["qty"] == 0.1


@pytest.mark.parametrize(
    "progress",
    [
        {"filled": 0.04, "remaining": 0.06},
        {"filled": 0.0, "remaining": 0.06},
    ],
)
def test_bitget_uta_websocket_partial_fill_requires_authoritative_refresh(progress):
    bot = BitgetBot.__new__(BitgetBot)
    bot._config_hedge_mode = True
    bot.hedge_mode = True
    bot.is_uta = True
    order = {
        "symbol": "BTC/USDT:USDT",
        "status": "open",
        "side": "buy",
        "amount": 0.1,
        **progress,
        "info": {"holdSide": "long", "side": "buy"},
    }

    normalized = bot._normalize_order_update(order)

    assert normalized["_pb_order_update_requires_authoritative_refresh"] is True


def test_bitget_uta_websocket_unfilled_open_does_not_force_refresh():
    bot = BitgetBot.__new__(BitgetBot)
    bot._config_hedge_mode = True
    bot.hedge_mode = True
    bot.is_uta = True
    order = {
        "symbol": "BTC/USDT:USDT",
        "status": "open",
        "side": "buy",
        "amount": 0.1,
        "filled": 0.0,
        "remaining": 0.1,
        "info": {"holdSide": "long", "side": "buy"},
    }

    normalized = bot._normalize_order_update(order)

    assert "_pb_order_update_requires_authoritative_refresh" not in normalized


def test_bitget_uta_websocket_order_rejects_conflicting_native_psides():
    bot = BitgetBot.__new__(BitgetBot)
    bot.hedge_mode = True
    bot.is_uta = True

    with pytest.raises(ValueError, match="authoritative position-side"):
        bot._get_position_side_for_order(
            {"info": {"posSide": "short", "holdSide": "long"}}
        )


@pytest.mark.parametrize("bot_cls", [BinanceBot, KucoinBot])
def test_sparse_websocket_order_update_uses_passivbot_client_pside(bot_cls):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = True
    bot.hedge_mode = True
    bot.get_exchange_time = lambda: 1_000
    client_id = _client_id("entry_grid_normal_long")
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 900,
            "exchange_id": "",
            "canonical_custom_id": bot._canonical_passivbot_custom_id(client_id),
        }
    ]
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 0.1,
        "clientOrderId": client_id,
        "info": {},
    }

    normalized = bot._normalize_order_update(order)

    assert normalized["position_side"] == "long"
    assert normalized["qty"] == 0.1
    assert normalized["_pb_order_update_requires_authoritative_refresh"] is True


@pytest.mark.parametrize("bot_cls", [BinanceBot, KucoinBot])
def test_sparse_non_passivbot_websocket_order_update_remains_rejected(bot_cls):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = True
    bot.hedge_mode = True
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 0.1,
        "clientOrderId": "user-order",
        "info": {},
    }

    with pytest.raises(ValueError, match="missing"):
        bot._normalize_order_update(order)


@pytest.mark.parametrize("bot_cls", [BinanceBot, KucoinBot])
def test_sparse_foreign_passivbot_websocket_order_update_remains_rejected(bot_cls):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = True
    bot.hedge_mode = True
    bot.get_exchange_time = lambda: 1_000
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 900,
            "exchange_id": "",
            "canonical_custom_id": bot._canonical_passivbot_custom_id(
                _client_id("entry_grid_normal_long") + "-ours"
            ),
        }
    ]
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 0.1,
        "clientOrderId": _client_id("entry_grid_normal_long") + "-foreign",
        "info": {},
    }

    with pytest.raises(ValueError, match="missing"):
        bot._normalize_order_update(order)


@pytest.mark.parametrize("bot_cls", [BinanceBot, KucoinBot])
def test_sparse_one_way_websocket_order_update_does_not_use_marker_recovery(bot_cls):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = False
    bot.hedge_mode = False
    bot.get_exchange_time = lambda: 1_000
    client_id = _client_id("entry_grid_normal_long")
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 900,
            "exchange_id": "",
            "canonical_custom_id": bot._canonical_passivbot_custom_id(client_id),
        }
    ]
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 0.1,
        "clientOrderId": client_id,
        "info": {},
    }

    with pytest.raises(ValueError):
        bot._normalize_order_update(order)


@pytest.mark.parametrize("bot_cls", [BinanceBot, KucoinBot])
def test_sparse_ws_recovery_uses_actual_exchange_hedge_mode(bot_cls):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = False
    bot.hedge_mode = True
    bot.get_exchange_time = lambda: 1_000
    client_id = _client_id("entry_grid_normal_long")
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 900,
            "exchange_id": "",
            "canonical_custom_id": bot._canonical_passivbot_custom_id(client_id),
        }
    ]
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 0.1,
        "clientOrderId": client_id,
        "info": {},
    }

    normalized = bot._normalize_order_update(order)

    assert normalized["position_side"] == "long"
    assert normalized["_pb_order_update_requires_authoritative_refresh"] is True


@pytest.mark.parametrize(
    ("bot_cls", "info"),
    [
        (BinanceBot, {"ps": "BOTH"}),
        (KucoinBot, {"positionSide": "BOTH"}),
    ],
)
def test_sparse_ws_recovery_rejects_explicit_native_one_way_metadata(bot_cls, info):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = True
    bot.hedge_mode = True
    bot.get_exchange_time = lambda: 1_000
    client_id = _client_id("entry_grid_normal_long")
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 900,
            "exchange_id": "",
            "canonical_custom_id": bot._canonical_passivbot_custom_id(client_id),
        }
    ]
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 0.1,
        "clientOrderId": client_id,
        "info": info,
    }

    with pytest.raises(ValueError):
        bot._normalize_order_update(order)


@pytest.mark.parametrize("bot_cls", [BinanceBot, KucoinBot])
def test_sparse_ws_recovery_rejects_conflicting_emitted_identities(bot_cls):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = True
    bot.hedge_mode = True
    bot.get_exchange_time = lambda: 1_000
    owned_client_id = _client_id("entry_grid_normal_long") + "-ours"
    foreign_client_id = _client_id("entry_grid_normal_short") + "-foreign"
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 900,
            "exchange_id": "owned-exchange-id",
            "canonical_custom_id": bot._canonical_passivbot_custom_id(
                owned_client_id
            ),
        }
    ]
    order = {
        "id": "owned-exchange-id",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 0.1,
        "clientOrderId": foreign_client_id,
        "info": {},
    }

    with pytest.raises(ValueError, match="missing"):
        bot._normalize_order_update(order)


@pytest.mark.parametrize("bot_cls", [BinanceBot, KucoinBot])
@pytest.mark.parametrize(
    ("top_level", "raw_info"),
    [
        (
            {"id": "owned-exchange-id"},
            {"orderId": "foreign-exchange-id"},
        ),
        (
            {"clientOrderId": _client_id("entry_grid_normal_long") + "-ours"},
            {"clientOid": _client_id("entry_grid_normal_short") + "-foreign"},
        ),
    ],
)
def test_sparse_ws_recovery_rejects_conflicting_duplicate_identity_aliases(
    bot_cls, top_level, raw_info
):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = True
    bot.hedge_mode = True
    bot.get_exchange_time = lambda: 1_000
    owned_client_id = _client_id("entry_grid_normal_long") + "-ours"
    bot.orders_emitted_to_exchange = [
        {
            "timestamp": 900,
            "exchange_id": "owned-exchange-id",
            "canonical_custom_id": bot._canonical_passivbot_custom_id(
                owned_client_id
            ),
        }
    ]
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "amount": 0.1,
        "info": raw_info,
        **top_level,
    }

    with pytest.raises(ValueError, match="missing"):
        bot._normalize_order_update(order)


@pytest.mark.parametrize(
    ("side", "position_side", "reported_reduce_only", "expected_close"),
    [
        ("buy", "LONG", False, False),
        ("sell", "SHORT", False, False),
        # WEEX V3 COMBINED has been observed returning reduceOnly=false for
        # ordinary closes even though side + positionSide closes the position.
        ("sell", "LONG", False, True),
        ("buy", "SHORT", False, True),
        # The response field is not part of the V3 placement contract, so the
        # authoritative action tuple also wins when that literal is true.
        ("buy", "LONG", True, False),
    ],
)
def test_weex_uses_v3_action_tuple_not_response_reduce_only_literal(
    side, position_side, reported_reduce_only, expected_close
):
    bot = WeexBot.__new__(WeexBot)
    order = {
        "side": side,
        "reduceOnly": reported_reduce_only,
        "info": {
            "side": side.upper(),
            "positionSide": position_side,
            "reduceOnly": reported_reduce_only,
        },
    }
    assert bot._canonical_open_order_reduce_only(order) is expected_close


@pytest.mark.parametrize(
    ("side", "position_side", "expected_close"),
    [
        ("buy", "LONG", False),
        ("sell", "SHORT", False),
        ("sell", "LONG", True),
        ("buy", "SHORT", True),
    ],
)
def test_kucoin_hedge_mode_uses_side_position_tuple_without_reduce_only(
    side, position_side, expected_close
):
    bot = KucoinBot.__new__(KucoinBot)
    bot.hedge_mode = True
    order = {
        "side": side,
        "info": {
            "side": side,
            "positionSide": position_side,
        },
    }

    assert bot._get_position_side_for_order(order) == position_side.lower()
    assert bot._canonical_open_order_reduce_only(order) is expected_close


def test_bitget_uta_uses_action_tuple_even_when_literal_reduce_only_is_false():
    bot = BitgetBot.__new__(BitgetBot)
    bot.is_uta = True
    close = {
        "side": "sell",
        "reduceOnly": False,
        "info": {"posSide": "LONG", "reduceOnly": "NO"},
    }
    assert bot._canonical_open_order_reduce_only(close) is True


def test_okx_hedge_mode_uses_action_tuple_when_ccxt_reduce_only_is_false():
    bot = OKXBot.__new__(OKXBot)
    close = {
        "side": "sell",
        "reduceOnly": False,
        "info": {"posSide": "long", "side": "sell", "reduceOnly": "false"},
    }
    entry = {
        "side": "buy",
        "reduceOnly": False,
        "info": {"posSide": "long", "side": "buy", "reduceOnly": "false"},
    }

    assert bot._canonical_open_order_reduce_only(close) is True
    assert bot._canonical_open_order_reduce_only(entry) is False


def test_ccxt_close_only_normalization_does_not_trust_parser_default_over_raw_info():
    bot = HyperliquidBot.__new__(HyperliquidBot)

    assert (
        bot._strict_order_reduce_only_response(
            {"reduceOnly": False, "info": {"someNativeField": "value"}}
        )
        is None
    )
    assert (
        bot._strict_order_reduce_only_response(
            {"reduceOnly": False, "info": {"reduceOnly": "true"}}
        )
        is True
    )


@pytest.mark.parametrize(
    "raw_position_idx", [True, False, "1.5", 1.5, float("nan"), 3]
)
def test_bybit_rejects_noncanonical_position_idx(raw_position_idx):
    bot = BybitBot.__new__(BybitBot)
    order = {
        "side": "buy",
        "reduceOnly": False,
        "info": {"positionIdx": raw_position_idx, "reduceOnly": False},
    }

    with pytest.raises(ValueError, match="positionIdx"):
        bot._get_position_side_for_order(order)
    with pytest.raises(ValueError, match="positionIdx"):
        bot._canonical_open_order_reduce_only(order)


@pytest.mark.parametrize(
    ("bot_cls", "info", "extra_attrs"),
    [
        (BinanceBot, {"positionSide": "BOTH"}, {"hedge_mode": False}),
        (BybitBot, {"positionIdx": 0}, {}),
        (BitgetBot, {}, {"is_uta": False, "hedge_mode": False}),
        (HyperliquidBot, {}, {}),
        (GateIOBot, {}, {}),
        (KucoinBot, {}, {"hedge_mode": False}),
        (OKXBot, {"posSide": "net"}, {}),
    ],
)
@pytest.mark.parametrize(
    ("side", "reduce_only", "expected_pside"),
    [
        ("buy", False, "long"),
        ("sell", False, "short"),
        ("buy", True, "short"),
        ("sell", True, "long"),
    ],
)
def test_effective_one_way_orders_cover_all_side_close_only_tuples(
    bot_cls, info, extra_attrs, side, reduce_only, expected_pside
):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = False
    bot.hedge_mode = getattr(bot, "hedge_mode", True)
    for key, value in extra_attrs.items():
        setattr(bot, key, value)
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": side,
        "reduceOnly": reduce_only,
        "info": {**info, "reduceOnly": reduce_only},
    }

    assert bot._get_position_side_for_order(order) == expected_pside
    assert bot._canonical_open_order_reduce_only(order) is reduce_only


@pytest.mark.parametrize(
    ("bot_cls", "info", "extra_attrs"),
    [
        (BinanceBot, {"positionSide": "BOTH"}, {"hedge_mode": False}),
        (BybitBot, {"positionIdx": 0}, {}),
        (BitgetBot, {}, {"is_uta": False, "hedge_mode": False}),
        (HyperliquidBot, {}, {}),
        (GateIOBot, {}, {}),
        (KucoinBot, {}, {"hedge_mode": False}),
        (OKXBot, {"posSide": "net"}, {}),
    ],
)
def test_one_way_metadata_must_agree_with_action_tuple(bot_cls, info, extra_attrs):
    bot = bot_cls.__new__(bot_cls)
    bot._config_hedge_mode = False
    bot.hedge_mode = getattr(bot, "hedge_mode", True)
    for key, value in extra_attrs.items():
        setattr(bot, key, value)
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "reduceOnly": False,
        "clientOrderId": _client_id("entry_grid_normal_short"),
        "info": {**info, "reduceOnly": False},
    }

    with pytest.raises(ValueError, match="contradicts"):
        bot._get_position_side_for_order(order)


def test_one_way_pside_does_not_trust_arbitrary_hex_prefixed_client_id():
    bot = CCXTBot.__new__(CCXTBot)
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "reduceOnly": False,
        "clientOrderId": "0007-user-created",
        "info": {"reduceOnly": False},
    }

    assert bot._normalize_one_way_position_side(order) == "short"


@pytest.mark.parametrize("bot_cls", [BinanceBot, KucoinBot, OKXBot])
def test_open_order_position_side_never_defaults_from_current_position(bot_cls):
    bot = bot_cls.__new__(bot_cls)
    bot.positions = {
        "BTC/USDT:USDT": {
            "long": {"size": 1.0},
            "short": {"size": 0.0},
        }
    }
    with pytest.raises((ValueError, Exception)):
        bot._get_position_side_for_order(
            {"symbol": "BTC/USDT:USDT", "side": "sell", "info": {}}
        )


def test_binance_one_way_open_order_normalizer_uses_action_tuple():
    bot = BinanceBot.__new__(BinanceBot)
    bot._config_hedge_mode = False
    bot.hedge_mode = False
    bot.markets_dict = {}
    bot._record_live_margin_mode_from_payload = lambda _order: None
    order = {
        "id": "1",
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "amount": 1.0,
        "timestamp": 1,
        "reduceOnly": False,
        "info": {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "reduceOnly": False,
        },
    }

    [normalized] = bot._normalize_open_orders([order])

    assert normalized["position_side"] == "short"


def test_binance_exchange_hedge_order_ignores_strategy_one_way_setting():
    bot = BinanceBot.__new__(BinanceBot)
    bot._config_hedge_mode = False
    bot.hedge_mode = True
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "info": {"positionSide": "LONG"},
    }

    assert bot._get_position_side_for_order(order) == "long"
    assert bot._canonical_open_order_reduce_only(order) is True


def test_bitget_one_way_open_order_normalizer_uses_action_tuple():
    bot = BitgetBot.__new__(BitgetBot)
    bot.is_uta = False
    bot._config_hedge_mode = False
    bot.hedge_mode = False
    bot._record_live_margin_mode_from_payload = lambda _order: None
    order = {
        "id": "1",
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "amount": 1.0,
        "timestamp": 1,
        "clientOrderId": "",
        "reduceOnly": False,
        "info": {"side": "sell", "posSide": "net", "reduceOnly": False},
    }

    [normalized] = bot._normalize_open_orders([order])

    assert normalized["position_side"] == "short"
    assert normalized["side"] == "sell"


def test_bitget_exchange_hedge_order_ignores_strategy_one_way_setting():
    bot = BitgetBot.__new__(BitgetBot)
    bot.is_uta = False
    bot._config_hedge_mode = False
    bot.hedge_mode = True
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "info": {"side": "sell", "posSide": "long", "tradeSide": "close"},
    }

    assert bot._get_position_side_for_order(order) == "long"
    assert bot._canonical_open_order_reduce_only(order) is True


@pytest.mark.parametrize(
    ("side", "pos_side", "expected_close"),
    [
        ("buy", "long", False),
        ("sell", "long", True),
        ("sell", "short", False),
        ("buy", "short", True),
    ],
)
def test_bitget_uta_one_way_open_order_normalizer_uses_action_tuple_without_recursion(
    side, pos_side, expected_close
):
    bot = BitgetBot.__new__(BitgetBot)
    bot.is_uta = True
    bot._config_hedge_mode = False
    bot.hedge_mode = False
    bot._record_live_margin_mode_from_payload = lambda _order: None
    order = {
        "id": "1",
        "symbol": "BTC/USDT:USDT",
        "side": side,
        "amount": 1.0,
        "timestamp": 1,
        "clientOrderId": "",
        # Bitget UTA may report the literal as false for an action which
        # closes the explicit posSide.  The action tuple is authoritative.
        "reduceOnly": False,
        "info": {"side": side, "posSide": pos_side, "reduceOnly": "NO"},
    }

    [normalized] = bot._normalize_open_orders([order])

    assert normalized["position_side"] == pos_side
    assert normalized["side"] == side
    assert bot._canonical_open_order_reduce_only(normalized) is expected_close


@pytest.mark.parametrize(
    ("side", "trade_side", "expected_pside", "expected_close"),
    [
        ("buy", "open", "long", False),
        ("sell", "open", "short", False),
        ("sell", "close", "long", True),
        ("buy", "close", "short", True),
    ],
)
def test_bitget_classic_one_way_uses_trade_side_without_reduce_only(
    side, trade_side, expected_pside, expected_close
):
    bot = BitgetBot.__new__(BitgetBot)
    bot.is_uta = False
    bot._config_hedge_mode = False
    bot.hedge_mode = False
    order = {
        "symbol": "BTC/USDT:USDT",
        "side": side,
        "info": {"side": side, "tradeSide": trade_side},
    }

    assert bot._get_position_side_for_order(order) == expected_pside
    assert bot._canonical_open_order_reduce_only(order) is expected_close


class _SnapshotBot:
    _loss_gate_enabled = staticmethod(lambda: False)

    def __init__(self, orders):
        self.active_symbols = []
        self.open_orders = {"BTC/USDT:USDT": orders}
        self.positions = {}
        self.dirty = []

    def _canonical_open_order_reduce_only(self, order):
        return reconciler.extract_order_reduce_only(order)

    def _mark_account_critical_state_dirty(self, **kwargs):
        self.dirty.append(kwargs)


def test_actual_snapshot_uses_remaining_quantity_and_includes_open_order_only_symbols():
    order = {
        "id": "1",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "position_side": "long",
        "amount": 2.0,
        "filled": 0.5,
        "remaining": 1.5,
        "price": 100.0,
        "reduceOnly": False,
        "type": "limit",
        "clientOrderId": _client_id("entry_grid_normal_long"),
    }
    bot = _SnapshotBot([order])
    snapshot = reconciler.snapshot_actual_orders(bot)
    assert snapshot["BTC/USDT:USDT"][0]["qty"] == 1.5
    assert bot.dirty == []


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param(lambda order: order.pop("id"), id="missing-id"),
        pytest.param(lambda order: order.pop("side"), id="missing-side"),
        pytest.param(lambda order: order.update(side="hold"), id="invalid-side"),
        pytest.param(
            lambda order: order.pop("position_side"), id="missing-position-side"
        ),
        pytest.param(
            lambda order: order.update(position_side="both"),
            id="invalid-position-side",
        ),
        pytest.param(lambda order: order.pop("price"), id="missing-price"),
        pytest.param(lambda order: order.update(price=0.0), id="zero-price"),
        pytest.param(
            lambda order: order.update(price=float("nan")), id="nonfinite-price"
        ),
        pytest.param(lambda order: order.pop("remaining"), id="missing-remaining"),
        pytest.param(
            lambda order: order.update(remaining=float("nan")),
            id="nonfinite-remaining",
        ),
        pytest.param(
            lambda order: order.pop("reduceOnly"), id="missing-close-only"
        ),
    ],
)
def test_malformed_open_order_identity_marks_its_symbol_unavailable(mutation):
    order = {
        "id": "1",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "position_side": "long",
        "remaining": 1.5,
        "price": 100.0,
        "reduceOnly": False,
        "type": "limit",
        "clientOrderId": _client_id("entry_grid_normal_long"),
    }
    mutation(order)
    bot = _SnapshotBot([order])

    assert reconciler.snapshot_actual_orders(bot)["BTC/USDT:USDT"] == []
    assert bot._malformed_actual_order_symbols == {"BTC/USDT:USDT"}
    assert not bot.dirty


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row_fields",
    [
        pytest.param({"symbol": "ETH/USDT:USDT"}, id="symbol-bucket-mismatch"),
        pytest.param({}, id="missing-symbol"),
        pytest.param({"symbol": None}, id="null-symbol"),
        pytest.param({"symbol": ""}, id="empty-symbol"),
        pytest.param({"symbol": 123}, id="non-string-symbol"),
        pytest.param({"symbol": " BTC/USDT:USDT "}, id="padded-symbol"),
        pytest.param("invalid row", id="non-dict-row"),
    ],
)
async def test_unattributed_row_blocks_reconciliation_on_another_symbol(row_fields):
    healthy = "ETH/USDT:USDT"
    order = {
        "id": "1",
        "side": "sell",
        "position_side": "long",
        "remaining": 1.5,
        "price": 100.0,
        "reduceOnly": True,
        "type": "limit",
    }
    malformed = dict(order, **row_fields) if isinstance(row_fields, dict) else row_fields
    bot = _SnapshotBot([malformed])
    bot.open_orders[healthy] = [dict(order, id="eth-close", symbol=healthy)]
    bot.positions[healthy] = {"long": {"size": 1.5, "price": 100.0}}
    bot._snapshot_actual_orders = reconciler.snapshot_actual_orders.__get__(bot)
    bot._reconcile_symbol_orders = reconciler.reconcile_symbol_orders.__get__(bot)
    bot._sort_orders_by_market_diff = AsyncMock(side_effect=lambda orders, _: orders)
    bot._annotate_order_deltas = lambda cancels, creates: (cancels, creates)
    bot._apply_order_match_tolerance = lambda cancels, creates: (cancels, creates, 0)
    ideal = {
        healthy: [
            dict(order, symbol=healthy, qty=1.5, price=102.0, reduce_only=True,
                 pb_order_type="close_grid_long")
        ]
    }

    async def plan():
        return await reconciler.calc_orders_to_cancel_and_create_from_ideal(
            bot, ideal, actual_symbols=[healthy], apply_mode_filters=False,
            collect_fresh_entry_eligibility=False,
        )

    assert await plan() == ([], [])
    unknown = reconciler.UNSCOPED_OPEN_ORDERS
    assert bot._malformed_actual_order_symbols == {unknown}
    assert bot._malformed_actual_order_counts == {unknown: 1}
    assert [entry["reason"] for entry in bot.dirty] == ["malformed_open_order_snapshot"]
    assert bot._held_close_deferrals[(healthy, "long")][1] == "malformed_open_order_snapshot"

    del bot.open_orders["BTC/USDT:USDT"]
    cancels, creates = await plan()
    assert [order["symbol"] for order in cancels] == [healthy]
    assert [order["symbol"] for order in creates] == [healthy]
    assert not bot._malformed_actual_order_symbols


def test_scoped_protective_snapshot_still_validates_all_account_open_orders():
    valid = {
        "id": "btc-1",
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "position_side": "long",
        "remaining": 1.0,
        "price": 101.0,
        "reduceOnly": True,
        "type": "limit",
        "clientOrderId": _client_id("close_panic_long"),
    }
    malformed_elsewhere = {
        "symbol": "ETH/USDT:USDT",
        "side": "buy",
        "position_side": "short",
        "remaining": 1.0,
        "price": 99.0,
        "reduceOnly": True,
        "type": "limit",
        "clientOrderId": _client_id("close_panic_short"),
    }
    bot = _SnapshotBot([valid])
    bot.open_orders["ETH/USDT:USDT"] = [malformed_elsewhere]

    snapshot = reconciler.snapshot_actual_orders(
        bot,
        ["BTC/USDT:USDT"],
        psides_by_symbol={"BTC/USDT:USDT": {"long"}},
    )

    assert list(snapshot) == ["BTC/USDT:USDT"]
    assert snapshot["BTC/USDT:USDT"][0]["id"] == "btc-1"
    assert bot._malformed_actual_order_symbols == {"ETH/USDT:USDT"}
    assert not bot.dirty


def test_malformed_unmanaged_order_is_still_diagnosed_in_its_symbol():
    symbol = "BTC/USDT:USDT"
    malformed_manual_order = {
        # An order outside a managed side still belongs to the symbol's snapshot.
        "symbol": symbol,
        "side": "buy",
        "position_side": "long",
        "remaining": 1.0,
        "price": 100.0,
        "reduceOnly": False,
        "type": "limit",
    }
    bot = _SnapshotBot([malformed_manual_order])
    bot.PB_modes = {"long": {symbol: "manual"}, "short": {symbol: "normal"}}

    assert reconciler.snapshot_actual_orders(bot)[symbol] == []
    assert bot._malformed_actual_order_symbols == {symbol}
    assert not bot.dirty


@pytest.mark.parametrize(
    "open_orders, account_wide",
    [
        ({"": [{"id": "orphan"}]}, True),
        ({None: [{"id": "orphan"}]}, True),
        ({123: [{"id": "orphan"}]}, True),
        ({"BTC/USDT:USDT": {"id": "not-a-list"}}, False),
        (["not-a-symbol-map"], True),
    ],
)
def test_malformed_open_order_container_or_bucket_preserves_known_scope(open_orders, account_wide):
    bot = _SnapshotBot([])
    bot.open_orders = open_orders

    reconciler.snapshot_actual_orders(bot)

    assert bot._malformed_actual_order_symbols
    assert bool(bot.dirty) is account_wide
    if account_wide:
        assert bot.dirty[0]["reason"] == "malformed_open_order_snapshot"


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        ({"amount": 2.0, "filled": 0.5, "remaining": 1.5}, 1.5),
        ({"amount": 2.0, "filled": 0.5}, 1.5),
        ({"qty": 1.5}, 1.5),
        ({"amount": 2.0}, None),
        ({"amount": 2.0, "filled": 0.5, "remaining": 1.4}, None),
        ({"amount": 2.0, "filled": 2.5, "remaining": 0.0}, None),
    ],
)
def test_remaining_open_quantity_requires_consistent_authoritative_fields(order, expected):
    assert reconciler.extract_order_remaining_qty(order) == expected


def test_unsupported_generic_connector_uses_legacy_open_order_identity():
    order = {
        "id": "generic-1",
        "symbol": "BTC/USDT:USDT",
        "side": "sell",
        "position_side": "long",
        "qty": 0.25,
        "price": 101.0,
        # Generic fallback preserves its legacy side/pside reconciliation and
        # does not enable the audited exact-type contradiction guard.
        "clientOrderId": _client_id("entry_grid_normal_long"),
    }
    bot = _SnapshotBot([order])
    bot._order_churn_gate_enabled_for_connector = False

    [normalized] = reconciler.snapshot_actual_orders(bot)["BTC/USDT:USDT"]

    assert normalized["qty"] == 0.25
    assert normalized["reduce_only"] is True
    assert normalized["type"] == "unknown"
    assert normalized["pb_order_type"] == "entry_grid_normal_long"
    assert bot.dirty == []


def test_unknown_order_type_is_managed_but_unknown_close_semantics_fail_closed():
    user_order = {
        "id": "manual-user-order",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "position_side": "long",
        "remaining": 1.0,
        "price": 90.0,
        "reduceOnly": False,
        "type": "stop_market",
    }
    bot = _SnapshotBot([user_order])
    [normalized] = reconciler.snapshot_actual_orders(bot)["BTC/USDT:USDT"]
    assert normalized["pb_order_type"] == "unknown"
    assert normalized["type"] == "unknown"
    to_cancel, to_create = reconciler.reconcile_symbol_orders(
        bot,
        "BTC/USDT:USDT",
        [normalized],
        [],
        (
            "symbol",
            "side",
            "position_side",
            "reduce_only",
            "type",
            "pb_order_type",
            "qty",
            "price",
        ),
        apply_mode_filters=False,
    )
    assert to_cancel == [normalized]
    assert to_create == []

    unknown_semantics = dict(user_order)
    unknown_semantics.pop("reduceOnly")
    malformed_bot = _SnapshotBot([unknown_semantics])
    assert reconciler.snapshot_actual_orders(malformed_bot)["BTC/USDT:USDT"] == []
    assert malformed_bot._malformed_actual_order_symbols == {"BTC/USDT:USDT"}


def test_arbitrary_hex_prefixed_client_id_is_not_trusted_as_pb_order_type():
    user_order = {
        "id": "user-order",
        "symbol": "BTC/USDT:USDT",
        "side": "buy",
        "position_side": "long",
        "remaining": 1.0,
        "price": 90.0,
        "reduceOnly": False,
        "type": "limit",
        # The legacy decoder accepts a leading four-hex token for historical
        # fill compatibility. Resting-order semantics require the explicit PB
        # marker so an unrelated user ID cannot fabricate a cohort type.
        "clientOrderId": "0007-user-created",
    }
    bot = _SnapshotBot([user_order])

    [normalized] = reconciler.snapshot_actual_orders(bot)["BTC/USDT:USDT"]

    assert normalized["pb_order_type"] == "unknown"
    assert bot.dirty == []


def test_mode_scope_contract_is_management_not_order_ownership():
    symbol = "BTC/USDT:USDT"
    entry = {
        "symbol": symbol,
        "position_side": "long",
        "reduce_only": False,
    }
    close = {
        "symbol": symbol,
        "position_side": "long",
        "reduce_only": True,
    }

    class Bot:
        PB_modes = {"long": {symbol: "manual"}, "short": {}}

    assert reconciler.apply_mode_filters(Bot(), symbol, [entry, close], [entry, close]) == (
        [],
        [],
    )
    Bot.PB_modes["long"][symbol] = "tp_only"
    assert reconciler.apply_mode_filters(Bot(), symbol, [entry, close], [entry, close]) == (
        [close],
        [close],
    )
    Bot.PB_modes["long"][symbol] = "tp_only_with_active_entry_cancellation"
    assert reconciler.apply_mode_filters(Bot(), symbol, [entry, close], [entry, close]) == (
        [entry, close],
        [close],
    )
    for fully_managed_mode in ("normal", "panic", "graceful_stop"):
        Bot.PB_modes["long"][symbol] = fully_managed_mode
        assert reconciler.apply_mode_filters(
            Bot(), symbol, [entry, close], [entry, close]
        ) == ([entry, close], [entry, close])


def test_manual_stop_preserves_only_forager_ema_entry_cancellation():
    symbol = "BTC/USDT:USDT"
    entry = {
        "id": "forager-entry",
        "symbol": symbol,
        "position_side": "long",
        "reduce_only": False,
    }
    close = {
        "id": "forager-close",
        "symbol": symbol,
        "position_side": "long",
        "reduce_only": True,
    }
    operator_entry = {
        "id": "operator-entry",
        "symbol": symbol,
        "position_side": "long",
        "reduce_only": False,
    }

    class Bot:
        PB_modes = {"long": {symbol: "manual"}, "short": {}}
        _orchestrator_ema_entry_cancellation_order_keys = {
            (symbol, "long", "exchange_id", "forager-entry")
        }

    assert reconciler.apply_mode_filters(
        Bot(), symbol, [entry, operator_entry, close], [entry, close]
    ) == ([entry], [])

    entry_with_both_ids = {
        **entry,
        "id": "exchange-id-arrived-later",
        "client_order_id": "forager-entry-client",
    }
    Bot._orchestrator_ema_entry_cancellation_order_keys = {
        (symbol, "long", "client_id", "forager-entry-client")
    }
    assert reconciler.apply_mode_filters(
        Bot(), symbol, [entry_with_both_ids, operator_entry, close], []
    ) == ([entry_with_both_ids], [])

    Bot._orchestrator_ema_entry_cancellation_order_keys = {
        (symbol, "short", "exchange_id", "forager-entry")
    }
    assert reconciler.apply_mode_filters(
        Bot(), symbol, [entry, close], [entry, close]
    ) == ([], [])


def _normalized_order(price: float) -> dict:
    return {
        "symbol": "BTC/USDT:USDT",
        "position_side": "long",
        "side": "buy",
        "reduce_only": False,
        "type": "limit",
        "pb_order_type": "entry_grid_normal_long",
        "qty": 1.0,
        "price": price,
    }


def test_tolerance_reconciliation_maximizes_one_to_one_matches():
    class Bot:
        _loss_gate_enabled = staticmethod(lambda: False)

        @staticmethod
        def live_value(key):
            assert key == "order_match_tolerance_fraction"
            return 0.0002

    # The first current order can match either actual; the second can match only
    # 100.02. A greedy first-match pass can preserve only one, while the
    # deterministic cohort pass preserves both.
    actual = [_normalized_order(100.02), _normalized_order(100.0)]
    current = [_normalized_order(100.01), _normalized_order(100.03)]

    to_cancel, to_create, skipped = reconciler.apply_order_match_tolerance(
        Bot(), actual, current
    )

    assert skipped == 2
    assert to_cancel == []
    assert to_create == []


def test_tolerance_reconciliation_maps_sorted_matches_back_to_source_orders():
    class Bot:
        _loss_gate_enabled = staticmethod(lambda: False)

        @staticmethod
        def live_value(key):
            assert key == "order_match_tolerance_fraction"
            return 0.0002

    unmatched_actual = _normalized_order(200.0)
    matching_actual = _normalized_order(100.0)
    unmatched_current = _normalized_order(300.0)
    matching_current = _normalized_order(100.01)

    to_cancel, to_create, skipped = reconciler.apply_order_match_tolerance(
        Bot(),
        [unmatched_actual, matching_actual],
        [unmatched_current, matching_current],
    )

    assert skipped == 1
    assert to_cancel == [unmatched_actual]
    assert to_create == [unmatched_current]


def test_churn_evidence_never_preserves_a_stale_actual_order():
    class Bot:
        _loss_gate_enabled = staticmethod(lambda: False)

        @staticmethod
        def live_value(key):
            assert key == "order_match_tolerance_fraction"
            return 0.0002

    actual = _normalized_order(100.0)
    current = {
        **_normalized_order(100.1),
        "_churn_evidence": True,
        "_churn_reason": "continuous_price_drift",
    }

    to_cancel, to_create, skipped = reconciler.apply_order_match_tolerance(
        Bot(), [actual], [current]
    )

    assert skipped == 0
    assert to_cancel == [actual]
    assert to_create == [current]


def test_time_in_force_and_post_only_do_not_change_resting_order_identity():
    actual = {
        **_normalized_order(100.0),
        "time_in_force": "GTC",
        "post_only": False,
    }
    current = {
        **_normalized_order(100.0),
        "time_in_force": "PO",
        "post_only": True,
    }
    keys = (
        "symbol",
        "side",
        "position_side",
        "reduce_only",
        "type",
        "pb_order_type",
        "qty",
        "price",
    )

    to_cancel, to_create = reconciler.reconcile_symbol_orders(
        object(),
        "BTC/USDT:USDT",
        [actual],
        [current],
        keys,
        apply_mode_filters=False,
    )

    assert to_cancel == []
    assert to_create == []


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("pb_order_type", "entry_ema_anchor_long"),
        ("type", "market"),
        ("reduce_only", True),
    ],
)
def test_semantic_identity_mismatches_require_reconciliation(field, replacement):
    actual = _normalized_order(100.0)
    current = _normalized_order(100.0)
    current[field] = replacement
    keys = (
        "symbol",
        "side",
        "position_side",
        "reduce_only",
        "type",
        "pb_order_type",
        "qty",
        "price",
    )

    to_cancel, to_create = reconciler.reconcile_symbol_orders(
        object(),
        "BTC/USDT:USDT",
        [actual],
        [current],
        keys,
        apply_mode_filters=False,
    )

    assert to_cancel == [actual]
    assert to_create == [current]


def test_unsupported_generic_connector_preserves_legacy_tolerance_matching():
    class Bot:
        _loss_gate_enabled = staticmethod(lambda: False)

        _order_churn_gate_enabled_for_connector = False

        @staticmethod
        def live_value(key):
            assert key == "order_match_tolerance_fraction"
            return 0.0002

    actual = {
        **_normalized_order(100.0),
        "pb_order_type": "unknown",
        "type": "unknown",
    }
    current = _normalized_order(100.01)

    to_cancel, to_create, skipped = reconciler.apply_order_match_tolerance(
        Bot(), [actual], [current]
    )

    assert skipped == 1
    assert to_cancel == []
    assert to_create == []


def test_rust_risk_active_pairs_cover_risk_orders_and_loss_gate_blocks():
    idx_to_symbol = {
        0: "BTC/USDT:USDT",
        1: "ETH/USDT:USDT",
        2: "SOL/USDT:USDT",
    }
    out = {
        "orders": [
            {
                "symbol_idx": 0,
                "pside": "long",
                "execution_priority": "ordinary",
            },
            {
                "symbol_idx": 1,
                "pside": "short",
                "execution_priority": "risk_critical",
            },
        ],
        "diagnostics": {
            "loss_gate_blocks": [
                {"symbol_idx": 2, "pside": "long"},
                {"symbol_idx": 1, "pside": "short"},
            ]
        },
    }

    assert reconciler.order_churn_risk_active_pairs_from_rust_output(
        out, idx_to_symbol
    ) == (("ETH/USDT:USDT", "short"), ("SOL/USDT:USDT", "long"))


@pytest.mark.parametrize("field", ["id", "clientOid", "reduceOnly", "remaining", "filled", "price", "side", "status", "execution_type", "execution_priority", "posSide", "positionIdx", "ps", "is_reduce_only", "posMode", "holdMode", "holdSide"])
def test_order_observation_projects_reconciliation_fields(field):
    from live.hsl_runtime import observe_open_orders

    row = {"symbol": "symbol", "info": {"updatedAt": 123}}
    bot = SimpleNamespace(open_orders={"symbol": [row]})
    before = observe_open_orders(bot)
    row["info"]["updatedAt"] += 1
    assert observe_open_orders(bot) == before
    row["info"][field] = 1
    assert observe_open_orders(bot) != before


def test_order_observation_distinguishes_empty_info_from_venue_metadata():
    from live.hsl_runtime import observe_open_orders

    order = {"info": {}}
    bot = SimpleNamespace(open_orders={"symbol": [order]})
    empty = observe_open_orders(bot)
    order["info"]["updatedAt"] = 123
    assert observe_open_orders(bot) != empty


@pytest.mark.parametrize("pside,side,size", [("long", "sell", 1.0), ("short", "buy", -1.0)])
@pytest.mark.parametrize("mode,held,preserve", [
    ("normal", 1, True), ("panic", 1, False), ("manual", 1, False),
    ("normal", 0, False), ("normal", -1, False),
])
def test_unavailable_close_reconciliation(pside, side, size, mode, held, preserve):
    symbol = "BTC/USDT:USDT"
    bot = SimpleNamespace(positions={symbol: {pside: {"size": size * held}}},
                          PB_modes={pside: {symbol: mode}})
    near = dict(symbol=symbol, position_side=pside, side=side, reduce_only=True,
                qty=0.6, price=100.0)
    far = dict(near, price=110.0 if pside == "long" else 90.0)
    entry = dict(near, reduce_only=False, side="buy" if pside == "long" else "sell")
    cancel, create = reconciler.reconcile_symbol_orders(
        bot, symbol, [far, near, entry], [], ("price",), apply_mode_filters=False,
        close_unavailable_psides=[pside],
    )
    assert create == []
    assert cancel == ([far, entry] if preserve else [far, near, entry])


@pytest.mark.parametrize("native_reduce_only", [True, False, None])
def test_unavailable_close_requires_confirmed_close_only_semantics(native_reduce_only):
    symbol = "BTC/USDT:USDT"
    order = dict(id="1", symbol=symbol, side="sell", position_side="long", qty=0.25, price=102)
    if native_reduce_only is not None:
        order["reduceOnly"] = native_reduce_only
    bot = _SnapshotBot([order])
    bot._order_churn_gate_enabled_for_connector = False
    [normalized] = reconciler.snapshot_actual_orders(bot, close_unavailable={symbol: {"long"}})[symbol]
    assert normalized["reduce_only"] is (native_reduce_only is True)


def test_preserved_closes_share_quantity_with_matched_and_new_reducers():
    symbol = "BTC/USDT:USDT"
    bot = SimpleNamespace(positions={symbol: {"long": {"size": 1.0}}})
    matched = dict(symbol=symbol, position_side="long", side="sell", reduce_only=True,
                   qty=0.3, price=102)
    new = dict(matched, qty=0.4, price=100)
    fits = dict(matched, price=101)
    excess = dict(matched, qty=0.1, price=103)
    cancel, create = reconciler.reconcile_symbol_orders(
        bot, symbol, [matched, fits, excess], [matched.copy(), new], ("price", "qty"),
        apply_mode_filters=False, close_unavailable_psides={"long"},
    )
    assert cancel == [excess]
    assert create == [new]


def test_unconfirmed_close_cannot_satisfy_an_independent_reducer():
    symbol = "BTC/USDT:USDT"
    bot = SimpleNamespace(positions={symbol: {"long": {"size": 1.0}}})
    actual = dict(symbol=symbol, position_side="long", side="sell", reduce_only=False,
                  qty=1.0, price=102)
    reducer = dict(actual, reduce_only=True)
    cancel, create = reconciler.reconcile_symbol_orders(
        bot, symbol, [actual], [reducer], ("price", "qty"), apply_mode_filters=False,
        close_unavailable_psides={"long"},
    )
    assert cancel == [actual]
    assert create == [reducer]


def test_partial_generic_close_preserves_remainder_and_emits_structured_observations():
    from live.event_bus import EventTypes, LiveEvent, format_console_event

    symbol = "BTC/USDT:USDT"
    order = dict(id="partial-1", symbol=symbol, position_side="long", side="sell",
                 price=103.0, reduceOnly=True, qty=1.0, amount=1.0, filled=0.4, remaining=0.6)
    bot = _SnapshotBot([order])
    bot._order_churn_gate_enabled_for_connector = False
    bot.positions = {symbol: {"long": {"size": 0.6}}}
    events = []
    bot._emit_live_event = lambda kind, **kwargs: events.append(LiveEvent(kind, **kwargs))
    row = dict(symbol_idx=0, pside="long", status="close_unavailable",
               degraded_threshold_only=False, entries_suppressed=True)
    for _ in range(2):
        reconciler.observe_close_availability(bot, {"diagnostics": {"close_availability": [row]}}, {0: symbol})
        actual = reconciler.snapshot_actual_orders(bot, close_unavailable={symbol: {"long"}})[symbol]
        assert actual[0]["qty"] == 0.6
        assert reconciler.reconcile_symbol_orders(
            bot, symbol, actual, [], ("price", "qty"), apply_mode_filters=False,
            close_unavailable_psides={"long"},
        ) == ([], [])
    transition, preservation = events
    assert (transition.event_type, transition.symbol, transition.pside) == (EventTypes.CLOSE_AVAILABILITY, symbol, "long")
    assert transition.data == {"status": "close_unavailable", "entries_suppressed": True, "degraded_threshold_only": False}
    assert preservation.event_type == EventTypes.RESTING_CLOSE_PRESERVED
    assert preservation.data == {
        "order_count": 1, "position_qty": 0.6, "remaining_qty": 0.6,
        "orders": [{"id": "partial-1", "qty": 0.6, "price": 103.0}],
    }
    assert "suppressing entries" in format_console_event(transition)
    assert "preserving 1 resting" in format_console_event(preservation)


def _degraded_loss_gate_out(
    *,
    symbol_idx: int = 0,
    pside: str = "long",
    order_type: str = "close_grid_long",
    qty: float = -2.0,
    price: float = 95.0,
    execution_type: str = "limit",
    outcome: str = "blocked",
    reason: str = "loss_gate_exhausted",
):
    return {
        "diagnostics": {
            "close_allocations": [
                {
                    "symbol_idx": symbol_idx,
                    "pside": pside,
                    "order_type": order_type,
                    "execution_type": execution_type,
                    "proposed_qty": qty,
                    "final_qty": 0.0 if outcome == "blocked" else qty,
                    "price": price,
                    "outcome": outcome,
                    "reason": reason,
                }
            ]
        }
    }


def _degraded_resting_close(
    symbol: str,
    *,
    order_id: str = "close-1",
    pside: str = "long",
    qty: float = 2.0,
    price: float = 95.0,
    pb_order_type: str = "close_grid_long",
    order_type: str = "limit",
):
    return {
        "id": order_id,
        "symbol": symbol,
        "side": "sell" if pside == "long" else "buy",
        "position_side": pside,
        "qty": qty,
        "price": price,
        "reduce_only": True,
        "type": order_type,
        "pb_order_type": pb_order_type,
        "custom_id": f"pb-{order_id}",
    }


@pytest.mark.parametrize(
    "resting_price, resting_qty, tolerance, expected_preserved",
    [
        pytest.param(95.0, 2.0, 0.0, True, id="exact-match-zero-tolerance"),
        pytest.param(95.15, 2.003, 0.002, True, id="within-price-and-qty-tolerance"),
        pytest.param(95.5, 2.0, 0.002, False, id="price-drifted-outside-tolerance"),
        pytest.param(95.0, 2.1, 0.002, False, id="qty-drifted-outside-tolerance"),
    ],
)
def test_degraded_loss_gate_preserves_matching_resting_close_within_tolerance(
    resting_price, resting_qty, tolerance, expected_preserved
):
    from live.event_bus import EventTypes, LiveEvent, ReasonCodes, format_console_event

    symbol = "BTC/USDT:USDT"
    resting = _degraded_resting_close(symbol, price=resting_price, qty=resting_qty)
    bot = _SnapshotBot([resting])
    bot._loss_gate_enabled = lambda: True
    bot.positions = {symbol: {"long": {"size": max(2.0, resting_qty)}}}
    bot.PB_modes = {"long": {symbol: "normal"}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": tolerance}[key]
    events = []
    bot._emit_live_event = lambda kind, **kwargs: events.append(LiveEvent(kind, **kwargs))

    blocked = reconciler.observe_degraded_loss_gate_blocked_closes(
        bot,
        _degraded_loss_gate_out(price=95.0, qty=-2.0),
        {0: symbol},
        realized_loss_budget_degraded=True,
    )
    keys = (
        "symbol", "side", "position_side", "reduce_only", "type", "pb_order_type", "qty", "price",
    )
    to_cancel, to_create = reconciler.reconcile_symbol_orders(
        bot,
        symbol,
        [resting],
        [],
        keys,
        apply_mode_filters=False,
        degraded_loss_gate_blocked_closes=blocked[symbol],
    )
    assert to_create == []
    if expected_preserved:
        assert to_cancel == []
        (preservation,) = events
        assert preservation.event_type == EventTypes.RESTING_CLOSE_PRESERVED
        assert preservation.level == "info"
        assert preservation.reason_code == ReasonCodes.REALIZED_LOSS_GATE_BLOCKED
        assert "realized-loss budget degraded" in format_console_event(preservation)
    else:
        assert to_cancel == [resting]
        assert events == []


def test_degraded_loss_gate_resting_close_preserved_throttles_console_only_and_hashes_all_orders():
    from live import event_emitters
    from live.event_bus import (
        EventTypes,
        LiveEvent,
        LiveEventPipeline,
        RESTING_CLOSE_PRESERVED_REMINDER_MS,
        ReasonCodes,
    )

    class _ListSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    symbol = "BTC/USDT:USDT"
    resting = _degraded_resting_close(symbol, order_id="close-1", price=95.0, qty=2.0)
    structured = _ListSink()
    console = _ListSink()
    text = _ListSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[structured], console_sink=console, text_sink=text
    )
    now_ms = [1_000_000]
    bot = _SnapshotBot([resting])
    bot._loss_gate_enabled = lambda: True
    bot.positions = {symbol: {"long": {"size": 2.0}}}
    bot.PB_modes = {"long": {symbol: "normal"}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.002}[key]
    bot._live_event_pipeline = pipeline
    bot._emit_live_event = lambda kind, **kwargs: pipeline.emit(
        LiveEvent(kind, ts_ms=now_ms[0], **kwargs)
    )
    keys = (
        "symbol", "side", "position_side", "reduce_only", "type", "pb_order_type", "qty", "price",
    )

    def _run_degraded(order, *, pos_size=2.0):
        bot.positions[symbol]["long"]["size"] = pos_size
        blocked = reconciler.observe_degraded_loss_gate_blocked_closes(
            bot,
            _degraded_loss_gate_out(price=order["price"], qty=-order["qty"]),
            {0: symbol},
            realized_loss_budget_degraded=True,
        )
        return reconciler.reconcile_symbol_orders(
            bot,
            symbol,
            [order],
            [],
            keys,
            apply_mode_filters=False,
            degraded_loss_gate_blocked_closes=blocked[symbol],
        )

    def _run_recovered():
        reconciler.observe_degraded_loss_gate_blocked_closes(
            bot,
            _degraded_loss_gate_out(price=95.0, qty=-2.0),
            {0: symbol},
            realized_loss_budget_degraded=False,
        )

    try:
        # 1. First preservation emits INFO to structured, console, and text sinks.
        assert _run_degraded(resting) == ([], [])
        assert pipeline.flush(timeout=2.0)
        assert len(structured.events) == 1
        assert len(console.events) == 1
        assert len(text.events) == 1
        assert structured.events[-1].level == "info"
        assert structured.events[-1].reason_code == ReasonCodes.REALIZED_LOSS_GATE_BLOCKED

        # 2. Brief recovery clears reconciler dedup, then degraded recurs 3m later on the exact
        #    same resting order & position -> structured still records the transition (Event Stream
        #    First) at INFO while console and text throttle the unchanged repeat.
        _run_recovered()
        now_ms[0] += 180_000
        assert _run_degraded(resting) == ([], [])
        assert pipeline.flush(timeout=2.0)
        assert len(structured.events) == 2
        assert len(console.events) == 1
        assert len(text.events) == 1

        # 3. After 30m, an unchanged repeat projects one INFO reminder to console and text.
        _run_recovered()
        now_ms[0] += RESTING_CLOSE_PRESERVED_REMINDER_MS
        assert _run_degraded(resting) == ([], [])
        assert pipeline.flush(timeout=2.0)
        assert len(structured.events) == 3
        assert len(console.events) == 2
        assert len(text.events) == 2

        # 4. Material change (new resting order id / price) projects immediately without waiting 30m.
        _run_recovered()
        now_ms[0] += 60_000
        replaced = _degraded_resting_close(symbol, order_id="close-2", price=96.0, qty=2.0)
        assert _run_degraded(replaced) == ([], [])
        assert pipeline.flush(timeout=2.0)
        assert len(structured.events) == 4
        assert len(console.events) == 3
        assert len(text.events) == 3
        assert console.events[-1].data["orders"][0]["id"] == "close-2"

        # 5. Changing only the 13th preserved order (beyond the 12-row payload cap) changes
        #    orders_digest and remaining_qty and projects immediately to console and text.
        thirteen_orders = [
            _degraded_resting_close(symbol, order_id=f"c-{i}", price=95.0 + i * 0.1, qty=1.0)
            for i in range(13)
        ]
        now_ms[0] += 60_000
        event_emitters.emit_resting_close_preserved(
            bot,
            symbol,
            "long",
            thirteen_orders,
            13.0,
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
        )
        assert pipeline.flush(timeout=2.0)
        assert len(console.events) == 4
        assert len(console.events[-1].data["orders"]) == 12
        first_digest = console.events[-1].data["orders_digest"]

        mutated_thirteen = list(thirteen_orders)
        mutated_thirteen[12] = _degraded_resting_close(
            symbol, order_id="c-12", price=95.0 + 12 * 0.1, qty=2.0
        )
        now_ms[0] += 60_000
        event_emitters.emit_resting_close_preserved(
            bot,
            symbol,
            "long",
            mutated_thirteen,
            13.0,
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
        )
        assert pipeline.flush(timeout=2.0)
        assert len(structured.events) == 6
        assert len(console.events) == 5
        assert len(text.events) == 5
        assert len(console.events[-1].data["orders"]) == 12
        assert console.events[-1].data["remaining_qty"] == pytest.approx(14.0)
        assert console.events[-1].data["orders_digest"] != first_digest

        # 6. Non-loss-gate preservation (close_unavailable) retains WARNING level and is never throttled.
        now_ms[0] += 1_000
        event_emitters.emit_resting_close_preserved(bot, symbol, "long", [replaced], 2.0)
        now_ms[0] += 1_000
        event_emitters.emit_resting_close_preserved(bot, symbol, "long", [replaced], 2.0)
        assert pipeline.flush(timeout=2.0)
        assert console.events[-1].level == "warning"
        assert console.events[-1].reason_code is None
        assert len(console.events) == 7
        assert len(text.events) == 7
    finally:
        assert pipeline.close(timeout=2.0)


def test_resting_close_preserved_failed_console_write_does_not_arm_throttle():
    from live import event_emitters
    from live.event_bus import EventTypes, LiveEvent, LiveEventPipeline, ReasonCodes

    class _FailOnceSink:
        def __init__(self):
            self.fail_next = True
            self.events = []

        def write(self, event):
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("transient console write error")
            self.events.append(event)

    class _ListSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    symbol = "BTC/USDT:USDT"
    resting = _degraded_resting_close(symbol, order_id="close-1", price=95.0, qty=2.0)
    structured = _ListSink()
    console = _FailOnceSink()
    text = _FailOnceSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[structured], console_sink=console, text_sink=text
    )
    now_ms = [1_000_000]
    bot = _SnapshotBot([resting])
    bot._live_event_pipeline = pipeline
    bot._emit_live_event = lambda kind, **kwargs: pipeline.emit(
        LiveEvent(kind, ts_ms=now_ms[0], **kwargs)
    )
    try:
        def _preserved(sink):
            return [e for e in sink.events if e.event_type == EventTypes.RESTING_CLOSE_PRESERVED]

        # 1. First write fails on console and text; structured still records it.
        event_emitters.emit_resting_close_preserved(
            bot, symbol, "long", [resting], 2.0,
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
        )
        assert pipeline.flush(timeout=2.0)
        assert len(_preserved(structured)) == 1
        assert len(_preserved(console)) == 0
        assert len(_preserved(text)) == 0

        # 2. One minute later after sink recovery, the identical preservation MUST project
        #    immediately because the failed write did not arm the 30-minute throttle.
        now_ms[0] += 60_000
        event_emitters.emit_resting_close_preserved(
            bot, symbol, "long", [resting], 2.0,
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
        )
        assert pipeline.flush(timeout=2.0)
        assert len(_preserved(structured)) == 2
        assert len(_preserved(console)) == 1
        assert len(_preserved(text)) == 1

        # 3. Now that delivery succeeded, a repeat 1 minute later IS throttled on console/text.
        now_ms[0] += 60_000
        event_emitters.emit_resting_close_preserved(
            bot, symbol, "long", [resting], 2.0,
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
        )
        assert pipeline.flush(timeout=2.0)
        assert len(_preserved(structured)) == 3
        assert len(_preserved(console)) == 1
        assert len(_preserved(text)) == 1
    finally:
        assert pipeline.close(timeout=2.0)


def test_resting_close_preserved_production_console_stream_oserror_does_not_arm_throttle():
    import logging
    from live import event_emitters
    from live.event_bus import (
        ConsoleSummarySink,
        EventTypes,
        LiveEvent,
        LiveEventPipeline,
        ReasonCodes,
    )

    class _FailOnceStream:
        def __init__(self):
            self.fail_next = True
            self.lines = []

        def write(self, data):
            if self.fail_next:
                self.fail_next = False
                raise OSError("broken console stream")
            self.lines.append(data)
            return len(data)

        def flush(self):
            pass

    class _ListSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    stream = _FailOnceStream()
    handler = logging.StreamHandler(stream)
    handler.handleError = lambda _record: None
    logger = logging.getLogger("test.console_summary_stream_fail_once")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)

    structured = _ListSink()
    console_sink = ConsoleSummarySink(logger=logger)
    pipeline = LiveEventPipeline(
        structured_sinks=[structured], console_sink=console_sink
    )
    now_ms = [1_000_000]
    symbol = "BTC/USDT:USDT"
    resting = _degraded_resting_close(symbol, order_id="close-1", price=95.0, qty=2.0)
    bot = _SnapshotBot([resting])
    bot._live_event_pipeline = pipeline
    bot._emit_live_event = lambda kind, **kwargs: pipeline.emit(
        LiveEvent(kind, ts_ms=now_ms[0], **kwargs)
    )
    try:
        ev1 = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=now_ms[0],
            level="info",
            symbol=symbol,
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data={
                "order_count": 1,
                "position_qty": 2.0,
                "remaining_qty": 2.0,
                "orders_digest": "abcd1234",
                "orders": [{"id": "close-1", "qty": 2.0, "price": 95.0}],
            },
        )
        pipeline.emit(ev1)
        assert pipeline.flush(timeout=2.0)
        assert pipeline.was_delivered_to_console(ev1) is False
        assert stream.lines == []

        # One minute later with recovered stream -> MUST write to console immediately.
        now_ms[0] += 60_000
        ev2 = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=now_ms[0],
            level="info",
            symbol=symbol,
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data=dict(ev1.data),
        )
        pipeline.emit(ev2)
        assert pipeline.flush(timeout=2.0)
        assert pipeline.was_delivered_to_console(ev2) is True
        assert len(stream.lines) == 1

        # One minute after successful delivery -> throttled on console, still in structured.
        now_ms[0] += 60_000
        ev3 = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=now_ms[0],
            level="info",
            symbol=symbol,
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data=dict(ev1.data),
        )
        pipeline.emit(ev3)
        assert pipeline.flush(timeout=2.0)
        assert pipeline.was_delivered_to_console(ev3) is False
        assert len(stream.lines) == 1
        assert len(structured.events) == 3
    finally:
        logger.handlers.clear()
        assert pipeline.close(timeout=2.0)


@pytest.mark.parametrize("failing_target", ["file", "stderr"])
def test_resting_close_preserved_independent_console_and_rotating_file_checkpoints(
    tmp_path, failing_target
):
    import logging
    from logging.handlers import RotatingFileHandler
    from live.event_bus import (
        ConsoleSummarySink,
        EventTypes,
        LiveEvent,
        LiveEventPipeline,
        ReasonCodes,
        RESTING_CLOSE_PRESERVED_REMINDER_MS,
    )

    class _FailOnceStream:
        def __init__(self, fail_once: bool):
            self.fail_next = fail_once
            self.lines = []

        def write(self, data):
            if self.fail_next:
                self.fail_next = False
                raise OSError("transient stderr failure")
            self.lines.append(data)
            return len(data)

        def flush(self):
            pass

    class _FailOnceRotatingFileHandler(RotatingFileHandler):
        def __init__(self, filename, *, fail_once: bool):
            super().__init__(filename, maxBytes=1_000_000, backupCount=1, encoding="utf-8")
            self.fail_next = fail_once

        def emit(self, record):
            if self.fail_next:
                self.fail_next = False
                try:
                    raise OSError("transient rotating file write failure")
                except Exception:
                    self.handleError(record)
                    return
            super().emit(record)

    class _ListSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    log_path = tmp_path / f"bot_{failing_target}.log"
    stderr_stream = _FailOnceStream(fail_once=(failing_target == "stderr"))
    stderr_handler = logging.StreamHandler(stderr_stream)
    stderr_handler.handleError = lambda _record: None
    file_handler = _FailOnceRotatingFileHandler(
        str(log_path), fail_once=(failing_target == "file")
    )
    file_handler.handleError = lambda _record: None

    logger = logging.getLogger(f"test.console_and_rotating_file_{failing_target}")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.addHandler(stderr_handler)
    logger.addHandler(file_handler)

    structured = _ListSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        console_sink=ConsoleSummarySink(logger=logger),
    )
    now_ms = [1_000_000]
    symbol = "BTC/USDT:USDT"
    base_data = {
        "order_count": 1,
        "position_qty": 2.0,
        "remaining_qty": 2.0,
        "orders_digest": "abcd1234",
        "orders": [{"id": "close-1", "qty": 2.0, "price": 95.0}],
    }

    def _file_lines():
        file_handler.flush()
        text = log_path.read_text(encoding="utf-8")
        return [line for line in text.splitlines() if line.strip() and "console_sink_failed" not in line]

    def _stderr_lines():
        return [line for line in stderr_stream.lines if "console_sink_failed" not in line]

    try:
        # Minute 0: healthy destination records 1 line and arms its 30m throttle;
        # failing destination records 0 lines and stays unarmed.
        ev0 = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=now_ms[0],
            level="info",
            symbol=symbol,
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data=dict(base_data),
        )
        pipeline.emit(ev0)
        assert pipeline.flush(timeout=2.0)
        if failing_target == "file":
            assert len(_stderr_lines()) == 1
            assert len(_file_lines()) == 0
        else:
            assert len(_stderr_lines()) == 0
            assert len(_file_lines()) == 1

        # Minute 1: ONLY the previously failing destination writes; the already-delivered
        # destination MUST NOT duplicate its line.
        now_ms[0] += 60_000
        ev1 = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=now_ms[0],
            level="info",
            symbol=symbol,
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data=dict(base_data),
        )
        pipeline.emit(ev1)
        assert pipeline.flush(timeout=2.0)
        assert len(_stderr_lines()) == 1
        assert len(_file_lines()) == 1

        # Minute 2: both destinations are now throttled; structured still captures the event.
        now_ms[0] += 60_000
        ev2 = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=now_ms[0],
            level="info",
            symbol=symbol,
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data=dict(base_data),
        )
        pipeline.emit(ev2)
        assert pipeline.flush(timeout=2.0)
        assert len(_stderr_lines()) == 1
        assert len(_file_lines()) == 1
        assert len(structured.events) == 3

        # Past 30m after minute 1: both destinations emit one reminder line each.
        now_ms[0] += RESTING_CLOSE_PRESERVED_REMINDER_MS
        ev3 = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=now_ms[0],
            level="info",
            symbol=symbol,
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data=dict(base_data),
        )
        pipeline.emit(ev3)
        assert pipeline.flush(timeout=2.0)
        assert len(_stderr_lines()) == 2
        assert len(_file_lines()) == 2
        assert len(structured.events) == 4
    finally:
        logger.handlers.clear()
        file_handler.close()
        assert pipeline.close(timeout=2.0)


def test_console_sink_concurrent_throttle_filter_replacement_and_closed_stderr_isolation(
    tmp_path,
):
    import logging
    import threading
    from logging.handlers import RotatingFileHandler
    from live.event_bus import (
        ConsoleSummarySink,
        EventTypes,
        LiveEvent,
        LiveEventPipeline,
        ReasonCodes,
    )

    class _ListSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    # 1. Concurrent emissions while stderr write is paused must reserve admission atomically
    #    so both destinations receive exactly one line instead of duplicating.
    entered_write = threading.Event()
    release_write = threading.Event()

    class _BlockingFirstStream:
        def __init__(self):
            self.lines = []
            self._first = True

        def write(self, data):
            if self._first:
                self._first = False
                entered_write.set()
                assert release_write.wait(timeout=2.0)
            self.lines.append(data)
            return len(data)

        def flush(self):
            pass

    log_path = tmp_path / "concurrent.log"
    stream = _BlockingFirstStream()
    h_stderr = logging.StreamHandler(stream)
    h_file = RotatingFileHandler(str(log_path), maxBytes=1_000_000, backupCount=1, encoding="utf-8")

    # 2. Destination-specific Python 3.12 LogRecord replacement filter on the rotating file.
    class _RedactingFilter(logging.Filter):
        def filter(self, record):
            return logging.LogRecord(
                record.name,
                record.levelno,
                record.pathname,
                record.lineno,
                "[REDACTED_FILE_RECORD]",
                (),
                None,
            )

    h_file.addFilter(_RedactingFilter())

    logger = logging.getLogger("test.console_concurrent_and_filter")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.addHandler(h_stderr)
    logger.addHandler(h_file)

    structured = _ListSink()
    pipeline = LiveEventPipeline(
        structured_sinks=[structured],
        console_sink=ConsoleSummarySink(logger=logger),
    )
    try:
        ev_a = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=2_000_000,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data={
                "order_count": 1,
                "position_qty": 2.0,
                "remaining_qty": 2.0,
                "orders_digest": "same1234",
                "orders": [{"id": "c1", "qty": 2.0, "price": 95.0}],
            },
        )
        ev_b = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=2_000_100,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data=dict(ev_a.data),
        )
        t1 = threading.Thread(target=pipeline.emit, args=(ev_a,))
        t1.start()
        assert entered_write.wait(timeout=2.0)
        # Emit identical event concurrently from main thread while t1 is inside stderr write.
        pipeline.emit(ev_b)
        release_write.set()
        t1.join(timeout=2.0)
        assert not t1.is_alive()
        assert pipeline.flush(timeout=2.0)

        h_file.flush()
        file_lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(stream.lines) == 1
        assert len(file_lines) == 1
        assert "[REDACTED_FILE_RECORD]" in file_lines[0]
        assert "[REDACTED_FILE_RECORD]" not in stream.lines[0]
        assert len(structured.events) == 2
    finally:
        logger.handlers.clear()
        h_file.close()
        assert pipeline.close(timeout=2.0)

    # 3. Closed stderr stream whose handleError raises ValueError must NOT abort the rotating
    #    file handler or durable structured enqueueing.
    log_path2 = tmp_path / "closed_stderr.log"

    class _ClosedStream:
        def write(self, _data):
            raise ValueError("I/O operation on closed file")

        def flush(self):
            raise ValueError("I/O operation on closed file")

    h_bad = logging.StreamHandler(_ClosedStream())

    def _raising_handle_error(_record):
        raise ValueError("handleError failed on closed stderr")

    h_bad.handleError = _raising_handle_error
    h_good = RotatingFileHandler(str(log_path2), maxBytes=1_000_000, backupCount=1, encoding="utf-8")

    logger2 = logging.getLogger("test.console_closed_stderr_isolation")
    logger2.handlers.clear()
    logger2.propagate = False
    logger2.setLevel(logging.INFO)
    logger2.addHandler(h_bad)
    logger2.addHandler(h_good)

    structured2 = _ListSink()
    pipeline2 = LiveEventPipeline(
        structured_sinks=[structured2],
        console_sink=ConsoleSummarySink(logger=logger2),
    )
    try:
        ev = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=3_000_000,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data={
                "order_count": 1,
                "position_qty": 2.0,
                "remaining_qty": 2.0,
                "orders_digest": "iso1234",
                "orders": [{"id": "c1", "qty": 2.0, "price": 95.0}],
            },
        )
        emitted = pipeline2.emit(ev)
        assert emitted is not None
        assert pipeline2.flush(timeout=2.0)
        h_good.flush()
        good_lines = [
            ln
            for ln in log_path2.read_text(encoding="utf-8").splitlines()
            if ln.strip() and "console_sink_failed" not in ln
        ]
        assert len(good_lines) == 1
        assert len(structured2.events) == 1
    finally:
        logger2.handlers.clear()
        h_good.close()
        assert pipeline2.close(timeout=2.0)


def test_console_sink_hsl_retry_overlapping_failures_and_level_promotion(tmp_path):
    import logging
    import threading
    import time
    from logging.handlers import RotatingFileHandler
    from live.event_bus import (
        ConsoleSummarySink,
        EventTypes,
        LiveEvent,
        LiveEventPipeline,
        ReasonCodes,
    )

    class _ListSink:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(event)

    # 1. Failed HSL console write must NOT advance ConsoleAdmission; recovery retries immediately.
    class _FailOnceStream:
        def __init__(self):
            self.fail_next = True
            self.lines = []

        def write(self, data):
            if self.fail_next:
                self.fail_next = False
                raise OSError("hsl stderr write failed")
            self.lines.append(data)
            return len(data)

        def flush(self):
            pass

    hsl_stream = _FailOnceStream()
    h_hsl = logging.StreamHandler(hsl_stream)
    h_hsl.handleError = lambda _r: (_ for _ in ()).throw(ValueError("broken handleError"))
    hsl_logger = logging.getLogger("test.hsl_admission_retry_on_failure")
    hsl_logger.handlers.clear()
    hsl_logger.propagate = False
    hsl_logger.setLevel(logging.INFO)
    hsl_logger.addHandler(h_hsl)

    hsl_structured = _ListSink()
    hsl_pipeline = LiveEventPipeline(
        structured_sinks=[hsl_structured],
        console_sink=ConsoleSummarySink(logger=hsl_logger),
    )
    try:
        hsl_data = {
            "engine": "hsl",
            "pside": "long",
            "tier": "yellow",
            "console_state": "a" * 64,
            "observation_status": "current",
            "account_unavailable": [],
            "drawdown_score": 0.12,
            "drawdown_raw": 0.12,
            "drawdown_ema": 0.11,
            "halted": False,
        }
        ev_hsl_1 = LiveEvent(
            EventTypes.HSL_STATUS,
            ts_ms=4_000_000,
            level="warning",
            status="degraded",
            pside="long",
            data=dict(hsl_data),
        )
        ev_hsl_2 = LiveEvent(
            EventTypes.HSL_STATUS,
            ts_ms=4_001_000,
            level="warning",
            status="degraded",
            pside="long",
            data=dict(hsl_data),
        )
        ev_hsl_3 = LiveEvent(
            EventTypes.HSL_STATUS,
            ts_ms=4_002_000,
            level="warning",
            status="degraded",
            pside="long",
            data=dict(hsl_data),
        )
        # 1st fails on stream -> admission MUST NOT advance.
        hsl_pipeline.emit(ev_hsl_1)
        assert hsl_pipeline.flush(timeout=2.0)
        assert hsl_stream.lines == []
        # 2nd recovers -> retries immediately and advances admission.
        hsl_pipeline.emit(ev_hsl_2)
        assert hsl_pipeline.flush(timeout=2.0)
        assert len(hsl_stream.lines) == 1
        # 3rd identical warning right after -> suppressed by ConsoleAdmission while structured keeps all 3.
        hsl_pipeline.emit(ev_hsl_3)
        assert hsl_pipeline.flush(timeout=2.0)
        assert len(hsl_stream.lines) == 1
        assert len(hsl_structured.events) == 3
        # 1b. Split-handler HSL delivery (stderr + rotating file): stderr fails while rotating
        #     file succeeds -> file advances its admission checkpoint (suppressing repeats),
        #     while stderr retries immediately on recovery and suppresses the 3rd warning.
        hsl_split_log = tmp_path / "hsl_split.log"
        hsl_split_stream = _FailOnceStream()
        h_hsl_stderr = logging.StreamHandler(hsl_split_stream)
        h_hsl_stderr.handleError = lambda _r: None
        h_hsl_file = RotatingFileHandler(
            str(hsl_split_log), maxBytes=1_000_000, backupCount=1, encoding="utf-8"
        )
        hsl_split_logger = logging.getLogger("test.hsl_split_handler_retry")
        hsl_split_logger.handlers.clear()
        hsl_split_logger.propagate = False
        hsl_split_logger.setLevel(logging.INFO)
        hsl_split_logger.addHandler(h_hsl_stderr)
        hsl_split_logger.addHandler(h_hsl_file)

        hsl_split_structured = _ListSink()
        hsl_split_pipeline = LiveEventPipeline(
            structured_sinks=[hsl_split_structured],
            console_sink=ConsoleSummarySink(logger=hsl_split_logger),
        )
        try:
            # Event 1: stderr fails, rotating file succeeds.
            hsl_split_pipeline.emit(ev_hsl_1)
            assert hsl_split_pipeline.flush(timeout=2.0)
            h_hsl_file.flush()
            file_lines_1 = [
                ln
                for ln in hsl_split_log.read_text(encoding="utf-8").splitlines()
                if ln.strip() and "console_sink_failed" not in ln
            ]
            assert len(hsl_split_stream.lines) == 0
            assert len(file_lines_1) == 1

            # Event 2: stderr recovered -> retries immediately on stderr; file stays suppressed.
            hsl_split_pipeline.emit(ev_hsl_2)
            assert hsl_split_pipeline.flush(timeout=2.0)
            h_hsl_file.flush()
            file_lines_2 = [
                ln
                for ln in hsl_split_log.read_text(encoding="utf-8").splitlines()
                if ln.strip() and "console_sink_failed" not in ln
            ]
            assert len(hsl_split_stream.lines) == 1
            assert len(file_lines_2) == 1

            # Event 3: both handlers admitted -> both suppress; structured records all 3.
            hsl_split_pipeline.emit(ev_hsl_3)
            assert hsl_split_pipeline.flush(timeout=2.0)
            h_hsl_file.flush()
            file_lines_3 = [
                ln
                for ln in hsl_split_log.read_text(encoding="utf-8").splitlines()
                if ln.strip() and "console_sink_failed" not in ln
            ]
            assert len(hsl_split_stream.lines) == 1
            assert len(file_lines_3) == 1
            assert len(hsl_split_structured.events) == 3
        finally:
            hsl_split_logger.handlers.clear()
            h_hsl_file.close()
            assert hsl_split_pipeline.close(timeout=2.0)

        # 1c. Split-handler HSL with pending superseded expiry + staggered recovery + 5-min reminders:
        #     each handler consumes its own replacement detail once on delivery, neither repeats stale
        #     replacement detail on its 5-min reminder, and reminder repeats=... stays on WARNING.
        from live.console_admission import ConsoleAdmission

        rem_clock = [100.0]
        rem_log = tmp_path / "hsl_split_rem.log"
        rem_stream = _FailOnceStream()
        rem_stream.fail_next = False
        h_rem_stderr = logging.StreamHandler(rem_stream)
        h_rem_stderr.setLevel(logging.DEBUG)
        h_rem_stderr.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        h_rem_stderr.handleError = lambda _r: None
        h_rem_file = RotatingFileHandler(
            str(rem_log), maxBytes=1_000_000, backupCount=1, encoding="utf-8"
        )
        h_rem_file.setLevel(logging.DEBUG)
        h_rem_file.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        rem_logger = logging.getLogger("test.hsl_split_replaced_and_reminders")
        rem_logger.handlers.clear()
        rem_logger.propagate = False
        rem_logger.setLevel(logging.DEBUG)
        rem_logger.addHandler(h_rem_stderr)
        rem_logger.addHandler(h_rem_file)

        rem_sink = ConsoleSummarySink(
            logger=rem_logger,
            admission=ConsoleAdmission(clock=lambda: rem_clock[0]),
        )
        rem_pipeline = LiveEventPipeline(
            structured_sinks=[],
            console_sink=rem_sink,
        )
        ev_hsl_superseded = LiveEvent(
            EventTypes.HSL_STATUS,
            ts_ms=3_999_000,
            level="warning",
            status="degraded",
            pside="long",
            data={
                "engine": "hsl",
                "pside": "long",
                "tier": "yellow",
                "console_state": "a" * 64,
                "observation_status": "stale",
                "account_unavailable": [],
                "stale_reasons": ["input_expired"],
                "counts": {"green": 2, "red": 0, "inactive": 0, "unavailable": 0, "estimated": 2},
                "candle_sources": {"failure_count": 0},
                "console_replaced_observation": True,
                "age_ms": 9500,
            },
        )
        try:
            # Record one superseded expiry before staggered recovery.
            rem_pipeline.emit(ev_hsl_superseded)
            assert rem_pipeline.flush(timeout=2.0)

            # t=100: Event 1 -> stderr fails, file succeeds (consumes its replacement detail).
            rem_stream.fail_next = True
            rem_pipeline.emit(ev_hsl_1)
            assert rem_pipeline.flush(timeout=2.0)
            h_rem_file.flush()
            f_lines = [
                ln
                for ln in rem_log.read_text(encoding="utf-8").splitlines()
                if ln.strip() and "console_sink_failed" not in ln
            ]
            assert sum(1 for ln in f_lines if ln.startswith("WARNING ")) == 1
            assert sum(1 for ln in f_lines if "prior observations replaced; count=1" in ln) == 1
            assert sum(1 for ln in rem_stream.lines if ln.startswith("WARNING ")) == 0

            # t=110: Event 2 -> stderr recovers (consumes its replacement detail); file suppresses.
            rem_clock[0] = 110.0
            rem_pipeline.emit(ev_hsl_2)
            assert rem_pipeline.flush(timeout=2.0)
            h_rem_file.flush()
            f_lines = [
                ln
                for ln in rem_log.read_text(encoding="utf-8").splitlines()
                if ln.strip() and "console_sink_failed" not in ln
            ]
            assert sum(1 for ln in rem_stream.lines if ln.startswith("WARNING ")) == 1
            assert sum(1 for ln in rem_stream.lines if "prior observations replaced; count=1" in ln) == 1
            assert sum(1 for ln in f_lines if ln.startswith("WARNING ")) == 1
            assert sum(1 for ln in f_lines if "prior observations replaced; count=1" in ln) == 1

            # t=400: file's 5-min reminder -> repeats=... on WARNING, zero stale replacement DEBUG.
            rem_clock[0] = 400.0
            rem_pipeline.emit(ev_hsl_3)
            assert rem_pipeline.flush(timeout=2.0)
            h_rem_file.flush()
            f_lines = [
                ln
                for ln in rem_log.read_text(encoding="utf-8").splitlines()
                if ln.strip() and "console_sink_failed" not in ln
            ]
            f_warns = [ln for ln in f_lines if ln.startswith("WARNING ")]
            assert len(f_warns) == 2
            assert "repeats=" in f_warns[1] and "over=300s" in f_warns[1]
            assert sum(1 for ln in f_lines if "prior observations replaced;" in ln) == 1
            assert sum(1 for ln in rem_stream.lines if ln.startswith("WARNING ")) == 1

            # t=410: stderr's 5-min reminder -> repeats=... on WARNING, zero stale replacement DEBUG.
            rem_clock[0] = 410.0
            rem_pipeline.emit(ev_hsl_3)
            assert rem_pipeline.flush(timeout=2.0)
            s_warns = [ln for ln in rem_stream.lines if ln.startswith("WARNING ")]
            assert len(s_warns) == 2
            assert "repeats=" in s_warns[1] and "over=300s" in s_warns[1]
            assert sum(1 for ln in rem_stream.lines if "prior observations replaced;" in ln) == 1

            # t=500 + t=700: a fresh superseded expiry before file's next reminder MUST keep
            # repeats=... on WARNING and emit replacement detail cleanly on DEBUG without repeats=.
            rem_clock[0] = 500.0
            rem_pipeline.emit(ev_hsl_superseded)
            assert rem_pipeline.flush(timeout=2.0)
            rem_clock[0] = 700.0
            rem_pipeline.emit(ev_hsl_3)
            assert rem_pipeline.flush(timeout=2.0)
            h_rem_file.flush()
            f_lines = [
                ln
                for ln in rem_log.read_text(encoding="utf-8").splitlines()
                if ln.strip() and "console_sink_failed" not in ln
            ]
            f_warns = [ln for ln in f_lines if ln.startswith("WARNING ")]
            f_replaced = [ln for ln in f_lines if "prior observations replaced;" in ln]
            assert len(f_warns) == 3
            assert "repeats=" in f_warns[2] and "over=300s" in f_warns[2]
            assert len(f_replaced) == 2
            assert "repeats=" not in f_replaced[-1]
        finally:
            rem_logger.handlers.clear()
            h_rem_file.close()
            assert rem_pipeline.close(timeout=2.0)

        # 1d. Edge-triggered logger-level filter MUST run once per shared rendered HSL line
        #     so both healthy handlers receive the warning.
        edge_seen: set[str] = set()
        edge_calls: list[str] = []

        class _EdgeFilter(logging.Filter):
            def filter(self, record):
                msg = record.getMessage()
                edge_calls.append(msg)
                if msg in edge_seen:
                    return False
                edge_seen.add(msg)
                return True

        edge_stream_1 = _FailOnceStream()
        edge_stream_1.fail_next = False
        edge_stream_2 = _FailOnceStream()
        edge_stream_2.fail_next = False
        h_edge_1 = logging.StreamHandler(edge_stream_1)
        h_edge_2 = logging.StreamHandler(edge_stream_2)
        edge_logger = logging.getLogger("test.hsl_edge_filter_fanout")
        edge_logger.handlers.clear()
        edge_logger.filters.clear()
        edge_logger.propagate = False
        edge_logger.setLevel(logging.INFO)
        edge_logger.addFilter(_EdgeFilter())
        edge_logger.addHandler(h_edge_1)
        edge_logger.addHandler(h_edge_2)
        edge_pipeline = LiveEventPipeline(
            structured_sinks=[],
            console_sink=ConsoleSummarySink(logger=edge_logger),
        )
        try:
            edge_pipeline.emit(ev_hsl_1)
            assert edge_pipeline.flush(timeout=2.0)
            assert len(edge_calls) == 1
            assert len(edge_stream_1.lines) == 1
            assert len(edge_stream_2.lines) == 1
        finally:
            edge_logger.handlers.clear()
            edge_logger.filters.clear()
            assert edge_pipeline.close(timeout=2.0)

        # 1e. Exception in replacement-detail DEBUG filter MUST NOT rollback primary warning
        #     admission on handler 1 or abort fan-out to handler 2.
        aux_clock = [100.0]
        aux_stream_1 = _FailOnceStream()
        aux_stream_1.fail_next = False
        aux_stream_2 = _FailOnceStream()
        aux_stream_2.fail_next = False
        h_aux_1 = logging.StreamHandler(aux_stream_1)
        h_aux_1.setLevel(logging.DEBUG)
        h_aux_1.setFormatter(logging.Formatter("%(levelname)s %(message)s"))

        class _BoomOnAuxDebugFilter(logging.Filter):
            def filter(self, record):
                if "prior observations replaced;" in record.getMessage():
                    raise RuntimeError("aux debug filter failed")
                return True

        h_aux_1.addFilter(_BoomOnAuxDebugFilter())
        h_aux_2 = logging.StreamHandler(aux_stream_2)
        h_aux_2.setLevel(logging.DEBUG)
        h_aux_2.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        aux_logger = logging.getLogger("test.hsl_aux_debug_filter_isolation")
        aux_logger.handlers.clear()
        aux_logger.filters.clear()
        aux_logger.propagate = False
        aux_logger.setLevel(logging.DEBUG)
        aux_logger.addHandler(h_aux_1)
        aux_logger.addHandler(h_aux_2)
        aux_pipeline = LiveEventPipeline(
            structured_sinks=[],
            console_sink=ConsoleSummarySink(
                logger=aux_logger,
                admission=ConsoleAdmission(clock=lambda: aux_clock[0]),
            ),
        )
        try:
            aux_pipeline.emit(ev_hsl_superseded)
            assert aux_pipeline.flush(timeout=2.0)
            aux_pipeline.emit(ev_hsl_1)
            assert aux_pipeline.flush(timeout=2.0)
            assert sum(1 for ln in aux_stream_1.lines if ln.startswith("WARNING ")) == 1
            assert sum(1 for ln in aux_stream_2.lines if ln.startswith("WARNING ")) == 1
            assert sum(1 for ln in aux_stream_2.lines if "prior observations replaced;" in ln) == 1

            # 1 second later, unchanged warning MUST stay suppressed on both handlers.
            aux_clock[0] = 101.0
            aux_pipeline.emit(ev_hsl_2)
            assert aux_pipeline.flush(timeout=2.0)
            assert sum(1 for ln in aux_stream_1.lines if ln.startswith("WARNING ")) == 1
            assert sum(1 for ln in aux_stream_2.lines if ln.startswith("WARNING ")) == 1
        finally:
            aux_logger.handlers.clear()
            aux_logger.filters.clear()
            assert aux_pipeline.close(timeout=2.0)

        # 1f. Partial fill reducing open remainder (2 -> 1 while original qty/amount stays 2)
        #     MUST update resting_close_preserved remaining_qty, digest, and bypass 30m throttle.
        from types import SimpleNamespace
        from live import reconciler

        pc_structured = _ListSink()
        pc_console = _ListSink()
        pc_text = _ListSink()
        pc_pipeline = LiveEventPipeline(
            structured_sinks=[pc_structured],
            console_sink=pc_console,
            text_sink=pc_text,
        )
        pc_bot = SimpleNamespace(
            exchange="binance",
            user="u1",
            bot_id="b1",
            positions={"BTC/USDT:USDT": {"long": {"size": 2.0, "price": 100.0}}},
            _live_event_pipeline=pc_pipeline,
            _emit_live_event=lambda kind, **kw: pc_pipeline.emit(LiveEvent(kind, **kw)),
            get_order_qty_tolerance=lambda _s: 0.0,
            get_order_price_tolerance=lambda _s: 0.0,
            c_mults={"BTC/USDT:USDT": 1.0},
            qty_steps={"BTC/USDT:USDT": 0.1},
            price_steps={"BTC/USDT:USDT": 0.1},
            config={},
        )
        ideal_close = {
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "position_side": "long",
            "type": "limit",
            "qty": 2.0,
            "price": 105.0,
            "reduce_only": True,
            "pb_order_type": "close_grid_long",
        }
        order_before_fill = {
            "id": "ord-partial-1",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "position_side": "long",
            "type": "limit",
            "pb_order_type": "close_grid_long",
            "qty": 2.0,
            "amount": 2.0,
            "remaining": 2.0,
            "filled": 0.0,
            "price": 105.0,
            "reduce_only": True,
        }
        order_after_fill = {
            "id": "ord-partial-1",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "position_side": "long",
            "type": "limit",
            "pb_order_type": "close_grid_long",
            "qty": 2.0,
            "amount": 2.0,
            "remaining": 1.0,
            "filled": 1.0,
            "price": 105.0,
            "reduce_only": True,
        }
        try:
            reconciler.preserve_degraded_loss_gate_resting_closes(
                pc_bot,
                "BTC/USDT:USDT",
                [],
                [order_before_fill],
                [ideal_close],
            )
            reconciler.preserve_degraded_loss_gate_resting_closes(
                pc_bot,
                "BTC/USDT:USDT",
                [],
                [order_after_fill],
                [ideal_close],
            )
            assert pc_pipeline.flush(timeout=2.0)
        finally:
            assert pc_pipeline.close(timeout=2.0)
        assert [e.data["remaining_qty"] for e in pc_structured.events] == [2.0, 1.0]
        assert [e.data["orders"][0]["qty"] for e in pc_structured.events] == [2.0, 1.0]
        assert pc_structured.events[0].data["orders_digest"] != pc_structured.events[1].data["orders_digest"]
        assert len(pc_console.events) == 2
        assert len(pc_text.events) == 2

        # 1g. Reordering unchanged equal-price resting closes (A/B -> B/A -> A/B) MUST keep
        #     the same digest, remaining_qty, producer dedup key, and 30m throttle suppression.
        from live import event_emitters as _ee

        perm_structured = _ListSink()
        perm_console = _ListSink()
        perm_text = _ListSink()
        perm_pipeline = LiveEventPipeline(
            structured_sinks=[perm_structured],
            console_sink=perm_console,
            text_sink=perm_text,
        )
        perm_bot = SimpleNamespace(
            exchange="binance",
            user="u1",
            bot_id="b1",
            positions={"BTC/USDT:USDT": {"long": {"size": 2.0, "price": 100.0}}},
            _live_event_pipeline=perm_pipeline,
            _emit_live_event=lambda kind, **kw: perm_pipeline.emit(LiveEvent(kind, **kw)),
            get_order_qty_tolerance=lambda _s: 0.0,
            get_order_price_tolerance=lambda _s: 0.0,
            c_mults={"BTC/USDT:USDT": 1.0},
            qty_steps={"BTC/USDT:USDT": 0.1},
            price_steps={"BTC/USDT:USDT": 0.1},
            config={},
        )
        order_a = {
            "id": "ord-tied-a",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "position_side": "long",
            "type": "limit",
            "pb_order_type": "close_grid_long",
            "qty": 0.7,
            "amount": 0.7,
            "remaining": 0.7,
            "filled": 0.0,
            "price": 105.0,
            "reduce_only": True,
        }
        order_b = {
            "id": "ord-tied-b",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "position_side": "long",
            "type": "limit",
            "pb_order_type": "close_grid_long",
            "qty": 0.3,
            "amount": 0.3,
            "remaining": 0.3,
            "filled": 0.0,
            "price": 105.0,
            "reduce_only": True,
        }
        ideals_ab = [
            {
                "symbol": "BTC/USDT:USDT",
                "side": "sell",
                "position_side": "long",
                "type": "limit",
                "qty": 0.7,
                "price": 105.0,
                "reduce_only": True,
                "pb_order_type": "close_grid_long",
            },
            {
                "symbol": "BTC/USDT:USDT",
                "side": "sell",
                "position_side": "long",
                "type": "limit",
                "qty": 0.3,
                "price": 105.0,
                "reduce_only": True,
                "pb_order_type": "close_grid_long",
            },
        ]
        try:
            for seq in ([order_a, order_b], [order_b, order_a], [order_a, order_b]):
                reconciler.preserve_degraded_loss_gate_resting_closes(
                    perm_bot, "BTC/USDT:USDT", [], seq, ideals_ab
                )
            # Also verify emitter digest + pipeline 30m throttle directly under permutation.
            _ee.emit_resting_close_preserved(
                perm_bot,
                "BTC/USDT:USDT",
                "long",
                [order_b, order_a],
                2.0,
                reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            )
            assert perm_pipeline.flush(timeout=2.0)
        finally:
            assert perm_pipeline.close(timeout=2.0)
        # Reconciler emitted only once across A/B -> B/A -> A/B, plus 1 direct permuted emit.
        assert len(perm_structured.events) == 2
        assert perm_structured.events[0].data["orders_digest"] == perm_structured.events[1].data["orders_digest"]
        assert perm_structured.events[0].data["remaining_qty"] == perm_structured.events[1].data["remaining_qty"]
        assert len(perm_console.events) == 1
        assert len(perm_text.events) == 1

        # 1h. Standard FileHandler reopen failure (missing directory after close) MUST route
        #     through bounded pipeline sink.degraded reporting (console_sink_failed +
        #     FileNotFoundError + console error counter), without dumping raw path/traceback
        #     to stderr, while healthy StreamHandler and text_sink deliver normally.
        import io
        import shutil
        import sys

        reopen_dir = tmp_path / "vanishing_log_dir"
        reopen_dir.mkdir()
        reopen_log = reopen_dir / "bot.log"
        reopen_stream = _FailOnceStream()
        reopen_stream.fail_next = False
        h_reopen_stream = logging.StreamHandler(reopen_stream)
        h_reopen_file = logging.FileHandler(str(reopen_log), mode="a", encoding="utf-8")
        h_reopen_file.close()
        shutil.rmtree(reopen_dir)

        reopen_logger = logging.getLogger("test.console_file_reopen_bounded_diagnostic")
        reopen_logger.handlers.clear()
        reopen_logger.propagate = False
        reopen_logger.setLevel(logging.INFO)
        reopen_logger.addHandler(h_reopen_stream)
        reopen_logger.addHandler(h_reopen_file)

        reopen_structured = _ListSink()
        reopen_text = _ListSink()
        reopen_pipeline = LiveEventPipeline(
            structured_sinks=[reopen_structured],
            console_sink=ConsoleSummarySink(logger=reopen_logger),
            text_sink=reopen_text,
        )
        captured_stderr = io.StringIO()
        prev_stderr = sys.stderr
        try:
            sys.stderr = captured_stderr
            reopen_pipeline.emit(
                LiveEvent(
                    EventTypes.REALIZED_LOSS_GATE_BLOCKED,
                    ts_ms=5_000_000,
                    level="warning",
                    symbol="BTC/USDT:USDT",
                    pside="long",
                    data={"symbol": "BTC/USDT:USDT", "pside": "long"},
                )
            )
            assert reopen_pipeline.flush(timeout=2.0)
        finally:
            sys.stderr = prev_stderr
            reopen_logger.handlers.clear()
            assert reopen_pipeline.close(timeout=2.0)

        assert any("[risk] symbol=BTC/USDT:USDT" in ln for ln in reopen_stream.lines)
        assert any(
            "console_sink_failed" in ln and "FileNotFoundError" in ln
            for ln in reopen_stream.lines
        )
        assert any(
            e.event_type == EventTypes.REALIZED_LOSS_GATE_BLOCKED
            for e in reopen_text.events
        )
        assert str(reopen_log) not in captured_stderr.getvalue()
        assert "Traceback" not in captured_stderr.getvalue()
        degraded = [
            e
            for e in reopen_pipeline.degraded_events
            if e.event_type == EventTypes.SINK_DEGRADED
            and e.reason_code == "console_sink_failed"
        ]
        assert len(degraded) == 1
        assert degraded[0].data.get("error_type") == "FileNotFoundError"
        assert str(reopen_log) not in str(degraded[0].data)
        assert reopen_pipeline.sink_error_counters["console"] >= 1

        # 1i. Production root-logger layout (propagating logger inheriting StreamHandler +
        #     broken FileHandler / RotatingFileHandler on root, with BOTH logging.raiseExceptions
        #     True and False, and broken handler ordered BEFORE healthy stream): MUST NOT escape
        #     emit(), MUST record exactly 1 console_sink_failed degradation per failed write,
        #     MUST NOT dump raw traceback/path to stderr, and MUST deliver original events to
        #     healthy stream (with checkpoint suppression), text_sink, and structured_sinks.
        root_logger = logging.getLogger()
        for handler_kind in ("file", "rotating"):
            for raise_exc_flag in (True, False):
                prev_root_handlers = list(root_logger.handlers)
                prev_root_level = root_logger.level
                prev_raise_exc = logging.raiseExceptions
                root_dir = tmp_path / f"root_{handler_kind}_{raise_exc_flag}"
                root_dir.mkdir()
                root_log = root_dir / "live.log"
                root_stream = _FailOnceStream()
                root_stream.fail_next = False
                h_root_stream = logging.StreamHandler(root_stream)
                if handler_kind == "file":
                    h_root_file = logging.FileHandler(str(root_log), mode="a", encoding="utf-8")
                else:
                    h_root_file = RotatingFileHandler(
                        str(root_log), maxBytes=1_000_000, backupCount=1, encoding="utf-8"
                    )
                h_root_file.close()
                shutil.rmtree(root_dir)
                # Put broken handler FIRST on root to prove healthy sibling AFTER it still delivers.
                root_logger.handlers = [h_root_file, h_root_stream]
                root_logger.setLevel(logging.INFO)
                logging.raiseExceptions = raise_exc_flag

                child_logger = logging.getLogger(
                    f"test.prod_root_inherit.{handler_kind}.{raise_exc_flag}"
                )
                child_logger.handlers.clear()
                child_logger.propagate = True
                child_logger.setLevel(logging.NOTSET)

                r_structured = _ListSink()
                r_text = _ListSink()
                r_pipeline = LiveEventPipeline(
                    structured_sinks=[r_structured],
                    console_sink=ConsoleSummarySink(logger=child_logger),
                    text_sink=r_text,
                )
                cap_err = io.StringIO()
                prev_stderr = sys.stderr
                try:
                    sys.stderr = cap_err
                    for ts in (6_000_000, 6_001_000):
                        r_pipeline.emit(
                            LiveEvent(
                                EventTypes.RESTING_CLOSE_PRESERVED,
                                ts_ms=ts,
                                level="info",
                                symbol="BTC/USDT:USDT",
                                pside="long",
                                reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
                                data={
                                    "order_count": 1,
                                    "position_qty": 1.0,
                                    "remaining_qty": 1.0,
                                    "orders_digest": "abcd1234abcd1234",
                                    "orders": [{"id": "o1", "qty": 1.0, "price": 100.0}],
                                },
                            )
                        )
                    assert r_pipeline.flush(timeout=2.0)
                finally:
                    sys.stderr = prev_stderr
                    logging.raiseExceptions = prev_raise_exc
                    root_logger.handlers = prev_root_handlers
                    root_logger.setLevel(prev_root_level)
                    assert r_pipeline.close(timeout=2.0)

                assert len(r_structured.events) == 2
                assert len(r_text.events) == 1
                primary_stream_lines = [
                    ln for ln in root_stream.lines if "console_sink_failed" not in ln
                ]
                assert len(primary_stream_lines) == 1
                assert str(root_log) not in cap_err.getvalue()
                assert "Traceback" not in cap_err.getvalue()
                deg = [
                    e
                    for e in r_pipeline.degraded_events
                    if e.event_type == EventTypes.SINK_DEGRADED
                    and e.reason_code == "console_sink_failed"
                ]
                # Only 2 failed file writes (one per emit), NEVER duplicated by _record_degraded.
                assert len(deg) == 2
                assert all(e.data.get("error_type") == "FileNotFoundError" for e in deg)
                assert r_pipeline.sink_error_counters["console"] == 2

        # 1j. Monitor failure during sink.degraded reporting AND HSL auxiliary DEBUG write on a
        #     broken root FileHandler / RotatingFileHandler MUST NOT re-enter the broken root
        #     handler, escape emit()/emit_event(), duplicate degradations, leak raw tracebacks/paths
        #     to stderr, or drop healthy stream/text/structured/monitor deliveries.
        class _FailMonitorSink:
            def __init__(self, only_degraded: bool = False):
                self.only_degraded = only_degraded

            def write(self, event):
                if not self.only_degraded or event.event_type == EventTypes.SINK_DEGRADED:
                    raise RuntimeError("monitor disk full")

        for handler_kind in ("file", "rotating"):
            for file_first in (True, False):
                for only_degraded in (True, False):
                    prev_root_handlers = list(root_logger.handlers)
                    prev_root_level = root_logger.level
                    prev_raise_exc = logging.raiseExceptions
                    m_dir = tmp_path / f"root_mon_aux_{handler_kind}_{file_first}_{only_degraded}"
                    m_dir.mkdir()
                    m_log = m_dir / "live.log"
                    m_stream = _FailOnceStream()
                    m_stream.fail_next = False
                    h_m_stream = logging.StreamHandler(m_stream)
                    h_m_stream.setLevel(logging.DEBUG)
                    if handler_kind == "file":
                        h_m_file = logging.FileHandler(str(m_log), mode="a", encoding="utf-8")
                    else:
                        h_m_file = RotatingFileHandler(
                            str(m_log), maxBytes=1_000_000, backupCount=1, encoding="utf-8"
                        )
                    h_m_file.setLevel(logging.DEBUG)
                    h_m_file.close()
                    shutil.rmtree(m_dir)
                    root_logger.handlers = (
                        [h_m_file, h_m_stream] if file_first else [h_m_stream, h_m_file]
                    )
                    root_logger.setLevel(logging.DEBUG)
                    logging.raiseExceptions = True

                    m_child = logging.getLogger(
                        f"test.prod_mon_aux.{handler_kind}.{file_first}.{only_degraded}"
                    )
                    m_child.handlers.clear()
                    m_child.propagate = True
                    m_child.setLevel(logging.DEBUG)

                    m_structured = _ListSink()
                    m_text = _ListSink()
                    m_healthy_mon = _ListSink()
                    m_pipeline = LiveEventPipeline(
                        structured_sinks=[m_structured],
                        console_sink=ConsoleSummarySink(logger=m_child),
                        text_sink=m_text,
                        monitor_sinks=[_FailMonitorSink(only_degraded=only_degraded), m_healthy_mon],
                    )
                    cap_err = io.StringIO()
                    prev_stderr = sys.stderr
                    try:
                        sys.stderr = cap_err
                        m_pipeline.emit(
                            LiveEvent(
                                EventTypes.RESTING_CLOSE_PRESERVED,
                                ts_ms=7_000_000,
                                level="info",
                                symbol="ETH/USDT:USDT",
                                pside="long",
                                reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
                                data={
                                    "order_count": 1,
                                    "position_qty": 1.0,
                                    "remaining_qty": 1.0,
                                    "orders_digest": "1111222233334444",
                                    "orders": [{"id": "o1", "qty": 1.0, "price": 100.0}],
                                },
                            )
                        )
                        # Superseded HSL observation with producer-owned state exercises
                        # _deliver_aux_lines at DEBUG, and a follow-up warning exercises
                        # replacement-detail DEBUG delivery on the broken root handler.
                        m_pipeline.emit(ev_hsl_superseded)
                        m_pipeline.emit(
                            LiveEvent(
                                EventTypes.HSL_STATUS,
                                ts_ms=7_002_000,
                                level="warning",
                                source="live",
                                component="hsl",
                                status="degraded",
                                pside="long",
                                data=dict(hsl_data),
                            )
                        )
                        # Forced emit_event DEBUG fallback on a failing pipeline MUST NOT leak stderr.
                        from live.event_bus import emit_event as _emit_event

                        class _BrokenPipe:
                            def emit(self, *_a, **_kw):
                                raise RuntimeError("forced emit failure")

                        _emit_event(
                            SimpleNamespace(_live_event_pipeline=_BrokenPipe()),
                            LiveEvent(EventTypes.RESTING_CLOSE_PRESERVED, level="info"),
                        )
                        assert m_pipeline.flush(timeout=2.0)
                    finally:
                        sys.stderr = prev_stderr
                        logging.raiseExceptions = prev_raise_exc
                        root_logger.handlers = prev_root_handlers
                        root_logger.setLevel(prev_root_level)
                        assert m_pipeline.close(timeout=2.0)

                    assert any(e.event_type == EventTypes.RESTING_CLOSE_PRESERVED for e in m_structured.events)
                    assert any(e.event_type == EventTypes.RESTING_CLOSE_PRESERVED for e in m_text.events)
                    assert any(e.event_type == EventTypes.RESTING_CLOSE_PRESERVED for e in m_healthy_mon.events)
                    assert any("ETH/USDT:USDT" in ln for ln in m_stream.lines)
                    assert any("prior observations replaced; count=1" in ln for ln in m_stream.lines)
                    assert any("failed to emit order.resting_close_preserved" in ln for ln in m_stream.lines)
                    assert any("failed to emit sink.degraded to monitor: RuntimeError" in ln for ln in m_stream.lines)
                    assert str(m_log) not in cap_err.getvalue()
                    assert "Traceback" not in cap_err.getvalue()
                    deg_console = [
                        e
                        for e in m_pipeline.degraded_events
                        if e.event_type == EventTypes.SINK_DEGRADED
                        and e.reason_code == "console_sink_failed"
                    ]
                    # Primary resting_close + follow-up HSL warning each failed on broken file once.
                    assert len(deg_console) == 2
                    console_deg_lines = [ln for ln in m_stream.lines if "console_sink_failed" in ln]
                    # Exactly 1 rendered line per console_sink_failed event (never duplicated by root warning).
                    assert len(console_deg_lines) == 2
                    if only_degraded:
                        assert m_pipeline.sink_error_counters["console"] == 2
                    else:
                        assert m_pipeline.sink_error_counters["console"] >= 2
                    assert m_pipeline.sink_error_counters["monitor"] >= 1

        # 1k. Child logger filter dropping monitor-failure breadcrumbs MUST still fall back to
        #     the healthy root handler.
        prev_root_handlers = list(root_logger.handlers)
        prev_root_level = root_logger.level
        f_dir = tmp_path / "root_filter_breadcrumb"
        f_dir.mkdir()
        f_log = f_dir / "live.log"
        f_stream = _FailOnceStream()
        f_stream.fail_next = False
        h_f_stream = logging.StreamHandler(f_stream)
        h_f_stream.setLevel(logging.WARNING)
        h_f_file = logging.FileHandler(str(f_log), mode="a", encoding="utf-8")
        h_f_file.close()
        shutil.rmtree(f_dir)
        root_logger.handlers = [h_f_file, h_f_stream]
        root_logger.setLevel(logging.INFO)
        f_child = logging.getLogger("test.prod_mon_filter_drop")
        f_child.handlers.clear()
        f_child.filters.clear()
        f_child.propagate = True
        f_child.setLevel(logging.INFO)
        f_child.addFilter(lambda rec: "failed to emit sink.degraded to monitor" not in rec.getMessage())
        f_pipe = LiveEventPipeline(
            structured_sinks=[_ListSink()],
            console_sink=ConsoleSummarySink(logger=f_child),
            monitor_sinks=[_FailMonitorSink(only_degraded=True)],
        )
        try:
            f_pipe.emit(
                LiveEvent(
                    EventTypes.REALIZED_LOSS_GATE_BLOCKED,
                    ts_ms=8_000_000,
                    level="warning",
                    symbol="BTC/USDT:USDT",
                    pside="long",
                    data={"symbol": "BTC/USDT:USDT", "pside": "long"},
                )
            )
            assert f_pipe.flush(timeout=2.0)
        finally:
            f_child.filters.clear()
            root_logger.handlers = prev_root_handlers
            root_logger.setLevel(prev_root_level)
            assert f_pipe.close(timeout=2.0)
        assert any("failed to emit sink.degraded to monitor: RuntimeError" in ln for ln in f_stream.lines)
        assert sum(1 for ln in f_stream.lines if "console_sink_failed" in ln) == 1
    finally:
        hsl_logger.handlers.clear()
        assert hsl_pipeline.close(timeout=2.0)

    # 2. Overlapping stderr failures for signatures A and B must NOT leave an undelivered
    #    throttle checkpoint for A after both fail.
    entered_a = threading.Event()
    release_a = threading.Event()
    entered_b = threading.Event()
    release_b = threading.Event()

    class _OverlappingFailStream:
        def __init__(self):
            self.calls = 0
            self.lines = []

        def write(self, data):
            self.calls += 1
            if self.calls == 1:
                entered_a.set()
                assert release_a.wait(timeout=2.0)
                raise OSError("stderr failure A")
            if self.calls == 2:
                entered_b.set()
                assert release_b.wait(timeout=2.0)
                raise OSError("stderr failure B")
            self.lines.append(data)
            return len(data)

        def flush(self):
            pass

    ov_log_path = tmp_path / "overlap.log"
    ov_stream = _OverlappingFailStream()
    ov_stderr = logging.StreamHandler(ov_stream)
    ov_stderr.handleError = lambda _r: None
    ov_file = RotatingFileHandler(str(ov_log_path), maxBytes=1_000_000, backupCount=1, encoding="utf-8")
    ov_logger = logging.getLogger("test.overlapping_failures")
    ov_logger.handlers.clear()
    ov_logger.propagate = False
    ov_logger.setLevel(logging.INFO)
    ov_logger.addHandler(ov_stderr)
    ov_logger.addHandler(ov_file)

    ov_structured = _ListSink()
    ov_pipeline = LiveEventPipeline(
        structured_sinks=[ov_structured],
        console_sink=ConsoleSummarySink(logger=ov_logger),
    )
    try:
        ev_a = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=5_000_000,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data={
                "order_count": 1,
                "position_qty": 2.0,
                "remaining_qty": 2.0,
                "orders_digest": "sigA",
                "orders": [{"id": "cA", "qty": 2.0, "price": 95.0}],
            },
        )
        ev_b = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=5_000_500,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data={
                "order_count": 1,
                "position_qty": 2.0,
                "remaining_qty": 2.0,
                "orders_digest": "sigB",
                "orders": [{"id": "cB", "qty": 2.0, "price": 96.0}],
            },
        )
        t_a = threading.Thread(target=ov_pipeline.emit, args=(ev_a,))
        t_a.start()
        assert entered_a.wait(timeout=2.0)
        t_b = threading.Thread(target=ov_pipeline.emit, args=(ev_b,))
        t_b.start()
        # Wait until t_b has reserved its own in-flight throttle slot for ov_stderr
        # while t_a is still blocked inside ov_stderr's write lock.
        stderr_key = (
            f"console:handler:{id(ov_stderr)}",
            EventTypes.RESTING_CLOSE_PRESERVED,
            "BTC/USDT:USDT",
            "long",
            ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with ov_pipeline._state_lock:
                if len(ov_pipeline._throttle_inflight.get(stderr_key, ())) >= 2:
                    break
            time.sleep(0.005)
        with ov_pipeline._state_lock:
            assert len(ov_pipeline._throttle_inflight.get(stderr_key, ())) == 2
        # Let A fail before B fails.
        release_a.set()
        t_a.join(timeout=2.0)
        assert entered_b.wait(timeout=2.0)
        release_b.set()
        t_b.join(timeout=2.0)
        assert ov_stream.lines == []

        # Now stderr recovered; emitting sigA again MUST deliver immediately to stderr!
        ev_a2 = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=5_001_000,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data=dict(ev_a.data),
        )
        ov_pipeline.emit(ev_a2)
        assert ov_pipeline.flush(timeout=2.0)
        assert len(ov_stream.lines) == 1
        assert len(ov_structured.events) == 3
    finally:
        ov_logger.handlers.clear()
        ov_file.close()
        assert ov_pipeline.close(timeout=2.0)

    # 3. Logger-level replacement filter promoting INFO -> WARNING MUST reach WARNING-only file.
    promo_log_path = tmp_path / "promo.log"
    promo_stream = _FailOnceStream()
    promo_stream.fail_next = False
    h_info = logging.StreamHandler(promo_stream)
    h_info.setLevel(logging.INFO)
    h_warn_file = RotatingFileHandler(str(promo_log_path), maxBytes=1_000_000, backupCount=1, encoding="utf-8")
    h_warn_file.setLevel(logging.WARNING)

    class _PromoteToWarningFilter(logging.Filter):
        def filter(self, record):
            return logging.LogRecord(
                record.name,
                logging.WARNING,
                record.pathname,
                record.lineno,
                "[PROMOTED] " + record.getMessage(),
                (),
                None,
            )

    promo_logger = logging.getLogger("test.level_promotion_filter")
    promo_logger.handlers.clear()
    promo_logger.filters.clear()
    promo_logger.propagate = False
    promo_logger.setLevel(logging.INFO)
    promo_logger.addFilter(_PromoteToWarningFilter())
    promo_logger.addHandler(h_info)
    promo_logger.addHandler(h_warn_file)

    promo_pipeline = LiveEventPipeline(
        structured_sinks=[],
        console_sink=ConsoleSummarySink(logger=promo_logger),
    )
    try:
        ev_info = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=6_000_000,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data={
                "order_count": 1,
                "position_qty": 2.0,
                "remaining_qty": 2.0,
                "orders_digest": "promo1",
                "orders": [{"id": "c1", "qty": 2.0, "price": 95.0}],
            },
        )
        promo_pipeline.emit(ev_info)
        assert promo_pipeline.flush(timeout=2.0)
        h_warn_file.flush()
        warn_lines = [ln for ln in promo_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(promo_stream.lines) == 1
        assert len(warn_lines) == 1
        assert "[PROMOTED]" in warn_lines[0]
    finally:
        promo_logger.handlers.clear()
        promo_logger.filters.clear()
        h_warn_file.close()
        assert promo_pipeline.close(timeout=2.0)

    # 4. Overlapping successful writes where A pauses in file filter while B finishes both
    #    handlers MUST NOT let late-finishing A overwrite stderr's newer checkpoint for B.
    file_pause_entered = threading.Event()
    file_pause_release = threading.Event()
    seq_stream = _FailOnceStream()
    seq_stream.fail_next = False
    seq_log_path = tmp_path / "seq_order.log"
    seq_stderr = logging.StreamHandler(seq_stream)
    seq_file = RotatingFileHandler(str(seq_log_path), maxBytes=1_000_000, backupCount=1, encoding="utf-8")

    class _PauseFirstAFilter(logging.Filter):
        def __init__(self):
            super().__init__()
            self.paused = False

        def filter(self, record):
            if not self.paused:
                self.paused = True
                file_pause_entered.set()
                assert file_pause_release.wait(timeout=2.0)
            return True

    seq_file.addFilter(_PauseFirstAFilter())
    seq_logger = logging.getLogger("test.overlapping_success_order")
    seq_logger.handlers.clear()
    seq_logger.propagate = False
    seq_logger.setLevel(logging.INFO)
    seq_logger.addHandler(seq_stderr)
    seq_logger.addHandler(seq_file)

    seq_pipeline = LiveEventPipeline(
        structured_sinks=[],
        console_sink=ConsoleSummarySink(logger=seq_logger),
    )
    try:
        ev_seq_a = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=7_001_000,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data={
                "order_count": 1,
                "position_qty": 2.0,
                "remaining_qty": 2.0,
                "orders_digest": "seqA",
                "orders": [{"id": "cA", "qty": 2.0, "price": 95.0}],
            },
        )
        ev_seq_b = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=7_002_000,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data={
                "order_count": 1,
                "position_qty": 2.0,
                "remaining_qty": 2.0,
                "orders_digest": "seqB",
                "orders": [{"id": "cB", "qty": 2.0, "price": 96.0}],
            },
        )
        t_seq_a = threading.Thread(target=seq_pipeline.emit, args=(ev_seq_a,))
        t_seq_a.start()
        assert file_pause_entered.wait(timeout=2.0)
        # B completes both stderr and file while A is paused in file filter.
        seq_pipeline.emit(ev_seq_b)
        file_pause_release.set()
        t_seq_a.join(timeout=2.0)
        assert len(seq_stream.lines) == 2  # A then B

        # Unchanged repeat of B MUST be suppressed on stderr (not printed a second time).
        ev_seq_b2 = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=7_003_000,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data=dict(ev_seq_b.data),
        )
        seq_pipeline.emit(ev_seq_b2)
        assert len(seq_stream.lines) == 2

        # Material return to A MUST print immediately on stderr (not hidden by stale A checkpoint).
        ev_seq_a2 = LiveEvent(
            EventTypes.RESTING_CLOSE_PRESERVED,
            ts_ms=7_004_000,
            level="info",
            symbol="BTC/USDT:USDT",
            pside="long",
            reason_code=ReasonCodes.REALIZED_LOSS_GATE_BLOCKED,
            data=dict(ev_seq_a.data),
        )
        seq_pipeline.emit(ev_seq_a2)
        assert len(seq_stream.lines) == 3
    finally:
        seq_logger.handlers.clear()
        seq_file.close()
        assert seq_pipeline.close(timeout=2.0)

    # 5. Single-handler stderr-only logging MUST also enforce lock-ordered write_seq checkpoints
    #    when A finishes after B has already committed.
    single_stream = _FailOnceStream()
    single_stream.fail_next = False
    single_stderr = logging.StreamHandler(single_stream)
    single_logger = logging.getLogger("test.single_handler_lock_ordered_seq")
    single_logger.handlers.clear()
    single_logger.propagate = False
    single_logger.setLevel(logging.INFO)
    single_logger.addHandler(single_stderr)

    single_sink = ConsoleSummarySink(logger=single_logger)
    single_pipeline = LiveEventPipeline(
        structured_sinks=[],
        console_sink=single_sink,
    )
    a_paused_post_write = threading.Event()
    a_resume_post_write = threading.Event()
    orig_write_to_handlers = single_sink.write_to_handlers
    delayed_once = [False]

    def _delayed_first_finalize(event, handlers, *, on_handler_done=None, **kwargs):
        if not delayed_once[0]:
            delayed_once[0] = True
            captured = []

            def _capture(hid, delivered, seq):
                captured.append((hid, delivered, seq))

            seqs = orig_write_to_handlers(event, handlers, on_handler_done=_capture, **kwargs)
            a_paused_post_write.set()
            assert a_resume_post_write.wait(timeout=2.0)
            if on_handler_done is not None:
                for hid, delivered, seq in captured:
                    on_handler_done(hid, delivered, seq)
            return seqs
        return orig_write_to_handlers(event, handlers, on_handler_done=on_handler_done, **kwargs)

    single_sink.write_to_handlers = _delayed_first_finalize
    try:
        t_single_a = threading.Thread(target=single_pipeline.emit, args=(ev_seq_a,))
        t_single_a.start()
        assert a_paused_post_write.wait(timeout=2.0)
        # B writes and commits while A is delayed after releasing stderr lock.
        single_pipeline.emit(ev_seq_b)
        a_resume_post_write.set()
        t_single_a.join(timeout=2.0)
        assert len(single_stream.lines) == 2

        # Unchanged repeat of B MUST be suppressed; material return to A MUST print immediately.
        single_pipeline.emit(ev_seq_b2)
        assert len(single_stream.lines) == 2
        single_pipeline.emit(ev_seq_a2)
        assert len(single_stream.lines) == 3
    finally:
        single_logger.handlers.clear()
        assert single_pipeline.close(timeout=2.0)


@pytest.mark.parametrize(
    "case",
    ["not_degraded", "flat_position", "panic_mode", "manual_mode", "unstuck_resting", "duplicate_resting"],
)
def test_degraded_loss_gate_preservation_cancels_ineligible_and_recovers_cleanly(case):
    symbol = "BTC/USDT:USDT"
    resting_type = "close_unstuck_long" if case == "unstuck_resting" else "close_grid_long"
    resting = _degraded_resting_close(symbol, order_id="close-1", pb_order_type=resting_type)
    actual = [resting]
    if case == "duplicate_resting":
        actual.append(_degraded_resting_close(symbol, order_id="close-2"))
    bot = _SnapshotBot(actual)
    bot._loss_gate_enabled = lambda: True
    bot.positions = {symbol: {"long": {"size": 0.0 if case == "flat_position" else 4.0}}}
    mode = {"panic_mode": "panic", "manual_mode": "manual"}.get(case, "normal")
    bot.PB_modes = {"long": {symbol: mode}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.002}[key]

    blocked = reconciler.observe_degraded_loss_gate_blocked_closes(
        bot,
        _degraded_loss_gate_out(price=95.0, qty=-2.0),
        {0: symbol},
        realized_loss_budget_degraded=(case != "not_degraded"),
    )
    keys = (
        "symbol", "side", "position_side", "reduce_only", "type", "pb_order_type", "qty", "price",
    )
    to_cancel, to_create = reconciler.reconcile_symbol_orders(
        bot,
        symbol,
        actual,
        [],
        keys,
        apply_mode_filters=False,
        degraded_loss_gate_blocked_closes=blocked.get(symbol, ()),
    )
    assert to_create == []
    if case == "duplicate_resting":
        # One-to-one matching preserves only one resting close; the duplicate is cancelled.
        assert len(to_cancel) == 1
    else:
        assert to_cancel == actual


@pytest.mark.asyncio
async def test_calc_orders_to_cancel_and_create_preserves_degraded_close_without_leaking_across_plans():
    from live import hsl_live
    from passivbot import Passivbot

    symbol = "BTC/USDT:USDT"
    resting = _degraded_resting_close(symbol, price=95.05, qty=2.0)
    bot = _SnapshotBot([resting])
    bot._loss_gate_enabled = lambda: True
    bot._order_churn_gate_enabled_for_connector = False
    bot.active_symbols = [symbol]
    bot.positions = {symbol: {"long": {"size": 2.0}}}
    bot.PB_modes = {"long": {symbol: "normal"}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.002}[key]
    bot._current_planning_snapshot = None
    bot._hsl_planning_wave = None
    bot._hsl_live = SimpleNamespace(bind=lambda *a, **kw: None)
    bot._snapshot_actual_orders = lambda *a, **kw: {symbol: [dict(resting)]}
    bot._reconcile_symbol_orders = Passivbot._reconcile_symbol_orders.__get__(bot)
    bot._apply_mode_filters = lambda sym, c, cr: (c, cr)
    bot._annotate_order_deltas = Passivbot._annotate_order_deltas.__get__(bot)
    bot._apply_order_match_tolerance = Passivbot._apply_order_match_tolerance.__get__(bot)
    bot._sort_orders_at_market_prices = lambda orders, *_a, **_kw: orders

    degraded_flag = True

    async def calc_ideal():
        reconciler.observe_degraded_loss_gate_blocked_closes(
            bot,
            _degraded_loss_gate_out(price=95.0, qty=-2.0),
            {0: symbol},
            realized_loss_budget_degraded=degraded_flag,
        )
        return {}

    # Cycle 1: degraded realized-loss memory -> matching resting close is preserved.
    cancels, creates = await reconciler.calc_orders_to_cancel_and_create(
        bot, calculate_ideal_orders=calc_ideal, sort_prices={symbol: 95.0}
    )
    assert cancels == [] and creates == []

    # Cycle 2: realized-loss memory recovered (still blocked by real cap) -> cancelled cleanly.
    degraded_flag = False
    cancels, creates = await reconciler.calc_orders_to_cancel_and_create(
        bot, calculate_ideal_orders=calc_ideal, sort_prices={symbol: 95.0}
    )
    assert len(cancels) == 1 and cancels[0]["id"] == "close-1" and creates == []


def test_combined_close_unavailable_and_degraded_loss_gate_share_held_size_budget():
    symbol = "BTC/USDT:USDT"
    keys = (
        "symbol", "side", "position_side", "reduce_only", "type", "pb_order_type", "qty", "price",
    )

    # Case 1: close_unavailable keeps 5-unit grid close on a 6-unit long; degraded-cap
    # pass shares the remaining 1-unit budget and MUST cancel the 2.01-unit WEL close
    # instead of keeping 7.01 units against a 6-unit position.
    grid_close = _degraded_resting_close(
        symbol, order_id="grid-5", qty=5.0, price=94.0, pb_order_type="close_grid_long"
    )
    wel_close = _degraded_resting_close(
        symbol,
        order_id="wel-201",
        qty=2.01,
        price=95.0,
        pb_order_type="close_auto_reduce_wel_long",
    )
    bot = _SnapshotBot([grid_close, wel_close])
    bot._loss_gate_enabled = lambda: True
    bot.positions = {symbol: {"long": {"size": 6.0}}}
    bot.PB_modes = {"long": {symbol: "normal"}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.0}[key]

    blocked = reconciler.observe_degraded_loss_gate_blocked_closes(
        bot,
        _degraded_loss_gate_out(
            order_type="close_auto_reduce_wel_long", price=95.0, qty=-2.01
        ),
        {0: symbol},
        realized_loss_budget_degraded=True,
    )
    to_cancel, to_create = reconciler.reconcile_symbol_orders(
        bot,
        symbol,
        [grid_close, wel_close],
        [],
        keys,
        apply_mode_filters=False,
        close_unavailable_psides={"long"},
        degraded_loss_gate_blocked_closes=blocked[symbol],
    )
    assert to_create == []
    assert to_cancel == [wel_close]
    kept = [order for order in (grid_close, wel_close) if order not in to_cancel]
    assert sum(order["qty"] for order in kept) == pytest.approx(5.0)
    assert sum(order["qty"] for order in kept) <= 6.0

    # Case 2: normal reconciliation keeps a resting close whose actual remaining qty (3.1)
    # exceeds its matched ideal qty (3.0) within tolerance. The shared budget must charge
    # the actual remaining 3.1 (leaving 2.9), cancelling a 3.0 blocked WEL close so total
    # kept closes never exceed 6.0.
    kept_actual = _degraded_resting_close(
        symbol, order_id="kept-31", qty=3.1, price=105.0, pb_order_type="close_grid_long"
    )
    blocked_wel = _degraded_resting_close(
        symbol,
        order_id="wel-30",
        qty=3.0,
        price=95.0,
        pb_order_type="close_auto_reduce_wel_long",
    )
    matched_ideal = dict(kept_actual, qty=3.0)
    bot2 = _SnapshotBot([kept_actual, blocked_wel])
    bot2._loss_gate_enabled = lambda: True
    bot2.positions = {symbol: {"long": {"size": 6.0}}}
    bot2.PB_modes = {"long": {symbol: "normal"}}
    bot2.live_value = lambda key: {"order_match_tolerance_fraction": 0.05}[key]
    blocked2 = reconciler.observe_degraded_loss_gate_blocked_closes(
        bot2,
        _degraded_loss_gate_out(
            order_type="close_auto_reduce_wel_long", price=95.0, qty=-3.0
        ),
        {0: symbol},
        realized_loss_budget_degraded=True,
    )
    # Match kept_actual against matched_ideal using the non-exact keys (price/side/pside),
    # simulating a kept resting close whose remaining qty exceeds ideal qty.
    to_cancel2, to_create2 = reconciler.reconcile_symbol_orders(
        bot2,
        symbol,
        [kept_actual, blocked_wel],
        [matched_ideal],
        ("symbol", "side", "position_side", "reduce_only", "type", "pb_order_type", "price"),
        apply_mode_filters=False,
        degraded_loss_gate_blocked_closes=blocked2[symbol],
    )
    assert to_create2 == []
    assert to_cancel2 == [blocked_wel]


def test_degraded_loss_gate_does_not_preserve_blocked_reducer_when_another_reducer_admitted():
    symbol = "BTC/USDT:USDT"
    keys = (
        "symbol", "side", "position_side", "reduce_only", "type", "pb_order_type", "qty", "price",
    )
    twel_admitted = _degraded_resting_close(
        symbol,
        order_id="twel-1",
        qty=1.0,
        price=105.0,
        pb_order_type="close_auto_reduce_twel_long",
    )
    wel_resting = _degraded_resting_close(
        symbol,
        order_id="wel-2",
        qty=2.0,
        price=95.0,
        pb_order_type="close_auto_reduce_wel_long",
    )
    bot = _SnapshotBot([twel_admitted, wel_resting])
    bot._loss_gate_enabled = lambda: True
    bot.positions = {symbol: {"long": {"size": 6.0}}}
    bot.PB_modes = {"long": {symbol: "normal"}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.0}[key]

    out = {
        "orders": [
            {
                "symbol_idx": 0,
                "pside": "long",
                "order_type": "close_auto_reduce_twel_long",
                "qty": -1.0,
                "price": 105.0,
                "execution_type": "limit",
            }
        ],
        "diagnostics": {
            "close_allocations": [
                {
                    "symbol_idx": 0,
                    "pside": "long",
                    "order_type": "close_auto_reduce_wel_long",
                    "execution_type": "limit",
                    "proposed_qty": -2.0,
                    "final_qty": 0.0,
                    "price": 95.0,
                    "outcome": "blocked",
                    "reason": "loss_gate_exhausted",
                },
                {
                    "symbol_idx": 0,
                    "pside": "long",
                    "order_type": "close_auto_reduce_twel_long",
                    "execution_type": "limit",
                    "proposed_qty": -1.0,
                    "final_qty": -1.0,
                    "price": 105.0,
                    "outcome": "admitted",
                    "reason": "within_bounds",
                },
            ]
        },
    }
    blocked = reconciler.observe_degraded_loss_gate_blocked_closes(
        bot, out, {0: symbol}, realized_loss_budget_degraded=True
    )
    assert blocked == {}
    to_cancel, to_create = reconciler.reconcile_symbol_orders(
        bot,
        symbol,
        [twel_admitted, wel_resting],
        [twel_admitted],
        keys,
        apply_mode_filters=False,
        degraded_loss_gate_blocked_closes=blocked.get(symbol, ()),
    )
    assert to_create == []
    assert to_cancel == [wel_resting]


@pytest.mark.asyncio
@pytest.mark.parametrize("churn_gate_enabled", [False, True])
async def test_tolerance_matching_enforces_shared_held_size_budget_after_preservation(
    churn_gate_enabled,
):
    from passivbot import Passivbot

    symbol = "BTC/USDT:USDT"
    resting_grid = {
        "id": "grid-409",
        "symbol": symbol,
        "side": "sell",
        "position_side": "long",
        "qty": 5.0,
        "amount": 5.0,
        "filled": 0.91,
        "remaining": 4.09,
        "price": 105.0,
        "reduce_only": True,
        "reduceOnly": True,
        "type": "limit",
        "pb_order_type": "close_grid_long",
        "custom_id": "0x0002grid",
    }
    resting_wel = {
        "id": "wel-201",
        "symbol": symbol,
        "side": "sell",
        "position_side": "long",
        "qty": 2.01,
        "remaining": 2.01,
        "price": 90.0,
        "reduce_only": True,
        "reduceOnly": True,
        "type": "limit",
        "pb_order_type": "close_auto_reduce_wel_long",
        "custom_id": "0x0009wel",
    }
    planned_grid = {
        "symbol": symbol,
        "side": "sell",
        "position_side": "long",
        "qty": 3.99,
        "price": 105.0,
        "reduce_only": True,
        "type": "limit",
        "pb_order_type": "close_grid_long",
        "custom_id": "0x0002ideal",
    }

    def make_bot(open_orders):
        from live import realized_close_admission as admission

        bot = _SnapshotBot(open_orders)
        bot._loss_gate_enabled = lambda: True
        bot._order_churn_gate_enabled_for_connector = churn_gate_enabled
        bot.active_symbols = [symbol]
        bot.positions = {symbol: {"long": {"size": 6.0, "price": 100.0}}}
        bot.PB_modes = {"long": {symbol: "normal"}}
        bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.05}[key]
        bot._reconcile_symbol_orders = Passivbot._reconcile_symbol_orders.__get__(bot)
        bot._apply_mode_filters = lambda sym, c, cr: (c, cr)
        bot._annotate_order_deltas = Passivbot._annotate_order_deltas.__get__(bot)
        bot._apply_order_match_tolerance = Passivbot._apply_order_match_tolerance.__get__(bot)
        bot._sort_orders_at_market_prices = lambda orders, *_a, **_kw: orders
        bot._snapshot_actual_orders = lambda *a, **kw: {
            symbol: [
                dict(order, qty=float(order["remaining"]))
                for order in open_orders
            ]
        }
        bot.live_realized_loss_gate_config = lambda: {"enabled": True}
        bot._venue_executable_price = lambda sym, side, price: float(price)
        bot._maker_fee_for_symbol = lambda sym: 0.0
        bot.price_steps = {symbol: 0.1}
        bot.qty_steps = {symbol: 0.01}
        bot.c_mults = {symbol: 1.0}
        snapshot = SimpleNamespace(symbols=(symbol,), invalid_details=lambda *, now_ms: [])
        bot._current_planning_snapshot = snapshot
        bot._realized_loss_memory_diagnostics = {"drawdown": None, "now": 1_000}
        admission.bind(
            bot,
            {
                "global": {
                    "loss_gate_enabled": True,
                    "loss_gate_max_drawdown_fraction": 0.0,
                    "realized_pnl_drawdown": 0.0,
                    "limit_orders_post_only": True,
                    "auto_unstuck_allowed": False,
                },
                "balance_raw": 1_000.0,
                "symbols": [
                    {
                        "symbol": symbol,
                        "symbol_idx": 0,
                        "exchange": {
                            "qty_step": 0.01,
                            "price_step": 0.1,
                            "min_qty": 0.01,
                            "min_cost": 1.0,
                            "c_mult": 1.0,
                            "maker_fee_fraction": 0.0,
                            "taker_fee_fraction": 0.0,
                        },
                        "order_book": {"bid": 90.0, "ask": 90.0},
                        "long": {"position": {"size": 6.0, "price": 100.0}},
                        "short": {"position": {"size": 0.0, "price": 0.0}},
                    }
                ],
            },
            [
                {
                    "outcome": "admitted",
                    "symbol_idx": 0,
                    "pside": "long",
                    "order_type": "close_grid_long",
                    "final_qty": -3.99,
                    "price": 105.0,
                    "execution_type": "limit",
                    "estimated_loss": 0.0,
                }
            ],
            snapshot,
        )
        assert not admission.spends_headroom(bot, planned_grid)
        assert not admission.spends_headroom(bot, resting_grid, resting=True)
        return bot

    # 4.09 resting grid + 2.01 preserved WEL would keep 6.10 > 6.00 under 5% tolerance.
    # Tolerance matching must reject the expanding 4.09->3.99 substitution so final kept + created <= 6.00.
    bot = make_bot([resting_grid, resting_wel])
    blocked = reconciler.observe_degraded_loss_gate_blocked_closes(
        bot,
        _degraded_loss_gate_out(
            order_type="close_auto_reduce_wel_long", price=90.0, qty=-2.01
        ),
        {0: symbol},
        realized_loss_budget_degraded=True,
    )
    to_cancel, to_create = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot,
        {symbol: [dict(planned_grid)]},
        apply_mode_filters=False,
        collect_fresh_entry_eligibility=False,
        sort_prices={symbol: 90.0},
        degraded_loss_gate_blocked_closes=blocked,
    )
    assert [o["id"] for o in to_cancel] == ["grid-409"]
    assert len(to_create) == 1 and to_create[0]["qty"] == pytest.approx(3.99)
    cancel_ids = {o["id"] for o in to_cancel}
    kept_qty = sum(
        o["remaining"] for o in (resting_grid, resting_wel) if o["id"] not in cancel_ids
    )
    created_qty = sum(o["qty"] for o in to_create)
    assert kept_qty == pytest.approx(2.01)
    assert kept_qty + created_qty == pytest.approx(6.0)
    assert kept_qty + created_qty <= 6.0

    # When resting WEL is 1.91 (still within 5% of 2.01), remaining budget is 0.10 so
    # 1.91 + 4.09 = 6.00 fits exactly and tolerance matching keeps both orders without churn.
    resting_wel_fits = dict(resting_wel, id="wel-191", qty=1.91, remaining=1.91)
    bot_fits = make_bot([resting_grid, resting_wel_fits])
    blocked_fits = reconciler.observe_degraded_loss_gate_blocked_closes(
        bot_fits,
        _degraded_loss_gate_out(
            order_type="close_auto_reduce_wel_long", price=90.0, qty=-2.01
        ),
        {0: symbol},
        realized_loss_budget_degraded=True,
    )
    to_cancel_fits, to_create_fits = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot_fits,
        {symbol: [dict(planned_grid)]},
        apply_mode_filters=False,
        collect_fresh_entry_eligibility=False,
        sort_prices={symbol: 90.0},
        degraded_loss_gate_blocked_closes=blocked_fits,
    )
    assert to_cancel_fits == []
    assert to_create_fits == []
    assert resting_grid["remaining"] + resting_wel_fits["remaining"] == pytest.approx(6.0)


def test_close_unavailable_excludes_protective_reducers_and_enforces_single_reducer_exclusion():
    symbol = "BTC/USDT:USDT"
    keys = (
        "symbol", "side", "position_side", "reduce_only", "type", "pb_order_type", "qty", "price",
    )
    grid_resting = _degraded_resting_close(
        symbol, order_id="grid-1", qty=1.5, price=105.0, pb_order_type="close_grid_long"
    )
    wel_resting = _degraded_resting_close(
        symbol, order_id="wel-1", qty=2.01, price=90.0, pb_order_type="close_auto_reduce_wel_long"
    )
    twel_resting = _degraded_resting_close(
        symbol, order_id="twel-1", qty=1.0, price=90.0, pb_order_type="close_auto_reduce_twel_long"
    )
    unstuck_resting = _degraded_resting_close(
        symbol, order_id="unstuck-1", qty=0.5, price=92.0, pb_order_type="close_unstuck_long"
    )
    bot = _SnapshotBot([grid_resting, wel_resting, twel_resting, unstuck_resting])
    bot._loss_gate_enabled = lambda: True
    bot.positions = {symbol: {"long": {"size": 6.0}}}
    bot.PB_modes = {"long": {symbol: "normal"}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.0}[key]

    # Simultaneous close_unavailable + degraded_loss_gate where Rust marked WEL
    # loss_gate_exhausted and TWEL superseded: close_unavailable preserves only the
    # strategy grid close; degraded_loss_gate preserves only WEL; TWEL and unstuck cancel.
    out = {
        "orders": [],
        "diagnostics": {
            "close_allocations": [
                {
                    "symbol_idx": 0,
                    "pside": "long",
                    "order_type": "close_auto_reduce_wel_long",
                    "execution_type": "limit",
                    "proposed_qty": -2.01,
                    "final_qty": 0.0,
                    "price": 90.0,
                    "outcome": "blocked",
                    "reason": "loss_gate_exhausted",
                },
                {
                    "symbol_idx": 0,
                    "pside": "long",
                    "order_type": "close_auto_reduce_twel_long",
                    "execution_type": "limit",
                    "proposed_qty": -1.0,
                    "final_qty": 0.0,
                    "price": 90.0,
                    "outcome": "blocked",
                    "reason": "superseded",
                },
            ]
        },
    }
    blocked = reconciler.observe_degraded_loss_gate_blocked_closes(
        bot, out, {0: symbol}, realized_loss_budget_degraded=True
    )
    to_cancel, to_create = reconciler.reconcile_symbol_orders(
        bot,
        symbol,
        [grid_resting, wel_resting, twel_resting, unstuck_resting],
        [],
        keys,
        apply_mode_filters=False,
        close_unavailable_psides={"long"},
        degraded_loss_gate_blocked_closes=blocked[symbol],
    )
    assert to_create == []
    assert {o["id"] for o in to_cancel} == {"twel-1", "unstuck-1"}
    kept = [o for o in (grid_resting, wel_resting, twel_resting, unstuck_resting) if o not in to_cancel]
    assert {o["id"] for o in kept} == {"grid-1", "wel-1"}
    assert sum(1 for o in kept if reconciler._order_is_protective_reducer(o)) == 1

    # Direct defensive check: even if two protective reducers were somehow passed as
    # blocked candidates on one side, at most one protective reducer is preserved.
    synthetic_blocked = [
        dict(wel_resting),
        dict(twel_resting),
    ]
    to_cancel_dup, to_create_dup = reconciler.reconcile_symbol_orders(
        bot,
        symbol,
        [wel_resting, twel_resting],
        [],
        keys,
        apply_mode_filters=False,
        degraded_loss_gate_blocked_closes=synthetic_blocked,
    )
    assert to_create_dup == []
    kept_dup = [o for o in (wel_resting, twel_resting) if o not in to_cancel_dup]
    assert len(kept_dup) == 1
    assert len(to_cancel_dup) == 1


def _degraded_unstuck_out(
    *,
    symbols: tuple[tuple[int, str, str], ...] = ((0, "long", "planning_disabled"),),
    orders: list[dict] | None = None,
    close_allocations: list[dict] | None = None,
):
    return {
        "orders": list(orders or ()),
        "diagnostics": {
            "close_allocations": list(close_allocations or ()),
            "unstuck": [
                {"symbol_idx": idx, "pside": pside, "reason": reason}
                for idx, pside, reason in symbols
            ],
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("loss_gate_enabled", [False, True])
async def test_degraded_unstuck_preserves_bot_owned_resting_close_and_recovers_cleanly(
    loss_gate_enabled,
):
    from live.event_bus import EventTypes, LiveEvent, ReasonCodes, format_console_event
    from passivbot import Passivbot

    symbol = "BTC/USDT:USDT"
    resting_unstuck = _degraded_resting_close(
        symbol, order_id="unstuck-1", qty=1.5, price=96.0, pb_order_type="close_unstuck_long"
    )
    external_close = _degraded_resting_close(
        symbol, order_id="manual-1", qty=0.5, price=95.5, pb_order_type="unknown"
    )
    external_close["custom_id"] = ""

    bot = _SnapshotBot([resting_unstuck, external_close])
    bot._loss_gate_enabled = lambda: loss_gate_enabled
    bot._order_churn_gate_enabled_for_connector = False
    bot.active_symbols = [symbol]
    bot.positions = {symbol: {"long": {"size": 4.0}}}
    bot.PB_modes = {"long": {symbol: "normal"}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.002}[key]
    bot._current_planning_snapshot = None
    bot._hsl_planning_wave = None
    bot._hsl_live = SimpleNamespace(bind=lambda *a, **kw: None)
    bot._snapshot_actual_orders = lambda *a, **kw: {
        symbol: [dict(resting_unstuck), dict(external_close)]
    }
    bot._reconcile_symbol_orders = Passivbot._reconcile_symbol_orders.__get__(bot)
    bot._apply_mode_filters = lambda sym, c, cr: (c, cr)
    bot._annotate_order_deltas = Passivbot._annotate_order_deltas.__get__(bot)
    bot._apply_order_match_tolerance = Passivbot._apply_order_match_tolerance.__get__(bot)
    bot._sort_orders_at_market_prices = lambda orders, *_a, **_kw: orders
    events = []
    bot._emit_live_event = lambda kind, **kwargs: events.append(LiveEvent(kind, **kwargs))

    degraded_flag = True

    async def calc_ideal():
        reconciler.observe_degraded_unstuck_psides(
            bot,
            _degraded_unstuck_out(),
            {0: symbol},
            auto_unstuck_degraded=degraded_flag,
        )
        return {}

    # Cycle 1: realized PnL unavailable -> bot-owned resting close_unstuck_long is preserved,
    # external/unmarked close is cancelled.
    cancels, creates = await reconciler.calc_orders_to_cancel_and_create(
        bot, calculate_ideal_orders=calc_ideal, sort_prices={symbol: 96.0}
    )
    assert creates == []
    assert [o["id"] for o in cancels] == ["manual-1"]
    (preservation,) = events
    assert preservation.event_type == EventTypes.RESTING_CLOSE_PRESERVED
    assert preservation.reason_code == ReasonCodes.REALIZED_CLOSE_ADMISSION_DEFERRED
    assert "realized-PnL unavailable (unstuck)" in format_console_event(preservation)

    # Cycle 2 (unchanged): event is deduplicated.
    cancels2, creates2 = await reconciler.calc_orders_to_cancel_and_create(
        bot, calculate_ideal_orders=calc_ideal, sort_prices={symbol: 96.0}
    )
    assert creates2 == [] and [o["id"] for o in cancels2] == ["manual-1"]
    assert len(events) == 1

    # Cycle 3: realized PnL recovered -> Rust is authoritative, unstuck cancels cleanly.
    degraded_flag = False
    cancels3, creates3 = await reconciler.calc_orders_to_cancel_and_create(
        bot, calculate_ideal_orders=calc_ideal, sort_prices={symbol: 96.0}
    )
    assert creates3 == []
    assert {o["id"] for o in cancels3} == {"unstuck-1", "manual-1"}


def test_degraded_unstuck_preserves_stripped_client_id_tracked_attempt():
    from fractions import Fraction
    from live import realized_close_admission as admission

    symbol = "BTC/USDT:USDT"
    stripped = _degraded_resting_close(
        symbol, order_id="u-stripped", qty=1.0, price=96.0, pb_order_type="unknown"
    )
    stripped["custom_id"] = ""
    bot = _SnapshotBot([stripped])
    bot._loss_gate_enabled = lambda: False
    bot.positions = {symbol: {"long": {"size": 4.0}}}
    bot.PB_modes = {"long": {symbol: "normal"}}
    bot._create_failure_guard = SimpleNamespace(
        realized_close_attempts={
            (symbol, "orig-unstuck"): admission.SubmittedClose(
                symbol, "long", "orig-unstuck", Fraction(1), Fraction(1), 96.0,
                "limit", True, True, 1_000, "orig-unstuck", exchange_id="u-stripped",
                submission_complete=True,
            )
        }
    )
    keys = (
        "symbol", "side", "position_side", "reduce_only", "type", "pb_order_type", "qty", "price",
    )
    to_cancel, to_create = reconciler.reconcile_symbol_orders(
        bot,
        symbol,
        [stripped],
        [],
        keys,
        apply_mode_filters=False,
        degraded_unstuck_psides={"long"},
    )
    assert to_cancel == [] and to_create == []


@pytest.mark.parametrize(
    "case",
    [
        "disabled_in_config",
        "rust_reason_disabled",
        "flat_position",
        "panic_mode",
        "manual_mode",
        "panic_ideal",
        "wel_admitted",
        "wel_loss_gate_exhausted",
        "twel_loss_gate_exhausted",
        "market_order",
    ],
)
def test_degraded_unstuck_preservation_excludes_ineligible_and_superseded_cases(case):
    symbol = "BTC/USDT:USDT"
    order_type = "market" if case == "market_order" else "limit"
    resting = _degraded_resting_close(
        symbol,
        order_id="unstuck-1",
        qty=1.5,
        price=96.0,
        pb_order_type="close_unstuck_long",
        order_type=order_type,
    )
    bot = _SnapshotBot([resting])
    bot._loss_gate_enabled = lambda: True
    bot.positions = {symbol: {"long": {"size": 0.0 if case == "flat_position" else 4.0}}}
    mode = {"panic_mode": "panic", "manual_mode": "manual"}.get(case, "normal")
    bot.PB_modes = {"long": {symbol: mode}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.0}[key]

    rust_orders = []
    close_allocations = []
    ideal_orders = []
    if case == "panic_ideal":
        ideal_orders.append(
            _degraded_resting_close(
                symbol, order_id="panic-1", qty=4.0, price=90.0, pb_order_type="close_panic_long"
            )
        )
        rust_orders.append(
            {
                "symbol_idx": 0, "pside": "long", "order_type": "close_panic_long",
                "qty": -4.0, "price": 90.0, "execution_type": "limit",
            }
        )
    elif case == "wel_admitted":
        ideal_orders.append(
            _degraded_resting_close(
                symbol, order_id="wel-1", qty=1.0, price=95.0,
                pb_order_type="close_auto_reduce_wel_long",
            )
        )
        rust_orders.append(
            {
                "symbol_idx": 0, "pside": "long", "order_type": "close_auto_reduce_wel_long",
                "qty": -1.0, "price": 95.0, "execution_type": "limit",
            }
        )
    elif case in ("wel_loss_gate_exhausted", "twel_loss_gate_exhausted"):
        reducer = (
            "close_auto_reduce_wel_long"
            if case == "wel_loss_gate_exhausted"
            else "close_auto_reduce_twel_long"
        )
        close_allocations.append(
            {
                "symbol_idx": 0,
                "pside": "long",
                "order_type": reducer,
                "execution_type": "limit",
                "proposed_qty": -1.5,
                "final_qty": 0.0,
                "price": 95.0,
                "outcome": "blocked",
                "reason": "loss_gate_exhausted",
            }
        )

    out = _degraded_unstuck_out(
        symbols=((0, "long", "disabled" if case == "rust_reason_disabled" else "planning_disabled"),),
        orders=rust_orders,
        close_allocations=close_allocations,
    )
    degraded_pairs = reconciler.observe_degraded_unstuck_psides(
        bot, out, {0: symbol}, auto_unstuck_degraded=(case != "disabled_in_config")
    )
    blocked = reconciler.observe_degraded_loss_gate_blocked_closes(
        bot, out, {0: symbol}, realized_loss_budget_degraded=bool(close_allocations)
    )
    keys = (
        "symbol", "side", "position_side", "reduce_only", "type", "pb_order_type", "qty", "price",
    )
    to_cancel, _ = reconciler.reconcile_symbol_orders(
        bot,
        symbol,
        [resting],
        ideal_orders,
        keys,
        apply_mode_filters=False,
        degraded_loss_gate_blocked_closes=blocked.get(symbol, ()),
        degraded_unstuck_psides={p for s, p in degraded_pairs if s == symbol},
    )
    assert to_cancel == [resting]


@pytest.mark.asyncio
async def test_degraded_unstuck_enforces_account_wide_single_slot_and_shared_held_size_budget():
    from passivbot import Passivbot

    sym_a, sym_b = "AAA/USDT:USDT", "BBB/USDT:USDT"
    u_a_near = _degraded_resting_close(
        sym_a, order_id="ua-near", qty=2.01, price=95.0, pb_order_type="close_unstuck_long"
    )
    u_a_far = _degraded_resting_close(
        sym_a, order_id="ua-far", qty=1.0, price=96.0, pb_order_type="close_unstuck_long"
    )
    u_b = _degraded_resting_close(
        sym_b, order_id="ub-1", qty=1.0, price=50.0, pb_order_type="close_unstuck_long"
    )
    resting_grid_a = {
        "id": "grid-a-409",
        "symbol": sym_a,
        "side": "sell",
        "position_side": "long",
        "qty": 4.09,
        "amount": 5.0,
        "filled": 0.91,
        "remaining": 4.09,
        "price": 105.0,
        "reduce_only": True,
        "type": "limit",
        "pb_order_type": "close_grid_long",
        "custom_id": "0x0002grid",
    }
    planned_grid_a = {
        "symbol": sym_a,
        "side": "sell",
        "position_side": "long",
        "qty": 3.99,
        "price": 105.0,
        "reduce_only": True,
        "type": "limit",
        "pb_order_type": "close_grid_long",
        "custom_id": "0x0002ideal",
    }

    bot = _SnapshotBot([u_a_near, u_a_far, resting_grid_a, u_b])
    bot._loss_gate_enabled = lambda: False
    bot._order_churn_gate_enabled_for_connector = False
    bot.active_symbols = [sym_a, sym_b]
    bot.positions = {
        sym_a: {"long": {"size": 6.0, "price": 100.0}},
        sym_b: {"long": {"size": 5.0, "price": 55.0}},
    }
    bot.PB_modes = {"long": {sym_a: "normal", sym_b: "normal"}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.05}[key]
    bot._reconcile_symbol_orders = Passivbot._reconcile_symbol_orders.__get__(bot)
    bot._apply_mode_filters = lambda sym, c, cr: (c, cr)
    bot._annotate_order_deltas = Passivbot._annotate_order_deltas.__get__(bot)
    bot._apply_order_match_tolerance = Passivbot._apply_order_match_tolerance.__get__(bot)
    bot._sort_orders_at_market_prices = lambda orders, *_a, **_kw: orders
    bot._snapshot_actual_orders = lambda *a, **kw: {
        sym_a: [dict(u_a_near), dict(u_a_far), dict(resting_grid_a)],
        sym_b: [dict(u_b)],
    }

    out = _degraded_unstuck_out(
        symbols=((0, "long", "planning_disabled"), (1, "long", "planning_disabled"))
    )
    degraded_pairs = reconciler.observe_degraded_unstuck_psides(
        bot, out, {0: sym_a, 1: sym_b}, auto_unstuck_degraded=True
    )
    to_cancel, to_create = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot,
        {sym_a: [dict(planned_grid_a)], sym_b: []},
        apply_mode_filters=False,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        degraded_unstuck=degraded_pairs,
    )
    cancel_ids = {o["id"] for o in to_cancel}
    # Account-wide single-slot: only ua-near is preserved; ua-far and ub-1 cancel.
    assert "ua-near" not in cancel_ids
    assert "ua-far" in cancel_ids
    assert "ub-1" in cancel_ids
    # Shared held-size budget: 2.01 (ua-near) + 4.09 (grid-a-409) = 6.10 > 6.00,
    # so tolerance matching rejects expanding 4.09->3.99 and replaces grid-a-409 with 3.99.
    assert "grid-a-409" in cancel_ids
    assert len(to_create) == 1 and to_create[0]["qty"] == pytest.approx(3.99)
    assert 2.01 + to_create[0]["qty"] == pytest.approx(6.0)


@pytest.mark.asyncio
async def test_close_unavailable_does_not_retain_second_stripped_tracked_unstuck_order():
    from fractions import Fraction
    from live import realized_close_admission as admission
    from passivbot import Passivbot

    sym_a, sym_b = "AAA/USDT:USDT", "BBB/USDT:USDT"
    tagged_unstuck_a = {
        **_degraded_resting_close(
            sym_a, order_id="ua-1", qty=1.0, price=95.0, pb_order_type="close_unstuck_long"
        ),
        "custom_id": _client_id("close_unstuck_long"),
    }
    stripped_unstuck_b = {
        "id": "ub-stripped",
        "symbol": sym_b,
        "side": "sell",
        "position_side": "long",
        "qty": 1.0,
        "amount": 1.0,
        "remaining": 1.0,
        "price": 50.0,
        "reduce_only": True,
        "type": "limit",
        "custom_id": "",
        "info": {},
    }
    strategy_close_b = {
        **_degraded_resting_close(
            sym_b, order_id="grid-b", qty=1.5, price=55.0, pb_order_type="close_grid_long"
        ),
        "custom_id": _client_id("close_grid_long"),
    }

    bot = _SnapshotBot([tagged_unstuck_a, stripped_unstuck_b, strategy_close_b])
    bot._loss_gate_enabled = lambda: False
    bot._order_churn_gate_enabled_for_connector = False
    bot.active_symbols = [sym_a, sym_b]
    bot.open_orders = {
        sym_a: [dict(tagged_unstuck_a)],
        sym_b: [dict(stripped_unstuck_b), dict(strategy_close_b)],
    }
    bot.positions = {
        sym_a: {"long": {"size": 4.0, "price": 100.0}},
        sym_b: {"long": {"size": 4.0, "price": 52.0}},
    }
    bot.PB_modes = {"long": {sym_a: "normal", sym_b: "normal"}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.0}[key]
    bot._snapshot_actual_orders = Passivbot._snapshot_actual_orders.__get__(bot)
    bot._reconcile_symbol_orders = Passivbot._reconcile_symbol_orders.__get__(bot)
    bot._apply_mode_filters = lambda sym, c, cr: (c, cr)
    bot._annotate_order_deltas = Passivbot._annotate_order_deltas.__get__(bot)
    bot._apply_order_match_tolerance = Passivbot._apply_order_match_tolerance.__get__(bot)
    bot._sort_orders_at_market_prices = lambda orders, *_a, **_kw: orders
    bot._create_failure_guard = SimpleNamespace(
        realized_close_attempts={
            (sym_b, "orig-unstuck-b"): admission.SubmittedClose(
                sym_b, "long", "orig-unstuck-b", Fraction(1), Fraction(1), 50.0,
                "limit", True, True, 1_000, "orig-unstuck-b", exchange_id="ub-stripped",
                submission_complete=True,
            )
        }
    )

    out = _degraded_unstuck_out(
        symbols=((0, "long", "planning_disabled"), (1, "long", "planning_disabled"))
    )
    degraded_pairs = reconciler.observe_degraded_unstuck_psides(
        bot, out, {0: sym_a, 1: sym_b}, auto_unstuck_degraded=True
    )

    # Symbol 1 claims the account-wide unstuck slot; symbol 2's client-ID-stripped
    # tracked unstuck must NOT be retained by close_unavailable as a strategy close,
    # while symbol 2's genuine strategy close IS preserved.
    to_cancel, to_create = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot,
        {sym_a: [], sym_b: []},
        apply_mode_filters=False,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        close_unavailable={(sym_b, "long")},
        degraded_unstuck=degraded_pairs,
    )
    assert to_create == []
    cancel_ids = {o["id"] for o in to_cancel}
    assert "ua-1" not in cancel_ids
    assert "grid-b" not in cancel_ids
    assert "ub-stripped" in cancel_ids
    cancelled_ub = next(o for o in to_cancel if o["id"] == "ub-stripped")
    assert cancelled_ub["pb_order_type"] == "close_unstuck_long"
    retained_unstuck = [
        o
        for o in (tagged_unstuck_a, stripped_unstuck_b, strategy_close_b)
        if o["id"] not in cancel_ids and reconciler._is_bot_owned_unstuck_close(bot, o)
    ]
    assert [o["id"] for o in retained_unstuck] == ["ua-1"]

    # Direct reconcile_symbol_orders call with close_unavailable only (healthy PnL,
    # no degraded_unstuck) also classifies and cancels the stripped tracked unstuck.
    keys = (
        "symbol", "side", "position_side", "reduce_only", "type", "pb_order_type", "qty", "price",
    )
    raw_stripped = {**stripped_unstuck_b, "pb_order_type": "unknown"}
    direct_cancel, direct_create = reconciler.reconcile_symbol_orders(
        bot,
        sym_b,
        [raw_stripped, strategy_close_b],
        [],
        keys,
        apply_mode_filters=False,
        close_unavailable_psides={"long"},
    )
    assert direct_create == []
    assert direct_cancel == [raw_stripped]

    # Single-reducer precedence: WEL supersedes a stripped tracked unstuck even when
    # both close_unavailable and degraded_unstuck are active on the same side.
    wel_ideal = _degraded_resting_close(
        sym_b, order_id="wel-b", qty=1.0, price=49.0, pb_order_type="close_auto_reduce_wel_long"
    )
    wel_cancel, _ = reconciler.reconcile_symbol_orders(
        bot,
        sym_b,
        [raw_stripped],
        [wel_ideal],
        keys,
        apply_mode_filters=False,
        close_unavailable_psides={"long"},
        degraded_unstuck_psides={"long"},
    )
    assert wel_cancel == [raw_stripped]


@pytest.mark.asyncio
async def test_degraded_unstuck_slot_claimed_by_malformed_deferred_unstuck_order():
    from fractions import Fraction
    from live import realized_close_admission as admission
    from passivbot import Passivbot

    sym_a, sym_b = "AAA/USDT:USDT", "BBB/USDT:USDT"
    tagged_unstuck_a = {
        **_degraded_resting_close(
            sym_a, order_id="ua-1", qty=1.0, price=95.0, pb_order_type="close_unstuck_long"
        ),
        "custom_id": _client_id("close_unstuck_long"),
    }
    # Missing client ID and remaining/filled (with amount set so extract_order_remaining_qty
    # returns None and snapshot validation drops + defers BBB), while still carrying
    # exchange ID, direction, and reduce_only.
    malformed_tracked_b = {
        "id": "ub-malformed",
        "symbol": sym_b,
        "side": "sell",
        "position_side": "long",
        "amount": 1.0,
        "price": 50.0,
        "reduce_only": True,
        "type": "limit",
        "custom_id": "",
        "info": {},
    }

    def _make_bot(open_orders_b, *, tracked_attempts=None):
        bot = _SnapshotBot([tagged_unstuck_a, *open_orders_b])
        bot._loss_gate_enabled = lambda: False
        bot._order_churn_gate_enabled_for_connector = False
        bot.active_symbols = [sym_a, sym_b]
        bot.open_orders = {
            sym_a: [dict(tagged_unstuck_a)],
            sym_b: [dict(row) for row in open_orders_b],
        }
        bot.positions = {
            sym_a: {"long": {"size": 4.0, "price": 100.0}},
            sym_b: {"long": {"size": 4.0, "price": 52.0}},
        }
        bot.PB_modes = {"long": {sym_a: "normal", sym_b: "normal"}}
        bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.0}[key]
        bot._snapshot_actual_orders = Passivbot._snapshot_actual_orders.__get__(bot)
        bot._reconcile_symbol_orders = Passivbot._reconcile_symbol_orders.__get__(bot)
        bot._apply_mode_filters = lambda sym, c, cr: (c, cr)
        bot._annotate_order_deltas = Passivbot._annotate_order_deltas.__get__(bot)
        bot._apply_order_match_tolerance = Passivbot._apply_order_match_tolerance.__get__(bot)
        bot._sort_orders_at_market_prices = lambda orders, *_a, **_kw: orders
        if tracked_attempts is not None:
            bot._create_failure_guard = SimpleNamespace(
                realized_close_attempts=tracked_attempts
            )
        return bot

    out = _degraded_unstuck_out(
        symbols=((0, "long", "planning_disabled"), (1, "long", "planning_disabled"))
    )

    # 1. Deferred BBB holds a malformed tracked unstuck -> claims account slot, cancels AAA's unstuck.
    bot = _make_bot(
        [malformed_tracked_b],
        tracked_attempts={
            (sym_b, "orig-unstuck-b"): admission.SubmittedClose(
                sym_b, "long", "orig-unstuck-b", Fraction(1), Fraction(1), 50.0,
                "limit", True, True, 1_000, "orig-unstuck-b", exchange_id="ub-malformed",
                submission_complete=True,
            )
        },
    )
    degraded_pairs = reconciler.observe_degraded_unstuck_psides(
        bot, out, {0: sym_a, 1: sym_b}, auto_unstuck_degraded=True
    )
    to_cancel, to_create = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot,
        {sym_a: [], sym_b: []},
        apply_mode_filters=False,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        degraded_unstuck=degraded_pairs,
    )
    assert sym_b in bot._malformed_actual_order_symbols
    assert to_create == []
    assert [o["id"] for o in to_cancel] == ["ua-1"]
    assert all(o["symbol"] != sym_b for o in to_cancel)

    # 2. Deferred BBB holds a malformed explicitly tagged unstuck (no tracked attempt) -> also claims slot.
    malformed_tagged_b = {
        **malformed_tracked_b,
        "id": "ub-malformed-tagged",
        "custom_id": _client_id("close_unstuck_long"),
    }
    bot_tagged = _make_bot([malformed_tagged_b])
    degraded_pairs_tagged = reconciler.observe_degraded_unstuck_psides(
        bot_tagged, out, {0: sym_a, 1: sym_b}, auto_unstuck_degraded=True
    )
    to_cancel_tagged, to_create_tagged = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot_tagged,
        {sym_a: [], sym_b: []},
        apply_mode_filters=False,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        degraded_unstuck=degraded_pairs_tagged,
    )
    assert sym_b in bot_tagged._malformed_actual_order_symbols
    assert to_create_tagged == []
    assert [o["id"] for o in to_cancel_tagged] == ["ua-1"]

    # 3. Negative control: deferred BBB with malformed non-unstuck grid close does NOT claim the slot.
    malformed_grid_b = {
        **malformed_tracked_b,
        "id": "grid-malformed",
        "custom_id": _client_id("close_grid_long"),
    }
    bot_grid = _make_bot([malformed_grid_b])
    degraded_pairs_grid = reconciler.observe_degraded_unstuck_psides(
        bot_grid, out, {0: sym_a, 1: sym_b}, auto_unstuck_degraded=True
    )
    to_cancel_grid, to_create_grid = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot_grid,
        {sym_a: [], sym_b: []},
        apply_mode_filters=False,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        degraded_unstuck=degraded_pairs_grid,
    )
    assert sym_b in bot_grid._malformed_actual_order_symbols
    assert to_create_grid == []
    assert to_cancel_grid == []


@pytest.mark.asyncio
async def test_legacy_exact_matching_does_not_match_unstuck_against_wel_ideal():
    from fractions import Fraction
    from live import realized_close_admission as admission
    from passivbot import Passivbot
    from pure_funcs import filter_orders

    sym_a, sym_b = "AAA/USDT:USDT", "BBB/USDT:USDT"
    tagged_unstuck_a = {
        **_degraded_resting_close(
            sym_a, order_id="ua-1", qty=1.0, price=95.0, pb_order_type="close_unstuck_long"
        ),
        "custom_id": _client_id("close_unstuck_long"),
    }
    stripped_unstuck_b = {
        "id": "ub-stripped",
        "symbol": sym_b,
        "side": "sell",
        "position_side": "long",
        "qty": 1.0,
        "amount": 1.0,
        "remaining": 1.0,
        "price": 50.0,
        "reduce_only": True,
        "type": "limit",
        "custom_id": "",
        "info": {},
    }
    wel_ideal_b = {
        "symbol": sym_b,
        "side": "sell",
        "position_side": "long",
        "qty": 1.0,
        "price": 50.0,
        "reduce_only": True,
        "type": "limit",
        "pb_order_type": "close_auto_reduce_wel_long",
        "custom_id": _client_id("close_auto_reduce_wel_long"),
    }

    # Generic non-churn-gate connector with loss_gate disabled uses legacy matching keys
    # without pb_order_type.
    bot = _SnapshotBot([tagged_unstuck_a, stripped_unstuck_b])
    bot._loss_gate_enabled = lambda: False
    bot._order_churn_gate_enabled_for_connector = False
    bot.active_symbols = [sym_a, sym_b]
    bot.open_orders = {
        sym_a: [dict(tagged_unstuck_a)],
        sym_b: [dict(stripped_unstuck_b)],
    }
    bot.positions = {
        sym_a: {"long": {"size": 4.0, "price": 100.0}},
        sym_b: {"long": {"size": 4.0, "price": 52.0}},
    }
    bot.PB_modes = {"long": {sym_a: "normal", sym_b: "normal"}}
    bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.05}[key]
    bot._snapshot_actual_orders = Passivbot._snapshot_actual_orders.__get__(bot)
    bot._reconcile_symbol_orders = Passivbot._reconcile_symbol_orders.__get__(bot)
    bot._apply_mode_filters = lambda sym, c, cr: (c, cr)
    bot._annotate_order_deltas = Passivbot._annotate_order_deltas.__get__(bot)
    bot._apply_order_match_tolerance = Passivbot._apply_order_match_tolerance.__get__(bot)
    bot._sort_orders_at_market_prices = lambda orders, *_a, **_kw: orders
    bot._create_failure_guard = SimpleNamespace(
        realized_close_attempts={
            (sym_b, "orig-unstuck-b"): admission.SubmittedClose(
                sym_b, "long", "orig-unstuck-b", Fraction(1), Fraction(1), 50.0,
                "limit", True, True, 1_000, "orig-unstuck-b", exchange_id="ub-stripped",
                submission_complete=True,
            )
        }
    )

    out = _degraded_unstuck_out(
        symbols=((0, "long", "planning_disabled"), (1, "long", "planning_disabled"))
    )
    degraded_pairs = reconciler.observe_degraded_unstuck_psides(
        bot, out, {0: sym_a, 1: sym_b}, auto_unstuck_degraded=True
    )
    to_cancel, to_create = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot,
        {sym_a: [], sym_b: [dict(wel_ideal_b)]},
        apply_mode_filters=False,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        degraded_unstuck=degraded_pairs,
    )
    cancel_ids = {o["id"] for o in to_cancel}
    assert "ua-1" not in cancel_ids
    assert "ub-stripped" in cancel_ids
    assert len(to_create) == 1
    assert to_create[0]["pb_order_type"] == "close_auto_reduce_wel_long"
    retained_unstuck = [
        o
        for o in (tagged_unstuck_a, stripped_unstuck_b)
        if o["id"] not in cancel_ids and reconciler._is_bot_owned_unstuck_close(bot, o)
    ]
    assert [o["id"] for o in retained_unstuck] == ["ua-1"]

    # Direct legacy filter_orders checks: unstuck never matches non-unstuck, while
    # unstuck-to-unstuck and unknown-to-grid still match normally.
    legacy_keys = ("symbol", "side", "position_side", "qty", "price")
    unstuck_row = {**wel_ideal_b, "pb_order_type": "close_unstuck_long"}
    unknown_row = {**wel_ideal_b, "pb_order_type": "unknown"}
    grid_ideal = {**wel_ideal_b, "pb_order_type": "close_grid_long"}
    assert filter_orders([unstuck_row], [wel_ideal_b], legacy_keys) == ([unstuck_row], [wel_ideal_b])
    assert filter_orders([unknown_row], [unstuck_row], legacy_keys) == ([unknown_row], [unstuck_row])
    assert filter_orders([unstuck_row], [dict(unstuck_row)], legacy_keys) == ([], [])
    assert filter_orders([unknown_row], [grid_ideal], legacy_keys) == ([], [])


@pytest.mark.asyncio
async def test_degraded_unstuck_slot_claimed_by_manual_mode_resting_unstuck_order():
    from fractions import Fraction
    from live import realized_close_admission as admission
    from passivbot import Passivbot

    sym_a, sym_b = "AAA/USDT:USDT", "BBB/USDT:USDT"

    def _tagged_unstuck(symbol, order_id, price):
        return {
            **_degraded_resting_close(
                symbol, order_id=order_id, qty=1.0, price=price, pb_order_type="close_unstuck_long"
            ),
            "custom_id": _client_id("close_unstuck_long"),
        }

    def _make_bot(
        orders_a,
        orders_b,
        *,
        long_modes,
        short_modes=None,
        tracked_attempts=None,
    ):
        bot = _SnapshotBot([*orders_a, *orders_b])
        bot._loss_gate_enabled = lambda: False
        bot._order_churn_gate_enabled_for_connector = False
        bot.active_symbols = [sym_a, sym_b]
        bot.open_orders = {
            sym_a: [dict(row) for row in orders_a],
            sym_b: [dict(row) for row in orders_b],
        }
        bot.positions = {
            sym_a: {"long": {"size": 4.0, "price": 100.0}},
            sym_b: {"long": {"size": 4.0, "price": 52.0}},
        }
        bot.PB_modes = {
            "long": dict(long_modes),
            "short": dict(short_modes or {sym_a: "normal", sym_b: "normal"}),
        }
        bot.live_value = lambda key: {"order_match_tolerance_fraction": 0.0}[key]
        bot._snapshot_actual_orders = Passivbot._snapshot_actual_orders.__get__(bot)
        bot._reconcile_symbol_orders = Passivbot._reconcile_symbol_orders.__get__(bot)
        bot._apply_mode_filters = Passivbot._apply_mode_filters.__get__(bot)
        bot._annotate_order_deltas = Passivbot._annotate_order_deltas.__get__(bot)
        bot._apply_order_match_tolerance = Passivbot._apply_order_match_tolerance.__get__(bot)
        bot._sort_orders_at_market_prices = lambda orders, *_a, **_kw: orders
        if tracked_attempts is not None:
            bot._create_failure_guard = SimpleNamespace(
                realized_close_attempts=tracked_attempts
            )
        return bot

    out_both = _degraded_unstuck_out(
        symbols=((0, "long", "planning_disabled"), (1, "long", "planning_disabled"))
    )

    # 1. AAA (normal, eligible degraded unstuck) + BBB (manual, sorting after AAA, tagged unstuck):
    # BBB's manual unstuck claims the account-wide slot upfront so AAA is cancelled and only BBB rests.
    bot_ab = _make_bot(
        [_tagged_unstuck(sym_a, "ua-1", 95.0)],
        [_tagged_unstuck(sym_b, "ub-manual", 50.0)],
        long_modes={sym_a: "normal", sym_b: "manual"},
    )
    degraded_ab = reconciler.observe_degraded_unstuck_psides(
        bot_ab,
        _degraded_unstuck_out(symbols=((0, "long", "planning_disabled"),)),
        {0: sym_a, 1: sym_b},
        auto_unstuck_degraded=True,
    )
    to_cancel_ab, to_create_ab = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot_ab,
        {sym_a: [], sym_b: []},
        apply_mode_filters=True,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        degraded_unstuck=degraded_ab,
    )
    assert to_create_ab == []
    assert [o["id"] for o in to_cancel_ab] == ["ua-1"]

    # 2. Reversed order: AAA (manual, tagged unstuck) + BBB (normal, eligible degraded unstuck):
    # BBB is cancelled and only AAA's manual unstuck remains resting.
    bot_ba = _make_bot(
        [_tagged_unstuck(sym_a, "ua-manual", 95.0)],
        [_tagged_unstuck(sym_b, "ub-1", 50.0)],
        long_modes={sym_a: "manual", sym_b: "normal"},
    )
    degraded_ba = reconciler.observe_degraded_unstuck_psides(
        bot_ba,
        _degraded_unstuck_out(symbols=((1, "long", "planning_disabled"),)),
        {0: sym_a, 1: sym_b},
        auto_unstuck_degraded=True,
    )
    to_cancel_ba, to_create_ba = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot_ba,
        {sym_a: [], sym_b: []},
        apply_mode_filters=True,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        degraded_unstuck=degraded_ba,
    )
    assert to_create_ba == []
    assert [o["id"] for o in to_cancel_ba] == ["ub-1"]

    # 3. Manual BBB holds an untagged tracked resting unstuck (stripped custom_id):
    # matches_tracked_unstuck() still claims the slot so AAA is cancelled.
    stripped_b = {
        "id": "ub-tracked-manual",
        "symbol": sym_b,
        "side": "sell",
        "position_side": "long",
        "qty": 1.0,
        "amount": 1.0,
        "remaining": 1.0,
        "price": 50.0,
        "reduce_only": True,
        "type": "limit",
        "custom_id": "",
        "info": {},
    }
    bot_tracked = _make_bot(
        [_tagged_unstuck(sym_a, "ua-1", 95.0)],
        [stripped_b],
        long_modes={sym_a: "normal", sym_b: "manual"},
        tracked_attempts={
            (sym_b, "orig-unstuck-b"): admission.SubmittedClose(
                sym_b, "long", "orig-unstuck-b", Fraction(1), Fraction(1), 50.0,
                "limit", True, True, 1_000, "orig-unstuck-b", exchange_id="ub-tracked-manual",
                submission_complete=True,
            )
        },
    )
    to_cancel_tracked, to_create_tracked = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot_tracked,
        {sym_a: [], sym_b: []},
        apply_mode_filters=True,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        degraded_unstuck=degraded_ab,
    )
    assert to_create_tracked == []
    assert [o["id"] for o in to_cancel_tracked] == ["ua-1"]

    # 4. Negative control: manual BBB holding a non-unstuck grid close does NOT claim the unstuck slot.
    grid_b = {
        **_degraded_resting_close(
            sym_b, order_id="gb-manual", qty=1.0, price=55.0, pb_order_type="close_grid_long"
        ),
        "custom_id": _client_id("close_grid_long"),
    }
    bot_grid = _make_bot(
        [_tagged_unstuck(sym_a, "ua-1", 95.0)],
        [grid_b],
        long_modes={sym_a: "normal", sym_b: "manual"},
    )
    to_cancel_grid, to_create_grid = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot_grid,
        {sym_a: [], sym_b: []},
        apply_mode_filters=True,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        degraded_unstuck=degraded_ab,
    )
    assert to_create_grid == []
    assert to_cancel_grid == []

    # 5. Pside isolation: BBB manual only on short does NOT block cancelling BBB's normal long unstuck.
    bot_pside = _make_bot(
        [_tagged_unstuck(sym_a, "ua-1", 95.0)],
        [_tagged_unstuck(sym_b, "ub-normal-long", 50.0)],
        long_modes={sym_a: "normal", sym_b: "normal"},
        short_modes={sym_a: "normal", sym_b: "manual"},
    )
    degraded_both = reconciler.observe_degraded_unstuck_psides(
        bot_pside, out_both, {0: sym_a, 1: sym_b}, auto_unstuck_degraded=True
    )
    to_cancel_pside, to_create_pside = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot_pside,
        {sym_a: [], sym_b: []},
        apply_mode_filters=True,
        collect_fresh_entry_eligibility=False,
        sort_prices={sym_a: 95.0, sym_b: 50.0},
        degraded_unstuck=degraded_both,
    )
    assert to_create_pside == []
    assert [o["id"] for o in to_cancel_pside] == ["ub-normal-long"]
