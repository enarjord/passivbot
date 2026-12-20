"""Offline venue contracts for resting limits and canonical execution attribution."""

import json
from types import SimpleNamespace

import ccxt
import pytest

from exchanges.binance import BinanceBot
from exchanges.bitget import BitgetBot
from exchanges.bitunix import BitunixBot, BitunixClient
from exchanges.bybit import BybitBot
from exchanges.gateio import GateIOBot
from exchanges.hyperliquid import HyperliquidBot
from exchanges.kucoin import KucoinBot
from exchanges.okx import OKXBot
from exchanges.weex import WeexBot
from exchanges.fake import FakeCCXTClient
from exchanges.lighter import AsyncLighter, LighterBot, encode_client_id
from fill_events_manager import FakeFetcher, FillEvent, _coalesce_events
from live.partial_fills import fill_order_id, working_partial

SYMBOL = "BTC/USDT:USDT"
OID = "9007199254740993"
CLIENT = "0x0013" + "a" * 28  # close_trailing_short
MARKET = {
    "symbol": SYMBOL,
    "type": "swap",
    "id": "BTCUSDT",
    "spot": False,
    "swap": True,
    "inverse": False,
    "linear": True,
    "contract": True,
    "base": "BTC",
    "quote": "USDT",
    "settle": "USDT",
    "contractSize": 1.0,
}

# These fixtures exercise the pinned parsers. In particular, never infer
# cumulative fill from the latest execution or from quote-currency turnover.
NATIVE = {
    "binance": dict(
        orderId=OID,
        clientOrderId="x-ABC" + CLIENT[:30],
        positionSide="SHORT",
        side="BUY",
        type="LIMIT",
        origQty="10",
        executedQty="3",
        status="PARTIALLY_FILLED",
    ),
    "bybit": dict(
        orderId=OID,
        orderLinkId=CLIENT,
        positionIdx=2,
        side="Buy",
        orderType="Limit",
        qty="10",
        cumExecQty="3",
        leavesQty="7",
        orderStatus="PartiallyFilled",
    ),
    "bitget": dict(
        orderId=OID,
        clientOid="ABC#" + CLIENT,
        posSide="short",
        tradeSide="close",
        reduceOnly="NO",
        side="buy",
        orderType="limit",
        size="10",
        baseVolume="3",
        quoteVolume="297",
        status="partial_fill",
    ),
    "bitget_uta": dict(
        orderId=OID,
        clientOid=CLIENT[:32],
        posSide="short",
        side="buy",
        orderType="limit",
        qty="10",
        cumExecQty="3",
        status="partially_filled",
    ),
    "bitunix": dict(
        orderId=OID,
        clientId=CLIENT,
        side="BUY",
        orderType="LIMIT",
        qty="10",
        tradeQty="3",
        dealAmount="3",
        positionMode="HEDGE",
        reduceOnly=True,
        status="PART_FILLED",
        ctime="1700000000000",
    ),
    "gateio": dict(
        id=OID,
        text="t-" + CLIENT[:28],
        size=10,
        left=7,
        status="open",
        contract="BTC_USDT",
        is_reduce_only=True,
        tif="poc",
    ),
    "hyperliquid": dict(
        oid=int(OID),
        cloid=CLIENT,
        side="B",
        orderType="Limit",
        limitPx="99",
        origSz="10",
        sz="7",
        ccxtStatus="open",
        reduceOnly=True,
    ),
    "kucoin": dict(
        id=OID,
        clientOid=CLIENT,
        side="buy",
        type="limit",
        size=10,
        filledSize=3,
        positionSide="SHORT",
        canceledSize=0,
        isActive=True,
        cancelExist=False,
    ),
    "lighter": dict(
        order_id=OID,
        client_order_id=encode_client_id(CLIENT[:14]),
        is_ask=False,
        type="limit",
        initial_base_amount="10",
        remaining_base_amount="7",
        filled_base_amount="3",
        status="in-progress",
        reduce_only=True,
    ),
    "okx": dict(
        ordId=OID,
        clOrdId="ABC" + CLIENT[:29],
        side="buy",
        ordType="post_only",
        posSide="short",
        sz="10",
        accFillSz="3",
        fillSz="1",
        px="99",
        state="partially_filled",
    ),
    "weex": dict(
        orderId=OID,
        clientOrderId="b-WEEX123456-" + CLIENT[:23],
        positionSide="SHORT",
        reduceOnly=False,
        side="BUY",
        type="LIMIT",
        origQty="10",
        executedQty="3",
        status="PARTIAL_FILL",
    ),
}


def parse_order(venue, raw):
    raw = {"symbol": "BTCUSDT", "price": "99", **raw}
    if venue == "bitunix":
        client = SimpleNamespace(
            safe_symbol=lambda _: SYMBOL, _order_status=BitunixClient._order_status
        )
        return BitunixClient._normalize_order(client, raw)
    cls = {
        "gateio": ccxt.gate,
        "kucoin": ccxt.kucoinfutures,
        "lighter": AsyncLighter,
        "bitget_uta": ccxt.bitget,
    }.get(venue) or getattr(ccxt, venue)
    client = cls()
    client.safe_market = lambda *args, **kwargs: MARKET
    if venue == "weex":
        # WEEX fetch_open_orders marks rows from its open endpoint explicitly.
        return client.parse_orders([raw], MARKET, params={"status": "open"})[0]
    return client.parse_order(raw, MARKET)


def parsed_working_close(venue):
    order = parse_order(venue, NATIVE[venue])
    exchange = venue.removesuffix("_uta")
    cls = {
        "binance": BinanceBot,
        "bitget": BitgetBot,
        "bitunix": BitunixBot,
        "bybit": BybitBot,
        "gateio": GateIOBot,
        "hyperliquid": HyperliquidBot,
        "kucoin": KucoinBot,
        "lighter": LighterBot,
        "okx": OKXBot,
        "weex": WeexBot,
    }[exchange]
    bot = object.__new__(cls)
    if exchange == "bitget":
        bot.is_uta = venue == "bitget_uta"
        order["side"] = bot._determine_side(order)
    order["position_side"] = bot._get_position_side_for_order(order)
    bot.exchange = exchange
    return bot, order


@pytest.mark.parametrize("venue", NATIVE)
def test_authoritative_open_orders(venue):
    bot, order = parsed_working_close(venue)
    exchange = bot.exchange
    assert bot._canonical_open_order_reduce_only(order) is True
    expected = dict(
        order_ref=OID,
        order_type="close_trailing_short",
        price=99,
        original_qty=10,
        filled_qty=3,
        remaining_qty=7,
    )
    assert working_partial(order, exchange, reduce_only=True) == expected, order
    assert working_partial(order, exchange, reduce_only=False) is None
    assert working_partial(dict(order, remaining=6), exchange, reduce_only=True) is None
    assert working_partial(dict(order, price=100), exchange, reduce_only=True) is None
    assert working_partial(dict(order, id="different"), exchange, reduce_only=True) is None


def working_order(**kwargs):
    return dict(
        dict(
            id=OID,
            symbol=SYMBOL,
            side="buy",
            position_side="short",
            status="open",
            clientOrderId=CLIENT,
            type="limit",
            amount=10,
            filled=3,
            remaining=7,
            reduceOnly=True,
            price=99,
        ),
        **kwargs,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"id": None},
        {"id": 1.0},
        {"id": False},
        {"id": "0"},
        {"id": "None"},
        {"status": "closed"},
        {"status": "canceled"},
        {"status": None},
        {"type": "market"},
        {"timeInForce": "IOC"},
        {"timeInForce": "FOK"},
        {"triggerPrice": 1},
        {"clientOrderId": "manual" + CLIENT},
        {"clientOrderId": "0x0013"},
        {"clientOrderId": "0013" + "a" * 24},
        {"clientOrderId": "0x0100" + "a" * 24},
        {"clientOrderId": "0x0014" + "a" * 24},  # unstuck belongs to actual risk
        {"custom_id": "0x0012" + "a" * 24},
        {"pb_order_type": "close_grid_short"},
        {"amount": 0},
        {"amount": -10},
        {"amount": "NaN"},
        {"filled": float("inf")},
        {"filled": 0},
        {"filled": True},
        {"remaining": 0},
        {"remaining": "bad"},
        {"price": 0},
        {"price": "nan"},
        {"price": False},
        {"price": 1e309},
        {"side": "sell"},
        {"position_side": "long"},
        {"reduceOnly": False},
        {"info": {"oid": 1}},
        {"info": {"origSz": "9"}},
        {"info": {"isTrigger": True}},
    ],
)
def test_unproven_or_terminal_order_cannot_continue(changes):
    assert working_partial(working_order(**changes), "hyperliquid") is None


def test_exact_terms_and_signed_gate_contracts():
    assert working_partial(working_order(), "unqualified") is None
    original = working_order(amount=0.3, remaining=0.2, filled=None)
    assert working_partial(original, "hyperliquid")["filled_qty"] == 0.1
    assert (
        working_partial(dict(original, filled=0.1, remaining=None), "bybit")["remaining_qty"] == 0.2
    )
    raw = dict(NATIVE["gateio"], size=-10, left=-7, text="t-0x0008" + "a" * 20)
    order = parse_order("gateio", raw)
    order["position_side"] = "long"
    assert working_partial(order, "gateio", reduce_only=True)["remaining_qty"] == 7


def execution(**kwargs):
    return dict(
        dict(
            id="execution-id",
            timestamp=1700000000000,
            symbol=SYMBOL,
            side="buy",
            qty=3,
            price=99,
            pnl=0,
            pb_order_type="close_trailing_short",
            position_side="short",
            client_order_id=CLIENT,
        ),
        **kwargs,
    )


@pytest.mark.parametrize(
    "source,data",
    [
        ("fetch_my_trades", {"order": OID, "info": {"orderId": int(OID)}}),
        ("fetch_my_trades", {"order": OID, "info": {"oid": int(OID)}}),
        ("fill_history", {"orderId": OID}),
        ("uta_fills", {"orderId": OID}),
        ("my_trades_timerange", {"order": OID, "info": {"order_id": OID}}),
        ("okx_fills", {"ordId": OID}),
        ("fake_fill_ledger", {"order": OID}),
        (
            "lighter_trades",
            {"ask_account_id": 41, "bid_account_id": 42, "ask_id": 3, "bid_id": int(OID)},
        ),
        (
            "lighter_trades",
            {"ask_account_id": 42, "bid_account_id": 41, "ask_id": int(OID), "bid_id": 3},
        ),
    ],
)
def test_legacy_execution_attribution_survives_cache_roundtrip(source, data):
    raw = [{"source": source, "data": data, "account_index": 42}]
    event = FillEvent.from_dict(execution(raw=raw))
    assert event.order_id == OID
    record = json.loads(json.dumps(event.to_dict()))
    assert record["order_id"] == OID
    assert fill_order_id(FillEvent.from_dict(record)) == OID


def test_settlement_and_trade_ids_cannot_establish_order_identity():
    assert fill_order_id(execution(id=OID)) is None
    settlement = [{"source": "positions_history", "data": {"orderId": OID}}]
    assert fill_order_id(execution(raw=settlement)) is None
    assert fill_order_id(execution(order_id=OID, raw=settlement)) == OID
    assert fill_order_id(execution(raw={"orderId": OID})) == OID
    assert fill_order_id(execution(order_id=OID), "unqualified") is None
    assert (
        fill_order_id(
            execution(
                order_id=OID,
                raw=[
                    {
                        "source": "lighter_trades",
                        "data": {
                            "ask_account_id": 42,
                            "bid_account_id": 42,
                            "ask_id": OID,
                            "bid_id": OID,
                        },
                        "account_index": 42,
                    }
                ],
            )
        )
        is None
    )


@pytest.mark.parametrize("order_id", ["conflicting-id", True, float(OID)])
def test_conflicting_order_evidence_stays_ineligible_after_reloads(order_id):
    event = execution(order_id=order_id, raw=[{"source": "okx_fills", "data": {"ordId": OID}}])
    for _ in range(3):
        assert fill_order_id(event) is None
        parsed = FillEvent.from_dict(event)
        assert fill_order_id(parsed) is None
        event = parsed.to_dict()


def test_same_time_coalescing_preserves_order_attribution():
    raw = [{"source": "okx_fills", "data": {"ordId": OID}}]
    other = [{"source": "okx_fills", "data": {"ordId": "other"}}]
    rows = [
        execution(order_id=OID, raw=raw),
        execution(id="next", order_id=OID, raw=raw),
        execution(id="last", order_id="other", raw=other),
    ]
    assert [(fill_order_id(row), row["qty"]) for row in _coalesce_events(rows)] == [
        (OID, 6),
        ("other", 3),
    ]
    assert fill_order_id(execution(raw=raw + other)) is None


def test_executions_must_agree_with_limit_and_ownership():
    from live.partial_fills import matches_execution

    row = working_order()
    assert matches_execution(FillEvent.from_dict(execution(price=98)), row)
    assert matches_execution(
        FillEvent.from_dict(execution(client_order_id="", pb_order_type="unknown")), row
    )
    for change in (
        dict(price=100),
        dict(symbol="ALT"),
        dict(position_side="long"),
        dict(side="sell"),
        dict(client_order_id="manual"),
        dict(pb_order_type="close_grid_short"),
    ):
        assert not matches_execution(FillEvent.from_dict(execution(**change)), row)
    sell = working_order(side="sell", position_side="long", clientOrderId="0x0008" + "b" * 28)
    fill = execution(
        side="sell",
        position_side="long",
        client_order_id=sell["clientOrderId"],
        pb_order_type="close_trailing_long",
    )
    assert matches_execution(FillEvent.from_dict(dict(fill, price=100)), sell)
    assert not matches_execution(FillEvent.from_dict(dict(fill, price=98)), sell)


def scenario(*actions):
    return {
        "start_time": "2026-01-01T00:00:00Z",
        "account": {
            "balance": 1000,
            "open_orders": [
                working_order(
                    position_side="long",
                    reduceOnly=False,
                    clientOrderId="0x0000" + "a" * 28,
                    amount=0.3,
                    remaining=0.3,
                    filled=0,
                )
            ],
        },
        "symbols": {SYMBOL: {}},
        "timeline": [
            {"t": 0, "prices": {SYMBOL: 100}},
            {"t": 1, "prices": {SYMBOL: 98}, "actions": list(actions)},
            {"t": 2, "prices": {SYMBOL: 97}},
        ],
    }


@pytest.mark.asyncio
async def test_scripted_taker_and_maker_fragments_then_automatic_completion():
    client = FakeCCXTClient(
        scenario(
            dict(type="fill_order", id=OID, qty=0.1, price=98, liquidity="taker"),
            dict(type="fill_order", id=OID, qty=0.1),
        ),
        quote="USDT",
    )
    assert client.advance_time()
    [order] = await client.fetch_open_orders()
    assert (order["price"], order["amount"], order["filled"], order["remaining"]) == (
        99,
        0.3,
        0.2,
        0.1,
    )
    assert working_partial(dict(order, position_side="long"), "fake")["remaining_qty"] == 0.1
    assert [f["info"]["liquidity"] for f in client.fills] == ["taker", "maker"]
    assert client.realized_fees == pytest.approx(0.1 * (98 * 0.00055 + 99 * 0.0002))
    events = await FakeFetcher(client).fetch(None, None, {})
    assert [FillEvent.from_dict(e).order_id for e in events] == [OID, OID]
    assert [e["pb_order_type"] for e in events] == ["entry_initial_normal_long"] * 2
    assert client.advance_time()
    assert await client.fetch_open_orders() == []
    assert [f["amount"] for f in client.fills] == [0.1, 0.1, 0.1]
    assert len({f["id"] for f in client.fills}) == 3
    assert client.positions[SYMBOL, "long"]["size"] == pytest.approx(0.3)


@pytest.mark.parametrize(
    "changes",
    [dict(qty=0.4), dict(qty=0), dict(price=101), dict(id="missing"), dict(liquidity="unknown")],
)
def test_invalid_script_cannot_overfill_or_cross_limit(changes):
    action = dict(dict(type="fill_order", id=OID, qty=0.1), **changes)
    client = FakeCCXTClient(scenario(action), quote="USDT")
    with pytest.raises(ValueError):
        client.advance_time()
    assert not client.fills
    assert client.open_orders[OID]["remaining"] == 0.3


@pytest.mark.asyncio
async def test_restarted_fake_order_only_fills_its_leaves():
    data = scenario()
    order = data["account"]["open_orders"][0]
    order.update(filled=0.2, remaining=0.1)
    client = FakeCCXTClient(data, quote="USDT")
    assert client.advance_time()
    assert [f["amount"] for f in client.fills] == [0.1]
    order.update(remaining=0.3)
    with pytest.raises(ValueError, match="order progress"):
        FakeCCXTClient(data, quote="USDT")


@pytest.mark.parametrize(
    "change", [{"canceledSize": "2"}, {"cancelExist": True}, {"cancelSize": "bad"}]
)
def test_kucoin_canceled_lots_are_not_executions(change):
    row = parse_order("kucoin", dict(NATIVE["kucoin"], **change))
    row.update(status="open", position_side="short")
    assert working_partial(row, "kucoin", reduce_only=True) is None


def test_retired_inflated_grid_does_not_get_continuation():
    row = working_order(clientOrderId="0x0006" + "b" * 28, position_side="long", reduceOnly=False)
    assert working_partial(row, "bybit") is None


@pytest.mark.asyncio
async def test_order_id_survives_sparse_repeat_and_cache_restart(tmp_path):
    from fill_events_manager import FillEventsManager

    class Fetcher:
        record = execution(order_id=OID, side="sell", qty=-3)

        async def fetch(self, start, end, details, on_batch=None):
            return [dict(self.record)]

    fetcher = Fetcher()

    def manager():
        return FillEventsManager(
            exchange="example", user="test", fetcher=fetcher, cache_path=tmp_path
        )

    live = manager()
    await live.refresh()
    assert live.get_events()[0].order_id == OID
    del fetcher.record["order_id"]
    await live.refresh()
    restored = manager()
    await restored.ensure_loaded()
    assert restored.get_events()[0].order_id == OID
    fetcher.record["order_id"] = "conflicting"
    await restored.refresh()
    assert fill_order_id(restored.get_events()[0]) is None
    restarted = manager()
    await restarted.ensure_loaded()
    assert fill_order_id(restarted.get_events()[0]) is None


def test_bitget_uta_and_okx_executions_are_attributed_before_coalescing():
    from fill_events_manager import BitgetFetcher, OkxFetcher

    uta = BitgetFetcher._normalize_fill_uta(
        SimpleNamespace(_resolve_symbol=lambda _: SYMBOL),
        dict(
            execId="trade",
            orderId=OID,
            createdTime="1700000000000",
            symbol="BTCUSDT",
            side="buy",
            posSide="short",
            execQty="1",
            execPrice="99",
            execPnl="0",
            clientOid=CLIENT,
        ),
    )
    assert uta["order_id"] == FillEvent.from_dict(uta).order_id == OID

    def normalize(trade_id, order_id):
        return OkxFetcher._normalize_fill(
            SimpleNamespace(api=SimpleNamespace(markets={SYMBOL: MARKET})),
            dict(
                tradeId=trade_id,
                ordId=order_id,
                ts="1700000000000",
                instId="BTC-USDT-SWAP",
                side="buy",
                posSide="short",
                fillSz="1",
                fillPx="99",
                fillPnl="0",
                clOrdId=CLIENT,
            ),
        )

    rows = [normalize("1", OID), normalize("2", OID), normalize("3", "different")]
    assert [row["order_id"] for row in rows] == [OID, OID, "different"]
    assert [FillEvent.from_dict(row).order_id for row in _coalesce_events(rows)] == [
        OID,
        "different",
    ]


def test_terminal_weex_native_state_overrides_unified_open():
    row = parse_order("weex", dict(NATIVE["weex"], status="CANCELED"))
    row.update(status="open", position_side="short")
    assert working_partial(row, "weex", reduce_only=True) is None


@pytest.mark.asyncio
async def test_scripted_fragments_conserve_position_and_cannot_reduce_past_flat():
    data = scenario(
        dict(type="fill_order", id=OID, qty=0.1),
        dict(type="fill_order", id=OID, qty=0.2),
    )
    data["account"]["open_orders"][0].update(amount=0.5, remaining=0.5)
    client = FakeCCXTClient(data, quote="USDT")
    assert client.advance_time()
    assert (await client.fetch_positions())[0]["contracts"] == 0.3
    close = dict(
        client.open_orders[OID], side="sell", amount=0.5, remaining=0.5, filled=0.0, reduceOnly=True
    )
    with pytest.raises(ValueError, match="exceeds held"):
        client._fill_order(close, fill_price=99, liquidity="maker", execution_qty=0.4)
    assert close["filled"] == 0
    client._fill_order(close, fill_price=99, liquidity="maker")
    assert client.fills[-1]["amount"] == 0.3
    assert close["status"] == "canceled"
    assert client.positions[SYMBOL, "long"]["size"] == 0
