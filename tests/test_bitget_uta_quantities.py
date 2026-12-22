"""Offline UTA order evidence through CCXT and live confirmation."""

from fractions import Fraction
from types import SimpleNamespace

import ccxt.pro as ccxt
import pytest

from exchanges.bitget import BitgetBot
from live import executor, realized_close_admission, reconciler
from test_entry_confirmation import (
    ENTRY,
    NOW,
    RETRY,
    SYMBOL,
    bot,
    cancel,
    confirmation,
    create,
    fill,
    refresh,
)


@pytest.fixture
def adapter():
    venue = BitgetBot.__new__(BitgetBot)
    venue.is_uta = venue.hedge_mode = True
    venue._record_live_margin_mode_from_payload = lambda _: None
    return venue


def parse_order(*, stream=False, **fields):
    market = dict(
        id="BTCUSDT",
        symbol=SYMBOL,
        type="swap",
        swap=True,
        spot=False,
        contract=True,
        linear=True,
        contractSize=1,
        base="BTC",
        quote="USDT",
        settle="USDT",
    )
    client = ccxt.bitget()
    client.markets = {SYMBOL: market}
    client.markets_by_id = {market["id"]: [market]}
    raw = dict(
        category="USDT-FUTURES",
        symbol=market["id"],
        orderId="venue",
        clientOid="first",
        side="buy",
        posSide="long",
        orderType="limit",
        orderStatus="live",
        price="100",
        qty="1",
        amount="0",
        cumExecQty="0",
        createdTime=str(NOW),
    )
    raw.update(fields)
    parse = client.parse_ws_order if stream else client.parse_order
    return parse(raw, market)


@pytest.mark.asyncio
@pytest.mark.parametrize("execution", ["none", "partial", "racing"])
async def test_uta_sparse_cancel_waits_for_covered_fills_and_position(bot, adapter, execution):
    await create(bot, ENTRY)
    partial = execution == "partial"
    parsed = (
        parse_order(cumExecQty="0.25", orderStatus="partially_filled") if partial else parse_order()
    )
    raw = parsed["info"].copy()
    (row,) = adapter._normalize_open_orders([parsed])
    assert row["info"] == raw
    assert row["amount"] == 1 and row["remaining"] == (0.75 if partial else 1)
    refresh(bot, row)
    await cancel(bot, row)  # ID-only acknowledgment
    refresh(bot, fills=False)
    assert confirmation.blocked(bot, RETRY)
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 1, NOW + 2)
    if execution != "racing":
        confirmation.observe_fills(bot, [])
        refresh(bot)
    if execution != "none":
        assert confirmation.blocked(bot, RETRY)
        confirmation.observe_fills(bot, [fill(0.25, 2.25)])
        refresh(bot)
        assert confirmation.blocked(bot, RETRY)
        bot.positions[SYMBOL]["long"]["size"] = 2.25
        refresh(bot)
    assert not confirmation.blocked(bot, RETRY)
    assert bot.events[-1].data["outcome"] == "confirmed"


@pytest.mark.parametrize(
    "changes", [{"qty": "2"}, {"qty": None}, {"cumExecQty": "0.1"}, {"category": None}]
)
async def test_uta_ambiguous_resting_order_cannot_clear_sparse_cancel(bot, adapter, changes):
    await create(bot, ENTRY)
    parsed = parse_order()
    parsed["info"].update(changes)
    (row,) = adapter._normalize_open_orders([parsed])
    refresh(bot, row)
    await cancel(bot, row)
    bot.clock = 5
    bot._hsl_fill_capture_interval = (NOW + 1, NOW + 2)
    confirmation.observe_fills(bot, [])
    refresh(bot)
    assert confirmation.blocked(bot, RETRY)


@pytest.mark.parametrize(
    "changes",
    [{}, {"qty": "2"}, {"qty": "bad"}, {"qty": "0"}, {"cumExecQty": "0.2"}, {"leavesQty": "0.5"}],
)
def test_uta_cancel_stream_keeps_raw_evidence(bot, adapter, changes):
    parsed = parse_order(
        stream=True, category="usdt-futures", amount="100", orderStatus="cancelled"
    )
    parsed["info"].update(changes)
    raw = parsed["info"].copy()
    update = adapter._normalize_order_update(parsed)
    assert update["info"] == raw
    bot.recent_order_cancellations = [
        dict(ENTRY, id="venue", execution_timestamp=executor._utc_ms())
    ]
    assert bot._ws_order_update_is_self_echo([update]) is (not changes)
    assert reconciler.order_zero_fill(update) is (not changes)


@pytest.mark.parametrize(
    "uta,category", [(False, "USDT-FUTURES"), (True, "SPOT"), (True, "MARGIN")]
)
def test_only_uta_futures_use_native_qty(adapter, uta, category):
    parsed = parse_order()
    parsed["info"]["category"] = category
    assert reconciler.order_zero_fill(parsed) is False  # No venue attribution.
    adapter.is_uta = uta
    (row,) = adapter._normalize_open_orders([parsed])
    assert reconciler.order_zero_fill(row) is False


@pytest.mark.parametrize("executed", ["0", "0.25"])
def test_uta_terminal_close_lookup_checks_native_size(adapter, executed):
    attempt = SimpleNamespace(
        symbol=SYMBOL, pside="long", qty=1, client_id="first", exchange_id="venue"
    )
    lookup = parse_order(side="sell", orderStatus="cancelled", cumExecQty=executed)
    terminal = realized_close_admission._terminal_quantity
    assert terminal(adapter, attempt, lookup) == Fraction(executed)
    lookup["info"]["qty"] = "2"
    assert terminal(adapter, attempt, lookup) is None
