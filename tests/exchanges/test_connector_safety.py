from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from ccxt.base.errors import MarginModeAlreadySet

from exchanges.binance import BinanceBot
from exchanges.bitget import BitgetBot
from exchanges.ccxt_bot import CCXTBot
from exchanges.gateio import GateIOBot
from exchanges.hyperliquid import HyperliquidBot
from exchanges.kucoin import KucoinBot
from exchanges.okx import OKXBot
from live.state_refresh import AuthoritativeSurfaceUnavailable


SYMBOL = "BTC/USDT:USDT"


@pytest.mark.asyncio
async def test_okx_rest_hedge_close_uses_exchange_mode_with_strategy_hedging_disabled():
    bot = OKXBot.__new__(OKXBot)
    bot._config_hedge_mode = False
    bot.hedge_mode = True
    bot.cca = SimpleNamespace(
        fetch_open_orders=AsyncMock(return_value=[{
            "id": "1", "symbol": SYMBOL, "side": "sell", "amount": 1, "timestamp": 1,
            "info": {"posSide": "long", "reduceOnly": False},
        }])
    )
    _, (order,) = await bot.capture_open_orders_snapshot()
    assert order["position_side"] == "long"
    assert bot._canonical_open_order_reduce_only(order) is True
    assert bot._durable_order_position_side({"info": order["info"]}) == "long"


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", ["fetch_positions", "capture_positions_snapshot"])
@pytest.mark.parametrize(
    ("invalid", "reason"),
    [
        ({"side": None}, "invalid_position_side"),
        ({"side": "buy"}, "invalid_position_side"),
        ({"entryPrice": 0}, "invalid_entry_price"),
        ({"entryPrice": None}, "invalid_entry_price"),
        ({"contracts": float("nan")}, "invalid_contracts"),
    ],
)
async def test_bitget_rejects_entire_invalid_position_snapshot(capture, invalid, reason):
    bot = BitgetBot.__new__(BitgetBot)
    bot.exchange = "bitget"
    bot._live_margin_modes = {}
    valid = dict(symbol=SYMBOL, side="long", contracts=1, entryPrice=10, marginMode="cross")
    bot.cca = SimpleNamespace(fetch_positions=AsyncMock(return_value=[valid, valid | invalid]))
    with pytest.raises(AuthoritativeSurfaceUnavailable, match=reason):
        await getattr(bot, capture)()
    assert bot._live_margin_modes == {}


@pytest.mark.asyncio
async def test_bitget_captures_held_and_flat_positions_from_same_response():
    bot = BitgetBot.__new__(BitgetBot)
    bot.exchange = "bitget"
    bot._live_margin_modes = {}
    raw = [
        dict(
            symbol=SYMBOL, side="short", contracts="1.5", entryPrice="12",
            marginMode="cross", hedged=True,
        ),
        {"contracts": 0},
    ]
    bot.cca = SimpleNamespace(fetch_positions=AsyncMock(return_value=raw))
    fetched, normalized = await bot.capture_positions_snapshot()
    assert fetched == raw
    assert normalized == [
        raw[0] | dict(position_side="short", size=1.5, price=12.0, margin_mode="cross")
    ]
    bot._validate_protective_position_snapshot(normalized)
    assert bot._live_margin_modes == {SYMBOL: "cross"}


@pytest.mark.parametrize(
    ("is_uta", "row", "expected"),
    [
        (False, {"assetMode": "single", "accountEquity": "101", "unrealizedPL": "6"}, 95),
        (False, {"accountEquity": "101", "unrealizedPL": "-6"}, 107),
        (False, {"assetMode": "union", "unionTotalMargin": "111", "unrealizedPL": "6"}, 105),
        (True, {"usdtEquity": "101", "usdtUnrealisedPnl": "6"}, 95),
        (True, {"accountEquity": "101", "unrealisedPnl": "6"}, 95),
        (False, {"accountEquity": "0", "unrealizedPL": "0"}, 0),
    ],
)
def test_bitget_wallet_balance(is_uta, row, expected):
    bot = BitgetBot.__new__(BitgetBot)
    bot.is_uta = is_uta
    bot.quote = "USDT"
    payload = {"data": row} if is_uta else {
        "info": [{"marginCoin": "USDC"}, {"marginCoin": "USDT", "available": "30", **row}]
    }
    assert bot._get_balance(payload) == expected


@pytest.mark.parametrize(
    ("is_uta", "row"),
    [
        (False, {"available": "30", "unrealizedPL": "0"}),
        (False, {"assetMode": "union", "accountEquity": "100", "unrealizedPL": "0"}),
        (False, {"accountEquity": "100", "unrealizedPL": "NaN"}),
        (False, {"accountEquity": "1e308", "unrealizedPL": "-1e308"}),
        (True, {"usdtEquity": "100", "unrealisedPnl": "0"}),
        (True, {"usdtEquity": "Inf", "usdtUnrealisedPnl": "0"}),
    ],
)
def test_bitget_rejects_unproven_wallet_balance(is_uta, row):
    bot = BitgetBot.__new__(BitgetBot)
    bot.is_uta = is_uta
    bot.quote = "USDT"
    payload = {"data": row} if is_uta else {"info": [{"marginCoin": "USDT", **row}]}
    with pytest.raises(AuthoritativeSurfaceUnavailable, match="balance unavailable"):
        bot._get_balance(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("hip3", [False, True], ids=["unified-core", "hip3"])
@pytest.mark.parametrize(
    ("invalid", "reason"),
    [
        ({"contracts": None}, "invalid_contracts"),
        ({"contracts": -1}, "invalid_contracts"),
        ({"contracts": float("inf")}, "invalid_contracts"),
        ({"entryPrice": None}, "invalid_entry_price"),
        ({"entryPrice": 0}, "invalid_entry_price"),
        ({"side": None}, "invalid_position_side"),
        ({"side": "buy"}, "invalid_position_side"),
        ({}, "duplicate_hyperliquid_position"),
    ],
)
async def test_hyperliquid_rejects_invalid_position_cohort(hip3, invalid, reason):
    bot = HyperliquidBot.__new__(HyperliquidBot)
    symbol = "XYZ-SP500/USDC:USDC" if hip3 else "BTC/USDC:USDC"
    bot.quote = "USDC"
    bot._hl_select_dex_names_for_state = Mock(return_value=(["xyz"] if hip3 else [], False))
    bot._hl_mark_dex_scope_consumed = Mock()
    bot._hl_last_dex_scope_summary = Mock(return_value="")
    bot._get_hl_dex_for_symbol = Mock(return_value="xyz" if hip3 else None)
    bot._record_hl_live_margin_mode = Mock()
    valid = dict(symbol=symbol, side="short", contracts=1, entryPrice=12, unrealizedPnl=2)
    bot.cca = SimpleNamespace(
        fetch_balance=AsyncMock(return_value={
            "total": {"USDC": "10"},
            "info": {"balances": [{"coin": "USDC", "total": "10"}]},
        }),
        fetch_positions=AsyncMock(side_effect=lambda **kwargs: (
            [valid, valid | invalid] if bool(kwargs.get("params")) == hip3 else []
        )),
    )
    with pytest.raises(AuthoritativeSurfaceUnavailable, match=reason):
        await bot._fetch_positions_and_balance()
    bot._record_hl_live_margin_mode.assert_not_called()


@pytest.mark.parametrize("contracts", [0, "0", -0.0])
def test_hyperliquid_skips_explicit_flat_position(contracts):
    bot = HyperliquidBot.__new__(HyperliquidBot)
    assert bot._normalize_ccxt_position({"contracts": contracts}) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("hip3", [False, True], ids=["unified-core", "hip3"])
@pytest.mark.parametrize("flat_upnl", ["5", "NaN", None], ids=["finite", "nan", "missing"])
async def test_hyperliquid_unified_balance_accounts_for_flat_row(hip3, flat_upnl):
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.quote = "USDC"
    bot._hl_unified_enabled = True
    bot._hl_select_dex_names_for_state = Mock(return_value=(["xyz"] if hip3 else [], hip3))
    bot._hl_mark_dex_scope_consumed = Mock()
    bot._hl_last_dex_scope_summary = Mock(return_value="")
    bot._record_hl_live_margin_mode = Mock()
    core_symbol = "BTC/USDC:USDC"
    dex_symbol = "XYZ-SP500/USDC:USDC"
    bot._get_hl_dex_for_symbol = lambda symbol: "xyz" if symbol == dex_symbol else None
    held = dict(symbol=core_symbol, side="long", contracts=1, entryPrice=12, unrealizedPnl=2)
    flat = dict(symbol=dex_symbol if hip3 else core_symbol, contracts=0)
    if flat_upnl is not None:
        flat["unrealizedPnl"] = flat_upnl
    bot.cca = SimpleNamespace(
        fetch_balance=AsyncMock(return_value={
            "total": {"USDC": "100"},
            "info": {"balances": [{"coin": "USDC", "total": "100"}]},
        }),
        fetch_positions=AsyncMock(
            side_effect=lambda **kwargs: (
                [flat] if kwargs.get("params") else [held] if hip3 else [held, flat]
            )
        ),
    )

    if flat_upnl in {"NaN", None}:
        with pytest.raises(AuthoritativeSurfaceUnavailable, match="invalid_unrealized_pnl"):
            await bot._fetch_positions_and_balance()
        bot._hl_mark_dex_scope_consumed.assert_not_called()
        bot._record_hl_live_margin_mode.assert_not_called()
    else:
        _, positions, balance = await bot._fetch_positions_and_balance()
        assert [(p["symbol"], p["size"]) for p in positions] == [(core_symbol, 1)]
        assert balance == 93
        bot._hl_mark_dex_scope_consumed.assert_called_once_with("positions", full_sweep=hip3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bot_class", "operation", "message"),
    [
        (BinanceBot, "set_leverage", "leverage rejected"),
        (BinanceBot, "set_margin_mode", "margin rejected"),
        (BitgetBot, "set_leverage", "leverage rejected"),
        (BitgetBot, "set_margin_mode", "margin rejected"),
        (KucoinBot, "set_leverage", "leverage rejected"),
        (KucoinBot, "set_margin_mode", "margin rejected"),
        (OKXBot, "set_margin_mode", '{"code":"51039"}'),
        (OKXBot, "set_margin_mode", "margin rejected"),
    ],
)
async def test_failed_exchange_setup_stays_unconfigured(bot_class, operation, message):
    bot = bot_class.__new__(bot_class)
    if bot_class is OKXBot:
        bot.okx_pm_account = False
    bot._get_margin_mode_for_symbol = Mock(return_value="cross")
    bot._calc_leverage_for_symbol = Mock(return_value=5)
    bot._activate_exchange_symbol_unavailable_cooldown = Mock(return_value=False)
    bot._emit_exchange_config_outcome_event = Mock()
    bot.cca = SimpleNamespace(
        set_margin_mode=AsyncMock(return_value={}),
        set_leverage=AsyncMock(return_value={}),
    )
    getattr(bot.cca, operation).side_effect = RuntimeError(message)
    assert await bot.update_exchange_configs([SYMBOL]) == set()
    assert bot.already_updated_exchange_config_symbols == set()
    assert bot._last_exchange_config_failed_attempt_symbols == {SYMBOL}
    assert bot._order_requires_exchange_config_before_create({"reduce_only": False})
    assert not bot._order_requires_exchange_config_before_create({"reduce_only": True})
    getattr(bot.cca, operation).assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("bot_class", [BinanceBot, BitgetBot, KucoinBot])
async def test_confirmed_margin_noop_still_sets_leverage(bot_class):
    bot = bot_class.__new__(bot_class)
    bot._get_margin_mode_for_symbol = Mock(return_value="cross")
    bot._calc_leverage_for_symbol = Mock(return_value=5)
    bot._exchange_config_success_pause_seconds = Mock(return_value=0)
    bot.cca = SimpleNamespace(
        set_margin_mode=AsyncMock(side_effect=MarginModeAlreadySet("already set")),
        set_leverage=AsyncMock(return_value={}),
    )
    assert await bot.update_exchange_configs([SYMBOL]) == {SYMBOL}
    bot.cca.set_leverage.assert_awaited_once()


@pytest.mark.asyncio
async def test_binance_book_ticker_uses_midpoint_and_ignores_invalid_quote():
    bot = BinanceBot.__new__(BinanceBot)
    bot.markets_dict = {SYMBOL: {}, "ETH/USDT:USDT": {}}
    bot.get_symbol_id_inv = lambda raw: f"{raw.removesuffix('USDT')}/USDT:USDT"
    bot.cca = SimpleNamespace(fapipublic_get_ticker_bookticker=AsyncMock(return_value=[
        {"symbol": "BTCUSDT", "bidPrice": "10", "askPrice": "14"},
        {"symbol": "ETHUSDT", "bidPrice": "NaN", "askPrice": "20"},
    ]))
    assert await bot.fetch_tickers() == {SYMBOL: {"bid": 10, "ask": 14, "last": 12}}


@pytest.mark.parametrize("bot_class", [BinanceBot, GateIOBot])
def test_binance_and_gate_preserve_attribution_on_rest_and_ws_clients(bot_class, monkeypatch):
    bot = bot_class.__new__(bot_class)
    bot.exchange_ccxt_id = "gateio" if bot_class is GateIOBot else "binance"
    bot.endpoint_override = None
    bot.broker_code = "futures-test-broker"
    bot.cca = SimpleNamespace(headers={}, options={"broker": {}})
    bot.ccp = SimpleNamespace(headers={}, options={"broker": {}})
    monkeypatch.setattr(CCXTBot, "create_ccxt_sessions", lambda self: None)
    monkeypatch.setattr("exchanges.binance.load_broker_code", lambda exchange: "spot-test-broker")
    monkeypatch.setattr("exchanges.gateio.resolve_custom_endpoint_override_with_aliases", lambda *_: None)

    bot.create_ccxt_sessions()

    for client in (bot.cca, bot.ccp):
        if bot_class is GateIOBot:
            assert client.headers["X-Gate-Channel-Id"] == bot.broker_code
        else:
            assert client.options["broker"] == {
                market: f"x-{bot.broker_code}" for market in ("future", "delivery", "swap", "option")
            } | {"spot": "x-spot-test-broker", "margin": "x-spot-test-broker"}


@pytest.mark.asyncio
@pytest.mark.parametrize("last_page_is_full", [False, True])
async def test_kucoin_open_order_snapshot_pages_past_create_cap(last_page_is_full):
    bot = KucoinBot.__new__(KucoinBot)
    bot.MAX_OPEN_ORDER_PAGES = 3
    sizes = (100, 100, 100 if last_page_is_full else 1)
    pages = [
        [{"id": str(page * 100 + index + 1)} for index in range(size)]
        for page, size in enumerate(sizes)
    ]
    bot.cca = SimpleNamespace(fetch_open_orders=AsyncMock(side_effect=pages))
    if last_page_is_full:
        with pytest.raises(AuthoritativeSurfaceUnavailable, match="pagination_limit_exceeded"):
            await bot._do_fetch_open_orders()
    else:
        assert len(await bot._do_fetch_open_orders()) == 201
    assert [
        call.kwargs["params"]["currentPage"]
        for call in bot.cca.fetch_open_orders.await_args_list
    ] == [1, 2, 3]


@pytest.mark.parametrize("value", [None, "NaN", "inf", True, "not-a-balance"])
def test_kucoin_requires_finite_margin_balance(value):
    bot = KucoinBot.__new__(KucoinBot)
    data = {"marginBalance": value} if value is not None else {}
    with pytest.raises(AuthoritativeSurfaceUnavailable, match="invalid_kucoin_margin_balance"):
        bot._get_balance({"info": {"data": data}})
    assert bot._get_balance({"info": {"data": {"marginBalance": "0"}}}) == 0


@pytest.mark.asyncio
async def test_hyperliquid_minimum_cost_reject_reaches_batch_failure_handler(
    monkeypatch, caplog
):
    import logging as stdlib_logging
    from live.event_bus import (
        ConsoleSummarySink,
        EventTypes,
        ListEventSink,
        LiveEventPipeline,
        ReasonCodes,
    )

    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.exchange = "hyperliquid"
    bot.user = "hl_01"
    bot.bot_id = "bot_1"
    bot.live_event_console_enabled = True
    sink = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
        console_sink=ConsoleSummarySink(stdlib_logging.getLogger("test.hl.min_cost")),
    )
    bot.markets_dict = {SYMBOL: {"info": {"baseId": 7}}}
    bot.min_costs = {SYMBOL: 10.0}
    error = RuntimeError(
        'hyperliquid {"response":{"data":{"statuses":'
        '[{"error":"Order must have minimum value of $10. asset=7 token=supersecret"}]}}}'
    )
    monkeypatch.setattr(CCXTBot, "execute_order", AsyncMock(side_effect=error))
    bot._handle_order_write_failures = AsyncMock()
    order = {"symbol": SYMBOL}
    try:
        with caplog.at_level("INFO"):
            assert await bot.execute_orders([order]) == [error]
        assert bot.min_costs[SYMBOL] == 11.0
        bot._handle_order_write_failures.assert_awaited_once_with(
            [("create", order, error)]
        )
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(sink.events) == 1
        event = sink.events[0]
        assert event.event_type == EventTypes.EXECUTION_MIN_COST_ATTRIBUTION
        assert event.status == "succeeded"
        assert event.level == "info"
        assert event.reason_code == ReasonCodes.EXCHANGE_MIN_COST_ADJUSTED
        assert event.symbol == SYMBOL
        assert event.data["old_min_cost"] == pytest.approx(10.0)
        assert event.data["new_min_cost"] == pytest.approx(11.0)
        assert event.data["attribution"] == "explicit_asset_tag"
        assert event.data["reported_asset_id"] == 7
        assert "supersecret" not in repr(event)
        assert "supersecret" not in caplog.text
        projected_lines = [
            r for r in caplog.records if "increased exchange minimum cost" in r.getMessage()
        ]
        assert len(projected_lines) == 1
    finally:
        assert bot._live_event_pipeline.close(timeout=2.0) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("statuses_json", "order_symbol", "expected_reason"),
    [
        # Malformed asset=1.5 must not prefix-match ETH (asset=1) or fall back to BTC
        (
            '[{"error":"Order must have minimum value of $10. asset=1.5"}]',
            SYMBOL,
            "min_cost_malformed_asset_tag",
        ),
        # Partially malformed multi-tag payload must reject even when first tag matches
        (
            '[{"error":"Order must have minimum value of $10. asset=0 asset=bad"}]',
            SYMBOL,
            "min_cost_malformed_asset_tag",
        ),
        # Conflicting multi-tag payload must reject even when first tag matches submitted order
        (
            '[{"error":"Order must have minimum value of $10. asset=0 asset=1"}]',
            SYMBOL,
            "min_cost_conflicting_asset_tags",
        ),
        # Word-boundary asset=1 glued to sentence period must not be misparsed as untagged
        (
            '[{"error":"Order must have minimum value of $10.asset=1"}]',
            SYMBOL,
            "min_cost_asset_id_mismatch",
        ),
        # Conflicting explicit asset=1 (ETH) on a submitted BTC (baseId=0) order
        (
            '[{"error":"Order must have minimum value of $10. asset=1"}]',
            SYMBOL,
            "min_cost_asset_id_mismatch",
        ),
        # Unknown explicit asset=999999 must not fall back to the submitted BTC symbol
        (
            '[{"error":"Order must have minimum value of $10. asset=999999"}]',
            SYMBOL,
            "min_cost_asset_id_mismatch",
        ),
        # Multi-status untagged rejection list is ambiguous and must not adjust repeatedly
        (
            '[{"error":"Order must have minimum value of $10."},{"error":"Order must have minimum value of $10."}]',
            SYMBOL,
            "min_cost_ambiguous_untagged_multi_status",
        ),
        # Untagged rejection for an unmapped order symbol must warn without mutating min_costs
        (
            '[{"error":"Order must have minimum value of $10."}]',
            "UNKNOWN/USDT:USDT",
            "min_cost_unattributed_untagged",
        ),
    ],
)
async def test_hyperliquid_minimum_cost_reject_ignores_malformed_conflicting_unknown_or_ambiguous_statuses(
    monkeypatch, caplog, statuses_json, order_symbol, expected_reason
):
    from live.event_bus import EventTypes, ListEventSink, LiveEventPipeline

    other_symbol = "ETH/USDT:USDT"
    bot = HyperliquidBot.__new__(HyperliquidBot)
    bot.exchange = "hyperliquid"
    bot.user = "hl_01"
    bot.bot_id = "bot_1"
    sink = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink],
        monitor_sinks=[],
    )
    bot.markets_dict = {
        SYMBOL: {"info": {"baseId": "0"}},
        other_symbol: {"info": {"baseId": 1}},
    }
    bot.min_costs = {SYMBOL: 10.0, other_symbol: 10.0}
    error = RuntimeError(
        f'hyperliquid {{"response":{{"data":{{"statuses":{statuses_json}}}}}}}'
    )
    monkeypatch.setattr(CCXTBot, "execute_order", AsyncMock(side_effect=error))
    bot._handle_order_write_failures = AsyncMock()
    order = {"symbol": order_symbol}

    try:
        with caplog.at_level("WARNING"):
            assert await bot.execute_orders([order]) == [error]
        assert bot.min_costs == {SYMBOL: 10.0, other_symbol: 10.0}
        bot._handle_order_write_failures.assert_awaited_once_with(
            [("create", order, error)]
        )
        assert bot._live_event_pipeline.flush(timeout=2.0) is True
        assert len(sink.events) == 1
        event = sink.events[0]
        assert event.event_type == EventTypes.EXECUTION_MIN_COST_ATTRIBUTION
        assert event.status == "skipped"
        assert event.level == "warning"
        assert event.reason_code == expected_reason
        assert event.data["disposition"] == "ignored"
        assert f"reason={expected_reason}" in caplog.text
    finally:
        assert bot._live_event_pipeline.close(timeout=2.0) is True
