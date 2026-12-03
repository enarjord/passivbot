"""Bounded live trailing reconstruction through the snapshot and native strategy paths."""

import logging

import pytest

from candlestick_manager import CandleResolutionResult
from live.market_snapshot import MarketSnapshot
from live.position_fill_sync import PositionFillSync
from passivbot import _orchestrator_trailing_input
from test_orchestrator_json_api import adaptive_strategy_params, compute, make_input, make_symbol
from test_unstucking_safeguards import (
    _DummyFillEvent,
    _DummyPnlsManager,
    _dummy_config,
    _make_candles,
    _make_dummy_bot,
    _set_basic_state,
)

NOW = 30_000_000


def setup_bot(*, events, position_ts=None):
    bot = _make_dummy_bot(_dummy_config())
    symbol = _set_basic_state(bot)
    clock = [0.0]
    bot._position_fill_sync = PositionFillSync(lambda: clock[0])
    bot.get_exchange_time = lambda: NOW + int(clock[0] * 1000)
    bot.is_trailing = lambda sym, pside: pside == "long"
    bot._pnls_manager = _DummyPnlsManager(
        [
            _DummyFillEvent(symbol, "long", timestamp, str(timestamp), psize=size, pprice=price)
            for timestamp, size, price in events
        ]
    )
    position = dict(symbol=symbol, position_side="long", size=1.0, price=100.0)
    if position_ts:
        position["lastUpdateTimestamp"] = position_ts
    bot._apply_positions_snapshot([position])
    return bot, symbol, clock


async def derive(bot, symbol, *, rows=(), mark=100.0):
    ts = bot.get_exchange_time()
    quotes = {symbol: MarketSnapshot(symbol, mark, mark, mark, ts, "ticker")} if mark else {}
    candles = {
        symbol: CandleResolutionResult(
            candles=_make_candles(rows),
            source_counts={"1m": len(rows)},
            failures={},
        )
    }
    await bot.update_trailing_data(
        allow_remote_fetch=False, prepared_candles=candles, quotes=quotes
    )
    return _orchestrator_trailing_input(bot, symbol, "long")


def orders(bundle, mark):
    import passivbot_rust as native

    assert not getattr(native, "__is_stub__", False)
    strategy = adaptive_strategy_params(
        entry={"retracement_base": 0.01}, close={"retracement_base": 0.01}
    )
    symbol = make_symbol(
        0, bid=mark, ask=mark, long_pos_size=1.0, long_pos_price=100.0, long_strategy=strategy
    )
    symbol["long"].update(trailing=bundle, trailing_available=True)
    return compute(native, make_input(balance=1000.0, symbols=[symbol]))["orders"]


@pytest.mark.asyncio
async def test_six_hour_basis_discrepancy_confirms_and_restarts(caplog):
    caplog.set_level(logging.INFO)
    anchor = NOW - 6 * 3_600_000
    rows = [
        (NOW - 120_000, 110.0, 112.0, 107.0, 110.0, 1.0),
        (NOW - 60_000, 110.0, 111.0, 107.0, 110.0, 1.0),
    ]
    decisions = []
    for _ in range(2):
        bot, symbol, _ = setup_bot(events=[(anchor, 1.0, 130.0)])
        assert not (await derive(bot, symbol))[1]
        bot._trailing_fill_fetch_generation = 1
        bundle, available = await derive(bot, symbol, rows=rows, mark=110.0)
        assert available and bot._trailing_anchors[symbol, "long"].timestamp == anchor
        assert bot.positions[symbol]["long"]["price"] == 100.0
        decisions.append(orders(bundle, 110.0))
    assert any(order["order_type"] == "close_trailing_long" for order in decisions[0])
    assert decisions[0] == decisions[1]
    assert caplog.text.count("[trailing] fill_pprice_discrepancy") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events,position_ts,generation,source,reason",
    [
        ([], None, 1, "first_observed", "missing_fill_anchor"),
        ([(NOW + 5, 2.0, 100.0)], NOW + 1, 1, "fill", "fill_size_mismatch"),
        ([(NOW - 1, 1.0, 100.0)], NOW + 5, 0, "position", "post_snapshot_fill_refresh_pending"),
    ],
)
async def test_deadline_and_late_matching_fill(
    events, position_ts, generation, source, reason, caplog
):
    bot, symbol, clock = setup_bot(events=events, position_ts=position_ts)
    recorded = []
    bot._monitor_record_event = lambda kind, tags, data, **kw: recorded.append((kind, data, kw))
    bot._trailing_fill_fetch_generation = generation
    clock[0] = 14.999
    bot._apply_positions_snapshot(bot.fetched_positions)
    assert not (await derive(bot, symbol))[1]
    clock[0] = 15.0
    bundle, available = await derive(bot, symbol)
    assert available and set(bundle.values()) == {100.0}
    detail = bot._trailing_fill_confirmation_diagnostics[symbol, "long"]
    assert detail["anchor_ts"] == max(NOW, position_ts or 0, *(row[0] for row in events))
    assert (detail["reason"], detail["anchor_source"], detail["wait_s"]) == (reason, source, 15.0)
    assert "[trailing] degraded_anchor_fallback" in caplog.text
    assert any(
        kind == "trailing.status"
        and data == {"kind": "degraded_anchor_fallback", **detail}
        and kw["symbol"] == symbol
        and kw["pside"] == "long"
        for kind, data, kw in recorded
    )
    assert not any(order["order_type"] == "close_trailing_long" for order in orders(bundle, 100.0))
    # A matching fill older than the conservative window cannot expand it.
    for offset in (-1, 1):
        timestamp = detail["anchor_ts"] + offset
        bot._pnls_manager._events.append(
            _DummyFillEvent(symbol, "long", timestamp, str(timestamp), psize=1.0, pprice=140.0)
        )
        bot._trailing_fill_fetch_generation += 1
        assert (await derive(bot, symbol))[1]
        assert bot._trailing_anchors[symbol, "long"].timestamp == detail["anchor_ts"] + max(
            0, offset
        )
    assert not bot._trailing_fill_confirmation_diagnostics


@pytest.mark.asyncio
async def test_fresh_minute_needs_only_a_current_quote():
    bot, symbol, _ = setup_bot(events=[(NOW - 1, 1.0, 100.0)])
    bot._trailing_fill_fetch_generation = 1
    assert not (await derive(bot, symbol, mark=None))[1]
    bundle, available = await derive(bot, symbol, mark=105.0)
    assert available and set(bundle.values()) == {105.0}
    assert not any(order["order_type"] == "close_trailing_long" for order in orders(bundle, 105.0))


@pytest.mark.asyncio
async def test_internal_gap_uses_available_rows_and_mark(caplog):
    bot, symbol, _ = setup_bot(events=[(NOW - 240_000, 1.0, 100.0)])
    bot._trailing_fill_fetch_generation = 1
    rows = [
        (NOW - 180_000, 100.0, 110.0, 99.0, 105.0, 1.0),
        (NOW - 60_000, 105.0, 109.0, 97.0, 100.0, 1.0),
    ]
    bundle, available = await derive(bot, symbol, rows=rows, mark=111.0)
    assert available
    assert bundle == dict(
        max_since_open=111.0, min_since_max=111.0, min_since_open=97.0, max_since_min=111.0
    )
    assert "[trailing] degraded_candle_extrema" in caplog.text


@pytest.mark.asyncio
async def test_position_change_requires_refresh_started_after_snapshot():
    bot, symbol, clock = setup_bot(events=[(NOW - 60_000, 1.0, 100.0)])
    bot._trailing_fill_fetch_generation = 1
    assert (await derive(bot, symbol))[1]
    bot._trailing_fill_refresh_started_generation = 2
    # The latest fill may already be cached when the position change is observed.
    bot._pnls_manager._events.append(
        _DummyFillEvent(symbol, "long", NOW, "add", psize=1.5, pprice=95.0)
    )
    bot._apply_positions_snapshot(
        [dict(symbol=symbol, position_side="long", size=1.5, price=102.0)]
    )
    bot._trailing_fill_fetch_generation = 2
    assert not (await derive(bot, symbol))[1]
    clock[0] = 4.0
    bot._apply_positions_snapshot(bot.fetched_positions)
    bot._trailing_fill_fetch_generation = 3
    assert (await derive(bot, symbol))[1]
    assert bot._trailing_anchors[symbol, "long"].timestamp == NOW
    bot._apply_positions_snapshot([])
    assert (symbol, "long") not in bot._trailing_anchors


@pytest.mark.asyncio
async def test_changes_during_pending_refresh_keep_original_deadline():
    bot, symbol, clock = setup_bot(events=[])
    clock[0] = 14.0
    bot._apply_positions_snapshot(
        [dict(symbol=symbol, position_side="long", size=2.0, price=101.0)]
    )
    assert not (await derive(bot, symbol))[1]
    clock[0] = 15.0
    assert (await derive(bot, symbol))[1]
    assert bot._trailing_anchors[symbol, "long"].timestamp == NOW + 14_000


@pytest.mark.asyncio
async def test_contract_quantity_and_refresh_wait_are_scoped_by_side(caplog):
    bot, symbol, _ = setup_bot(events=[(NOW, 2.5, 95.0)])
    bot.c_mults[symbol] = 2.0
    bot.is_trailing = lambda sym, pside: True
    bot._pnls_manager._events.append(
        _DummyFillEvent(symbol, "short", NOW, "short", psize=-2.004, pprice=100.01)
    )
    bot._apply_positions_snapshot(
        [
            *bot.fetched_positions,
            dict(symbol=symbol, position_side="short", size=-1.0, price=100.0),
        ]
    )
    bot._trailing_fill_fetch_generation = 1
    caplog.set_level(logging.INFO)
    assert not (await derive(bot, symbol))[1]
    bundle, available = _orchestrator_trailing_input(bot, symbol, "short")
    assert available and set(bundle.values()) == {100.0}
    assert "[trailing] fill_pprice_discrepancy" not in caplog.text
