"""Bounded live trailing reconstruction through the snapshot and native strategy paths."""

import logging

import pytest

from candlestick_manager import CandleResolutionResult
from live.market_snapshot import MarketSnapshot
from live.position_fill_sync import PositionFillSync
from passivbot import _orchestrator_trailing_input
from test_orchestrator_json_api import (
    adaptive_strategy_params,
    bot_params_pair,
    compute,
    make_input,
    make_symbol,
)
from test_unstucking_safeguards import (
    _DummyFillEvent,
    _DummyPnlsManager,
    _dummy_config,
    _make_candles,
    _make_dummy_bot,
    _set_basic_state,
)

NOW = 30_000_000


def setup_bot(*, events, position_ts=None, side="long"):
    bot = _make_dummy_bot(_dummy_config())
    symbol = _set_basic_state(bot)
    clock = [0.0]
    bot._position_fill_sync = PositionFillSync(lambda: clock[0])
    bot.get_exchange_time = lambda: NOW + int(clock[0] * 1000)
    bot.is_trailing = lambda sym, pside: pside == side
    bot._pnls_manager = _DummyPnlsManager(
        [
            _DummyFillEvent(symbol, side, timestamp, str(timestamp), psize=size, pprice=price)
            for timestamp, size, price in events
        ]
    )
    bot._pnls_manager.get_coverage_status = lambda **kwargs: {"ready": True}
    position = dict(symbol=symbol, position_side=side, size=1.0, price=100.0)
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


def orders(bundle, mark, *, pside="long", basis=100.0):
    import passivbot_rust as native

    assert not getattr(native, "__is_stub__", False)
    strategy = adaptive_strategy_params(
        entry={"retracement_base": 0.01}, close={"retracement_base": 0.01}
    )
    global_bp = bot_params_pair()
    if pside == "short":
        global_bp["long"], global_bp["short"] = global_bp["short"], global_bp["long"]
    symbol = make_symbol(
        0, bid=mark, ask=mark, long_bp=global_bp["long"], short_bp=global_bp["short"]
    )
    symbol[pside].update(
        position={"size": 1.0 if pside == "long" else -1.0, "price": basis},
        strategy_params=strategy,
        trailing=bundle,
        trailing_available=True,
    )
    return compute(native, make_input(balance=1000.0, symbols=[symbol], global_bp=global_bp))["orders"]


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
    # A newer matching execution always advances the window.
    timestamp = detail["anchor_ts"] + 1
    bot._pnls_manager._events.append(
        _DummyFillEvent(symbol, "long", timestamp, "latest", psize=1.0, pprice=140.0)
    )
    bot._trailing_fill_fetch_generation += 1
    assert (await derive(bot, symbol))[1]
    assert bot._trailing_anchors[symbol, "long"].timestamp == timestamp
    assert not bot._trailing_fill_confirmation_diagnostics


@pytest.mark.asyncio
@pytest.mark.parametrize("pside", ["long", "short"])
@pytest.mark.parametrize("delay", [14.999, 15.0, 40.0])
async def test_preload_and_derivation_recover_the_same_window(pside, delay):
    anchor = NOW - 180_000
    bot, symbol, clock = setup_bot(events=[], side=pside)
    sign = 1 if pside == "long" else -1
    # A partial add resets at the last execution, even on an unchanged refresh.
    for i in (0, 1):
        bot._pnls_manager._events.append(_DummyFillEvent(
            symbol, pside, anchor - (1 - i) * 60_000, str(i), psize=(i + 1) * 0.5,
            side="buy" if sign > 0 else "sell", qty=sign * 0.5,
        ))
    clock[0] = delay
    await derive(bot, symbol)
    state = bot._trailing_anchors[symbol, pside]
    assert state.timestamp == (None if delay < 15 else NOW)
    rows = [
        (anchor, 100.0, 150.0, 50.0, 100.0, 1.0),
        (anchor + 60_000, 100.0, 112.0, 88.0, 110.0, 1.0),
        (anchor + 120_000, 110.0, 111.0, 90.0, 100.0, 1.0),
    ]
    starts = []

    async def read(sym, *, start_ts, **kwargs):
        starts.append(start_ts)
        selected = [r for r in rows if r[0] >= start_ts]
        return CandleResolutionResult(_make_candles(selected), {"1m": len(selected)}, {})

    bot.cm.get_candles_with_resolution_ladder = read
    bot._trailing_fill_fetch_generation = 1
    candles = await bot._preload_trailing_candles(allow_remote_fetch=False)
    assert starts == [anchor + 60_000]
    assert state.timestamp == (None if delay < 15 else NOW)
    await bot.update_trailing_data(allow_remote_fetch=False, prepared_candles=candles)
    bundle, available = _orchestrator_trailing_input(bot, symbol, pside)
    assert available and state.timestamp == anchor and state.degraded is None
    assert bundle["max_since_open"] == 112.0 and bundle["min_since_open"] == 88.0
    assert any(
        o["order_type"] == f"close_trailing_{pside}" for o in orders(bundle, 100.0, pside=pside)
    )
    bot._pnls_manager._events.pop()
    bot._pnls_manager._events[0].psize = 1.0
    bot._trailing_fill_fetch_generation += 1
    await derive(bot, symbol)
    assert state.timestamp == anchor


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


@pytest.mark.asyncio
@pytest.mark.parametrize("pside", ["long", "short"])
@pytest.mark.parametrize("delayed", [False, True])
async def test_basis_correction_reconfirms_same_fill_without_losing_extrema(pside, delayed):
    anchor = NOW - 180_000
    rows = [
        (NOW - 120_000, 100.0, 112.0, 88.0, 100.0, 1.0),
        (NOW - 60_000, 100.0, 106.0, 94.0, 100.0, 1.0),
    ]
    bot, symbol, clock = setup_bot(events=[(anchor, 1.0, 100.0)], side=pside)
    bot._trailing_fill_fetch_generation = 1
    await derive(bot, symbol, rows=rows)
    control, available = _orchestrator_trailing_input(bot, symbol, pside)
    assert available
    basis = 100.000001
    expected = orders(control, 100.0, pside=pside, basis=basis)
    assert any(o["order_type"] == f"close_trailing_{pside}" for o in expected)

    # A price correction needs a new receipt, but adds no execution to the ledger.
    clock[0] = 2.0
    bot._trailing_fill_refresh_started_generation = 2
    bot._apply_positions_snapshot([{**bot.fetched_positions[0], "price": basis}])
    bot._trailing_fill_fetch_generation = 2
    await derive(bot, symbol, rows=rows)
    assert not _orchestrator_trailing_input(bot, symbol, pside)[1]
    if delayed:
        clock[0] += 15.0
        await derive(bot, symbol, rows=rows)
        assert bot._trailing_anchors[symbol, pside].degraded
    clock[0] += 1.0
    bot._trailing_fill_fetch_generation = 3
    await derive(bot, symbol, rows=rows)
    state = bot._trailing_anchors[symbol, pside]
    assert state.timestamp == anchor and state.degraded is None
    actual, available = _orchestrator_trailing_input(bot, symbol, pside)
    assert available and actual == control
    assert orders(actual, 100.0, pside=pside, basis=basis) == expected

    # A newly reported execution still resets this side.
    bot._pnls_manager._events.append(
        _DummyFillEvent(symbol, pside, NOW, "next", psize=1.0)
    )
    bot._trailing_fill_fetch_generation += 1
    await derive(bot, symbol, rows=rows)
    assert state.timestamp == NOW


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["round_trip", "reopen"])
@pytest.mark.parametrize("previous_confirmed", [True, False])
async def test_late_refresh_cannot_reuse_previous_position(change, previous_confirmed):
    bot, symbol, clock = setup_bot(events=[(NOW - 180_000, 1.0, 100.0)])
    if previous_confirmed:
        bot._trailing_fill_fetch_generation = 1
    else:
        clock[0] = 15.0
    await derive(bot, symbol)
    initial = bot.fetched_positions
    clock[0] = 20.0
    if change == "reopen":
        bot._apply_positions_snapshot([])
    elif change == "round_trip":
        bot._apply_positions_snapshot([{**initial[0], "size": 2.0}])
    clock[0] = 25.0
    bot._trailing_fill_refresh_started_generation = 2
    bot._apply_positions_snapshot(initial)
    # A receipt from before this exposure change cannot prevent fallback.
    bot._trailing_fill_fetch_generation = 2
    assert not (await derive(bot, symbol))[1]
    clock[0] = 40.0
    await derive(bot, symbol)
    state = bot._trailing_anchors[symbol, "long"]
    assert state.degraded and state.timestamp == NOW + 25_000
    bot._trailing_fill_fetch_generation = 3
    await derive(bot, symbol)
    assert state.degraded and state.timestamp == NOW + 25_000
    # The actual fill came between the last different and first current snapshot.
    bot._pnls_manager._events.append(
        _DummyFillEvent(symbol, "long", NOW + 24_000, "current", psize=1.0)
    )
    bot._trailing_fill_fetch_generation = 4
    await derive(bot, symbol)
    assert not state.degraded and state.timestamp == NOW + 24_000


@pytest.mark.asyncio
async def test_recovery_rechecks_coverage_and_partial_after_state_at_consumption():
    anchor = NOW - 180_000
    bot, symbol, clock = setup_bot(events=[(anchor, 1.0, 100.0)])
    event = bot._pnls_manager._events[0]
    event.side, event.qty = "sell", -0.5
    clock[0] = 15.0
    await derive(bot, symbol)
    state = bot._trailing_anchors[symbol, "long"]
    bot._trailing_fill_fetch_generation = 1
    covered = False

    def coverage(*, start_ms, end_ms):
        assert start_ms == anchor
        return {"ready": covered}

    bot._pnls_manager.get_coverage_status = coverage
    await derive(bot, symbol)
    assert state.degraded
    covered = True

    async def read(sym, *, start_ts, **kwargs):
        assert start_ts == anchor + 60_000
        event.psize = 1.5
        return None

    bot.cm.get_candles_with_resolution_ladder = read
    await bot.update_trailing_data(allow_remote_fetch=False)
    assert state.degraded and state.timestamp == NOW
    event.psize = 1.0
    bot._pnls_manager._events.append(
        _DummyFillEvent(symbol, "long", anchor, "ambiguous", psize=1.0)
    )
    await derive(bot, symbol)
    assert state.degraded
    bot._pnls_manager._events.pop()
    bot._trailing_fill_fetch_generation += 1
    await derive(bot, symbol)
    assert not state.degraded and state.timestamp == anchor


@pytest.mark.asyncio
async def test_equal_fallback_needs_post_snapshot_fetch_and_reports_recovery(caplog):
    bot, symbol, clock = setup_bot(events=[])
    bot._trailing_fill_refresh_started_generation = 1
    bot._apply_positions_snapshot([{**bot.fetched_positions[0], "size": 1.5}])
    bot._pnls_manager._events.append(
        _DummyFillEvent(symbol, "long", NOW, "add", psize=1.5)
    )
    clock[0] = 15.0
    await derive(bot, symbol)
    bot._trailing_fill_fetch_generation = 1
    await derive(bot, symbol)
    state = bot._trailing_anchors[symbol, "long"]
    assert state.timestamp == NOW and state.degraded
    caplog.set_level(logging.INFO)
    recorded = []
    bot._monitor_record_event = lambda kind, tags, data, **kw: recorded.append((kind, data))
    bot._trailing_fill_fetch_generation = 2
    await derive(bot, symbol)
    await derive(bot, symbol)
    assert state.timestamp == NOW and state.degraded is None
    assert recorded.count(("trailing.status", {
        "kind": "anchor_recovered", "previous_anchor_ts": NOW, "anchor_ts": NOW,
    })) == 1
    assert caplog.text.count("[trailing] anchor_recovered") == 1


@pytest.mark.asyncio
async def test_provisional_window_survives_unsettled_partial_and_inflight_refresh():
    timestamp = NOW - 60_000
    bot, symbol, clock = setup_bot(events=[(timestamp, 1.0, 100.0)])
    clock[0] = 15.0
    await derive(bot, symbol)
    state = bot._trailing_anchors[symbol, "long"]
    sync = bot._position_fill_sync
    sync.defer_partial((symbol, "long", "partial"), 0.5)
    bot._trailing_fill_fetch_generation = 1
    await derive(bot, symbol)
    assert state.degraded
    bot._apply_positions_snapshot(bot.fetched_positions)
    clock[0] += 5.0
    bot._trailing_fill_refresh_started_generation = 2
    sync.finish_fetch(sync.begin_fetch())
    await derive(bot, symbol)
    assert state.degraded
    bot._trailing_fill_fetch_generation = 2
    await derive(bot, symbol)
    assert not state.degraded and state.timestamp == timestamp


@pytest.mark.asyncio
async def test_provisional_window_respects_opening_but_not_generic_update():
    timestamp = NOW - 120_000
    bot, symbol, clock = setup_bot(events=[(timestamp, 1.0, 100.0)])
    bot._apply_positions_snapshot([
        {**bot.fetched_positions[0], "openTime": timestamp + 1, "lastUpdateTimestamp": NOW}
    ])
    clock[0] = 15.0
    await derive(bot, symbol)
    state = bot._trailing_anchors[symbol, "long"]
    bot._trailing_fill_fetch_generation = 1
    await derive(bot, symbol)
    assert state.degraded
    bot._pnls_manager._events.append(
        _DummyFillEvent(symbol, "long", timestamp + 1, "current", psize=1.0)
    )
    bot._trailing_fill_fetch_generation += 1
    await derive(bot, symbol)
    assert not state.degraded and state.timestamp == timestamp + 1


@pytest.mark.asyncio
async def test_recovery_proof_arriving_during_preload_uses_full_window_immediately():
    anchor = NOW - 120_000
    bot, symbol, clock = setup_bot(events=[(anchor, 1.0, 100.0)])
    clock[0] = 15.0
    await derive(bot, symbol)
    covered = False
    bot._pnls_manager.get_coverage_status = lambda **kwargs: {"ready": covered}
    sync = bot._position_fill_sync
    sync.defer_partial((symbol, "long", "partial"), 0.5)
    bot._apply_positions_snapshot(bot.fetched_positions)
    clock[0] += 5.0
    receipt = sync.begin_fetch()
    starts = []

    async def read(sym, *, start_ts, **kwargs):
        nonlocal covered
        starts.append(start_ts)
        covered = True
        sync.finish_fetch(receipt)
        bot._trailing_fill_fetch_generation = 1
        rows = [(NOW - 60_000, 100.0, 112.0, 98.0, 100.0, 1.0)]
        selected = [r for r in rows if r[0] >= start_ts]
        return CandleResolutionResult(_make_candles(selected), {"1m": len(selected)}, {})

    bot.cm.get_candles_with_resolution_ladder = read
    await bot.update_trailing_data(allow_remote_fetch=False)
    assert starts == [anchor + 60_000]
    assert bot._trailing_anchors[symbol, "long"].timestamp == anchor
    assert bot.trailing_prices[symbol]["long"]["max_since_open"] == 112.0


@pytest.mark.asyncio
async def test_basis_correction_cannot_rewind_past_a_confirmed_execution():
    anchor = NOW - 60_000
    bot, symbol, clock = setup_bot(events=[(anchor - 60_000, 1.0, 100.0), (anchor, 1.0, 100.0)])
    bot._trailing_fill_fetch_generation = 1
    await derive(bot, symbol)
    bot._apply_positions_snapshot([{**bot.fetched_positions[0], "price": 101.0}])
    missing = bot._pnls_manager._events.pop()
    bot._trailing_fill_fetch_generation = 2
    assert not (await derive(bot, symbol))[1]
    clock[0] = 15.0
    assert (await derive(bot, symbol))[1]
    state = bot._trailing_anchors[symbol, "long"]
    assert state.degraded["reason"] == "fill_before_confirmed_anchor"
    bot._trailing_fill_fetch_generation = 3
    await derive(bot, symbol)
    assert state.degraded
    bot._pnls_manager._events.append(missing)
    bot._trailing_fill_fetch_generation = 4
    await derive(bot, symbol)
    assert not state.degraded and state.timestamp == anchor
