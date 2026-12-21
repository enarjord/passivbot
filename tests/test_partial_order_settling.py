"""Open orders can advance before both position and execution snapshots."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from live import position_fill_sync, state_refresh
from test_partial_context import SYMBOL, build, setup_bot
from test_position_fill_sync import settling_config


KEY = (SYMBOL, "long")
TARGET = {"symbol": SYMBOL, "position_side": "long"}


def _lagging():
    bot, history = setup_bot()
    bot.config = settling_config("portfolio")
    bot.positions[SYMBOL]["long"]["size"] = 10
    del history[1:]
    clock = [0.0]
    gate = bot._position_fill_sync = position_fill_sync.PositionFillSync(lambda: clock[0])
    gate.observe({KEY: (10, 100)})
    return bot, gate, clock


@pytest.mark.parametrize("action", ["cancel", "create"])
def test_open_order_ahead_of_both_snapshots_blocks_only_ordinary_writes_on_its_side(action):
    bot, gate, clock = _lagging()
    # Resting close has 7 left. Position still says 10 and the concurrent
    # tail has no matching execution. There is no position delta to notice.
    stale = gate.begin_fetch()
    groups, reasons = build(bot)
    assert groups == [] and reasons[SYMBOL, "long", False] == "unproven_history"
    gate.finish_fetch(stale)
    assert not position_fill_sync.permits(bot, TARGET, action)
    assert position_fill_sync.permits(bot, dict(TARGET, position_side="short"), action)
    assert position_fill_sync.permits(bot, dict(TARGET, symbol="OTHER"), action)
    assert gate.fetch_ready()  # unrelated history acquisition can still run
    bot._hsl_live = SimpleNamespace(
        _protective_batch=SimpleNamespace(contains=lambda order, verb: order is TARGET)
    )
    assert position_fill_sync.permits(bot, TARGET, action)
    assert not position_fill_sync.permits(bot, dict(TARGET), action)
    clock[0] = 5
    gate.finish_fetch(gate.begin_fetch())
    assert gate.blocked(KEY)  # no later position read yet
    gate.observe(gate.positions)
    gate.finish_fetch(gate.begin_fetch())
    assert not gate.blocked(KEY)
    for clock[0] in (6, 15, 60):
        assert not build(bot)[0]
        assert not gate.blocked(KEY)  # a permanent history gap cannot rearm


def test_repeated_progress_preserves_deadline_and_invalidates_inflight_receipt():
    bot, gate, clock = _lagging()
    build(bot)
    gate.observe(gate.positions)
    clock[0] = 5
    captured = gate.begin_fetch()
    assert KEY in captured
    row = bot.open_orders[SYMBOL][0]
    for now, filled in ((6, 4), (10, 5), (14, 6), (15, 7)):
        clock[0] = now
        row.update(filled=filled, remaining=10 - filled)
        build(bot)
        gate.finish_fetch(captured)
        assert gate.blocked(KEY) == (now < 15)
    assert gate.pending[KEY].expired_reported
    gate.finish_fetch(gate.begin_fetch())
    build(bot)
    assert not gate.blocked(KEY)


def test_confirmed_position_change_restores_aggregate_dependency():
    bot, gate, clock = _lagging()
    build(bot)
    clock[0] = 3
    gate.observe({KEY: (7, 100)})
    assert not position_fill_sync.permits(bot, dict(TARGET, symbol="OTHER"), "create")
    clock[0] = 7.999
    gate.finish_fetch(gate.begin_fetch())
    assert gate.blocked(KEY)
    clock[0] = 8.0
    gate.finish_fetch(gate.begin_fetch())
    assert not gate.blocked(KEY)


def test_restart_coherent_partial_does_not_add_a_settling_delay():
    bot, _ = setup_bot()
    position_fill_sync.observe_open_orders(bot, bot.open_orders[SYMBOL])
    assert build(bot)[0]
    assert not position_fill_sync.state(bot).pending


@pytest.mark.asyncio
@pytest.mark.parametrize("protective", [True, False])
async def test_refresh_observes_changed_leaves_before_another_ordinary_plan(protective):
    bot, gate, clock = _lagging()
    rows = bot.open_orders[SYMBOL]
    position_fill_sync.observe_open_orders(bot, [dict(rows[0], filled=0, remaining=10)])
    bot.stop_signal_received = False
    bot._begin_authoritative_refresh_epoch = Mock()
    bot._authoritative_staged_refresh_plan = lambda: {"positions", "open_orders"}
    bot._fetch_authoritative_state_staged_snapshot = AsyncMock(
        return_value={"open_orders": rows, "positions": []}
    )
    bot._apply_open_orders_snapshot = AsyncMock(return_value=True)
    bot._apply_positions_snapshot = lambda snapshot: (gate.observe(gate.positions), [])
    bot._record_authoritative_surface = Mock()
    bot._positions_signature = lambda positions: ()
    bot._update_entry_cooldown_position_delta_guard = Mock()
    bot.get_exchange_time = lambda: 1
    bot._finalize_authoritative_refresh_consistency = Mock()
    if protective:
        assert await state_refresh._refresh_protective_authoritative_state(bot, require_balance=False)
    else:
        assert await state_refresh.refresh_authoritative_state_staged(bot)
    assert gate.blocked(KEY)
    assert not position_fill_sync.permits(bot, TARGET, "cancel")
    # Same progress at consumption cannot restart the five-second timer.
    clock[0] = 4
    build(bot)
    gate.observe(gate.positions)
    clock[0] = 5
    gate.finish_fetch(gate.begin_fetch())
    assert not gate.blocked(KEY)
    position_fill_sync.observe_open_orders(bot, [])
    assert not gate.deferred_leaves


def test_sparse_progress_requires_settling_without_granting_continuation():
    bot, gate, _ = _lagging()
    row = bot.open_orders[SYMBOL][0]
    position_fill_sync.observe_open_orders(bot, [dict(row, filled=0, remaining=10)])
    del row["amount"]
    position_fill_sync.observe_open_orders(bot, [row])
    assert build(bot) == ([], {})
    assert gate.blocked(KEY)
    assert not position_fill_sync.permits(bot, TARGET, "cancel")


def test_sparse_startup_and_alternating_evidence_do_not_rearm_settling():
    bot, gate, clock = _lagging()
    full = bot.open_orders[SYMBOL][0]
    sparse = dict(full)
    del sparse["amount"]
    position_fill_sync.observe_open_orders(bot, [sparse])
    assert gate.blocked(KEY)
    clock[0] = 5
    gate.observe(gate.positions)
    gate.finish_fetch(gate.begin_fetch())
    for row in (full, sparse, dict(sparse, filled=None), full, sparse):
        position_fill_sync.observe_open_orders(bot, [row])
        build(bot)
        assert not gate.blocked(KEY)
    position_fill_sync.observe_open_orders(bot, [dict(full, filled=4, remaining=6)])
    assert gate.blocked(KEY)
