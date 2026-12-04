"""Post-write confirmation scope, cooldown pause and cancel-wave scoping."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from ccxt.base.errors import NetworkError

from live import executor, hsl_live, state_refresh
from live.event_bus import EventTypes
from live.freshness import ACCOUNT_SURFACES, FreshnessLedger
from live.reconciler import apply_mode_filters
from passivbot import Passivbot
from test_order_churn_cancel_first import _PlanBot, _order, execution_shell  # noqa: F401

FULL = set(ACCOUNT_SURFACES)
OPEN_ORDERS = {"open_orders"}


class _WriteBot:
    did_create_order = Passivbot.did_create_order
    did_cancel_order = Passivbot.did_cancel_order
    _cancel_result_requires_full_authoritative_confirmation = (
        Passivbot._cancel_result_requires_full_authoritative_confirmation
    )
    _is_market_execution_order = staticmethod(Passivbot._is_market_execution_order)
    _request_authoritative_confirmation = Passivbot._request_authoritative_confirmation

    def __init__(self, *, loss_gate=False):
        self.loss_gate = loss_gate
        self.ledger = FreshnessLedger()
        self._authoritative_pending_confirmations = {}
        self._hsl_live = SimpleNamespace(
            _write_lock=asyncio.Lock(), admit=lambda order, action=None: True
        )
        self.cca = SimpleNamespace()

    def _ensure_freshness_ledger(self):
        return self.ledger

    def _loss_gate_enabled(self):
        return self.loss_gate

    def _orchestrator_uses_realized_pnl(self):
        # Realized-PnL consumers previously forced fills after every write.
        return True

    def live_value(self, key):
        return {"execution_delay_seconds": 5.0}[key]


def _limit(name="entry", **changes):
    return {**_order(name), "id": name, **changes}


def _close(name="close", **changes):
    close = dict(side="sell", reduce_only=True, pb_order_type="close_grid_long")
    return _limit(name, **{**close, **changes})


@pytest.mark.parametrize(
    "order, result, expected",
    [
        pytest.param(_limit(), {"id": "1", "status": "open"}, OPEN_ORDERS, id="passive-entry"),
        pytest.param(_close(), {"id": "1"}, OPEN_ORDERS, id="passive-profit-close"),
        pytest.param(_limit(), {"status": "open"}, FULL, id="unacknowledged"),
        pytest.param(_limit(), {"id": "1", "status": "rejected"}, FULL, id="rejected"),
        pytest.param(_limit(), {"id": "1", "filled": 0.5}, FULL, id="filled-on-create"),
        pytest.param(_limit(), {"id": "1", "status": "closed"}, FULL, id="closed-on-create"),
        pytest.param(_limit(type="market"), {"id": "1"}, FULL, id="market"),
        pytest.param(
            _close(pb_order_type="close_panic_long"), {"id": "1"}, FULL, id="panic"
        ),
        pytest.param(
            _limit(execution_priority="risk_critical"), {"id": "1"}, FULL, id="risk-critical"
        ),
        pytest.param(
            _close(pb_order_type="close_unstuck_long"), {"id": "1"}, FULL, id="unstuck-close"
        ),
        pytest.param(
            _limit(), executor.DeferredOrderCreation(),
            executor.WRITE_ACCOUNT_SURFACES, id="not-submitted",
        ),
    ],
)
def test_create_confirmation_scope(order, result, expected):
    assert executor.write_confirmation_surfaces(
        _WriteBot(), order, "create", result=result
    ) == set(expected)


@pytest.mark.parametrize(
    "order, result, expected",
    [
        pytest.param(_limit(), {"id": "entry"}, OPEN_ORDERS, id="passive-entry"),
        pytest.param(_close(), {"id": "close"}, OPEN_ORDERS, id="profit-close-no-gate"),
        pytest.param(_limit(), {"status": "ok"}, FULL, id="unacknowledged"),
        pytest.param(_limit(), {"id": "entry", "filled": 0.25}, FULL, id="partially-filled"),
        pytest.param(
            _limit(),
            {"id": "entry", "_passivbot_cancel_requires_full_authoritative_confirmation": True},
            FULL,
            id="already-gone",
        ),
        pytest.param(
            _close(pb_order_type="close_unstuck_long"), {"id": "close"}, FULL, id="unstuck"
        ),
    ],
)
def test_cancel_confirmation_scope(order, result, expected):
    assert executor.write_confirmation_surfaces(
        _WriteBot(), order, "cancel", result=result
    ) == expected


@pytest.mark.parametrize("action", ["create", "cancel"])
def test_loss_spending_close_and_errors_request_fills(action):
    bot = _WriteBot(loss_gate=True)
    # Without a current allocation the close is treated as budget-consuming.
    assert executor.write_confirmation_surfaces(
        bot, _close(), action, result={"id": "close"}
    ) == FULL
    assert executor.write_confirmation_surfaces(
        bot, _limit(), action, error=NetworkError("offline")
    ) == FULL
    # A loss gate does not escalate an entry.
    assert executor.write_confirmation_surfaces(
        bot, _limit(), action, result={"id": "entry"}
    ) == OPEN_ORDERS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action, order, response, expected",
    [
        ("create", _limit(), {"id": "ack"}, OPEN_ORDERS),
        ("cancel", _limit(), {"id": "entry"}, OPEN_ORDERS),
        ("create", _limit(type="market"), {"id": "ack"}, FULL),
        ("cancel", _limit(), {"id": "entry", "status": "closed"}, FULL),
        ("create", _limit(), NetworkError("offline"), FULL),
    ],
)
async def test_connector_write_uses_fast_cadence_for_routine_writes(
    monkeypatch, action, order, response, expected
):
    monkeypatch.setattr(executor, "record_cancel_connector_admission", lambda *_: None)
    bot = _WriteBot()

    @hsl_live.connector_write(action)
    async def write(_bot, _order):
        if isinstance(response, Exception):
            raise response
        return response

    if isinstance(response, Exception):
        with pytest.raises(type(response)):
            await write(bot, order)
    else:
        assert await write(bot, order) == response
    pending = set(bot._authoritative_pending_confirmations)
    assert pending == expected
    delay = Passivbot._authoritative_confirmation_retry_delay_seconds(
        bot, details={"required": sorted(pending)}
    )
    if expected == OPEN_ORDERS:
        # The routine write does not mark fills unconfirmed and keeps the
        # fast open-order retry and refresh plan.
        assert delay <= 1.0
        assert state_refresh.authoritative_staged_refresh_plan(bot) == OPEN_ORDERS
    else:
        assert delay == 5.0


def test_open_order_refresh_escalates_when_local_write_is_missing():
    bot = _WriteBot()
    bot.ledger.begin_epoch()
    created = _limit("created")
    bot.recent_order_cancellations = []
    bot.recent_order_executions = [
        {**created, "execution_timestamp": executor._utc_ms()}
    ]
    bot.open_orders = {}
    bot._local_order_open_orders_confirmed = lambda: Passivbot._local_order_open_orders_confirmed(bot)
    Passivbot._finalize_authoritative_refresh_consistency(bot, {"open_orders"})
    assert set(bot._authoritative_pending_confirmations) == FULL

    bot._authoritative_pending_confirmations.clear()
    bot.open_orders = {created["symbol"]: [dict(created)]}
    Passivbot._finalize_authoritative_refresh_consistency(bot, {"open_orders"})
    assert bot._authoritative_pending_confirmations == {}


def test_uncovered_cooldown_pauses_entries_without_cancelling_resting_ones(monkeypatch):
    bot = Passivbot.__new__(Passivbot)
    now = 60 * 60_000
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    ledger.stamp("fills", now_ms=now)
    # A routine fill confirmation is pending: cooldown history is unproven.
    bot._authoritative_pending_confirmations = {"fills": ledger.epoch + 1}
    monkeypatch.setattr(
        Passivbot, "_entry_cooldown_horizon", lambda _, side, symbol: 5.0
    )
    bot._fill_history_coverage_status = lambda *, start_ms, end_ms: {"ready": True}
    modes = {
        "long": {"A": "normal", "B": "tp_only_with_active_entry_cancellation"},
        "short": {"A": "manual", "B": "normal"},
    }
    bot._restrict_uncovered_entry_cooldowns(["A", "B"], modes, now)
    # HSL-owned and operator modes are unchanged.
    assert modes == {
        "long": {"A": "tp_only", "B": "tp_only_with_active_entry_cancellation"},
        "short": {"A": "manual", "B": "tp_only"},
    }

    resting_entry = {"symbol": "A", "position_side": "long", "reduce_only": False}
    stale_close = {"symbol": "A", "position_side": "long", "reduce_only": True}
    new_entry = dict(resting_entry, price=1.0)
    new_close = dict(stale_close, price=2.0)
    filter_bot = SimpleNamespace(PB_modes=modes)
    cancels, creates = apply_mode_filters(
        filter_bot, "A", [resting_entry, stale_close], [new_entry, new_close]
    )
    assert cancels == [stale_close]
    assert creates == [new_close]
    # Unavailable HSL permission still cancels the resting entry.
    cancels, creates = apply_mode_filters(
        filter_bot, "B", [dict(resting_entry, symbol="B")], [dict(new_entry, symbol="B")]
    )
    assert cancels == [dict(resting_entry, symbol="B")] and creates == []


def _cancel_wave_bot(*cancels):
    bot = _PlanBot()
    wave = hsl_live.OrdinaryCancelWave(tuple(cancels), deadline=float("inf"))
    bot._hsl_live = SimpleNamespace(
        _ordinary_cancel_wave=wave, _protective_batch=None, _ordinary_create_wave=None
    )
    bot.live_value = {"max_n_creations_per_batch": 10}.__getitem__
    observed = []

    async def create(orders):
        observed.append(hsl_live.active_ordinary_cancel_wave(bot))
        bot.created = list(orders)
        return list(orders)

    bot.execute_orders_parent = create
    cancel = bot.execute_cancellations_parent

    async def submitted_cancels(orders):
        # The guarded connector records each clean cancel in the wave.
        wave.confirmations.update(OPEN_ORDERS)
        return await cancel(orders)

    bot.execute_cancellations_parent = submitted_cancels
    return bot, wave, observed


@pytest.mark.asyncio
async def test_ordinary_cancel_wave_defers_only_cancelled_scopes(execution_shell):
    _wave, events = execution_shell
    stale = [_limit("stale-1"), _limit("stale-2")]
    bot, wave, observed = _cancel_wave_bot(*stale)
    same_scope = _order("same_scope")
    other_symbol = {**_order("other_symbol"), "symbol": "ETH/USDT:USDT"}
    other_pside = {**_order("other_pside"), "position_side": "short"}

    await executor.execute_order_plan(bot, stale, [same_scope, other_symbol, other_pside])

    assert bot.cancelled == stale
    assert bot.created == [other_symbol, other_pside]
    # Creates never run under the cancel-only wave.
    assert observed == [None]
    assert hsl_live.active_ordinary_cancel_wave(bot) is None
    assert bot.confirmations == [OPEN_ORDERS]
    [barrier] = [
        event for event in events
        if event["event_type"] == EventTypes.EXECUTION_CANCEL_FIRST_BARRIER
    ]
    assert barrier["order_count"] == 1
    assert barrier["data"]["unaffected_scope_create_count"] == 2


@pytest.mark.asyncio
async def test_ordinary_cancel_wave_keeps_account_barrier_for_loss_spending_close(
    execution_shell,
):
    stale_close = _close("stale-close")
    bot, _wave, observed = _cancel_wave_bot(stale_close, _limit("stale-entry"))
    bot._loss_gate_enabled = lambda: True
    other_symbol = {**_order("other_symbol"), "symbol": "ETH/USDT:USDT"}

    await executor.execute_order_plan(bot, [stale_close, _limit("stale-entry")], [other_symbol])

    assert bot.created == [] and observed == []
    assert bot.confirmations == [FULL]
