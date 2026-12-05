"""WebSocket echoes of local creates that are still awaiting their reply."""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from types import SimpleNamespace

import pytest
from ccxt.base.errors import InvalidOrder, NetworkError

import passivbot as passivbot_module
from live import executor, hsl_live, reconciler
from live.console_health import ws_presentation_self_echo
from live.freshness import ACCOUNT_SURFACES, FreshnessLedger
from passivbot import Passivbot

SYMBOL = "BTC/USDT:USDT"
FULL = set(ACCOUNT_SURFACES)
OPEN_ORDERS = {"open_orders"}
NOW_MS = 1_700_000_000_000


def _order(**changes):
    order = dict(
        symbol=SYMBOL,
        side="buy",
        position_side="long",
        qty=0.5,
        price=100.0,
        type="limit",
        reduce_only=False,
        custom_id="0x0001pbentrygrid",
        pb_order_type="entry_grid_normal_long",
    )
    return {**order, **changes}


def _echo(order, **changes):
    """Private WS row for ``order`` before any fill."""
    row = dict(
        id="venue-1",
        clientOrderId=order["custom_id"],
        symbol=order["symbol"],
        side=order["side"],
        position_side=order["position_side"],
        price=order["price"],
        amount=order["qty"],
        qty=order["qty"],
        filled=0.0,
        remaining=order["qty"],
        status="open",
    )
    return {**row, **changes}


def _bot(exchange="binance"):
    bot = Passivbot.__new__(Passivbot)
    bot.exchange = exchange
    bot.debug_mode = False
    bot.recent_order_executions = []
    bot.recent_order_cancellations = []
    bot._authoritative_pending_confirmations = {}
    bot.freshness_ledger = FreshnessLedger(now_ms=0)
    bot.freshness_ledger.epoch = 4
    bot.execution_scheduled = False
    bot.state_change_detected_by_symbol = set()
    bot._account_invalidation_generation = 0
    bot._build_order_params = lambda order: {}
    bot._emit_execution_connector_call_started_event = lambda **_: None
    bot._orchestrator_uses_realized_pnl = lambda: False
    bot._loss_gate_enabled = lambda: False
    bot._hsl_live = SimpleNamespace(
        _write_lock=asyncio.Lock(), admit=lambda order, action=None: True
    )
    return bot


@pytest.fixture
def clock(monkeypatch):
    now = [NOW_MS]
    monkeypatch.setattr(passivbot_module, "utc_ms", lambda: now[0])
    monkeypatch.setattr(reconciler, "_utc_ms", lambda: now[0])
    import utils

    monkeypatch.setattr(utils, "utc_ms", lambda: now[0])
    return now


@pytest.fixture
def connector(monkeypatch, clock):
    """Run the real guarded create path without exchange or event side effects."""
    monkeypatch.setattr(hsl_live, "owner", lambda bot: bot._hsl_live)
    monkeypatch.setattr(
        Passivbot, "_record_emitted_order_custom_id", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        Passivbot, "_record_order_churn_allowance_attempts", lambda *a, **kw: None
    )
    monkeypatch.setattr(Passivbot, "_emit_execution_order_event", lambda *a, **kw: None)
    monkeypatch.setattr(executor, "_record_fresh_entry_orders", lambda *a, **kw: None)


class _Venue:
    """Hold each create until the test releases its reply."""

    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.sent = asyncio.Event()
        self.release = asyncio.Event()

    async def create_order(self, **kwargs):
        self.sent.set()
        await self.release.wait()
        if self.error is not None:
            raise self.error
        return self.reply


def _external(bot):
    return (
        bot._account_invalidation_generation > 0
        or set(bot._authoritative_pending_confirmations) == FULL
        or bool(bot.state_change_detected_by_symbol)
    )


async def _submit(bot, order, venue):
    bot.cca = venue
    task = asyncio.create_task(Passivbot.execute_order(bot, order))
    await _sent(venue, task)
    return task


async def _sent(venue, task=None):
    waiter = asyncio.create_task(venue.sent.wait())
    pending = {waiter} if task is None else {waiter, task}
    done, _ = await asyncio.wait(pending, timeout=2.0, return_when=asyncio.FIRST_COMPLETED)
    if waiter not in done:
        waiter.cancel()
        raise AssertionError(
            f"create never reached the venue: {task.result() if task in done else 'timeout'!r}"
        )


@pytest.mark.asyncio
async def test_open_echo_before_create_reply_is_self_echo(connector):
    bot = _bot()
    order = _order()
    venue = _Venue(reply={"id": "venue-1", "status": "open"})
    task = await _submit(bot, order, venue)
    bot.handle_order_update([_echo(order)])
    assert not _external(bot)
    assert bot._authoritative_pending_confirmations == {}
    assert bot.execution_scheduled is True
    venue.release.set()
    assert (await task)["id"] == "venue-1"
    # The create's own reply requests only the open-order proof.
    assert set(bot._authoritative_pending_confirmations) == OPEN_ORDERS
    assert bot._account_invalidation_generation == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(dict(filled=0.1, remaining=0.4), id="filled"),
        pytest.param(dict(filled=None, remaining=0.4), id="remaining-below-amount"),
        pytest.param(dict(symbol="ETH/USDT:USDT"), id="wrong-symbol"),
        pytest.param(dict(side="sell"), id="wrong-side"),
        pytest.param(dict(position_side="short"), id="wrong-position-side"),
        pytest.param(dict(price=100.1), id="wrong-price"),
        pytest.param(dict(qty=0.6, amount=0.6, remaining=0.6), id="wrong-qty"),
        pytest.param(dict(clientOrderId="0x0001pbother"), id="conflicting-client-id"),
        pytest.param(
            dict(_pb_order_update_requires_authoritative_refresh=True),
            id="connector-requires-refresh",
        ),
    ],
)
async def test_inexact_or_fill_bearing_echo_is_external(connector, changes):
    bot = _bot()
    order = _order()
    venue = _Venue(reply={"id": "venue-1", "status": "open"})
    task = await _submit(bot, order, venue)
    bot.handle_order_update([_echo(order, **changes)])
    assert bot._account_invalidation_generation == 1
    assert set(bot._authoritative_pending_confirmations) == FULL
    assert bot.state_change_detected_by_symbol
    venue.release.set()
    await task


@pytest.mark.asyncio
async def test_echo_without_client_id_matches_only_while_create_is_unrecorded(connector):
    bot = _bot()
    order = _order()
    venue = _Venue(reply={"id": "venue-1", "status": "open"})
    task = await _submit(bot, order, venue)
    echo = _echo(order)
    echo.pop("clientOrderId")
    assert bot._ws_order_update_is_self_echo([echo]) is True
    venue.release.set()
    await task
    # Acknowledged but not yet recorded by its batch: still ours.
    assert bot._ws_order_update_is_self_echo([echo]) is True
    reconciler.discard_acknowledged_inflight_creates(bot)
    assert bot._ws_order_update_is_self_echo([echo]) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply, error",
    [
        pytest.param({"status": "rejected", "info": {"code": "x"}}, None, id="rejected-reply"),
        pytest.param(None, InvalidOrder("rejected"), id="rejected-error"),
        pytest.param(None, NetworkError("timeout"), id="transport-error"),
        pytest.param({"id": "venue-1", "clientOrderId": "0x0001pbother"}, None,
                     id="reply-names-another-client-order"),
    ],
)
async def test_unacknowledged_create_stops_vouching_for_echoes(connector, reply, error):
    bot = _bot()
    order = _order()
    venue = _Venue(reply=reply, error=error)
    task = await _submit(bot, order, venue)
    assert bot._ws_order_update_is_self_echo([_echo(order)]) is True
    venue.release.set()
    if error is None:
        await task
    else:
        with pytest.raises(type(error)):
            await task
    assert bot._inflight_order_creates == {}
    bot.handle_order_update([_echo(order)])
    assert bot._account_invalidation_generation == 1
    assert set(bot._authoritative_pending_confirmations) == FULL


@pytest.mark.asyncio
async def test_cancelled_create_task_stops_vouching(connector):
    bot = _bot()
    order = _order()
    task = await _submit(bot, order, _Venue(reply={"id": "venue-1"}))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert bot._inflight_order_creates == {}


def test_inflight_registry_expires_and_is_bounded(clock):
    bot = _bot()
    order = _order()
    reconciler.register_inflight_create(bot, order)
    assert reconciler.order_matches_inflight_create(bot, _echo(order)) is True
    clock[0] += reconciler.INFLIGHT_CREATE_MAX_AGE_MS
    assert reconciler.order_matches_inflight_create(bot, _echo(order)) is False
    assert bot._inflight_order_creates == {}
    orders = [_order(price=float(i + 1)) for i in range(reconciler.INFLIGHT_CREATE_MAX_ENTRIES + 5)]
    for each in orders:
        reconciler.register_inflight_create(bot, each)
    assert len(bot._inflight_order_creates) == reconciler.INFLIGHT_CREATE_MAX_ENTRIES
    assert reconciler.order_matches_inflight_create(bot, _echo(orders[-1])) is True
    assert reconciler.order_matches_inflight_create(bot, _echo(orders[0])) is False


@pytest.mark.asyncio
async def test_batch_gap_between_ack_and_record_has_no_unrecognized_window(
    connector, monkeypatch
):
    """A sibling create still awaiting its reply delays batch recording."""
    bot = _bot()
    fast, slow = _order(), _order(price=99.0, custom_id="0x0001pbentrytwo")
    venues = {
        id(fast): _Venue(reply={"id": "venue-1", "status": "open"}),
        id(slow): _Venue(reply={"id": "venue-2", "status": "open"}),
    }

    class Router:
        async def create_order(self, **kwargs):
            venue = venues[id(fast) if kwargs["price"] == fast["price"] else id(slow)]
            return await venue.create_order(**kwargs)

    bot.cca = Router()
    bot.execute_order = partial(Passivbot.execute_order, bot)
    bot._handle_order_write_failures = lambda failures: asyncio.sleep(0)
    bot.get_exchange_time = lambda: NOW_MS
    bot.add_new_order = lambda *a, **kw: None
    bot._monitor_record_event = lambda *a, **kw: None
    bot._monitor_order_payload = lambda *a, **kw: {}
    bot._health_orders_placed = 0
    bot.log_order_action = lambda *a, **kw: None
    bot._log_order_action_summary = lambda *a, **kw: None
    bot.live_value = lambda key: {"max_n_creations_per_batch": 4}[key]
    monkeypatch.setattr(executor, "_filter_connector_deferred_creations",
                        lambda bot, cls, orders, wave: orders)
    monkeypatch.setattr(executor, "_emit_fresh_entry_eligibility", lambda *a: None)
    monkeypatch.setattr(Passivbot, "_live_event_console_available", lambda *a: False)
    parent = asyncio.create_task(executor.execute_orders_parent(bot, [fast, slow]))
    await _sent(venues[id(fast)])
    venues[id(fast)].release.set()
    # The connector write lock admits the sibling only after the first reply.
    await _sent(venues[id(slow)])
    # The fast create is acknowledged but its batch has not recorded it.
    assert bot.recent_order_executions == []
    echo = _echo(fast, id="venue-1")
    bot.handle_order_update([echo])
    assert not _external(bot)
    venues[id(slow)].release.set()
    created = await parent
    assert [row["id"] for row in created] == ["venue-1", "venue-2"]
    assert bot._inflight_order_creates == {}
    assert bot._ws_order_update_is_self_echo([echo]) is True
    assert bot._account_invalidation_generation == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("acknowledged", [False, True], ids=["in-flight", "acknowledged"])
async def test_weex_pending_echo_of_local_create_requests_only_open_orders(
    connector, acknowledged, caplog
):
    bot = _bot("weex")
    order = _order()
    venue = _Venue(reply={"id": "venue-1", "status": "open"})
    task = await _submit(bot, order, venue)
    if acknowledged:
        venue.release.set()
        await task
        reconciler.discard_inflight_create(bot, order)
        bot.recent_order_executions = [
            {**order, "id": "venue-1", "execution_timestamp": NOW_MS}
        ]
        bot._authoritative_pending_confirmations = {}
    with caplog.at_level(logging.DEBUG):
        bot.handle_order_update([_echo(order, status="pending")])
    assert bot._account_invalidation_generation == 0
    assert bot.state_change_detected_by_symbol == set()
    assert bot._authoritative_pending_confirmations == {"open_orders": 5}
    assert bot.execution_scheduled is True
    lines = [r for r in caplog.records if "[ws] account refresh requested" in r.message]
    assert len(lines) == 1 and lines[0].levelno == logging.DEBUG
    if not acknowledged:
        venue.release.set()
        await task


def test_weex_canceling_echo_of_local_cancel_requests_only_open_orders(clock):
    bot = _bot("weex")
    order = {**_order(), "id": "venue-1"}
    bot.recent_order_cancellations = [{**order, "execution_timestamp": NOW_MS}]
    bot.handle_order_update([_echo(order, status="canceling")])
    assert bot._account_invalidation_generation == 0
    assert bot.state_change_detected_by_symbol == set()
    assert bot._authoritative_pending_confirmations == {"open_orders": 5}
    assert bot.execution_scheduled is True


@pytest.mark.parametrize("status", ["pending", "canceling"])
@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(dict(filled=0.1, remaining=0.4), id="filled"),
        pytest.param(dict(id="venue-2", clientOrderId=None), id="foreign-venue-id"),
        pytest.param(dict(clientOrderId="0x0001pbother"), id="conflicting-client-id"),
        pytest.param(dict(price=101.0), id="wrong-price"),
    ],
)
def test_weex_provisional_without_exact_local_write_is_external(clock, status, changes):
    bot = _bot("weex")
    order = {**_order(), "id": "venue-1"}
    recent = [{**order, "execution_timestamp": NOW_MS}]
    bot.recent_order_executions = recent
    bot.recent_order_cancellations = list(recent)
    bot.handle_order_update([_echo(order, status=status, **changes)])
    assert bot._account_invalidation_generation == 1
    assert set(bot._authoritative_pending_confirmations) == FULL
    assert bot.state_change_detected_by_symbol == {SYMBOL}


def test_weex_pending_requires_shared_identity_with_recorded_create(clock):
    bot = _bot("weex")
    order = _order()
    # A recorded create without venue or client identity cannot vouch for a row.
    bot.recent_order_executions = [
        {**order, "custom_id": "", "execution_timestamp": NOW_MS}
    ]
    echo = _echo(order, status="pending", clientOrderId=None)
    assert bot._ws_order_update_is_self_echo([echo]) is False


def test_presentation_recognizes_inflight_create_without_mutation(clock):
    bot = _bot("weex")
    order = _order()
    reconciler.register_inflight_create(bot, order)
    assert ws_presentation_self_echo(bot, [_echo(order, status="pending")]) is True
    clock[0] += reconciler.INFLIGHT_CREATE_MAX_AGE_MS
    assert ws_presentation_self_echo(bot, [_echo(order, status="pending")]) is False
    # Presentation never prunes execution-owned state.
    assert len(bot._inflight_order_creates) == 1


@pytest.mark.asyncio
async def test_active_create_wave_still_rejects_inflight_echo(connector, monkeypatch):
    bot = _bot()
    order = _order()
    reconciler.register_inflight_create(bot, order)
    monkeypatch.setattr(hsl_live, "active_ordinary_create_wave", lambda bot: object())
    assert bot._ws_order_update_is_self_echo([_echo(order)]) is False
