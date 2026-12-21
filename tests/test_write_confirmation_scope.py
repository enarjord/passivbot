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
    _local_writes_lack_fill_proof = Passivbot._local_writes_lack_fill_proof
    _limit_orders_are_post_only = Passivbot._limit_orders_are_post_only
    _create_order_is_post_only = Passivbot._create_order_is_post_only
    _ws_order_update_is_self_echo = Passivbot._ws_order_update_is_self_echo
    order_matches_recent_execution = Passivbot.order_matches_recent_execution
    order_matches_bot_cancellation = Passivbot.order_matches_bot_cancellation

    def __init__(self, *, loss_gate=False, time_in_force="good_till_cancelled"):
        self.loss_gate = loss_gate
        self.time_in_force = time_in_force
        self.open_orders = {}
        self.recent_order_cancellations = []
        self.recent_order_executions = []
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
        return {"execution_delay_seconds": 5.0, "time_in_force": self.time_in_force}[key]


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
        pytest.param(
            _limit(), {"id": "1", "amount": 10, "remaining": 6}, FULL, id="remaining-only-fill"
        ),
        pytest.param(_limit(), {"id": "1", "status": "expired"}, FULL, id="expired-ack"),
        pytest.param(
            _limit(), {"id": "1", "info": {"orderStatus": "PartiallyFilled"}}, FULL,
            id="raw-partial-fill",
        ),
        pytest.param(_limit(), {"id": "1", "info": {"status": "error"}}, FULL, id="raw-error"),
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
            _limit(), {"id": "entry", "status": "canceled", "amount": 10, "remaining": 6}, FULL,
            id="remaining-only-fill",
        ),
        pytest.param(_limit(), {"id": "entry", "status": "rejected"}, FULL, id="rejected-with-id"),
        pytest.param(
            _limit(), [{"id": "entry", "status": "canceled", "filled": 0}], OPEN_ORDERS,
            id="singleton-list",
        ),
        pytest.param(
            _limit(), [{"id": "entry", "status": "canceled", "filled": 0.5}], FULL,
            id="singleton-list-fill",
        ),
        pytest.param(
            _limit(), {"id": "entry", "info": {"orderStatus": "New"}}, FULL, id="raw-still-new"
        ),
        pytest.param(
            _limit(), {"id": "entry", "amount": 1.0, "remaining": 1.5}, FULL,
            id="remaining-above-amount",
        ),
        pytest.param(_limit(), {"id": "entry", "status": "open"}, FULL, id="still-open"),
        pytest.param(
            _limit(), {"id": "entry", "info": {"status": "failed"}}, FULL, id="raw-failure"
        ),
        # Bybit reports leavesQty=0 on a cancelled order; filled is authoritative.
        pytest.param(
            _limit(), {"id": "entry", "status": "canceled", "filled": 0, "remaining": 0, "amount": 10},
            OPEN_ORDERS, id="cancelled-zero-remaining",
        ),
        pytest.param(
            _limit(),
            {"id": "entry", "_passivbot_cancel_requires_full_authoritative_confirmation": True},
            FULL,
            id="already-gone",
        ),
        pytest.param(
            _close(pb_order_type="close_unstuck_long"), {"id": "close"}, FULL, id="unstuck"
        ),
        pytest.param(
            _close(pb_order_type="close_unstuck_long"),
            {"id": "close", "symbol": "BTC/USDT:USDT", "status": "canceled", "info": {}},
            FULL,
            id="unstuck-sparse-bitunix-ack",
        ),
        pytest.param(
            _close(pb_order_type="close_unstuck_long"),
            {"id": "close", "filled": 0.1},
            FULL,
            id="unstuck-filled",
        ),
        pytest.param(
            _limit(),
            {"id": "entry", "symbol": "ETH/USDT:USDT", "status": "canceled"},
            FULL,
            id="conflicting-symbol",
        ),
    ],
)
def test_cancel_confirmation_scope(order, result, expected):
    assert executor.write_confirmation_surfaces(
        _WriteBot(), order, "cancel", result=result
    ) == expected


def test_loss_spending_close_and_errors_request_fills():
    from fractions import Fraction
    from live import realized_close_admission

    bot = _WriteBot(loss_gate=True)
    # Without a current allocation both creates and cancels of closes are treated
    # as budget-consuming and require full account + fill confirmation.
    for action in ("create", "cancel"):
        assert executor.write_confirmation_surfaces(
            bot, _close(), action, result={"id": "close"}
        ) == FULL
        assert executor.write_confirmation_surfaces(
            bot,
            _close(),
            action,
            result={"id": "close", "symbol": "BTC/USDT:USDT", "status": "canceled", "info": {}},
        ) == FULL
        assert executor.write_confirmation_surfaces(
            bot,
            _close(),
            action,
            result={"id": "close", "status": "canceled", "filled": 0},
        ) == FULL
    # With a current allocation, a resting close that spends headroom still requires FULL
    # on cancel (even on a sparse Bitunix-style ack omitting filled or filled=0), while a
    # proven non-loss-spending resting close can confirm through open orders only.
    snapshot = object()
    bot._current_planning_snapshot = snapshot
    lossy_close = _close("lossy", price=90.0, qty=1.0)
    profit_close = _close("profit", price=110.0, qty=1.0)
    bot._realized_close_allocation = SimpleNamespace(
        snapshot=snapshot,
        headroom=Fraction(100),
        positions={("BTC/USDT:USDT", "long"): {"size": 2.0, "price": 100.0}},
        order_books={"BTC/USDT:USDT": {"bid": 99.0, "ask": 100.0}},
        exchanges={
            "BTC/USDT:USDT": {
                "qty_step": 0.01,
                "price_step": 0.1,
                "min_qty": 0.01,
                "min_cost": 1.0,
                "c_mult": 1.0,
                "maker_fee_fraction": 0.0,
                "taker_fee_fraction": 0.0,
            }
        },
        market_slippage=0.0,
        loss_gate_enabled=True,
        loss_gate_cap=0.1,
    )
    orig_project = realized_close_admission._project_loss
    try:
        realized_close_admission._project_loss = (
            lambda _alloc, _sym, _pside, _qty, price, _route, **_kw: (
                Fraction(10) if float(price) < 100.0 else Fraction(0)
            )
        )
        # Loss-spending close cancel requires full confirmation even on sparse or zero-fill ack.
        for reply in (
            {"id": "lossy", "symbol": "BTC/USDT:USDT", "status": "canceled", "info": {}},
            {"id": "lossy", "symbol": "BTC/USDT:USDT", "status": "canceled", "filled": 0},
        ):
            assert executor.write_confirmation_surfaces(
                bot, lossy_close, "cancel", result=reply
            ) == FULL
        # Proven non-loss-spending close cancel can confirm via open orders only.
        assert executor.write_confirmation_surfaces(
            bot,
            profit_close,
            "cancel",
            result={"id": "profit", "symbol": "BTC/USDT:USDT", "status": "canceled", "filled": 0},
        ) == OPEN_ORDERS
        # Explicit symbol mismatch on that same non-loss-spending close escalates to FULL.
        assert executor.write_confirmation_surfaces(
            bot,
            profit_close,
            "cancel",
            result={"id": "profit", "symbol": "ETH/USDT:USDT", "status": "canceled", "filled": 0},
        ) == FULL
    finally:
        realized_close_admission._project_loss = orig_project
    # Fill-bearing, ambiguous, contradictory, rejected, or failed cancels still require fills.
    for bad_result in (
        {"id": "close", "status": "canceled", "filled": 0.25},
        {"id": "close", "_passivbot_cancel_requires_full_authoritative_confirmation": True},
        {"id": "close", "status": "open"},
        {"id": "close", "status": "rejected"},
        {"status": "ok"},
    ):
        assert executor.write_confirmation_surfaces(
            bot, _close(), "cancel", result=bad_result
        ) == FULL
    for action in ("create", "cancel"):
        assert executor.write_confirmation_surfaces(
            bot, _limit(), action, error=NetworkError("offline")
        ) == FULL
        assert executor.write_confirmation_surfaces(
            bot, _close(), action, error=NetworkError("offline")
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
        ("cancel", _limit(), [{"id": "entry", "status": "canceled", "filled": 0}], OPEN_ORDERS),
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


THREE_SURFACE_REFRESH = {"balance", "positions", "open_orders"}


async def _write(bot, action, order, response):
    """Submit through the guarded connector so narrow writes register proofs."""

    @hsl_live.connector_write(action)
    async def write(_bot, _order):
        return response

    return await write(bot, order)


def _refreshed(bot, *, rows=(), new_snapshot=True):
    """Run the production finalizer after the owner's three-surface read."""
    if new_snapshot:
        bot.ledger.begin_epoch()
        bot.ledger.stamp("open_orders", now_ms=executor._utc_ms())
    bot.open_orders = {}
    for row in rows:
        bot.open_orders.setdefault(row["symbol"], []).append(dict(row))
    bot._authoritative_pending_confirmations.clear()
    # Positions are stamped unchanged, so only the write proof can escalate.
    Passivbot._finalize_authoritative_refresh_consistency(bot, THREE_SURFACE_REFRESH)
    return set(bot._authoritative_pending_confirmations)


# A sparse acknowledgment only carries the venue order id.
_SPARSE_ACK = {**_limit("gtc"), "custom_id": "pb-gtc"}
_SPARSE_ACK.pop("id")
_ROW = {**_SPARSE_ACK, "id": "9"}


@pytest.fixture
def connector(monkeypatch):
    monkeypatch.setattr(executor, "record_cancel_connector_admission", lambda *_: None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "time_in_force, row, expected",
    [
        pytest.param("good_till_cancelled", None, FULL, id="missing-filled-create"),
        pytest.param(
            "good_till_cancelled",
            {**_ROW, "amount": 1.0, "filled": 0.4, "remaining": 0.6},
            FULL, id="same-id-partial-row",
        ),
        pytest.param(
            "good_till_cancelled",
            {**_ROW, "amount": 1.0, "remaining": 0.6},
            FULL, id="same-id-remaining-only-row",
        ),
        pytest.param(
            "post_only",
            {**_ROW, "amount": 1.0, "remaining": 1.5},
            FULL, id="remaining-above-amount",
        ),
        pytest.param(
            "good_till_cancelled",
            {**_ROW, "amount": 1.0, "filled": 0.0, "remaining": 1.0},
            set(), id="same-id-zero-fill-row",
        ),
        pytest.param(
            "good_till_cancelled",
            {**_ROW, "amount": 1.0, "remaining": 1.0},
            set(), id="same-id-full-remaining-row",
        ),
        pytest.param("good_till_cancelled", _ROW, FULL, id="gtc-row-without-fill-fields"),
        pytest.param("post_only", _ROW, set(), id="post-only-row-without-fill-fields"),
        pytest.param(
            "post_only", {**_ROW, "amount": 1.0, "filled": 0.4}, FULL,
            id="post-only-partial-row",
        ),
        pytest.param(
            "good_till_cancelled",
            {**_ROW, "id": "other", "custom_id": "pb-other", "filled": 0.0},
            FULL, id="different-identity",
        ),
    ],
)
async def test_refresh_proves_zero_fill_by_exact_identity(
    connector, time_in_force, row, expected
):
    bot = _WriteBot(time_in_force=time_in_force)
    await _write(bot, "create", _SPARSE_ACK, {"id": "9"})
    # The narrow cohort applies at write time for GTC and post-only limits.
    assert set(bot._authoritative_pending_confirmations) == OPEN_ORDERS
    rows = [] if row is None else [row]
    assert _refreshed(bot, rows=rows) == expected
    # The snapshot discharged the proof; its full refresh supplies the fills.
    assert _refreshed(bot, rows=rows) == set()


@pytest.mark.asyncio
async def test_proof_waits_for_a_snapshot_taken_after_the_write(connector, monkeypatch):
    bot = _WriteBot()
    bot.ledger.begin_epoch()
    bot.ledger.stamp("open_orders", now_ms=executor._utc_ms())
    await _write(bot, "create", _SPARSE_ACK, {"id": "9"})
    partial = {**_ROW, "amount": 1.0, "filled": 0.4}
    # A snapshot from before the write cannot inspect or drop the proof.
    assert _refreshed(bot, rows=[partial], new_snapshot=False) == set()
    # The first post-write read arrives after more than 15 seconds.
    from live import reconciler

    later = executor._utc_ms() + 16_000
    monkeypatch.setattr(reconciler, "_utc_ms", lambda: later)
    assert _refreshed(bot, rows=[partial]) == FULL


@pytest.mark.asyncio
async def test_same_shape_prior_cancel_cannot_discharge_replacement_proof(connector):
    bot = _WriteBot()
    old = {**_SPARSE_ACK, "id": "old", "custom_id": "pb-old"}
    await _write(bot, "cancel", old, {"id": "old"})
    await _write(bot, "create", _SPARSE_ACK, {"id": "9"})
    assert set(bot._authoritative_pending_confirmations) == OPEN_ORDERS
    # The old order is gone; the replacement's exact-id row shows a fill.
    assert _refreshed(bot, rows=[{**_ROW, "amount": 1.0, "filled": 0.4}]) == FULL


@pytest.mark.asyncio
async def test_cancel_proof_uses_identity_not_shape(connector):
    bot = _WriteBot()
    old = {**_SPARSE_ACK, "id": "old", "custom_id": "pb-old"}
    await _write(bot, "cancel", old, {"id": "old"})
    # The still-live original now reports a reduced quantity.
    assert _refreshed(bot, rows=[{**old, "qty": 0.5}]) == FULL

    bot = _WriteBot()
    await _write(bot, "cancel", old, {"id": "old"})
    assert _refreshed(bot, rows=[]) == set()


@pytest.mark.asyncio
async def test_proofs_match_rows_only_on_the_written_symbol(connector):
    other_symbol = "ETH/USDT:USDT"
    # A zero-fill row with the same venue id on another symbol proves nothing.
    bot = _WriteBot()
    await _write(bot, "create", _SPARSE_ACK, {"id": "9"})
    unrelated = {**_ROW, "symbol": other_symbol, "custom_id": "pb-eth", "filled": 0.0}
    assert _refreshed(bot, rows=[unrelated]) == FULL
    # Another symbol's live order with the cancelled venue id does not block it.
    bot = _WriteBot()
    old = {**_SPARSE_ACK, "id": "old", "custom_id": "pb-old"}
    await _write(bot, "cancel", old, {"id": "old"})
    live = {**old, "symbol": other_symbol, "custom_id": "pb-eth"}
    assert _refreshed(bot, rows=[live]) == set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        pytest.param({"id": "B", "status": "canceled"}, id="dict"),
        pytest.param([{"id": "B", "status": "canceled"}], id="singleton-list"),
        pytest.param({"id": "A", "clientOrderId": "pb-other"}, id="client-id"),
        pytest.param({"id": "A", "symbol": "ETH/USDT:USDT", "status": "canceled"}, id="symbol"),
    ],
)
async def test_cancel_reply_for_another_order_requests_fills(connector, reply):
    bot = _WriteBot()
    target = {**_SPARSE_ACK, "id": "A", "custom_id": "pb-a"}
    assert executor.write_confirmation_surfaces(bot, target, "cancel", result=reply) == FULL
    await _write(bot, "cancel", target, reply)
    assert set(bot._authoritative_pending_confirmations) == FULL
    # A matching reply still proves through absence of the submitted target.
    bot = _WriteBot()
    await _write(bot, "cancel", target, {"id": "A", "status": "canceled"})
    assert set(bot._authoritative_pending_confirmations) == OPEN_ORDERS
    assert _refreshed(bot, rows=[{**target, "qty": 0.5}]) == FULL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "conflicting_row",
    [
        pytest.param(
            {"id": "B", "clientOrderId": "pb-a", "amount": 1.0, "filled": 0.4, "remaining": 0.6},
            id="same-client-id-different-venue-id-filled",
        ),
        pytest.param(
            {"id": "B", "clientOrderId": "pb-a", "amount": 1.0, "filled": 0.0, "remaining": 1.0},
            id="same-client-id-different-venue-id-zero-fill",
        ),
        pytest.param(
            {"id": "A", "clientOrderId": "pb-other", "amount": 1.0, "filled": 0.0, "remaining": 1.0},
            id="same-venue-id-different-client-id",
        ),
    ],
)
async def test_cancel_absence_proof_escalates_on_partial_identity_conflict(
    connector, conflicting_row
):
    bot = _WriteBot()
    target = {**_SPARSE_ACK, "id": "A", "custom_id": "pb-a"}
    await _write(bot, "cancel", target, {"id": "A", "symbol": target["symbol"], "status": "canceled"})
    assert set(bot._authoritative_pending_confirmations) == OPEN_ORDERS
    row = {k: v for k, v in target.items() if k != "custom_id"}
    row.update(conflicting_row)
    # A same-symbol row matching clientOrderId with a conflicting venue id (or vice versa)
    # must NOT be treated as proven zero-fill absence; it must escalate to FULL.
    assert _refreshed(bot, rows=[row]) == FULL


@pytest.mark.asyncio
async def test_create_proof_escalates_on_symbol_or_partial_identity_conflict(connector):
    bot = _WriteBot()
    assert executor.write_confirmation_surfaces(
        bot, _SPARSE_ACK, "create", result={"id": "9", "symbol": "ETH/USDT:USDT", "status": "open"}
    ) == FULL
    await _write(bot, "create", _SPARSE_ACK, {"id": "9"})
    assert set(bot._authoritative_pending_confirmations) == OPEN_ORDERS
    conflicting = {k: v for k, v in _ROW.items() if k != "custom_id"}
    conflicting.update({"id": "9", "clientOrderId": "pb-other", "amount": 1.0, "filled": 0.0})
    assert _refreshed(bot, rows=[conflicting]) == FULL
    # Same-client-id with conflicting venue id also escalates to FULL on create.
    bot = _WriteBot()
    await _write(bot, "create", _SPARSE_ACK, {"id": "9"})
    assert set(bot._authoritative_pending_confirmations) == OPEN_ORDERS
    conflicting_venue = {k: v for k, v in _ROW.items() if k != "custom_id"}
    conflicting_venue.update({"id": "10", "clientOrderId": "pb-gtc", "amount": 1.0, "filled": 0.0})
    assert _refreshed(bot, rows=[conflicting_venue]) == FULL


def test_kucoin_creates_are_never_proven_post_only():
    from exchanges.kucoin import KucoinBot

    class _KucoinWriteBot(_WriteBot):
        _limit_orders_are_post_only = KucoinBot._limit_orders_are_post_only
        _create_order_is_post_only = KucoinBot._create_order_is_post_only

    assert KucoinBot._create_order_is_post_only is Passivbot._create_order_is_post_only
    bot = _KucoinWriteBot(time_in_force="post_only")
    assert bot._create_order_is_post_only(_SPARSE_ACK) is False
    assert _WriteBot(time_in_force="post_only")._create_order_is_post_only(_SPARSE_ACK) is True


@pytest.mark.parametrize(
    "update, self_echo",
    [
        pytest.param({"status": "open", "filled": 0.0, "remaining": 1.0}, True, id="open-zero"),
        pytest.param({"status": "open", "filled": 0.4, "remaining": 0.6}, False, id="open-partial"),
        pytest.param({"status": "open", "remaining": 0.6}, False, id="open-remaining-only"),
        pytest.param(
            {"status": "canceled", "filled": 0.0, "remaining": 0.0}, True,
            id="cancelled-zero-leaves",
        ),
        pytest.param({"status": "canceled", "filled": 0.4}, False, id="cancelled-after-fill"),
    ],
)
def test_ws_self_echo_requires_zero_fill(monkeypatch, update, self_echo):
    from live import reconciler

    bot = _WriteBot()
    order = {**_SPARSE_ACK, "amount": 1.0}
    now = executor._utc_ms()
    bot.recent_order_executions = [{**order, "execution_timestamp": now}]
    bot.recent_order_cancellations = [{**order, "execution_timestamp": now}]
    monkeypatch.setattr(reconciler, "_utc_ms", lambda: now)
    assert bot._ws_order_update_is_self_echo([{**order, **update}]) is self_echo


@pytest.mark.asyncio
async def test_protection_batch_cancel_requests_fills(monkeypatch):
    monkeypatch.setattr(executor, "record_cancel_connector_admission", lambda *_: None)
    bot = _WriteBot()
    entry = _limit("red-entry")
    batch = hsl_live.ProtectiveBatch(wave=None, cancels=(entry,), creates=())
    bot._hsl_live._protective_batch = batch

    @hsl_live.connector_write("cancel")
    async def cancel(_bot, _order):
        return {"id": "red-entry", "status": "canceled", "filled": 0}

    await cancel(bot, entry)
    # An acknowledged entry cancel in a cancel-only RED batch.
    assert id(entry) in batch.acknowledged_cancels
    assert batch.confirmations == FULL
    assert bot._authoritative_pending_confirmations == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response, expected_delay",
    [({"id": "ack"}, 1.0), ({"id": "ack", "filled": 0.5}, 5.0)],
)
async def test_live_owner_uses_fast_delay_after_clean_write(monkeypatch, response, expected_delay):
    bot = _WriteBot()
    bot.stop_signal_received = False
    owner = hsl_live.Owner(bot)
    entry = _limit("owner-entry")
    reads, delays = [], []

    @hsl_live.connector_write("create")
    async def create(_bot, _order):
        return response

    async def cycle():
        reads.append(sorted(THREE_SURFACE_REFRESH))
        await create(bot, entry)
        return {"updated": True}

    async def sleep(delay, *, stage):
        delays.append((stage, delay))
        bot.stop_signal_received = True

    owner.cycle = cycle
    bot._authoritative_confirmation_retry_delay_seconds = (
        lambda **kwargs: Passivbot._authoritative_confirmation_retry_delay_seconds(bot, **kwargs)
    )
    bot._sleep_unless_shutdown = sleep
    bot._maybe_log_health_summary = bot._maybe_log_trailing_status = lambda: None
    bot._maybe_log_unstuck_status = lambda: None
    bot._hsl_live = SimpleNamespace(
        _write_lock=asyncio.Lock(), admit=lambda order, action=None: True
    )
    monkeypatch.setattr(hsl_live, "owner", lambda _bot: bot._hsl_live)
    await owner.run()

    assert reads == [sorted(THREE_SURFACE_REFRESH)]
    assert delays == [("hsl_execution_delay", expected_delay)]
    # The next pass keeps the protective three-surface read.
    assert set(bot._authoritative_pending_confirmations) == (
        OPEN_ORDERS if expected_delay == 1.0 else FULL
    )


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
@pytest.mark.parametrize(
    "loss_gate, close_type, expected_surfaces",
    [
        pytest.param(True, "close_grid_long", FULL, id="loss-gate-close-barrier"),
        pytest.param(False, "close_unstuck_long", FULL, id="unstuck-close-without-loss-gate"),
    ],
)
async def test_ordinary_cancel_wave_keeps_account_barrier_for_loss_spending_close(
    execution_shell, loss_gate, close_type, expected_surfaces
):
    stale_close = _close("stale-close", pb_order_type=close_type)
    bot, _wave, observed = _cancel_wave_bot(stale_close, _limit("stale-entry"))
    bot._loss_gate_enabled = lambda: loss_gate
    other_symbol = {**_order("other_symbol"), "symbol": "ETH/USDT:USDT"}

    await executor.execute_order_plan(bot, [stale_close, _limit("stale-entry")], [other_symbol])

    if loss_gate:
        assert bot.created == [] and observed == []
    assert bot.confirmations == [expected_surfaces]


@pytest.mark.asyncio
async def test_stripped_client_id_tracked_unstuck_cancel_requests_full_confirmation(connector):
    from fractions import Fraction
    from live import realized_close_admission as admission

    bot = _WriteBot(loss_gate=False)
    bot._create_failure_guard = SimpleNamespace(
        realized_close_attempts={
            ("BTC/USDT:USDT", "pb-unstuck"): admission.SubmittedClose(
                "BTC/USDT:USDT", "long", "pb-unstuck", Fraction(1), Fraction(1), 99.0,
                "limit", True, True, 1_000, "pb-unstuck", exchange_id="u-1",
                submission_complete=True,
            )
        }
    )
    stripped = {
        **_close("u-1", pb_order_type="unknown"),
        "id": "u-1",
        "custom_id": "",
    }
    reply = {"id": "u-1", "symbol": "BTC/USDT:USDT", "status": "canceled", "filled": 0}
    assert executor.write_confirmation_surfaces(bot, stripped, "cancel", result=reply) == FULL

    await _write(bot, "cancel", stripped, reply)
    assert set(bot._authoritative_pending_confirmations) == FULL
    (attempt,) = bot._create_failure_guard.realized_close_attempts.values()
    assert attempt.terminal_fill_qty == Fraction(0)
    assert attempt.confirmation is not None


@pytest.mark.parametrize(
    "changes",
    [
        {"filled": None, "remaining": None},
        {"filled": None, "remaining": 0},
        {"filled": True},
        {"filled": "nan"},
        {"remaining": "bad"},
        {"remaining": 0.75},
        {"remaining": 1.5},
        {"info": {"cumExecQty": "0.2"}},
        {"info": {"fillSz": "0.2"}},
        {"info": {"filled": {"totalSz": "0.1"}}},
        {"info": {"cumExecQty": "bad"}},
        {"info": {"orderStatus": "PartiallyFilledCanceled"}},
        {"info": {"orderStatus": "New"}},
        {"info": {"state": "canceling"}},
        {"info": {"status": "closed"}},
        {"id": "other"},
        {"custom_id": "other"},
        {"info": {"orderId": "other"}},
        {"info": {"orderLinkId": "other"}},
        {"id": None, "custom_id": None},
    ],
)
def test_uncertain_cancel_is_not_a_local_echo(changes):
    bot = _WriteBot()
    bot.recent_order_cancellations = [dict(_ROW, execution_timestamp=executor._utc_ms())]
    row = dict(_ROW, status="canceled", amount=1, filled=0, remaining=1)
    assert not bot._ws_order_update_is_self_echo([{**row, **changes}])


@pytest.mark.parametrize("prior", [{"_working_partial": True}, {"filled": 0.2}])
def test_cancel_echo_cannot_erase_prior_execution(prior):
    bot = _WriteBot()
    target = dict(_ROW, **prior)
    bot.recent_order_cancellations = [dict(target, execution_timestamp=executor._utc_ms())]
    zero = dict(_ROW, status="canceled", amount=1, filled=0, remaining=0)
    assert not bot._ws_order_update_is_self_echo([zero])
    assert executor.write_confirmation_surfaces(bot, target, "cancel", result=zero) == FULL


@pytest.mark.parametrize("action", ["create", "cancel"])
@pytest.mark.parametrize("changes", [
    {"info": {"cumExecQty": "0.1"}},
    {"info": {"fillSz": "0.1"}},
    {"info": {"filled": {"totalSz": "1"}}},
    {"remaining": 0.9},
    {"remaining": -1},
    {"amount": True},
])
def test_inconsistent_zero_needs_all_surfaces(action, changes):
    reply = dict(_ROW, status="open" if action == "create" else "canceled",
                 amount=1, filled=0, remaining=1)
    assert executor.write_confirmation_surfaces(
        _WriteBot(), _ROW, action, result={**reply, **changes}
    ) == FULL


@pytest.mark.parametrize("info", [
    {"amount": 1, "remaining": 0.4},
    {"remaining": 0.4},
    {"leavesQty": "0.5", "cumExecQty": "0"},
    {"filled": 0.3},
    {"filled": "NaN"},
])
def test_raw_quantity_conflict_survives_normalization(info):
    from exchanges.ccxt_bot import CCXTBot

    row = dict(_ROW, status="canceled", filled=0, remaining=1, amount=1, info=info)
    normalized = CCXTBot.__new__(CCXTBot)._normalize_order_update(row)
    assert normalized["_pb_order_update_requires_authoritative_refresh"] is True


def test_incremental_fill_does_not_replace_cumulative_execution():
    from fractions import Fraction
    from live.order_quantities import contradicts_filled

    row = dict(filled=0.5, remaining=0, amount=1, info={"fillSz": "0.1", "accFillSz": "0.5"})
    assert not contradicts_filled(row, Fraction("0.5"), status="canceled")
    row["info"]["fillSz"] = "0.6"
    assert contradicts_filled(row, Fraction("0.5"), status="canceled")
    row["info"] = {"accFillSz": "0.1"}
    assert contradicts_filled(row, Fraction("0.5"), status="canceled")


@pytest.mark.parametrize("raw_status", ["PartiallyFilled", "Filled", "Cancelled", "Rejected"])
def test_open_echo_cannot_hide_raw_status(raw_status):
    bot = _WriteBot()
    bot.recent_order_executions = [dict(_ROW, execution_timestamp=executor._utc_ms())]
    row = dict(_ROW, status="open", filled=0, remaining=1, amount=1,
               info={"orderStatus": raw_status})
    assert not bot._ws_order_update_is_self_echo([row])


@pytest.mark.parametrize("last_increment", [None, "0"])
@pytest.mark.parametrize("executed", ["0", "0.25", "1"])
def test_bitget_classic_cancel_echo_checks_cumulative_volume(executed, last_increment):
    import ccxt.pro as ccxt_pro
    from exchanges.bitget import BitgetBot

    bot = _WriteBot()
    bot.exchange = "bitget"
    bot.recent_order_cancellations = [dict(_ROW, execution_timestamp=executor._utc_ms())]
    market = dict(
        id="BTCUSDT", symbol=_ROW["symbol"], swap=True, type="swap",
        contract=True, linear=True, contractSize=1,
    )
    raw = dict(
        instId=market["id"], orderId=_ROW["id"], clientOid=_ROW["custom_id"],
        side="buy", tradeSide="open", posMode="hedge_mode", posSide="long",
        size="1", accBaseVolume=executed, price="100",
        orderType="limit", status="cancelled",
    )
    if last_increment is not None:
        raw["baseVolume"] = last_increment
    parsed = ccxt_pro.bitget().parse_ws_order(raw, market)
    update = BitgetBot.__new__(BitgetBot)._normalize_order_update(parsed)
    if last_increment is not None:
        assert update["filled"] == 0  # Last increment can be zero after an earlier fill.
    assert bot._ws_order_update_is_self_echo([update]) is (executed == "0")
    assert bot._cancel_result_requires_full_authoritative_confirmation(update) is (executed != "0")
