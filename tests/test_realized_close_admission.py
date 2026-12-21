import asyncio
import json
from fractions import Fraction
from types import MethodType, SimpleNamespace

import pytest
from ccxt.base.errors import InvalidOrder, NetworkError, OrderNotFound, RateLimitExceeded

from live import realized_close_admission as admission
from live.event_bus import LiveEvent, format_console_event
from live.freshness import ACCOUNT_SURFACES, FreshnessLedger
from live.reconciler import apply_order_match_tolerance, extract_order_reduce_only


@pytest.fixture
def native():
    from rust_utils import verify_loaded_runtime_extension

    if getattr(admission.native, "__is_stub__", False):
        pytest.skip("requires the real Rust close projector")
    verify_loaded_runtime_extension()
    return admission.native


def _close(symbol, *, pside, identifier, qty=1.0, order_type="grid"):
    return {
        "symbol": symbol,
        "position_side": pside,
        "side": "sell" if pside == "long" else "buy",
        "qty": qty,
        "price": 99.0 if pside == "long" else 101.0,
        "reduce_only": True,
        "type": "limit",
        "custom_id": identifier,
        "pb_order_type": f"close_{order_type}_{pside}",
    }


def _bot(connector_type=None):
    from passivbot import Passivbot

    connector_type = connector_type or Passivbot
    events = []
    ledger = FreshnessLedger()
    bot = SimpleNamespace(
        cca=SimpleNamespace(),
        _current_planning_snapshot=object(),
        _canonical_open_order_reduce_only=extract_order_reduce_only,
        _create_failure_guard=SimpleNamespace(),
        _ensure_freshness_ledger=lambda: ledger,
        _loss_gate_enabled=lambda: True,
        _pnls_manager=SimpleNamespace(
            get_events=lambda start_ms, end_ms: [
                event for event in events if start_ms <= event.timestamp <= end_ms
            ]
        ),
        _realized_loss_memory_diagnostics={"now": 1_000},
        open_orders={},
        live_value=lambda key: {
            "time_in_force": "post_only", "order_match_tolerance_fraction": 0.01,
        }[key],
        balance_raw=1000.0,
        get_exchange_time=lambda: 1_000,
    )
    bot.get_raw_balance = lambda: bot.balance_raw
    bot._limit_orders_are_post_only = MethodType(
        connector_type._limit_orders_are_post_only, bot
    )
    bot._create_order_is_post_only = MethodType(connector_type._create_order_is_post_only, bot)
    return bot, events


def _use_lookup_connector(bot, connector_type, **client_attributes):
    connector = connector_type.__new__(connector_type)
    bot.cca = connector.cca = SimpleNamespace(**client_attributes)
    bot.realized_close_lookup_routes = connector.realized_close_lookup_routes


def _bind(
    bot, orders, *, cap=0.001, enabled=True, balance=1000.0, drawdown=0.0, symbols=("A", "B"),
    post_only=True,
):
    exchange = {
        "qty_step": 0.1, "price_step": 0.1, "min_qty": 0.1, "min_cost": 0.0,
        "c_mult": 1.0, "maker_fee_fraction": 0.0, "taker_fee_fraction": 0.0,
    }
    indices = {symbol: index for index, symbol in enumerate(symbols)}
    symbols = [
        {
            "symbol": symbol, "symbol_idx": index, "exchange": exchange,
            "order_book": {"bid": 98.0, "ask": 102.0},
            "long": {"position": {"size": 5.0, "price": 100.0}},
            "short": {"position": {"size": -5.0, "price": 100.0}},
        }
        for symbol, index in indices.items()
    ]
    rows = [
        {
            "outcome": "admitted", "symbol_idx": indices[order["symbol"]],
            "pside": order["position_side"], "order_type": order["pb_order_type"],
            "final_qty": order["qty"], "price": order["price"],
            "execution_type": order["type"], "estimated_loss": order.get("loss", order["qty"]),
        }
        for order in orders
    ]
    if not hasattr(bot._current_planning_snapshot, "invalid_details"):
        bot._current_planning_snapshot = SimpleNamespace(
            symbols=tuple(indices), invalid_details=lambda *, now_ms: [],
        )
    bot.balance_raw = balance
    admission.bind(
        bot,
        {
            "global": {
                "loss_gate_enabled": enabled, "loss_gate_max_drawdown_fraction": cap,
                "realized_pnl_drawdown": drawdown, "limit_orders_post_only": post_only,
                "auto_unstuck_allowed": True,
            },
            "balance_raw": balance,
            "symbols": symbols,
        },
        rows,
        bot._current_planning_snapshot,
    )


def test_resting_close_reserves_other_symbol_and_side_until_fresh_plan(native):
    bot, _ = _bot()
    resting = _close("A", pside="long", identifier="old-a")
    replacement = _close("B", pside="short", identifier="new-b")
    bot.open_orders = {"A": [resting]}
    _bind(bot, [replacement])
    assert not admission.permits(bot, replacement)

    bot.open_orders = {}
    bot._current_planning_snapshot = object()
    assert not admission.permits(bot, replacement)
    _bind(bot, [replacement])
    assert admission.permits(bot, replacement)
    assert not admission.permits(bot, {**replacement, "type": "market"})
    assert not admission.permits(bot, {**replacement, "qty": 1.1})


def test_unresolved_cross_side_write_counts_once_when_exact_order_is_observed(native):
    bot, events = _bot()
    first = _close("A", pside="long", identifier="first")
    second = _close("B", pside="short", identifier="second")
    _bind(bot, [first])
    assert admission.permits(bot, first)
    admission.submitted(bot, first)
    _bind(bot, [second])
    assert not admission.permits(bot, second)

    events.append(SimpleNamespace(
        symbol="A", position_side="long", qty=-0.4,
        client_order_id="first", timestamp=1_001, id="partial-fill",
    ))
    bot.open_orders = {"A": [{**first, "amount": 1.0, "filled": 0.4, "remaining": 0.6}]}
    bot._realized_loss_memory_diagnostics = {"now": 1_002}
    replan = {**second, "qty": 0.1}
    _bind(bot, [replan], cap=0.0012, balance=999.6, drawdown=0.4)
    assert admission.permits(bot, replan)
    assert not bot._create_failure_guard.realized_close_attempts


@pytest.mark.parametrize("cap", [None, 0.0, 0.03])
def test_disabled_gate_preserves_normal_creates_and_owns_one_unstuck(native, cap):
    bot, _ = _bot()
    bot._loss_gate_enabled = lambda: False
    old = _close("A", pside="long", identifier="old-unstuck", order_type="unstuck")
    new = _close("B", pside="short", identifier="new-unstuck", order_type="unstuck")
    ordinary = _close("B", pside="short", identifier="ordinary")
    _bind(bot, [new], cap=cap, enabled=False)
    bot.open_orders = {"A": [old]}
    assert admission.permits(bot, ordinary)
    assert not admission.permits(bot, new)
    bot.open_orders = {}
    _bind(bot, [new], cap=cap, enabled=False)
    assert admission.permits(bot, new)


def test_bitunix_durable_transport_can_recheck_its_own_exact_attempt(native):
    bot, _ = _bot()
    order = _close("A", pside="long", identifier="submitted")
    _bind(bot, [order])
    bot.cca.ordinary_create_recovery = SimpleNamespace(error=False, attempts={"submitted": object()})
    assert admission.permits(bot, order)
    bot.cca.ordinary_create_recovery.attempts["other"] = object()
    assert not admission.permits(bot, order)


def test_native_overrun_funds_only_the_order_that_rounded_above_budget(native):
    bot, _ = _bot()
    resting = _close("A", pside="long", identifier="old", qty=0.9)
    first = _close("A", pside="long", identifier="first", qty=0.5)
    overrun = _close("B", pside="short", identifier="oversized", qty=10.0)
    _bind(bot, [first, overrun])
    bot.open_orders = {"A": [resting]}
    assert not admission.permits(bot, first)
    assert not admission.permits(bot, overrun)


@pytest.mark.asyncio
async def test_fake_connector_cancels_cross_symbol_reservation_before_replanning(native):
    import asyncio

    from exchanges.fake import FakeCCXTClient
    from live import hsl_live
    from live.executor import DeferredOrderCreation
    from passivbot import Passivbot

    bot, _ = _bot()
    a, b = "A/USDT:USDT", "B/USDT:USDT"
    old = _close(a, pside="long", identifier="old")
    replacement = _close(b, pside="short", identifier="new")
    bot.cca = FakeCCXTClient({
        "name": "cross_symbol_loss_reservation",
        "start_time": "2026-01-01T00:00:00Z",
        "symbols": {a: {}, b: {}},
        "timeline": [{"t": 0, "prices": {a: 98.0, b: 102.0}}],
        "account": {
            "balance": 1000.0,
            "positions": [
                {"symbol": a, "position_side": "long", "qty": 5.0, "price": 100.0},
                {"symbol": b, "position_side": "short", "qty": 5.0, "price": 100.0},
            ],
            "open_orders": [{**old, "id": "1", "amount": old["qty"]}],
        },
    })
    bot._hsl_live = SimpleNamespace(
        _write_lock=asyncio.Lock(), admit=lambda order, action=None: True
    )
    bot.add_to_recent_order_cancellations = lambda *_: None
    bot.log_order_action = lambda *_, **__: None
    bot._log_order_action_summary = lambda *_: None
    bot._orchestrator_uses_realized_pnl = lambda: True
    for name in (
        "did_create_order", "did_cancel_order",
        "_cancel_result_requires_full_authoritative_confirmation",
    ):
        setattr(bot, name, getattr(Passivbot, name).__get__(bot))
    bot._is_market_execution_order = Passivbot._is_market_execution_order
    bot.get_exchange_time = lambda: bot.cca.now_ms
    bot._realized_loss_memory_diagnostics = {"now": bot.cca.now_ms}
    confirmations = []

    def require_confirmation(surfaces):
        confirmations.append(set(surfaces))
        bot._current_planning_snapshot = object()

    bot._request_authoritative_confirmation = require_confirmation

    async def observe_orders():
        bot.open_orders = {}
        for order in await bot.cca.fetch_open_orders():
            order["position_side"] = order["info"]["positionSide"].lower()
            bot.open_orders.setdefault(order["symbol"], []).append(order)

    @hsl_live.connector_write("create")
    async def create(bot, order):
        return await bot.cca.create_order(
            order["symbol"], order["type"], order["side"], order["qty"], order["price"],
            params={
                "positionSide": order["position_side"].upper(),
                "reduceOnly": True, "clientOrderId": order["custom_id"],
            },
        )

    @hsl_live.connector_write("cancel")
    async def cancel(bot, order):
        return await bot.cca.cancel_order(order["id"], symbol=order["symbol"])

    await observe_orders()
    _bind(bot, [replacement], symbols=(a, b))
    assert isinstance(await create(bot, replacement), DeferredOrderCreation)
    assert not any(row["method"] == "create_order" for row in bot.cca.request_log)
    await cancel(bot, bot.open_orders[a][0])
    # A cancelled loss-spending close may have filled before cancellation.
    assert confirmations == [{"balance", "positions", "open_orders", "fills"}]
    assert isinstance(await create(bot, replacement), DeferredOrderCreation)
    await observe_orders()
    _bind(bot, [replacement], symbols=(a, b))
    assert (await create(bot, replacement))["clientOrderId"] == "new"
    writes = [
        (row["method"], row["symbol"])
        for row in bot.cca.request_log if row["method"] in ("create_order", "cancel_order")
    ]
    assert writes == [("cancel_order", a), ("create_order", b)]


def test_gate_rechecks_current_quote_receipt_at_transport(native):
    bot, _ = _bot()
    order = _close("A", pside="long", identifier="pending")
    _bind(bot, [order])
    assert admission.permits(bot, order)
    bot._current_planning_snapshot.invalid_details = lambda *, now_ms: [
        {"surface": "market", "reason": "expired_quote"},
    ]
    assert not admission.permits(bot, order)


@pytest.mark.parametrize("gate_enabled", [True, False])
@pytest.mark.parametrize("venue", ["binance", "bybit"])
@pytest.mark.asyncio
async def test_accepted_close_cancelled_before_open_order_observation(native, gate_enabled, venue):
    from exchanges.binance import BinanceBot
    from exchanges.bybit import BybitBot

    bot, _ = _bot()
    bot._loss_gate_enabled = lambda: gate_enabled
    initial = _close("A", pside="long", identifier="initial", order_type="unstuck")
    subsequent = _close("B", pside="short", identifier="next", order_type="unstuck")
    requests = []
    bot._trailing_fill_refresh_started_generation = 1

    async def lookup(order_id, symbol):
        requests.append((order_id, symbol))
        return {"id": order_id, "symbol": symbol, "status": "canceled", "filled": 0}

    async def terminal_history(symbol, since, limit, params):
        assert since is None and limit == 2
        return [await lookup(params["orderId"], symbol)]

    if venue == "bybit":
        _use_lookup_connector(
            bot, BybitBot, has={"fetchCanceledAndClosedOrders": True},
            fetch_canceled_and_closed_orders=terminal_history,
        )
    else:
        _use_lookup_connector(bot, BinanceBot, has={"fetchOrder": True}, fetch_order=lookup)
    confirmations = []
    bot._request_authoritative_confirmation = (
        lambda surfaces, *, min_epoch: confirmations.append((surfaces, min_epoch))
    )
    _bind(bot, [initial], enabled=gate_enabled)
    assert admission.permits(bot, initial)
    admission.submitted(bot, initial)
    admission.result(bot, initial, response={"id": "123", "status": "open"})
    _bind(bot, [subsequent], enabled=gate_enabled)
    assert not admission.permits(bot, subsequent)

    await admission.recover(bot)
    assert requests == [("123", "A")]
    assert confirmations == [(ACCOUNT_SURFACES, 1)]
    assert not admission.permits(bot, subsequent)
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    for surface in ACCOUNT_SURFACES - {"fills"}:
        ledger.stamp(surface, now_ms=1_001)
    assert not admission.permits(bot, subsequent)
    ledger.stamp("fills", now_ms=1_001)
    bot._hsl_fill_capture_interval = (1_000, 1_001)
    bot._trailing_fill_refresh_generation = 1
    assert not admission.permits(bot, subsequent)
    bot._trailing_fill_refresh_generation = 2
    assert admission.permits(bot, subsequent)
    assert not bot._create_failure_guard.realized_close_attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [TimeoutError(), InvalidOrder("client order index already exists")])
async def test_ambiguous_close_history_requires_exact_identity_and_complete_fills(
    native, monkeypatch, error
):
    bot, events = _bot()
    initial = _close("A", pside="long", identifier="initial")
    subsequent = _close("B", pside="short", identifier="next")
    now = [0.0]
    monkeypatch.setattr(admission, "time", SimpleNamespace(monotonic=lambda: now[0]))
    confirmations = []
    bot._request_authoritative_confirmation = (
        lambda surfaces, *, min_epoch: confirmations.append((surfaces, min_epoch))
    )
    diagnostics = []
    bot._emit_live_event = lambda event_type, **event: diagnostics.append((event_type, event))
    requests = []

    async def lookup(order_id, symbol, params):
        requests.append((order_id, symbol, params))
        raise OrderNotFound("not seen")

    async def history(symbol, since, limit):
        requests.append((symbol, since, limit))
        return [
            {"id": "unrelated", "symbol": "A", "clientOrderId": "other",
             "status": "canceled", "filled": 0.0},
            {"id": "123", "symbol": "A", "clientOrderId": "initial",
             "status": "canceled", "filled": 0.3},
        ]

    from exchanges.okx import OKXBot

    _use_lookup_connector(
        bot, OKXBot, has={"fetchOrder": True, "fetchClosedOrders": True},
        fetch_order=lookup, fetch_closed_orders=history,
    )
    _bind(bot, [initial])
    admission.submitted(bot, initial)
    admission.result(bot, initial, error=error)
    _bind(bot, [subsequent])
    await admission.recover(bot)
    await admission.recover(bot)
    assert requests == [(None, "A", {"clientOrderId": "initial"})]
    assert not confirmations
    assert len(diagnostics) == 1
    event_type, event = diagnostics[0]
    assert event_type == "risk.realized_close_recovery"
    assert event["reason_code"] == "realized_close_order_evidence_unavailable"
    assert event["data"] == {"pending_count": 1}
    console = format_console_event(LiveEvent(event_type, **event))
    assert console.startswith("[risk]")
    assert "pending=1" in console
    assert not admission.permits(bot, subsequent)

    now[0] += 5.0
    await admission.recover(bot)
    assert requests[-1] == ("A", 0, 50)
    assert confirmations == [(ACCOUNT_SURFACES, 1)]
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    for surface in ACCOUNT_SURFACES:
        ledger.stamp(surface, now_ms=1_002)
    bot._hsl_fill_capture_interval = (1_001, 1_002)
    bot._trailing_fill_refresh_generation = 1
    assert not admission.permits(bot, subsequent)

    events.append(SimpleNamespace(
        symbol="A", position_side="long", qty=-(0.1 + 0.2), client_order_id="",
        raw=[{"data": {"id": "trade-1", "order": "123"}}],
        timestamp=995, id="trade-1",
    ))
    bot._realized_loss_memory_diagnostics = {"now": 1_002}
    _bind(bot, [subsequent], cap=0.002)
    assert admission.permits(bot, subsequent)
    assert not bot._create_failure_guard.realized_close_attempts


def test_unstuck_working_by_venue_id_retains_attribution_when_client_id_is_missing(native):
    bot, _ = _bot()
    bot._loss_gate_enabled = lambda: False
    initial = _close("A", pside="long", identifier="initial", order_type="unstuck")
    subsequent = _close("B", pside="short", identifier="next", order_type="unstuck")
    _bind(bot, [initial], enabled=False)
    admission.submitted(bot, initial)
    admission.result(bot, initial, response={"id": "123", "status": "open"})
    working = {**initial, "id": "123", "custom_id": "", "pb_order_type": ""}
    bot.open_orders = {"A": [working]}
    _bind(bot, [subsequent], enabled=False)
    assert not admission.permits(bot, subsequent)
    assert not admission.permits(bot, subsequent)
    assert bot._create_failure_guard.realized_close_attempts


@pytest.mark.parametrize("error_type", [RateLimitExceeded, NetworkError])
@pytest.mark.asyncio
async def test_recovery_lookup_preserves_owner_backpressure(native, error_type):
    bot, _ = _bot()
    initial = _close("A", pside="long", identifier="initial")
    _bind(bot, [initial])
    admission.submitted(bot, initial)
    admission.result(bot, initial, error=TimeoutError())

    async def lookup(*args):
        error = error_type("busy")
        if error_type is NetworkError:
            error.retry_after_seconds = 10.0
        raise error

    from exchanges.okx import OKXBot

    _use_lookup_connector(bot, OKXBot, has={"fetchOrder": True}, fetch_order=lookup)
    with pytest.raises(error_type, match="busy"):
        await admission.recover(bot)
    assert bot._create_failure_guard.realized_close_attempts


@pytest.mark.parametrize(
    "ideal_price,resting_price,order_type,expected_matches",
    [
        (100.2, 100.1, "grid", 1),
        (100.2, 99.9, "grid", 0),
        (99.9, 100.2, "grid", 0),
        (100.2, 100.1, "unstuck", 0),
    ],
)
def test_order_match_tolerance_uses_both_close_projections(
    native, ideal_price, resting_price, order_type, expected_matches
):
    bot, _ = _bot()
    ideal = {
        **_close("A", pside="long", identifier="ideal", order_type=order_type),
        "price": ideal_price, "loss": max(0, 100.0 - ideal_price),
    }
    resting = {
        **_close("A", pside="long", identifier="resting", order_type=order_type),
        "price": resting_price, "remaining": 1.0,
    }
    _bind(bot, [ideal])
    cancels, creates, matches = apply_order_match_tolerance(bot, [resting], [ideal])
    assert matches == expected_matches
    assert cancels == ([] if expected_matches else [resting])
    assert creates == ([] if expected_matches else [ideal])


def test_allocation_validation_uses_global_market_slippage(native):
    exchange = {
        "qty_step": 0.1, "price_step": 0.1, "min_qty": 0.1, "min_cost": 0.0,
        "c_mult": 1.0, "maker_fee_fraction": 0.0, "taker_fee_fraction": 0.0,
    }
    order_book = {"bid": 99.0, "ask": 101.0}
    position = {"size": 5.0, "price": 100.0}
    symbol = {
        "symbol_idx": 0, "order_book": order_book, "exchange": exchange,
        "long": {"position": position},
    }
    order = {
        "symbol_idx": 0, "pside": "long", "order_type": "close_grid_long",
        "qty": -1.0, "price": 99.0, "execution_type": "market",
    }
    policy = {
        "loss_gate_enabled": True, "loss_gate_max_drawdown_fraction": 0.03,
        "limit_orders_post_only": False, "market_order_slippage_fraction": 0.01,
    }
    row = {
        **order, "proposed_qty": -1.0, "final_qty": -1.0, "execution_price": 98.0,
        "proposed_loss": 2.0, "estimated_loss": 2.0,
        "outcome": "admitted", "binding_cap": None, "headroom_before": None,
        "headroom_after": None, "overshoot": 0.0, "reason": "admitted",
        "loss_gate_enabled": True, "loss_gate_max_drawdown_fraction": 0.03,
    }
    admission.validate_allocations([row], [order], {"global": policy, "symbols": [symbol]})


@pytest.mark.parametrize(
    "problem, reason, pending_count, gate_enabled",
    [
        ("duplicate_order", "realized_close_duplicate_exchange_order_id", 2, True),
        ("fill_identity", "realized_close_conflicting_fill_identity", 1, True),
        ("coalesced_fill", "realized_close_ambiguous_fill_identity", 1, True),
        ("coalesced_without_ack_id", "realized_close_ambiguous_fill_identity", 1, True),
        ("fill_quantity", "realized_close_conflicting_fill_quantity", 1, True),
        ("fill_quantity", "realized_close_conflicting_fill_quantity", 1, False),
    ],
)
def test_unresolved_reservation_evidence_defers_with_bounded_warning(
    native, monkeypatch, problem, reason, pending_count, gate_enabled
):
    bot, fills = _bot()
    bot._loss_gate_enabled = lambda: gate_enabled
    now = [10.0]
    diagnostics = []
    monkeypatch.setattr(admission, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def emit(event_type, **event):
        diagnostic = LiveEvent(event_type, **event)
        diagnostics.append(diagnostic)
        return diagnostic

    bot._emit_live_event = emit
    initial = _close(
        "A", pside="long", identifier="initial",
        order_type="grid" if gate_enabled else "unstuck",
    )
    next_order = _close("B", pside="short", identifier="next", order_type="unstuck")
    _bind(bot, [initial], cap=0.01, enabled=gate_enabled)
    admission.submitted(bot, initial)
    response = {"status": "open"}
    if problem != "coalesced_without_ack_id":
        response["id"] = "venue-private-id"
    admission.result(bot, initial, response=response)
    if problem == "duplicate_order":
        duplicate = {**initial, "custom_id": "duplicate"}
        admission.submitted(bot, duplicate)
        admission.result(bot, duplicate, response={"id": "venue-private-id", "status": "open"})
    else:
        order_ids = {
            "fill_identity": ["other"],
            "coalesced_fill": ["venue-private-id", "other"],
            "coalesced_without_ack_id": ["venue-private-id", "other"],
            "fill_quantity": ["venue-private-id"],
        }[problem]
        fills.append(SimpleNamespace(
            symbol="A", position_side="long", client_order_id="initial",
            id="fill-1", timestamp=1_000,
            qty=-1.2 if problem == "fill_quantity" else -0.1,
            raw=[{"data": {"order": order_id}} for order_id in order_ids],
        ))
    _bind(bot, [next_order], cap=0.01, enabled=gate_enabled)

    assert not admission.permits(bot, next_order)
    assert not admission.permits(bot, next_order)
    now[0] += 299.0
    assert not admission.permits(bot, next_order)
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.event_type == "risk.realized_close_recovery"
    assert diagnostic.level == "warning"
    assert diagnostic.status == "deferred"
    assert diagnostic.reason_code == reason
    assert diagnostic.data == {"pending_count": pending_count}
    assert diagnostic.symbol == (None if problem == "duplicate_order" else "unknown")
    formatted = format_console_event(diagnostic)
    assert reason in formatted
    assert f"pending={pending_count}" in formatted
    assert "venue-private-id" not in formatted
    assert len(bot._create_failure_guard.realized_close_attempts) == pending_count

    now[0] += 1.0
    assert not admission.permits(bot, next_order)
    assert len(diagnostics) == 2


def test_exact_terminal_fill_awaits_freshness_without_contradiction_warning(native):
    bot, fills = _bot()
    diagnostics = []
    bot._emit_live_event = lambda event_type, **event: diagnostics.append((event_type, event))
    bot._request_authoritative_confirmation = lambda *args, **kwargs: None
    initial = _close("A", pside="long", identifier="initial")
    next_order = _close("B", pside="short", identifier="next", order_type="unstuck")
    _bind(bot, [initial], cap=0.01)
    admission.submitted(bot, initial)
    admission.result(bot, initial, response={"status": "filled", "filled": 1.0})
    fills.append(SimpleNamespace(
        symbol="A", position_side="long", client_order_id="initial",
        id="fill-1", qty=-1.0, timestamp=1_000,
    ))
    _bind(bot, [next_order], cap=0.01)

    assert not admission.permits(bot, next_order)
    assert not diagnostics
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    for surface in ACCOUNT_SURFACES:
        ledger.stamp(surface, now_ms=1_001)
    bot._hsl_fill_capture_interval = (1_000, 1_001)
    bot._trailing_fill_refresh_generation = 1
    assert admission.permits(bot, next_order)


@pytest.mark.parametrize(
    "issue, reason",
    [
        ("reduce_only", "realized_close_unknown_reduce_only"),
        ("quantity", "realized_close_missing_remaining_qty"),
        ("client_id", "realized_close_duplicate_client_order_id"),
        ("side", "realized_close_conflicting_resting_side"),
        ("execution_type", "realized_close_unknown_resting_execution_type"),
        ("missing_type", "realized_close_unknown_resting_execution_type"),
        ("bad_price", "realized_close_invalid_resting_order"),
    ],
)
def test_resting_close_evidence_defers_with_bounded_warning(native, monkeypatch, issue, reason):
    bot, _ = _bot()
    now = [10.0]
    diagnostics = []
    monkeypatch.setattr(admission, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def emit(event_type, **event):
        diagnostic = LiveEvent(event_type, **event)
        diagnostics.append(diagnostic)
        return diagnostic

    bot._emit_live_event = emit
    resting_symbol = "BTC/USDT:USDT"
    resting = _close(resting_symbol, pside="long", identifier="venue-private-id")
    bot.open_orders[resting_symbol] = [resting]
    if issue == "reduce_only":
        resting.pop("reduce_only")
    elif issue == "quantity":
        resting.pop("qty")
    elif issue == "client_id":
        bot.open_orders[resting_symbol].append({**resting, "price": 98.9})
    elif issue == "side":
        resting["side"] = "buy"
    elif issue == "bad_price":
        resting["price"] = float("nan")
    else:
        resting["type"] = "market" if issue == "execution_type" else None
    proposed = _close("B", pside="short", identifier="next")
    _bind(bot, [proposed], cap=0.01, symbols=(resting_symbol, "B"))

    assert not admission.permits(bot, proposed)
    assert not admission.permits(bot, proposed)
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.event_type == "risk.realized_close_recovery"
    assert diagnostic.level == "warning"
    assert diagnostic.reason_code == reason
    assert diagnostic.symbol == resting_symbol
    assert diagnostic.data == {"pending_count": 0}
    assert "venue-private-id" not in format_console_event(diagnostic)

    now[0] += 300.0
    assert not admission.permits(bot, proposed)
    assert len(diagnostics) == 2


@pytest.mark.parametrize("pside", ["long", "short"])
def test_proven_profit_bypasses_missing_and_stale_allocation(pside):
    bot, _ = _bot()
    bot.positions = {"A": {pside: {"size": 1 if pside == "long" else -1, "price": 100}}}
    bot.price_steps = {"A": 0.1}
    bot._get_exchange_fee_fractions = lambda _: (0.001, 0.002)
    close = _close("A", pside=pside, identifier="profitable")
    close["price"] = 101 if pside == "long" else 99
    assert admission.permits(bot, close)
    admission.submitted(bot, close)
    assert not admission._attempts(bot)

    # At the displayed price the margin is positive, but rounding to the
    # exchange tick and charging fees can remove it.
    close["price"] = 100.401 if pside == "long" else 99.601
    assert not admission.permits(bot, close)
    close["price"] = 101 if pside == "long" else 99
    assert not admission.permits(
        bot, dict(close, pb_order_type=f"close_unstuck_{pside}")
    )
    assert not admission.permits(bot, dict(close, type="market"))


def _kucoin_bot():
    from exchanges.kucoin import KucoinBot

    # KuCoin submits GTC limits even when time_in_force is post_only.
    bot, events = _bot(KucoinBot)
    assert bot.live_value("time_in_force") == "post_only"
    assert bot._limit_orders_are_post_only() is False
    return bot, events


@pytest.mark.parametrize("pside", ["long", "short"])
def test_kucoin_gtc_take_profit_is_not_proven_passive(pside):
    bot, _ = _kucoin_bot()
    bot.positions = {"A": {pside: {"size": 1 if pside == "long" else -1, "price": 100}}}
    bot.price_steps = {"A": 0.1}
    bot._get_exchange_fee_fractions = lambda _: (0.001, 0.002)
    close = _close("A", pside=pside, identifier="profitable")
    close["price"] = 101 if pside == "long" else 99

    assert not admission.proven_profitable_passive_close(bot, close)
    # Without the passive-profit bypass, a missing allocation fails closed.
    assert not admission.permits(bot, close)
    bot._realized_close_allocation = None
    bot._loss_gate_enabled = lambda: False
    admission.submitted(bot, dict(close, pb_order_type=f"close_unstuck_{pside}"))
    (attempt,) = admission._attempts(bot).values()
    assert attempt.post_only is False


def test_kucoin_allocation_binds_connector_submission_policy(native):
    bot, _ = _kucoin_bot()
    close = _close("A", pside="long", identifier="kucoin")
    _bind(bot, [close], post_only=True)
    assert bot._realized_close_allocation.post_only is True
    assert not admission.permits(bot, close)

    _bind(bot, [close], post_only=False)
    assert bot._realized_close_allocation.post_only is False
    assert admission.permits(bot, close)
    admission.submitted(bot, close)
    (attempt,) = admission._attempts(bot).values()
    assert attempt.post_only is False


@pytest.mark.asyncio
async def test_unresolved_reservation_expires_with_distinct_clean_pairs(
    native, monkeypatch
):
    from fractions import Fraction
    from live.event_bus import EventTypes

    bot, _ = _bot()
    ledger = bot._ensure_freshness_ledger()
    bot._authoritative_pending_confirmations = {}
    bot.fetched_open_orders = []
    fills = []
    bot._pnls_manager = SimpleNamespace(
        get_coverage_status=lambda **_: {"ready": True},
        get_events=lambda **_: list(fills),
    )
    events = []
    bot._emit_live_event = lambda name, **fields: events.append((name, fields))
    elapsed = 0
    monkeypatch.setattr(admission.time, "monotonic", lambda: elapsed)
    attempt = admission.SubmittedClose(
        "A",
        "long",
        "old",
        Fraction(1),
        Fraction(2),
        98,
        "limit",
        True,
        False,
        1000,
        "old",
        submission_complete=True,
        completed_ms=1100,
        submitted_monotonic=0,
    )
    attempts = admission._attempts(bot)
    attempts[("A", "old")] = attempt

    def refresh(ms, *, fill=True):
        ledger.begin_epoch()
        ledger.stamp("open_orders", now_ms=ms + 2)
        if fill:
            ledger.stamp("fills", now_ms=ms + 1)
            bot._hsl_fill_capture_interval = ms, ms + 1

    for ms in (1200, 1300, 1400):
        refresh(ms)
        await admission.recover(bot)
    assert attempt.absence.clean_refreshes == 3
    assert attempts
    elapsed = 601
    # Matching authoritative execution evidence defeats age and clean count.
    fills[:] = [
        SimpleNamespace(symbol="A", position_side="long", client_order_id="old")
    ]
    refresh(1500)
    await admission.recover(bot)
    assert attempts and attempt.absence.clean_refreshes == 0
    fills.clear()
    refresh(1600)
    await admission.recover(bot)
    refresh(1700, fill=False)
    await admission.recover(bot)
    assert attempt.absence.clean_refreshes == 1
    refresh(1800)
    await admission.recover(bot)
    assert attempts
    refresh(1900)
    await admission.recover(bot)
    assert not attempts
    [alarm] = [
        row
        for name, row in events
        if name == EventTypes.REALIZED_CLOSE_RESERVATION_EXPIRED
    ]
    assert alarm["level"] == "warning"
    assert (alarm["symbol"], alarm["pside"]) == ("A", "long")
    assert alarm["data"] == {
        "age_seconds": 601, "clean_refreshes": 3, "expiry": "clean_refreshes"
    }


@pytest.mark.parametrize("pside, side, qty", [("long", "sell", -1.0), ("short", "buy", 1.0)])
def test_client_id_less_unrelated_activity_preserves_clean_refreshes(pside, side, qty):
    bot, _ = _bot()
    ledger = bot._ensure_freshness_ledger()
    bot._authoritative_pending_confirmations = {}
    entry_side = "buy" if side == "sell" else "sell"
    bot.fetched_open_orders = [{"symbol": "A", "position_side": pside, "side": entry_side}]
    related = dict(symbol="A", position_side=pside, client_order_id="", side=side, qty=qty)
    fills = [
        SimpleNamespace(**related, timestamp=999),
        SimpleNamespace(**{**related, "side": entry_side, "qty": -qty}, timestamp=1100),
        SimpleNamespace(**{**related, "qty": -qty}, timestamp=1100),
        SimpleNamespace(**{**related, "symbol": "B"}, timestamp=1100),
    ]
    bot._pnls_manager = SimpleNamespace(
        get_coverage_status=lambda **_: {"ready": True},
        get_events=lambda **_: fills,
    )
    absence = admission.AbsenceEvidence()

    def observe(now):
        ledger.begin_epoch()
        ledger.stamp("open_orders", now_ms=now + 1)
        ledger.stamp("fills", now_ms=now + 1)
        return absence.observe(
            bot, fill_interval=(now, now + 1), refresh_after_ms=1100,
            since_ms=0, symbol="A", pside=pside, client_id="submitted",
            exchange_id="known", submitted_close_at_ms=1000,
        )

    assert not observe(1200)
    assert not observe(1300)
    assert observe(1400)
    assert absence.clean_refreshes == 3
    fills.append(SimpleNamespace(**related, timestamp=1000))
    assert not observe(1500)
    assert absence.clean_refreshes == 0
    fills[-1] = SimpleNamespace(
        **related, timestamp=999, raw=[{"data": {"order": "known"}}]
    )
    assert not observe(1600)
    assert absence.clean_refreshes == 0


@pytest.mark.asyncio
async def test_unresolved_reservation_hard_ttl_releases_with_unready_fill_coverage(native, monkeypatch):
    from live.event_bus import EventTypes

    bot, _ = _bot()
    ledger = bot._ensure_freshness_ledger()
    bot._authoritative_pending_confirmations = {}
    bot.fetched_open_orders = []
    bot._pnls_manager = SimpleNamespace(
        get_coverage_status=lambda **_: {"ready": False},
        get_events=lambda **_: [],
    )
    events = []
    bot._emit_live_event = lambda name, **fields: events.append(LiveEvent(name, **fields))
    first = _close("A", pside="long", identifier="first", order_type="unstuck")
    second = _close("B", pside="short", identifier="second", order_type="unstuck")
    _bind(bot, [first], cap=0.01)
    admission.submitted(bot, first)
    admission.result(bot, first, response={"status": "open"})
    [attempt] = admission._attempts(bot).values()
    ledger.begin_epoch()
    for surface in ("open_orders", "fills"):
        ledger.stamp(surface, now_ms=attempt.completed_ms + 2)
    bot._hsl_fill_capture_interval = attempt.completed_ms + 1, attempt.completed_ms + 2
    _bind(bot, [second], cap=0.01)
    assert not admission.permits(bot, second)

    elapsed = admission.RESERVATION_MAX_AGE_SECONDS - 1
    monkeypatch.setattr(admission, "time", SimpleNamespace(monotonic=lambda: elapsed))
    attempt.submitted_monotonic = 0
    await admission.recover(bot)
    assert attempt.absence.clean_refreshes == 0
    assert admission._attempts(bot)
    elapsed += 1
    await admission.recover(bot)
    assert not admission._attempts(bot)
    assert admission.permits(bot, second)
    [alarm] = [event for event in events if event.event_type == EventTypes.REALIZED_CLOSE_RESERVATION_EXPIRED]
    assert (alarm.symbol, alarm.pside, alarm.level) == ("A", "long", "warning")
    assert alarm.data == {"age_seconds": elapsed, "clean_refreshes": 0, "expiry": "hard_ttl"}
    assert "expiry=hard_ttl" in format_console_event(alarm)


@pytest.mark.parametrize("positive_evidence", ["working", "terminal"])
def test_hard_ttl_preserves_reservations_with_positive_exchange_evidence(positive_evidence):
    bot, _ = _bot()
    order = _close("A", pside="long", identifier="first")
    attempt = admission.SubmittedClose(
        "A", "long", "first", Fraction(1), Fraction(2), order["price"],
        "limit", True, False, 1000, "first", submission_complete=True,
        completed_ms=1100, submitted_monotonic=0,
    )
    attempts = {("A", "first"): attempt}
    if positive_evidence == "working":
        bot.open_orders = {"A": [order]}
    else:
        attempt.terminal_fill_qty = Fraction(1)
    admission._expire_unresolved(bot, attempts, now=admission.RESERVATION_MAX_AGE_SECONDS)
    assert attempts == {("A", "first"): attempt}


def _projection(native, *, pside, qty, price, position, exchange, order_book, enabled, cap):
    return json.loads(native.project_close_reservation_json(json.dumps({
        "pside": pside,
        "qty": qty,
        "price": price,
        "execution_type": "limit",
        "post_only": True,
        "position": position,
        "order_book": order_book,
        "exchange": exchange,
        "market_order_slippage_fraction": 0.0,
        "loss_gate_enabled": enabled,
        "loss_gate_max_drawdown_fraction": cap,
    }, allow_nan=False)))


def _executable_bot(gate_enabled):
    bot, _events = _bot()
    bot.balance_raw = 1_000_000.0
    bot._loss_gate_enabled = lambda: gate_enabled
    bot._current_planning_snapshot = SimpleNamespace(
        symbols=("A",), invalid_details=lambda *, now_ms: [],
    )
    return bot


def _symbol_inputs(*, position, exchange, order_book, enabled, cap):
    return {
        "global": {
            "loss_gate_enabled": enabled,
            "loss_gate_max_drawdown_fraction": cap,
            "realized_pnl_drawdown": 0.0,
            "limit_orders_post_only": True,
            "auto_unstuck_allowed": True,
            "market_order_slippage_fraction": 0.0,
        },
        "balance_raw": 1_000_000.0,
        "symbols": [{
            "symbol": "A",
            "symbol_idx": 0,
            "exchange": exchange,
            "order_book": order_book,
            "long": {"position": position["long"]},
            "short": {"position": position["short"]},
        }],
    }


@pytest.mark.parametrize(
    ("pside", "kind", "gate_enabled", "executable_price"),
    [
        ("long", "unstuck", True, 12_346.0),
        ("short", "unstuck", True, 12_345.0),
        ("long", "unstuck", False, 12_346.0),
        ("short", "unstuck", False, 12_345.0),
        ("long", "grid", True, 12_346.0),
        ("short", "grid", True, 12_345.0),
    ],
)
def test_hyperliquid_close_allocation_uses_sigfig_price(
    native, pside, kind, gate_enabled, executable_price
):
    from exchanges.hyperliquid import HyperliquidBot

    native_price = 12_345.6
    signed_qty = -1.0 if pside == "long" else 1.0
    exchange = {
        "qty_step": 0.001, "price_step": 0.001, "min_qty": 0.001, "min_cost": 0.0,
        "c_mult": 1.0, "maker_fee_fraction": 0.0, "taker_fee_fraction": 0.0,
    }
    order_book = {"bid": 12_000.0, "ask": 13_000.0}
    position = {
        "long": {"size": 5.0, "price": 20_000.0},
        "short": {"size": -5.0, "price": 10_000.0},
    }
    cap = 0.5
    bot = _executable_bot(gate_enabled)
    bot.n_decimal_places = 6
    bot.n_significant_figures = 5
    bot.price_steps = {"A": 0.001}
    bot._venue_executable_price = HyperliquidBot._venue_executable_price.__get__(
        bot, HyperliquidBot
    )
    order = _close("A", pside=pside, identifier=f"{kind}-{pside}", qty=1.0, order_type=kind)
    order["price"] = native_price
    submitted = dict(order)
    row = {
        "outcome": "admitted",
        "symbol_idx": 0,
        "pside": pside,
        "order_type": order["pb_order_type"],
        "final_qty": signed_qty,
        "price": native_price,
        "execution_type": "limit",
        "estimated_loss": 0.0,
    }
    inputs = _symbol_inputs(
        position=position, exchange=exchange, order_book=order_book,
        enabled=gate_enabled, cap=cap,
    )
    adjusted = admission.allocations_for_executable_orders(
        bot, inputs, [row], {"A": [submitted]}
    )
    admission.bind(bot, inputs, adjusted, bot._current_planning_snapshot)

    native_loss = _projection(
        native, pside=pside, qty=signed_qty, price=native_price,
        position=position[pside], exchange=exchange, order_book=order_book,
        enabled=gate_enabled, cap=cap,
    )["estimated_loss"]
    executable_loss = _projection(
        native, pside=pside, qty=signed_qty, price=executable_price,
        position=position[pside], exchange=exchange, order_book=order_book,
        enabled=gate_enabled, cap=cap,
    )["estimated_loss"]
    assert submitted["price"] == native_price
    assert native_loss > executable_loss
    asyncio.run(HyperliquidBot._finalize_exchange_ideal_orders(bot, {"A": [submitted]}))
    assert submitted["price"] == executable_price
    stored = bot._realized_close_allocation.losses[admission._order_key(submitted)]
    assert stored == Fraction(executable_loss)
    assert stored < Fraction(native_loss)
    assert admission.permits(bot, submitted)
    assert not admission.permits(bot, {**submitted, "price": native_price})
    assert not admission.permits(bot, {**submitted, "qty": submitted["qty"] + 1.0})


def test_matching_executable_close_keeps_native_loss(native):
    bot = _executable_bot(True)
    bot._venue_executable_price = lambda symbol, side, price: price
    order = _close("A", pside="long", identifier="same", qty=1.0)
    exchange = {
        "qty_step": 0.1, "price_step": 0.1, "min_qty": 0.1, "min_cost": 0.0,
        "c_mult": 1.0, "maker_fee_fraction": 0.0, "taker_fee_fraction": 0.0,
    }
    order_book = {"bid": 90.0, "ask": 110.0}
    position = {
        "long": {"size": 5.0, "price": 100.0},
        "short": {"size": -5.0, "price": 100.0},
    }
    row = {
        "outcome": "admitted", "symbol_idx": 0, "pside": "long",
        "order_type": order["pb_order_type"], "final_qty": -1.0, "price": order["price"],
        "execution_type": "limit", "estimated_loss": 1.25,
    }
    inputs = _symbol_inputs(
        position=position, exchange=exchange, order_book=order_book, enabled=True, cap=0.5,
    )
    adjusted = admission.allocations_for_executable_orders(bot, inputs, [row], {"A": [order]})
    admission.bind(bot, inputs, adjusted, bot._current_planning_snapshot)
    assert order["price"] == 99.0
    assert bot._realized_close_allocation.losses[admission._order_key(order)] == Fraction(1.25)


def test_trimmed_reduce_only_close_reserves_submitted_quantity(native):
    bot = _executable_bot(True)
    bot._venue_executable_price = lambda symbol, side, price: price
    order = _close("A", pside="long", identifier="trimmed", qty=1.0)
    exchange = {
        "qty_step": 0.001, "price_step": 0.1, "min_qty": 0.001, "min_cost": 0.0,
        "c_mult": 1.0, "maker_fee_fraction": 0.0, "taker_fee_fraction": 0.0,
    }
    order_book = {"bid": 90.0, "ask": 110.0}
    position = {
        "long": {"size": 5.0, "price": 150.0},
        "short": {"size": -5.0, "price": 50.0},
    }
    cap = 0.5
    row = {
        "outcome": "admitted", "symbol_idx": 0, "pside": "long",
        "order_type": order["pb_order_type"], "final_qty": -2.0, "price": order["price"],
        "execution_type": "limit", "estimated_loss": 0.0,
    }
    inputs = _symbol_inputs(
        position=position, exchange=exchange, order_book=order_book, enabled=True, cap=cap,
    )
    adjusted = admission.allocations_for_executable_orders(bot, inputs, [row], {"A": [order]})
    admission.bind(bot, inputs, adjusted, bot._current_planning_snapshot)
    expected = _projection(
        native, pside="long", qty=-1.0, price=order["price"],
        position=position["long"], exchange=exchange, order_book=order_book,
        enabled=True, cap=cap,
    )["estimated_loss"]
    full = _projection(
        native, pside="long", qty=-2.0, price=order["price"],
        position=position["long"], exchange=exchange, order_book=order_book,
        enabled=True, cap=cap,
    )["estimated_loss"]
    stored = bot._realized_close_allocation.losses[admission._order_key(order)]
    assert stored == Fraction(expected)
    assert stored < Fraction(full)
    assert admission.permits(bot, order)
    assert not admission.permits(bot, {**order, "qty": 2.0})


def test_collapsed_hyperliquid_prices_fail_closed(native):
    from exchanges.hyperliquid import HyperliquidBot

    bot = _executable_bot(True)
    bot.n_decimal_places = 6
    bot.n_significant_figures = 5
    bot.price_steps = {"A": 0.001}
    bot._venue_executable_price = HyperliquidBot._venue_executable_price.__get__(
        bot, HyperliquidBot
    )
    exchange = {
        "qty_step": 0.001, "price_step": 0.001, "min_qty": 0.001, "min_cost": 0.0,
        "c_mult": 1.0, "maker_fee_fraction": 0.0, "taker_fee_fraction": 0.0,
    }
    order_book = {"bid": 12_000.0, "ask": 13_000.0}
    position = {
        "long": {"size": 5.0, "price": 20_000.0},
        "short": {"size": -5.0, "price": 10_000.0},
    }
    inputs = _symbol_inputs(
        position=position, exchange=exchange, order_book=order_book, enabled=True, cap=0.5,
    )
    orders = []
    rows = []
    for price in (12_345.6, 12_345.4):
        order = _close("A", pside="long", identifier=str(price), qty=1.0, order_type="unstuck")
        order["price"] = price
        orders.append(order)
        rows.append({
            "outcome": "admitted", "symbol_idx": 0, "pside": "long",
            "order_type": order["pb_order_type"], "final_qty": -1.0, "price": price,
            "execution_type": "limit", "estimated_loss": 1.0,
        })
    adjusted = admission.allocations_for_executable_orders(bot, inputs, rows, {"A": orders})
    admission.bind(bot, inputs, adjusted, bot._current_planning_snapshot)
    assert [order["price"] for order in orders] == [12_345.6, 12_345.4]
    assert all(row["price"] != 12_346.0 for row in adjusted)
    asyncio.run(HyperliquidBot._finalize_exchange_ideal_orders(bot, {"A": orders}))
    assert [order["price"] for order in orders] == [12_346.0, 12_346.0]
    assert all(not admission.permits(bot, order) for order in orders)


@pytest.mark.parametrize(
    (
        "pside",
        "native_price",
        "once",
        "twice",
        "entry_side",
        "entry_native",
        "entry_once",
        "entry_twice",
    ),
    [
        ("long", 512.07, 512.08, 512.09, "buy", 145.395, 145.39, 145.38),
        ("long", 16.19512, 16.196, 16.197, "sell", 512.07, 512.08, 512.09),
        ("short", 145.395, 145.39, 145.38, "sell", 16.19512, 16.196, 16.197),
    ],
)
def test_hyperliquid_live_sequence_rounds_non_idempotent_prices_once(
    native, pside, native_price, once, twice, entry_side, entry_native, entry_once, entry_twice
):
    from exchanges.hyperliquid import HyperliquidBot, hyperliquid_executable_price

    step = 0.001
    assert hyperliquid_executable_price(
        native_price, "sell" if pside == "long" else "buy",
        decimal_places=6, significant_figures=5, price_step=step,
    ) == once
    assert hyperliquid_executable_price(
        once, "sell" if pside == "long" else "buy",
        decimal_places=6, significant_figures=5, price_step=step,
    ) == twice
    assert once != twice
    assert hyperliquid_executable_price(
        entry_native, entry_side,
        decimal_places=6, significant_figures=5, price_step=step,
    ) == entry_once
    assert hyperliquid_executable_price(
        entry_once, entry_side,
        decimal_places=6, significant_figures=5, price_step=step,
    ) == entry_twice
    assert entry_once != entry_twice

    signed_qty = -1.0 if pside == "long" else 1.0
    exchange = {
        "qty_step": 0.001, "price_step": step, "min_qty": 0.001, "min_cost": 0.0,
        "c_mult": 1.0, "maker_fee_fraction": 0.0, "taker_fee_fraction": 0.0,
    }
    order_book = {"bid": native_price * 0.5, "ask": native_price * 1.5}
    position = {
        "long": {"size": 5.0, "price": native_price * 2.0},
        "short": {"size": -5.0, "price": native_price * 0.5},
    }
    cap = 0.5
    bot = _executable_bot(True)
    bot.n_decimal_places = 6
    bot.n_significant_figures = 5
    bot.price_steps = {"A": step}
    bot._venue_executable_price = HyperliquidBot._venue_executable_price.__get__(
        bot, HyperliquidBot
    )
    close = _close("A", pside=pside, identifier=f"unstuck-{native_price}", qty=1.0, order_type="unstuck")
    close["price"] = native_price
    entry = {
        "symbol": "A",
        "position_side": "long" if entry_side == "buy" else "short",
        "side": entry_side,
        "qty": 1.0,
        "price": entry_native,
        "reduce_only": False,
        "type": "limit",
        "pb_order_type": "entry_grid_long" if entry_side == "buy" else "entry_grid_short",
    }
    row = {
        "outcome": "admitted",
        "symbol_idx": 0,
        "pside": pside,
        "order_type": close["pb_order_type"],
        "final_qty": signed_qty,
        "price": native_price,
        "execution_type": "limit",
        "estimated_loss": 0.0,
    }
    inputs = _symbol_inputs(
        position=position, exchange=exchange, order_book=order_book, enabled=True, cap=cap,
    )
    adjusted = admission.allocations_for_executable_orders(
        bot, inputs, [row], {"A": [close, entry]}
    )
    admission.bind(bot, inputs, adjusted, bot._current_planning_snapshot)
    assert close["price"] == native_price
    assert entry["price"] == entry_native

    asyncio.run(HyperliquidBot._finalize_exchange_ideal_orders(bot, {"A": [close, entry]}))
    assert close["price"] == once
    assert entry["price"] == entry_once
    executable_loss = _projection(
        native, pside=pside, qty=signed_qty, price=once,
        position=position[pside], exchange=exchange, order_book=order_book,
        enabled=True, cap=cap,
    )["estimated_loss"]
    native_loss = _projection(
        native, pside=pside, qty=signed_qty, price=native_price,
        position=position[pside], exchange=exchange, order_book=order_book,
        enabled=True, cap=cap,
    )["estimated_loss"]
    stored = bot._realized_close_allocation.losses[admission._order_key(close)]
    assert stored == Fraction(executable_loss)
    assert stored != Fraction(native_loss)
    assert admission.permits(bot, close)
    assert not admission.permits(bot, {**close, "price": twice})
    assert not admission.permits(bot, {**close, "price": native_price})


def test_gtc_zero_loss_non_unstuck_close_does_not_leak_attempts(native):
    bot, _ = _kucoin_bot()
    bot._loss_gate_enabled = lambda: True
    for idx in range(5):
        close = {
            **_close("A", pside="long", identifier=f"gtc-tp-{idx}", order_type="grid"),
            "price": 105.0,
            "loss": 0.0,
        }
        assert not admission.proven_profitable_passive_close(bot, close)
        _bind(bot, [close], cap=0.01, post_only=False)
        assert admission.permits(bot, close)
        admission.submitted(bot, close)
        assert not admission._attempts(bot)

    # Zero-loss unstuck closes still record an attempt to enforce the account-wide slot.
    unstuck = {
        **_close("A", pside="long", identifier="gtc-unstuck-0", order_type="unstuck"),
        "price": 105.0,
        "loss": 0.0,
    }
    _bind(bot, [unstuck], cap=0.01, post_only=False)
    assert admission.permits(bot, unstuck)
    admission.submitted(bot, unstuck)
    assert len(admission._attempts(bot)) == 1


@pytest.mark.asyncio
async def test_recover_prunes_working_and_confirmed_terminal_attempts_without_new_loss_create(
    native,
):
    bot, _ = _bot()
    ledger = bot._ensure_freshness_ledger()
    bot._authoritative_pending_confirmations = {}
    bot._request_authoritative_confirmation = lambda *args, **kwargs: None

    # 1. Working loss-spending close waits for open_orders confirmation, then prunes in recover().
    lossy = _close("A", pside="long", identifier="lossy-1", order_type="grid")
    _bind(bot, [lossy], cap=0.01)
    assert admission.permits(bot, lossy)
    admission.submitted(bot, lossy)
    admission.result(bot, lossy, response={"id": "ex-1", "status": "open"})
    bot.open_orders = {"A": [{**lossy, "id": "ex-1"}]}
    bot._authoritative_pending_confirmations = {"open_orders": ledger.epoch + 1}
    await admission.recover(bot)
    assert len(admission._attempts(bot)) == 1

    ledger.begin_epoch()
    ledger.stamp("open_orders", now_ms=1_001)
    await admission.recover(bot)
    assert not admission._attempts(bot)

    # 2. Stripped-client-id working unstuck keeps its attempt in recover() for attribution.
    unstuck = _close("A", pside="long", identifier="unstuck-1", order_type="unstuck")
    bot.open_orders = {}
    _bind(bot, [unstuck], cap=0.01)
    assert admission.permits(bot, unstuck)
    admission.submitted(bot, unstuck)
    admission.result(bot, unstuck, response={"id": "ex-u1", "status": "open"})
    bot.open_orders = {
        "A": [{**unstuck, "id": "ex-u1", "custom_id": "", "pb_order_type": ""}]
    }
    await admission.recover(bot)
    assert len(admission._attempts(bot)) == 1

    # 3. Terminal-confirmed zero-fill attempt prunes in recover() with no future permits() call.
    bot.open_orders = {}
    bot._authoritative_pending_confirmations = {}
    bot._trailing_fill_refresh_started_generation = 1
    rejected = _close("B", pside="short", identifier="rej-1", order_type="grid")
    _bind(bot, [rejected], cap=0.01)
    admission.submitted(bot, rejected)
    admission.result(bot, rejected, response={"status": "rejected", "filled": 0})
    assert ("B", "rej-1") in admission._attempts(bot)
    await admission.recover(bot)
    assert ("B", "rej-1") in admission._attempts(bot)

    ledger.begin_epoch()
    for surface in ACCOUNT_SURFACES:
        ledger.stamp(surface, now_ms=1_002)
    bot._hsl_fill_capture_interval = (1_001, 1_002)
    bot._trailing_fill_refresh_generation = 2
    await admission.recover(bot)
    assert ("B", "rej-1") not in admission._attempts(bot)


@pytest.mark.parametrize("gate_enabled", [False, True])
@pytest.mark.asyncio
async def test_clean_zero_fill_cancel_releases_tracked_unstuck_attempt_after_confirmation(
    native, gate_enabled
):
    from passivbot import Passivbot

    bot, _ = _bot()
    bot._loss_gate_enabled = lambda: gate_enabled
    for name in (
        "did_cancel_order",
        "_cancel_result_requires_full_authoritative_confirmation",
    ):
        setattr(bot, name, getattr(Passivbot, name).__get__(bot))
    confirmations = []
    bot._request_authoritative_confirmation = (
        lambda surfaces, *, min_epoch=None: confirmations.append((set(surfaces), min_epoch))
    )
    bot._trailing_fill_refresh_started_generation = 3

    initial = _close("A", pside="long", identifier="unstuck-a", order_type="unstuck")
    next_unstuck = _close("B", pside="short", identifier="unstuck-b", order_type="unstuck")
    _bind(bot, [initial], cap=0.01, enabled=gate_enabled)
    assert admission.permits(bot, initial)
    admission.submitted(bot, initial)
    admission.result(bot, initial, response={"id": "u-1", "status": "open"})

    # Venue strips custom_id on open orders so the attempt stays for unstuck attribution.
    stripped = {**initial, "id": "u-1", "custom_id": "", "pb_order_type": "unknown"}
    bot.open_orders = {"A": [stripped]}
    assert admission.matches_tracked_unstuck(bot, stripped)
    await admission.recover(bot)
    assert len(admission._attempts(bot)) == 1

    # Sparse cancel ack omitting fill fields must NOT falsely mark terminal_fill_qty = 0.
    admission.cancel_result(
        bot, stripped, response={"id": "u-1", "symbol": "A", "status": "canceled", "info": {}}
    )
    (attempt,) = admission._attempts(bot).values()
    assert attempt.terminal_fill_qty is None
    assert confirmations == []

    # Clean zero-fill cancel ack marks terminal_fill_qty = 0 and requests confirmation.
    admission.cancel_result(
        bot, stripped, response={"id": "u-1", "symbol": "A", "status": "canceled", "filled": 0}
    )
    assert attempt.terminal_fill_qty == Fraction(0)
    assert len(confirmations) == 1
    assert confirmations[0][0] == set(ACCOUNT_SURFACES)

    # Order removed from open orders, but before authoritative fill refresh settles,
    # a second unstuck order remains blocked.
    bot.open_orders = {}
    _bind(bot, [next_unstuck], cap=0.01, enabled=gate_enabled)
    assert not admission.permits(bot, next_unstuck)

    # Once authoritative account + fill refresh settles with 0 fill, recover() prunes
    # the cancelled attempt and the next unstuck order is admitted cleanly.
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    for surface in ACCOUNT_SURFACES:
        ledger.stamp(surface, now_ms=1_005)
    bot._hsl_fill_capture_interval = (1_004, 1_005)
    bot._trailing_fill_refresh_generation = 4
    await admission.recover(bot)
    assert not admission._attempts(bot)
    assert admission.permits(bot, next_unstuck)


@pytest.mark.parametrize("gate_enabled", [False, True])
@pytest.mark.asyncio
async def test_contradictory_cancel_reply_defers_terminal_qty_to_lookup_and_unblocks_next_unstuck(
    native, gate_enabled
):
    from passivbot import Passivbot

    bot, fills = _bot()
    bot._loss_gate_enabled = lambda: gate_enabled
    for name in (
        "did_cancel_order",
        "_cancel_result_requires_full_authoritative_confirmation",
    ):
        setattr(bot, name, getattr(Passivbot, name).__get__(bot))
    confirmations = []
    bot._request_authoritative_confirmation = (
        lambda surfaces, *, min_epoch=None: confirmations.append((set(surfaces), min_epoch))
    )
    bot._trailing_fill_refresh_started_generation = 3

    initial = _close("A", pside="long", identifier="unstuck-a", qty=1.0, order_type="unstuck")
    next_unstuck = _close("B", pside="short", identifier="unstuck-b", qty=1.0, order_type="unstuck")
    _bind(bot, [initial], cap=0.01, enabled=gate_enabled)
    assert admission.permits(bot, initial)
    admission.submitted(bot, initial)
    admission.result(bot, initial, response={"id": "u-1", "status": "open"})

    stripped = {**initial, "id": "u-1", "custom_id": "", "pb_order_type": "unknown"}
    bot.open_orders = {"A": [stripped]}
    (attempt,) = admission._attempts(bot).values()

    # The target can already carry partial execution even if a stale reply reports zero.
    admission.cancel_result(
        bot, dict(stripped, _working_partial=True),
        response={"id": "u-1", "symbol": "A", "status": "canceled", "filled": 0},
    )
    assert attempt.terminal_fill_qty is None
    assert confirmations == []

    # Contradictory cancel replies (raw cumExecQty or unified remaining != 0/amount)
    # must NOT record terminal_fill_qty = 0 so lookup recovery stays available.
    contradictory_raw = {
        "id": "u-1",
        "symbol": "A",
        "status": "canceled",
        "filled": 0,
        "info": {"cumExecQty": "0.5"},
    }
    admission.cancel_result(bot, stripped, response=contradictory_raw)
    assert attempt.terminal_fill_qty is None
    assert confirmations == []
    assert admission._terminal_quantity(bot, attempt, contradictory_raw) is None

    contradictory_remaining = {
        "id": "u-1",
        "symbol": "A",
        "status": "canceled",
        "filled": 0,
        "amount": 1.0,
        "remaining": 0.5,
    }
    admission.cancel_result(bot, stripped, response=contradictory_remaining)
    assert attempt.terminal_fill_qty is None
    assert confirmations == []
    assert admission._terminal_quantity(bot, attempt, contradictory_remaining) is None

    # Order leaves open orders; lookup recovery resolves the actual 0.5 partial fill.
    bot.open_orders = {}
    lookup_calls = []

    async def fetch_order(order_id, symbol):
        lookup_calls.append((order_id, symbol))
        return {
            "id": order_id,
            "symbol": symbol,
            "side": "sell",
            "reduceOnly": True,
            "status": "canceled",
            "filled": 0.5,
            "info": {"cumExecQty": "0.5"},
        }

    bot.realized_close_lookup_routes = (
        lambda symbol, exchange_id, client_id, **_: [(fetch_order, (exchange_id, symbol), False)]
    )
    _bind(bot, [next_unstuck], cap=0.01, enabled=gate_enabled)
    assert not admission.permits(bot, next_unstuck)

    await admission.recover(bot)
    assert lookup_calls == [("u-1", "A")]
    assert attempt.terminal_fill_qty == Fraction("0.5")
    assert len(confirmations) == 1
    assert confirmations[0][0] == set(ACCOUNT_SURFACES)
    assert not admission.permits(bot, next_unstuck)

    # Once the authoritative refresh confirms the 0.5 fill, recover() prunes the
    # attempt cleanly and subsequent unstuck creates are admitted.
    fills.append(
        SimpleNamespace(
            symbol="A",
            position_side="long",
            client_order_id="",
            id="fill-u1",
            qty=-0.5,
            timestamp=1_002,
            raw=[{"data": {"order": "u-1"}}],
        )
    )
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    for surface in ACCOUNT_SURFACES:
        ledger.stamp(surface, now_ms=1_005)
    bot._hsl_fill_capture_interval = (1_004, 1_005)
    bot._trailing_fill_refresh_generation = 4
    await admission.recover(bot)
    assert not admission._attempts(bot)
    assert admission.permits(bot, next_unstuck)


@pytest.mark.parametrize("gate_enabled", [False, True])
@pytest.mark.asyncio
async def test_positive_terminal_lookup_conflict_rejects_row_and_keeps_recovery_available(
    native, gate_enabled
):
    bot, fills = _bot()
    bot._loss_gate_enabled = lambda: gate_enabled
    confirmations = []
    bot._request_authoritative_confirmation = (
        lambda surfaces, *, min_epoch=None: confirmations.append((set(surfaces), min_epoch))
    )
    bot._trailing_fill_refresh_started_generation = 3

    initial = _close("A", pside="long", identifier="unstuck-a", qty=1.0, order_type="unstuck")
    next_unstuck = _close("B", pside="short", identifier="unstuck-b", qty=1.0, order_type="unstuck")
    _bind(bot, [initial], cap=0.01, enabled=gate_enabled)
    assert admission.permits(bot, initial)
    admission.submitted(bot, initial)
    admission.result(bot, initial, response={"id": "u-1", "status": "open"})
    (attempt,) = admission._attempts(bot).values()

    base_row = {
        "id": "u-1",
        "symbol": "A",
        "side": "sell",
        "reduceOnly": True,
        "status": "canceled",
    }
    # Contradictory positive cumulative raw fill or remaining/amount must be rejected.
    assert (
        admission._terminal_quantity(
            bot, attempt, {**base_row, "filled": 0.25, "info": {"cumExecQty": "0.5"}}
        )
        is None
    )
    assert (
        admission._terminal_quantity(
            bot, attempt, {**base_row, "filled": 0.25, "info": {"cumExecQty": "0"}}
        )
        is None
    )
    assert (
        admission._terminal_quantity(
            bot, attempt, {**base_row, "filled": 0.25, "amount": 1.0, "remaining": 0.5}
        )
        is None
    )
    assert (
        admission._terminal_quantity(
            bot,
            attempt,
            {**base_row, "status": "closed", "filled": 0.25, "amount": 1.0, "remaining": 0.0},
        )
        is None
    )
    assert (
        admission._terminal_quantity(
            bot, attempt, {**base_row, "filled": 0.25, "info": {"fillSz": "0.5"}}
        )
        is None
    )
    # Consistent positive rows (including Bybit leavesQty=0 on canceled and OKX last fill <= accFillSz) pass.
    assert admission._terminal_quantity(
        bot,
        attempt,
        {
            **base_row,
            "filled": 0.25,
            "amount": 1.0,
            "remaining": 0.0,
            "info": {"cumExecQty": "0.25"},
        },
    ) == Fraction("0.25")
    assert admission._terminal_quantity(
        bot,
        attempt,
        {
            **base_row,
            "filled": 0.5,
            "amount": 1.0,
            "remaining": 0.5,
            "info": {"accFillSz": "0.5", "fillSz": "0.25"},
        },
    ) == Fraction("0.5")

    # End-to-end recovery: first lookup returns conflicting filled=0.25 vs cumExecQty="0.5";
    # recover() rejects it so terminal_fill_qty stays None and lookup recovery remains active.
    bot.open_orders = {}
    lookup_responses = [
        {**base_row, "filled": 0.25, "info": {"cumExecQty": "0.5"}},
        {
            **base_row,
            "filled": 0.5,
            "amount": 1.0,
            "remaining": 0.5,
            "info": {"cumExecQty": "0.5"},
        },
    ]
    lookup_calls = []

    async def fetch_order(order_id, symbol):
        lookup_calls.append((order_id, symbol))
        return lookup_responses.pop(0)

    bot.realized_close_lookup_routes = (
        lambda symbol, exchange_id, client_id, **_: [(fetch_order, (exchange_id, symbol), False)]
    )
    _bind(bot, [next_unstuck], cap=0.01, enabled=gate_enabled)
    assert not admission.permits(bot, next_unstuck)

    await admission.recover(bot)
    assert lookup_calls == [("u-1", "A")]
    assert attempt.terminal_fill_qty is None
    assert confirmations == []
    assert not admission.permits(bot, next_unstuck)

    # Next lookup resolves the consistent 0.5 fill and requests confirmation.
    bot._create_failure_guard.next_realized_close_lookup = 0.0
    attempt.next_lookup = 0.0
    await admission.recover(bot)
    assert lookup_calls == [("u-1", "A"), ("u-1", "A")]
    assert attempt.terminal_fill_qty == Fraction("0.5")
    assert len(confirmations) == 1
    assert confirmations[0][0] == set(ACCOUNT_SURFACES)
    assert not admission.permits(bot, next_unstuck)

    # Once authoritative refresh confirms the 0.5 fill, attempt prunes and next unstuck is admitted.
    fills.append(
        SimpleNamespace(
            symbol="A",
            position_side="long",
            client_order_id="",
            id="fill-u1-pos",
            qty=-0.5,
            timestamp=1_002,
            raw=[{"data": {"order": "u-1"}}],
        )
    )
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    for surface in ACCOUNT_SURFACES:
        ledger.stamp(surface, now_ms=1_005)
    bot._hsl_fill_capture_interval = (1_004, 1_005)
    bot._trailing_fill_refresh_generation = 4
    await admission.recover(bot)
    assert not admission._attempts(bot)
    assert admission.permits(bot, next_unstuck)


@pytest.mark.parametrize("gate_enabled", [False, True])
@pytest.mark.asyncio
async def test_terminal_quantity_precision_matches_terminal_confirmed_at_large_quantities(
    native, gate_enabled
):
    bot, fills = _bot()
    bot._loss_gate_enabled = lambda: gate_enabled
    bot.qty_steps = {"A": 0.1, "B": 0.1}
    confirmations = []
    bot._request_authoritative_confirmation = (
        lambda surfaces, *, min_epoch=None: confirmations.append((set(surfaces), min_epoch))
    )
    bot._trailing_fill_refresh_started_generation = 3

    large_qty = 1_000_000_000.0
    initial = _close(
        "A", pside="long", identifier="unstuck-large", qty=large_qty, order_type="unstuck"
    )
    next_unstuck = _close(
        "B", pside="short", identifier="unstuck-next", qty=1.0, order_type="unstuck"
    )
    _bind(bot, [initial], cap=0.01, enabled=gate_enabled)
    bot._realized_close_allocation.symbols["A"]["long"]["position"]["size"] = large_qty
    admission.submitted(bot, initial)
    admission.result(bot, initial, response={"id": "u-large", "status": "open"})
    (attempt,) = admission._attempts(bot).values()

    base_row = {
        "id": "u-large",
        "symbol": "A",
        "side": "sell",
        "reduceOnly": True,
        "status": "canceled",
    }
    # At qty_step=0.1 and filled=800_000_000.0, a 0.5 (5-lot) disagreement in raw
    # cumExecQty or amount - remaining exceeds _same_fill_qty()'s tolerance and must
    # be rejected so terminal_fill_qty does not pin the reservation permanently.
    conflicting_both = {
        **base_row,
        "filled": 800_000_000.0,
        "amount": 1_000_000_000.0,
        "remaining": 199_999_999.5,
        "info": {"cumExecQty": "800000000.5"},
    }
    conflicting_raw_only = {
        **base_row,
        "filled": 800_000_000.0,
        "info": {"cumExecQty": "800000000.5"},
    }
    conflicting_remaining_only = {
        **base_row,
        "filled": 800_000_000.0,
        "amount": 1_000_000_000.0,
        "remaining": 199_999_999.5,
    }
    conflicting_sub_lot = {
        **base_row,
        "filled": 800_000_000.0,
        "info": {"cumExecQty": "800000000.0005"},
    }
    assert admission._terminal_quantity(bot, attempt, conflicting_both) is None
    assert admission._terminal_quantity(bot, attempt, conflicting_raw_only) is None
    assert admission._terminal_quantity(bot, attempt, conflicting_remaining_only) is None
    assert admission._terminal_quantity(bot, attempt, conflicting_sub_lot) is None

    # Representation-only float noise (0.1 + 0.2 == 0.30000000000000004) remains accepted
    # and agrees with _same_fill_qty() / _terminal_confirmed().
    noisy_filled = 0.1 + 0.2
    noisy_row = {
        **base_row,
        "filled": noisy_filled,
        "amount": 1.0,
        "remaining": 0.7,
        "info": {"cumExecQty": "0.3", "fillSz": "0.3"},
    }
    noisy_qty = admission._terminal_quantity(bot, attempt, noisy_row)
    assert noisy_qty == Fraction(str(noisy_filled))
    assert admission._same_fill_qty(
        bot._realized_close_allocation, attempt, Fraction("0.3"), noisy_qty, bot=bot
    )

    # End-to-end recovery: conflicting large-quantity lookup leaves terminal_fill_qty
    # unset so a subsequent consistent lookup resolves and prunes cleanly.
    bot.open_orders = {}
    lookup_responses = [
        conflicting_both,
        {
            **base_row,
            "filled": 800_000_000.5,
            "amount": 1_000_000_000.0,
            "remaining": 199_999_999.5,
            "info": {"cumExecQty": "800000000.5"},
        },
    ]
    lookup_calls = []

    async def fetch_order(order_id, symbol):
        lookup_calls.append((order_id, symbol))
        return lookup_responses.pop(0)

    bot.realized_close_lookup_routes = (
        lambda symbol, exchange_id, client_id, **_: [(fetch_order, (exchange_id, symbol), False)]
    )
    _bind(bot, [next_unstuck], cap=0.01, enabled=gate_enabled)
    assert not admission.permits(bot, next_unstuck)

    await admission.recover(bot)
    assert lookup_calls == [("u-large", "A")]
    assert attempt.terminal_fill_qty is None
    assert confirmations == []

    bot._create_failure_guard.next_realized_close_lookup = 0.0
    attempt.next_lookup = 0.0
    await admission.recover(bot)
    assert lookup_calls == [("u-large", "A"), ("u-large", "A")]
    assert attempt.terminal_fill_qty == Fraction("800000000.5")
    assert len(confirmations) == 1

    fills.append(
        SimpleNamespace(
            symbol="A",
            position_side="long",
            client_order_id="",
            id="fill-u-large",
            qty=-800_000_000.5,
            timestamp=1_002,
            raw=[{"data": {"order": "u-large"}}],
        )
    )
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    for surface in ACCOUNT_SURFACES:
        ledger.stamp(surface, now_ms=1_005)
    bot._hsl_fill_capture_interval = (1_004, 1_005)
    bot._trailing_fill_refresh_generation = 4
    await admission.recover(bot)
    assert not admission._attempts(bot)
    assert admission.permits(bot, next_unstuck)


def test_loss_spending_and_unstuck_permits_require_exact_bound_raw_balance(native):
    bot, _ = _bot()
    lossy = _close("A", pside="long", identifier="lossy-a", qty=0.5)
    lossy["loss"] = 0.0004
    zero_loss = _close("B", pside="long", identifier="zero-b", qty=0.5)
    zero_loss["loss"] = 0.0

    assert native.calc_loss_gate_headroom_v9(1000.0, True, 0.001, 1.0005) > 0.0
    assert native.calc_loss_gate_headroom_v9(999.1, True, 0.001, 1.0005) == 0.0

    _bind(bot, [lossy, zero_loss], cap=0.001, enabled=True, balance=1000.0, drawdown=1.0005)
    assert admission.permits(bot, lossy)
    assert admission.permits(bot, zero_loss)

    # Sub-tolerance raw-balance decrease (1000 -> 999.1) rejects loss-spending close
    # while still permitting zero-loss closes.
    bot.balance_raw = 999.1
    assert not admission.permits(bot, lossy)
    assert admission.permits(bot, zero_loss)

    # Standalone unstuck (loss gate disabled) also requires exact bound raw balance,
    # even when projected loss is zero.
    bot._loss_gate_enabled = lambda: False
    unstuck = _close("A", pside="long", identifier="unstuck-a", qty=0.5, order_type="unstuck")
    unstuck["loss"] = 0.0
    ordinary = _close("B", pside="long", identifier="ordinary-b", qty=0.5)
    _bind(bot, [unstuck], cap=None, enabled=False, balance=1000.0, drawdown=0.0)
    assert admission.permits(bot, unstuck)
    assert admission.permits(bot, ordinary)

    bot.balance_raw = 999.1
    assert not admission.permits(bot, unstuck)
    assert admission.permits(bot, ordinary)

    _bind(bot, [unstuck], cap=None, enabled=False, balance=999.1, drawdown=0.0)
    assert admission.permits(bot, unstuck)
