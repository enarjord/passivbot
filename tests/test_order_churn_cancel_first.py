from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from ccxt.base.errors import (
    DDoSProtection, DuplicateOrderId, ExchangeError, ExchangeNotAvailable, InsufficientFunds,
    InvalidOrder, NetworkError, OperationRejected, OrderNotCached, OrderNotFound,
    RateLimitExceeded, RequestTimeout,
)

from exchanges.bitunix import BitunixClient
from exchanges.ccxt_bot import CCXTBot
from exchanges.gateio import GateIOBot
from live import executor, hsl_live, hsl_runtime, position_fill_sync, realized_close_admission
from live.event_bus import EventTypes, ReasonCodes
from live.freshness import FreshnessLedger
from live.order_churn_gate import OrderChurnGateState
from live.planning_snapshot import PlanningSnapshot
from passivbot import Passivbot


def _order(name: str, *, execution_type: str = "limit", panic: bool = False) -> dict:
    return {
        "name": name,
        "symbol": "BTC/USDT:USDT",
        "position_side": "long",
        "side": "sell" if panic else "buy",
        "qty": 1.0,
        "price": 100.0,
        "reduce_only": panic,
        "type": execution_type,
        "pb_order_type": "close_panic_long" if panic else "entry_grid_normal_long",
        "execution_priority": "risk_critical" if panic else "ordinary",
    }


class _PlanBot:
    debug_mode = False
    balance_threshold = 0.0
    quote = "USDT"
    _config_hedge_mode = True
    hedge_mode = True
    state_change_detected_by_symbol = set()
    _order_churn_gate_state = None
    did_create_order = Passivbot.did_create_order
    did_cancel_order = Passivbot.did_cancel_order
    _cancel_result_requires_full_authoritative_confirmation = (
        Passivbot._cancel_result_requires_full_authoritative_confirmation
    )

    def __init__(self, *, cancel_error: Exception | None = None):
        self.cancel_error = cancel_error
        self.state_change_detected_by_symbol = set()
        self.cancelled: list[dict] = []
        self.created: list[dict] = []
        self.confirmations: list[set[str]] = []
        self.execution_scheduled = False
        self._fresh_entry_eligibility_trace = None
        self._order_wave_in_progress = None

    def get_raw_balance(self):
        return 100.0

    def _loss_gate_enabled(self):
        return False

    def _orchestrator_uses_realized_pnl(self):
        return False

    def _is_market_execution_order(self, order):
        return order.get("type") == "market"

    async def execute_cancellations_parent(self, orders):
        self.cancelled = list(orders)
        if self.cancel_error is not None:
            raise self.cancel_error
        return list(orders)

    async def execute_orders_parent(self, orders):
        self.created = list(orders)
        return list(orders)

    def _request_authoritative_confirmation(self, surfaces):
        self.confirmations.append(set(surfaces))

    def _authoritative_full_confirmation_surfaces(self):
        return {"balance", "positions", "open_orders", "fills"}

    def order_was_recently_updated(self, _order):
        return 0

    def _shutdown_requested(self):
        return False

    async def update_exchange_configs(self, symbols):
        return set(symbols)


@pytest.fixture
def execution_shell(monkeypatch):
    wave = {
        "event_id": "ow_test",
        "skipped_create": 0,
        "deferred_create": 0,
        "cancel_posted": 0,
        "create_posted": 0,
    }
    events = []

    async def keep_market_snapshot(_bot, orders, **kwargs):
        return list(orders)

    monkeypatch.setattr(Passivbot, "_begin_order_wave", lambda *args, **kwargs: wave)
    monkeypatch.setattr(
        Passivbot,
        "_emit_execution_create_filter_event",
        lambda _bot, **kwargs: events.append(kwargs),
    )
    monkeypatch.setattr(
        Passivbot, "_filter_fresh_market_snapshot_creations", keep_market_snapshot
    )
    monkeypatch.setattr(Passivbot, "_shutdown_requested", lambda *args: False)
    monkeypatch.setattr(Passivbot, "_track_order_wave_confirmation", lambda *args: None)
    monkeypatch.setattr(Passivbot, "_log_order_wave_summary", lambda *args: None)
    monkeypatch.setattr(Passivbot, "_live_event_console_available", lambda *args: False)
    return wave, events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario, sent_ids, expected_cancels",
    [
        ("capped", ["close-1", "close-2"], ["close-1", "close-2"]),
        ("ambiguous", ["close-1"], []),
        ("contradictory_ack", ["close-1", "close-2"], ["close-1"]),
        ("fill_bearing_ack", ["close-1", "close-2"], ["close-1"]),
        ("invalidated_in_limiter", ["close-1"], ["close-1"]),
        ("position_fill_settling", ["close-1"], ["close-1"]),
        ("queued_past_deadline", ["close-1"], ["close-1"]),
        ("queued_past_account_expiry", ["close-1"], ["close-1"]),
        ("admission_crosses_deadline", ["close-1"], ["close-1"]),
        ("hsl_enables_in_limiter", ["close-1"], ["close-1"]),
        ("slow_wire_response", ["close-1", "close-2"], ["close-1", "close-2"]),
        ("response_count_mismatch", ["close-1", "close-2"], ["close-1"]),
        ("denied_submitted_retry", ["close-1", "close-2"], ["close-1"]),
        ("hsl_enabled", ["close-1"], ["close-1"]),
        ("hsl_override_enabled", ["close-1"], ["close-1"]),
        ("risk_critical_create", ["close-1"], ["close-1"]),
        ("forced_panic_create", ["close-1"], ["close-1"]),
    ],
)
async def test_bitunix_ordinary_cancel_wave(
    execution_shell, monkeypatch, scenario, sent_ids, expected_cancels
):
    from test_hsl_runtime import NOW, bot as make_account
    from live.position_fill_sync import PositionFillSync

    class Bot(_PlanBot):
        exchange = "bitunix"
        execute_cancellations_parent = Passivbot.execute_cancellations_parent
        execute_cancellation = Passivbot.execute_cancellation
        execute_cancellations = CCXTBot.execute_cancellations
        execute_order_plan_to_exchange = Passivbot.execute_order_plan_to_exchange
        did_cancel_order = Passivbot.did_cancel_order
        _cancel_result_requires_full_authoritative_confirmation = (
            Passivbot._cancel_result_requires_full_authoritative_confirmation
        )
        _ambiguous_cancel_success_result = Passivbot._ambiguous_cancel_success_result

        def _request_authoritative_confirmation(self, surfaces):
            super()._request_authoritative_confirmation(surfaces)
            Passivbot._request_authoritative_confirmation(self, surfaces)

        def live_value(self, key):
            delay_seconds = {
                "queued_past_deadline": 0.05,
                "queued_past_account_expiry": 2.0,
                "slow_wire_response": 0.05,
            }.get(scenario, 0.25)
            return {
                "execution_delay_seconds": delay_seconds,
                "max_n_cancellations_per_batch": 2 if scenario == "capped" else 3,
                "max_n_creations_per_batch": 3,
            }[key]

        def remove_order(self, order, **_):
            self.cancelled.append(order["id"])
            self.open_orders[order["symbol"]].remove(
                next(row for row in self.open_orders[order["symbol"]] if row["id"] == order["id"])
            )

    bot = Bot()
    vars(bot).update(vars(make_account()))
    bot.config["bot"]["long"]["risk"]["hsl"]["enabled"] = scenario == "hsl_enabled"
    if scenario == "hsl_override_enabled":
        bot.coin_overrides = {"ALT/USDT:USDT": {"bot": {"long": {"risk": {"hsl": {"enabled": True}}}}}}
    bot._account_invalidation_generation = 0
    bot._health_orders_cancelled = 0
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._ensure_freshness_ledger().stamp("open_orders", now_ms=NOW - 100)
    if scenario == "queued_past_account_expiry":
        bot._ensure_freshness_ledger().stamp("positions", now_ms=NOW - 9750)
    bot._emit_execution_connector_call_started_event = lambda **kw: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_order_payload = lambda *args, **kwargs: {}
    bot.log_order_action = lambda *args, **kwargs: None
    bot._log_order_action_summary = lambda *args, **kwargs: None
    bot._resolve_pb_order_type = lambda order: order["pb_order_type"]
    bot.order_matches_bot_cancellation = lambda _: True
    bot.add_to_recent_order_cancellations = lambda order: recorded.append(order["id"])
    bot._position_fill_sync = PositionFillSync(lambda: 0.0)
    symbol = "BTC/USDT:USDT"
    position_key = (symbol, "long")
    bot._position_fill_sync.observe({position_key: (0.0, 0.0)})
    monkeypatch.setattr("utils.utc_ms", lambda: NOW)
    order_events = []
    monkeypatch.setattr(
        Passivbot, "_emit_execution_order_event", lambda *a, **kw: order_events.append(kw)
    )

    async def handle_failures(failures):
        if scenario == "denied_submitted_retry" and failures:
            [(action, order, error)] = failures
            assert action == "cancel" and order["id"] == "close-2"
            assert isinstance(error, NetworkError)
        else:
            assert not failures

    bot._handle_order_write_failures = handle_failures
    ordinary = hsl_live.owner(bot)
    admissions = []

    async def record_creates(orders):
        # The wave no longer withholds unrelated scopes; connector admission
        # still requires the account cohort the cancels just changed.
        assert hsl_live.active_ordinary_cancel_wave(bot) is None
        admissions.extend(ordinary.admit(order, "create") for order in orders)
        bot.created = list(orders)
        return []

    bot.execute_orders_parent = record_creates
    cancels = [
        dict(_order(name), id=name, reduce_only=name.startswith("close"))
        for name in ("close-1", "close-2", "entry")
    ]
    if scenario == "capped":
        cancels.reverse()
        cancels[1], cancels[2] = cancels[2], cancels[1]
    creates = [dict(_order("unrelated"), symbol="ETH/USDT:USDT")]
    if scenario == "risk_critical_create":
        creates[0]["execution_priority"] = "risk_critical"
    elif scenario == "forced_panic_create":
        creates[0]["pb_order_type"] = "close_panic_long"
    bot.open_orders = {symbol: [dict(order) for order in cancels]}
    wave = hsl_live.Wave(
        NOW, NOW - 100, (), (), (), hsl_runtime.observe_positions(bot).payload,
        hsl_runtime.observe_open_orders(bot), bot.get_raw_balance(), 0,
    )
    # The real final admission checks account state. This fixture isolates
    # transport by providing a fixed risk evaluation result.
    ordinary.capture = lambda **kwargs: wave
    ordinary.bind(wave, cancels, creates)
    sent, recorded = [], []
    second_in_limiter = False

    if scenario == "admission_crosses_deadline":
        admit = ordinary.admit

        def admit_at_deadline(order, action=None):
            admitted = admit(order, action)
            if second_in_limiter and action == "cancel":
                # The event loop has not run the queue timeout yet. The write
                # guard must detect crossing the deadline during sync admission.
                ordinary._ordinary_cancel_wave.deadline = asyncio.get_running_loop().time()
            return admitted

        ordinary.admit = admit_at_deadline

    async def throttle(**_):
        nonlocal second_in_limiter
        if len(sent) != 1:
            return
        second_in_limiter = True
        if scenario == "invalidated_in_limiter":
            bot._account_invalidation_generation += 1
        elif scenario == "position_fill_settling":
            bot._position_fill_sync.observe({position_key: (1.0, 100.0)})
        elif scenario in {"queued_past_deadline", "queued_past_account_expiry"}:
            await asyncio.Future()
        elif scenario == "hsl_enables_in_limiter":
            bot.config["bot"]["long"]["risk"]["hsl"]["enabled"] = True
        elif scenario == "capped":
            echo = dict(symbol=symbol, id="close-1", status="canceled", info={"tradeQty": "0"})
            assert Passivbot._ws_order_update_is_self_echo(bot, [echo])
            for unexpected in (
                dict(echo, id="other-order"),
                dict(echo, status="open"),
                dict(echo, info={}),
                dict(echo, info={"tradeQty": "0.01"}),
            ):
                assert not Passivbot._ws_order_update_is_self_echo(bot, [unexpected])

    class Response:
        status = 200

        def __init__(self, order_id):
            self.order_id = order_id

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def text(self):
            if scenario == "slow_wire_response" and self.order_id == "close-2":
                await asyncio.sleep(0.1)
            if scenario == "ambiguous":
                return json.dumps({
                    "code": 0,
                    "data": {"failureList": [
                        {"orderId": self.order_id, "errorCode": "20007", "errorMsg": "order not found"}
                    ]},
                })
            data = {"successList": [{"orderId": self.order_id}]}
            if scenario == "contradictory_ack" and self.order_id == "close-2":
                data["failureList"] = [{"orderId": self.order_id, "errorCode": "20007"}]
            return json.dumps({"code": 0, "data": data})

    class Session:
        def request(self, method, url, *, data, **_):
            order_id = json.loads(data)["orderList"][0]["orderId"]
            sent.append(order_id)
            return Response(order_id)

    async def session():
        return Session()

    client = BitunixClient()
    client.market = lambda _: {"id": "BTCUSDT"}
    client._signed_headers = lambda *_: {}
    client._get_session = session
    client._throttle = throttle
    bot.cca = client

    if scenario == "denied_submitted_retry":
        cancel_order = client.cancel_order

        async def cancel_twice(order_id, symbol):
            result = await cancel_order(order_id, symbol)
            if order_id == "close-2":
                bot._account_invalidation_generation += 1
                return await cancel_order(order_id, symbol)
            return result

        client.cancel_order = cancel_twice
    if scenario in {"response_count_mismatch", "fill_bearing_ack"}:
        execute_cancellations = bot.execute_cancellations

        async def invalidate_response(orders):
            result = await execute_cancellations(orders)
            if orders[0]["id"] == "close-2":
                if scenario == "response_count_mismatch":
                    return []
                result[0]["filled"] = 0.1
            return result

        bot.execute_cancellations = invalidate_response

    legacy = scenario in {
        "hsl_enabled", "hsl_override_enabled", "risk_critical_create", "forced_panic_create"
    }
    if legacy:
        # Keep the legacy case focused on same-scope cancellation deferral.
        creates[0]["symbol"] = symbol
    snapshot = SimpleNamespace(account_invalidation_generation=0)
    result = await asyncio.wait_for(
        ordinary._service_ordinary(
            (cancels, creates, snapshot, wave), {"ordinary_execute": 0}, now=NOW
        ),
        1.0,
    )

    assert result is None
    assert sent == recorded == sent_ids
    assert bot.cancelled == expected_cancels
    assert hsl_live.active_ordinary_cancel_wave(bot) is None
    if legacy or scenario in {"invalidated_in_limiter", "denied_submitted_retry"}:
        # Same-scope deferral, or an account invalidation, withholds the create.
        assert bot.created == []
    else:
        assert bot.created == creates
        assert admissions == [False]
        expected = {"open_orders"}
        if scenario in {
            "ambiguous", "contradictory_ack", "fill_bearing_ack",
            "response_count_mismatch", "denied_submitted_retry",
        }:
            expected = {"balance", "positions", "open_orders", "fills"}
        assert bot.confirmations == [expected]
    if scenario == "response_count_mismatch":
        assert [
            event["order"]["id"]
            for event in order_events
            if event["reason_code"] == ReasonCodes.LENGTH_MISMATCH
        ] == ["close-2"]
    if scenario in {"ambiguous", "contradictory_ack"}:
        assert [
            event["order"]["id"]
            for event in order_events
            if event["event_type"] == EventTypes.EXECUTION_CANCEL_AMBIGUOUS_TERMINAL
        ] == sent_ids[-1:]


@pytest.mark.asyncio
@pytest.mark.parametrize("blocker", [None, "cancel", "risk", "unstuck"])
async def test_create_wave_binding_respects_original_plan(
    execution_shell, monkeypatch, blocker
):
    bot = _PlanBot()
    bot.cca = SimpleNamespace(
        supports_ordinary_create_wave=True, ordinary_create_recovery=object()
    )
    bot._hsl_live = SimpleNamespace(_ordinary_create_wave=None)
    bot._current_planning_snapshot = SimpleNamespace(account_invalidation_generation=0)
    cancelled = (
        [{**_order("stale"), "symbol": "SOL/USDT:USDT"}] if blocker == "cancel" else []
    )
    planned = [
        {
            **_order(name),
            "symbol": symbol,
            "side": "sell",
            "reduce_only": True,
            "pb_order_type": "close_grid_long",
        }
        for name, symbol in (("one", "BTC/USDT:USDT"), ("two", "ETH/USDT:USDT"))
    ]
    if blocker == "risk":
        planned.append(_order("panic", panic=True))
    elif blocker == "unstuck":
        planned.append({**planned[0], "pb_order_type": "close_unstuck_long"})
    bound = []
    confirmed = []
    create_wave = SimpleNamespace(confirm=lambda _: confirmed.append(True))

    def bind(owner, orders, snapshot):
        assert owner is bot and snapshot is bot._current_planning_snapshot
        bound.append(tuple(orders))
        return create_wave

    async def submit(orders):
        assert hsl_live.active_ordinary_create_wave(bot) is (
            create_wave if blocker is None else None
        )
        return orders

    monkeypatch.setattr(hsl_live, "bind_ordinary_create_wave", bind)
    bot.execute_orders_parent = submit
    await executor.execute_order_plan(bot, cancelled, planned)
    assert bot.cancelled == cancelled
    assert bound == ([tuple(planned)] if blocker is None else [])
    assert confirmed == ([True] if blocker is None else [])
    assert hsl_live.active_ordinary_create_wave(bot) is None


@pytest.mark.asyncio
async def test_stale_actual_defers_normal_create_for_same_symbol_and_pside(
    execution_shell,
):
    _wave, events = execution_shell
    bot = _PlanBot()
    stale = _order("stale")
    desired = _order("desired")

    await executor.execute_order_plan(bot, [stale], [desired])

    assert bot.cancelled == [stale]
    assert bot.created == []
    assert bot.confirmations == [{"open_orders"}]
    [barrier] = [
        event
        for event in events
        if event["event_type"] == EventTypes.EXECUTION_CANCEL_FIRST_BARRIER
    ]
    assert barrier["reason_code"] == ReasonCodes.ACCOUNT_CANCEL_FIRST_BARRIER
    assert barrier["order_count"] == 1
    assert barrier["data"]["cancel_scope_count"] == 1
    assert barrier["data"]["unscoped_cancel_count"] == 0
    assert barrier["data"]["dedicated_market_panic_bypass_count"] == 0
    assert barrier["data"]["unaffected_scope_create_count"] == 0


@pytest.mark.asyncio
async def test_cancel_first_allows_creates_for_unaffected_position_scopes(
    execution_shell,
):
    _wave, events = execution_shell
    bot = _PlanBot()
    stale = _order("stale")
    same_scope = _order("same_scope")
    other_pside = {**_order("other_pside"), "position_side": "short"}
    other_symbol = {**_order("other_symbol"), "symbol": "ETH/USDT:USDT"}

    await executor.execute_order_plan(
        bot,
        [stale],
        [same_scope, other_pside, other_symbol],
    )

    assert bot.cancelled == [stale]
    assert bot.created == [other_pside, other_symbol]
    assert bot.confirmations == [{"open_orders"}]
    [barrier] = [
        event
        for event in events
        if event["event_type"] == EventTypes.EXECUTION_CANCEL_FIRST_BARRIER
    ]
    assert barrier["order_count"] == 1
    assert barrier["data"]["cancel_scope_count"] == 1
    assert barrier["data"]["unscoped_cancel_count"] == 0
    assert barrier["data"]["dedicated_market_panic_bypass_count"] == 0
    assert barrier["data"]["unaffected_scope_create_count"] == 2


@pytest.mark.asyncio
async def test_cancel_first_defers_opposite_pside_on_same_symbol_in_one_way_mode(
    execution_shell,
):
    _wave, events = execution_shell
    bot = _PlanBot()
    bot._config_hedge_mode = False
    stale = _order("stale")
    opposite_pside = {**_order("opposite_pside"), "position_side": "short"}
    other_symbol = {**_order("other_symbol"), "symbol": "ETH/USDT:USDT"}

    await executor.execute_order_plan(
        bot,
        [stale],
        [opposite_pside, other_symbol],
    )

    assert bot.cancelled == [stale]
    assert bot.created == [other_symbol]
    [barrier] = [
        event
        for event in events
        if event["event_type"] == EventTypes.EXECUTION_CANCEL_FIRST_BARRIER
    ]
    assert barrier["order_count"] == 1
    assert barrier["data"]["cancel_scope_count"] == 1
    assert barrier["data"]["unscoped_cancel_count"] == 0
    assert barrier["data"]["unaffected_scope_create_count"] == 1


@pytest.mark.asyncio
async def test_unscoped_cancel_conservatively_defers_all_normal_creates(
    execution_shell,
):
    _wave, events = execution_shell
    bot = _PlanBot()
    stale = _order("stale")
    stale.pop("position_side")
    desired = {**_order("desired"), "symbol": "ETH/USDT:USDT"}

    await executor.execute_order_plan(bot, [stale], [desired])

    assert bot.cancelled == [stale]
    assert bot.created == []
    [barrier] = [
        event
        for event in events
        if event["event_type"] == EventTypes.EXECUTION_CANCEL_FIRST_BARRIER
    ]
    assert barrier["order_count"] == 1
    assert barrier["data"]["cancel_scope_count"] == 0
    assert barrier["data"]["unscoped_cancel_count"] == 1


@pytest.mark.asyncio
async def test_failed_cancellation_still_arms_full_confirmation_and_never_creates(
    execution_shell,
):
    bot = _PlanBot(cancel_error=RuntimeError("exchange cancellation failed"))

    with pytest.raises(RuntimeError, match="cancellation failed"):
        await executor.execute_order_plan(bot, [_order("stale")], [_order("desired")])

    assert bot.created == []
    assert bot.confirmations == [{"balance", "positions", "open_orders", "fills"}]


@pytest.mark.asyncio
async def test_only_dedicated_protective_market_panic_bypasses_cancel_first(
    execution_shell,
):
    bot = _PlanBot()
    market_panic = _order("market_panic", execution_type="market", panic=True)
    limit_panic = _order("limit_panic", execution_type="limit", panic=True)

    await executor.execute_order_plan(
        bot,
        [_order("stale")],
        [limit_panic, market_panic],
        configure_creations=False,
    )

    assert bot.created == [market_panic]
    assert bot.confirmations == [{"balance", "positions", "open_orders", "fills"}]


@pytest.mark.asyncio
async def test_dedicated_market_panic_survives_ambiguous_cancel_state_filter(
    execution_shell,
):
    bot = _PlanBot()
    market_panic = _order("market_panic", execution_type="market", panic=True)

    async def ambiguous_cancel(orders):
        bot.cancelled = list(orders)
        bot.state_change_detected_by_symbol.add(orders[0]["symbol"])
        return []

    bot.execute_cancellations_parent = ambiguous_cancel

    await executor.execute_order_plan(
        bot,
        [_order("stale")],
        [market_panic],
        configure_creations=False,
    )

    assert bot.created == [market_panic]
    assert bot.confirmations == [{"balance", "positions", "open_orders", "fills"}]


@pytest.mark.asyncio
async def test_exposure_increasing_market_panic_never_bypasses_cancel_first(
    execution_shell,
):
    bot = _PlanBot()
    malformed_panic = _order("market_panic", execution_type="market", panic=True)
    malformed_panic["reduce_only"] = False

    await executor.execute_order_plan(
        bot,
        [_order("stale")],
        [malformed_panic],
        configure_creations=False,
    )

    assert bot.created == []
    assert bot.confirmations == [{"balance", "positions", "open_orders", "fills"}]


@pytest.mark.asyncio
async def test_unsupported_generic_connector_keeps_legacy_same_wave_execution(
    execution_shell,
):
    bot = _PlanBot()
    bot._order_churn_gate_enabled_for_connector = False
    stale = _order("stale")
    desired = _order("desired")

    await executor.execute_order_plan(bot, [stale], [desired])

    assert bot.cancelled == [stale]
    assert bot.created == [desired]
    assert bot.confirmations == []


@pytest.mark.asyncio
async def test_local_create_deferral_consumes_no_churn_attempt(execution_shell):
    bot = _PlanBot()
    bot._order_churn_gate_state = OrderChurnGateState()
    bot.order_was_recently_updated = lambda _order: 1_000

    await executor.execute_order_plan(bot, [], [_order("desired")])

    assert bot.created == []
    assert list(bot._order_churn_gate_state.action_attempt_timestamps) == []


@pytest.mark.asyncio
async def test_final_churn_distance_recheck_runs_after_exchange_config_writes(
    execution_shell, monkeypatch
):
    bot = _PlanBot()
    bot._order_churn_gate_state = OrderChurnGateState()
    bot._order_churn_gate_state.record_action_attempts(
        1, now_monotonic=executor.time.monotonic()
    )
    bot.configured = []

    def live_value(key):
        return {
            "order_replacement_churn_gate_activation_count": 1,
            "order_replacement_churn_gate_window_minutes": 10.0,
            "max_n_creations_per_batch": 20,
            "order_replacement_churn_gate_market_distance_fraction": 0.005,
        }[key]

    async def update_configs(symbols):
        bot.configured.append(list(symbols))
        return set(symbols)

    async def final_market_recheck(_bot, orders, **kwargs):
        assert bot.configured == [[orders[0]["symbol"]]]
        orders[0]["_churn_gate_market_distance"] = 0.01
        return list(orders)

    bot.live_value = live_value
    bot.update_exchange_configs = update_configs
    monkeypatch.setattr(
        Passivbot,
        "_filter_fresh_market_snapshot_creations",
        final_market_recheck,
    )
    desired = _order("desired")
    desired["_churn_evidence"] = True

    await executor.execute_order_plan(bot, [], [desired])

    assert bot.configured == [[desired["symbol"]]]
    assert bot.created == []
    assert desired["_churn_gate_reason"] == "allowance_exhausted"


@pytest.mark.asyncio
async def test_exchange_config_uses_precreate_eligibility_snapshot(
    execution_shell, monkeypatch
):
    bot = _PlanBot()
    observed = {}

    async def update_configs(symbols, *, eligibility_now_ms):
        observed["symbols"] = list(symbols)
        observed["eligibility_now_ms"] = eligibility_now_ms
        return set(symbols)

    monkeypatch.setattr(executor, "_utc_ms", lambda: 12_345)
    bot.update_exchange_configs = update_configs
    desired = _order("desired")

    await executor.execute_order_plan(bot, [], [desired])

    assert observed == {
        "symbols": [desired["symbol"]],
        "eligibility_now_ms": 12_345,
    }
    assert bot.created == [desired]


@pytest.mark.asyncio
async def test_risk_first_capacity_applies_after_exchange_config_writes(
    execution_shell,
):
    bot = _PlanBot()
    bot.configured = []

    def live_value(key):
        return {
            "max_n_creations_per_batch": 1,
        }[key]

    async def update_configs(symbols):
        bot.configured.append(list(symbols))
        return set(symbols)

    bot.live_value = live_value
    bot.update_exchange_configs = update_configs
    ordinary = _order("ordinary")
    ordinary["symbol"] = "ETH/USDT:USDT"
    critical = _order("critical", panic=True)

    await executor.execute_order_plan(bot, [], [ordinary, critical])

    assert bot.configured == [[critical["symbol"], ordinary["symbol"]]]
    assert bot.created == [critical]
    assert ordinary["_churn_gate_reason"] == "batch_capacity"


def _limit_close(name, *, pside="long"):
    return dict(
        _order(name), position_side=pside, reduce_only=True,
        side={"long": "sell", "short": "buy"}[pside],
        pb_order_type=f"close_grid_{pside}",
    )


def _hyperliquid_capacity_bot(*, cap=1):
    bot = _PlanBot()
    bot.exchange = "hyperliquid"
    bot.hedge_mode = False
    bot.live_value = {"max_n_creations_per_batch": cap}.__getitem__
    bot.positions = {"BTC/USDT:USDT": {"long": {"size": 2.0}}}
    bot.fetched_open_orders = []
    bot._account_invalidation_generation = 0
    ledger = FreshnessLedger()
    bot._ensure_freshness_ledger = lambda: ledger
    return bot, ledger


def _capture_close_capacity_snapshot(bot, ledger, **overrides):
    epoch = ledger.begin_epoch()
    signatures = {
        "balance": 100.0,
        "positions": tuple(
            (symbol, side, position.get("size"))
            for symbol, sides in bot.positions.items() for side, position in sides.items()
        ),
        "open_orders": tuple(
            (order.get("symbol"), order.get("position_side"), order.get("side"))
            for order in bot.fetched_open_orders
            if isinstance(order, dict)
        ),
        "fills": (),
    }
    for surface, signature in signatures.items():
        ledger.stamp(surface, signature, now_ms=epoch * 100)
    kwargs = {
        "required_surfaces": signatures,
        "min_epochs": dict.fromkeys(signatures, epoch),
        **overrides,
    }
    bot._current_planning_snapshot = PlanningSnapshot.capture(
        ts_ms=epoch * 100, exchange=bot.exchange, user="test", ledger=ledger,
        symbols=(), market_snapshots={}, market_snapshot_max_age_ms=1000,
        account_invalidation_generation=bot._account_invalidation_generation,
        **kwargs,
    )
    return bot._current_planning_snapshot


@pytest.mark.parametrize(
    "case, eligibility, proof_reason, surface",
    [
        ("uncovered", None, None, None),
        ("resting_entry", None, None, None),
        ("covered", "resting_close_present", "account_snapshot_confirmed", None),
        ("opposite_side_close", "resting_close_present", "account_snapshot_confirmed", None),
        ("ambiguous", "ambiguous_resting_order", "account_snapshot_confirmed", None),
        ("flat", "position_not_held", "account_snapshot_confirmed", None),
        ("missing_size", "position_size_unavailable", "account_snapshot_confirmed", None),
        ("null_size", "position_size_unavailable", "account_snapshot_confirmed", None),
        ("nan_size", "position_size_unavailable", "account_snapshot_confirmed", None),
        ("infinite_size", "position_size_unavailable", "account_snapshot_confirmed", None),
        ("fill_sync", "position_fill_settling", "account_snapshot_confirmed", None),
        ("no_snapshot", None, "planning_snapshot_missing", None),
        ("missing_generation", None, "account_generation_missing", None),
        ("generation", None, "account_generation_changed", None),
        ("missing_stamp", None, "missing_snapshot_surfaces", None),
        ("account_epoch", None, "account_epoch_changed", None),
        ("surface_epoch", None, "surface_epoch_changed", "positions"),
        ("unconfirmed_stamp", None, "snapshot_surface_unconfirmed", "positions"),
        ("stale_signature", None, "surface_signature_changed", "open_orders"),
        ("missing_signature", None, "surface_signature_missing", "positions"),
        ("pending_fill", None, "authoritative_confirmation_pending", "fills"),
        ("pending_unknown", None, "authoritative_confirmation_pending", "other"),
        ("missing_committed", None, "committed_open_orders_unavailable", None),
        ("malformed_committed", None, "committed_open_order_malformed", None),
    ],
)
def test_hyperliquid_capacity_uses_confirmed_uncovered_close(
    execution_shell, case, eligibility, proof_reason, surface
):
    _, events = execution_shell
    bot, ledger = _hyperliquid_capacity_bot()
    close = _limit_close("close")
    entry = dict(_order("entry"), symbol="ETH/USDT:USDT")
    position = bot.positions[close["symbol"]]["long"]
    if case in {"flat", "null_size", "nan_size", "infinite_size"}:
        position["size"] = {
            "flat": 0.0, "null_size": None, "nan_size": float("nan"),
            "infinite_size": float("inf"),
        }[case]
    elif case == "missing_size":
        position.clear()
    if case == "covered":
        bot.fetched_open_orders = [close.copy()]
        bot.open_orders = {}
    elif case == "opposite_side_close":
        bot.fetched_open_orders = [_limit_close("resting", pside="short")]
    elif case == "ambiguous":
        bot.fetched_open_orders = [close.copy(), {"symbol": close["symbol"], "side": "sell"}]
    elif case == "resting_entry":
        bot.fetched_open_orders = [_order("resting")]
        bot.open_orders = {close["symbol"]: [close.copy()]}
    elif case == "malformed_committed":
        bot.fetched_open_orders = [{"side": "sell"}]

    snapshot = _capture_close_capacity_snapshot(bot, ledger)
    if case == "no_snapshot":
        snapshot = None
    elif case == "missing_generation":
        snapshot = SimpleNamespace(epoch=snapshot.epoch, surfaces=snapshot.surfaces)
    elif case == "generation":
        bot._account_invalidation_generation += 1
    elif case == "missing_stamp":
        snapshot = replace(
            snapshot, surfaces=tuple(stamp for stamp in snapshot.surfaces if stamp.name != "positions")
        )
    elif case == "account_epoch":
        ledger.begin_epoch()
    elif case == "surface_epoch":
        ledger.stamp("positions", ledger.surface_signature("positions"), now_ms=101, epoch=2)
    elif case == "unconfirmed_stamp":
        snapshot = _capture_close_capacity_snapshot(
            bot, ledger, min_epochs=dict.fromkeys(snapshot.required_surfaces, ledger.epoch + 2)
        )
    elif case == "stale_signature":
        ledger.stamp("open_orders", ("changed",), now_ms=101)
    elif case == "missing_signature":
        ledger.stamp("positions", now_ms=101)
        snapshot = replace(
            snapshot, surfaces=tuple(
                replace(stamp, signature=None) if stamp.name == "positions" else stamp
                for stamp in snapshot.surfaces
            )
        )
    elif case in {"pending_fill", "pending_unknown"}:
        bot._authoritative_pending_confirmations = {
            "fills" if case == "pending_fill" else "private-surface": ledger.epoch + 1
        }
        ledger.stamp("open_orders", ("also changed",), now_ms=101)
    elif case == "missing_committed":
        del bot.fetched_open_orders
    elif case == "fill_sync":
        bot.config = {"bot": {"portfolio": {"risk": {"hsl": {"scope": "coin"}}}}}
        bot._position_fill_sync = position_fill_sync.PositionFillSync(clock=lambda: 0.0)
        bot._position_fill_sync.observe({})
        bot._position_fill_sync.observe({(close["symbol"], "long"): (2.0, 100.0)})

    selected = executor._apply_creation_batch_capacity(
        bot, [entry, close], planning_snapshot=snapshot
    )
    (event,) = events
    assert event["event_type"] == EventTypes.EXECUTION_CREATE_DEFERRED
    assert event["reason_code"] == ReasonCodes.BATCH_CAPACITY
    if proof_reason is None:
        assert selected == [close]
        assert entry["_churn_gate_reason"] == "batch_capacity"
        assert "uncovered_close_priority" not in event["data"]
    else:
        assert selected == [entry]
        assert event["data"]["uncovered_close_priority"] == {
            "proof": {"reason": proof_reason, **({"surface": surface} if surface else {})},
            "selected_risk_critical": 0,
            "selected_uncovered": 0,
            "selected_ordinary": 1,
            "deferred_ordinary_closes": 1,
            "deferred_sample": [{
                "symbol": close["symbol"], "position_side": "long",
                "eligibility": eligibility or proof_reason,
            }],
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("lose_sink", [False, True])
async def test_hyperliquid_close_capacity_stable_tiers_and_bounded_sample(
    execution_shell, monkeypatch, lose_sink
):
    _, events = execution_shell
    bot, ledger = _hyperliquid_capacity_bot(cap=4)
    close_orders = [_limit_close(f"close-{i}") for i in range(11)]
    for i, order in enumerate(close_orders):
        order["symbol"] = f"COIN{i}/USDT:USDT"
        bot.positions[order["symbol"]] = {"long": {"size": 2.0}}
    risk_orders = [
        _order("panic", panic=True),
        _limit_close("protective-close"),
    ]
    risk_orders[1]["execution_priority"] = "risk_critical"
    entry = dict(_order("entry"), symbol="ETH/USDT:USDT")
    _capture_close_capacity_snapshot(bot, ledger)

    if lose_sink:
        def fail_capacity_event(_bot, **event):
            events.append(event)
            raise RuntimeError("unavailable diagnostic sink")

        monkeypatch.setattr(Passivbot, "_emit_execution_create_filter_event", fail_capacity_event)

    await executor.execute_order_plan(
        bot, [], [entry, close_orders[0], risk_orders[0], *close_orders[1:], risk_orders[1]]
    )

    assert bot.created == [*risk_orders, *close_orders[:2]]
    assert all(order["_churn_gate_reason"] == "batch_capacity" for order in close_orders[2:])
    (event,) = events
    diagnostic = event["data"]["uncovered_close_priority"]
    assert diagnostic["selected_risk_critical"] == 2
    assert diagnostic["selected_uncovered"] == 2
    assert diagnostic["selected_ordinary"] == 0
    assert diagnostic["deferred_ordinary_closes"] == 9
    assert diagnostic["deferred_sample"] == [
        {"symbol": order["symbol"], "position_side": "long", "eligibility": "eligible_for_priority"}
        for order in close_orders[2:10]
    ]


@pytest.mark.asyncio
async def test_hyperliquid_capacity_preserves_native_realized_loss_order(execution_shell):
    _, events = execution_shell
    bot, ledger = _hyperliquid_capacity_bot(cap=2)
    bot._loss_gate_enabled = lambda: True
    snapshot = _capture_close_capacity_snapshot(bot, ledger)
    uncovered = _limit_close("uncovered")
    allocated = dict(_limit_close("allocated"), symbol="ETH/USDT:USDT")
    risk = _order("risk", panic=True)
    bot._realized_close_allocation = SimpleNamespace(
        snapshot=snapshot, headroom=1, priority={realized_close_admission._order_key(allocated): 0}
    )
    await executor.execute_order_plan(bot, [], [uncovered, risk, allocated])

    assert bot.created == [risk, allocated]
    (event,) = events
    diagnostic = event["data"]["uncovered_close_priority"]
    assert diagnostic["proof"] == {"reason": "realized_loss_order_preserved"}
    assert diagnostic["deferred_sample"][0]["eligibility"] == "realized_loss_order_preserved"


@pytest.mark.parametrize("exchange, cap, ordinary_close", [
    ("bybit", 1, True), ("hyperliquid", 2, True), ("hyperliquid", 1, False),
])
def test_uncovered_close_capacity_payload_absent_when_inapplicable(
    execution_shell, exchange, cap, ordinary_close
):
    _, events = execution_shell
    bot, ledger = _hyperliquid_capacity_bot(cap=cap)
    bot.exchange = exchange
    entry = _order("entry")
    close = _limit_close("close")
    if not ordinary_close:
        close["type"] = "market"
    orders = [entry, close]
    snapshot = _capture_close_capacity_snapshot(bot, ledger)
    expected = [close, entry] if ordinary_close else orders
    assert executor._apply_creation_batch_capacity(bot, orders, planning_snapshot=snapshot) == expected[:cap]
    assert len(events) == 2 - cap
    assert all("uncovered_close_priority" not in event["data"] for event in events)


@pytest.mark.asyncio
@pytest.mark.parametrize("exchange", ["hyperliquid", "kucoin", "bitget", "bybit"])
async def test_uncovered_close_precedes_unrelated_cancel(execution_shell, exchange):
    bot, ledger = _hyperliquid_capacity_bot()
    bot.exchange = exchange
    entry = dict(_order("entry"), symbol="ETH/USDT:USDT")
    close = _limit_close("uncovered-close")
    stale = dict(_limit_close("stale"), symbol="LTC/USDT:USDT")
    bot.fetched_open_orders = [stale]
    _capture_close_capacity_snapshot(bot, ledger)
    await executor.execute_order_plan(bot, [stale], [entry, close])
    assert bot.cancelled == []
    assert bot.created == [close]


@pytest.mark.asyncio
@pytest.mark.parametrize("exchange", ["hyperliquid", "binance"])
async def test_profitable_uncovered_close_retains_close_first_and_batch_priority_with_loss_gate(
    execution_shell, exchange
):
    from fractions import Fraction

    bot, ledger = _hyperliquid_capacity_bot(cap=1)
    bot.exchange = exchange
    bot._loss_gate_enabled = lambda: True
    entry = dict(_order("entry"), symbol="ETH/USDT:USDT")
    profitable_close = _limit_close("profitable-close")
    lossy_close = dict(_limit_close("lossy-close"), symbol="SOL/USDT:USDT", price=95.0)
    bot.positions[lossy_close["symbol"]] = {"long": {"size": 2.0}}
    stale_entry = dict(_order("stale-entry"), symbol="LTC/USDT:USDT")
    bot.fetched_open_orders = [stale_entry]
    snapshot = _capture_close_capacity_snapshot(bot, ledger)
    bot._realized_close_allocation = SimpleNamespace(
        snapshot=snapshot,
        headroom=Fraction(10),
        losses={
            realized_close_admission._order_key(profitable_close): Fraction(0),
            realized_close_admission._order_key(lossy_close): Fraction(5),
        },
        priority={
            realized_close_admission._order_key(lossy_close): 0,
            realized_close_admission._order_key(profitable_close): 1,
        },
    )

    # Profitable uncovered close takes close-first priority ahead of unrelated entry cancels.
    await executor.execute_order_plan(bot, [stale_entry], [entry, profitable_close])
    assert bot.cancelled == []
    assert bot.created == [profitable_close]

    # Loss-spending uncovered close does NOT bypass cancels via close-first priority.
    bot.cancelled.clear()
    bot.created.clear()
    await executor.execute_order_plan(bot, [stale_entry], [entry, lossy_close])
    assert bot.cancelled == [stale_entry]
    assert bot.created == [lossy_close]

    # With no cancels, profitable uncovered close beats entries and is not starved on Hyperliquid/Binance.
    bot.cancelled.clear()
    bot.created.clear()
    bot._realized_close_allocation.priority = {
        realized_close_admission._order_key(profitable_close): 1,
    }
    await executor.execute_order_plan(bot, [], [entry, profitable_close])
    assert bot.created == [profitable_close]


@pytest.mark.asyncio
async def test_capacity_selects_later_admissible_order_after_churn_deferral(
    execution_shell,
):
    bot = _PlanBot()
    bot._order_churn_gate_state = OrderChurnGateState()
    bot._order_churn_gate_state.record_action_attempts(
        1, now_monotonic=executor.time.monotonic()
    )
    bot.configured = []

    def live_value(key):
        return {
            "max_n_creations_per_batch": 1,
            "order_replacement_churn_gate_activation_count": 1,
            "order_replacement_churn_gate_window_minutes": 10.0,
            "order_replacement_churn_gate_market_distance_fraction": 0.005,
        }[key]

    async def update_configs(symbols):
        bot.configured.append(list(symbols))
        return set(symbols)

    bot.live_value = live_value
    bot.update_exchange_configs = update_configs
    far_churn = _order("far_churn")
    far_churn["symbol"] = "ETH/USDT:USDT"
    far_churn["_churn_evidence"] = True
    far_churn["_churn_gate_market_distance"] = 0.01
    stable = _order("stable")
    stable["_churn_evidence"] = False

    await executor.execute_order_plan(bot, [], [far_churn, stable])

    assert bot.configured == [[stable["symbol"], far_churn["symbol"]]]
    assert bot.created == [stable]
    assert far_churn["_churn_gate_reason"] == "allowance_exhausted"


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred_sibling", [False, True])
@pytest.mark.parametrize("strategy_hedge_mode", [False, True])
async def test_confirmed_uncovered_bitunix_close_executes_after_replan(
    execution_shell, deferred_sibling, strategy_hedge_mode
):
    from live.freshness import FreshnessLedger
    from live.planning_snapshot import PlanningSnapshot

    bot = _PlanBot()
    bot.exchange = "bitunix"
    bot._config_hedge_mode = strategy_hedge_mode
    ledger = FreshnessLedger()
    bot._ensure_freshness_ledger = lambda: ledger
    bot._order_churn_gate_state = OrderChurnGateState()
    bot._order_churn_gate_state.record_action_attempts(
        1, now_monotonic=executor.time.monotonic()
    )
    bot._authoritative_pending_confirmations = {}
    bot.live_value = {
        "max_n_creations_per_batch": 1,
        "order_replacement_churn_gate_activation_count": 1,
        "order_replacement_churn_gate_window_minutes": 10.0,
        "order_replacement_churn_gate_market_distance_fraction": 0.005,
    }.__getitem__
    close = dict(
        _order("replacement"),
        side="sell",
        reduce_only=True,
        pb_order_type="close_grid_long",
        _churn_evidence=True,
        _churn_gate_market_distance=0.01,
    )
    old = dict(close, id="old", price=98.0)
    symbol = close["symbol"]
    bot.positions = {symbol: {"long": {"size": 2.0}}}
    bot.fetched_open_orders = [old]

    def capture_account():
        ledger.begin_epoch()
        signatures = {
            "positions": ((symbol, "long", 2.0),),
            "open_orders": tuple(order["id"] for order in bot.fetched_open_orders),
        }
        for surface, signature in signatures.items():
            ledger.stamp(surface, signature, now_ms=1000)
        bot._current_planning_snapshot = PlanningSnapshot.capture(
            ts_ms=1000,
            exchange=bot.exchange,
            user="test",
            ledger=ledger,
            required_surfaces=signatures,
            min_epochs=dict.fromkeys(signatures, ledger.epoch),
            symbols=(),
            market_snapshots={},
            market_snapshot_max_age_ms=1000,
        )

    capture_account()
    await executor.execute_order_plan(bot, [old], [close])
    assert bot.cancelled == [old]
    assert bot.created == []
    assert bot.confirmations == [{"open_orders"}]

    bot.fetched_open_orders = []
    capture_account()
    entry = dict(_order("entry"), symbol="ETH/USDT:USDT")
    plan = [entry, close]
    if deferred_sibling:
        sibling = dict(close, name="recent-close", price=103.0)
        plan.append(sibling)
        bot.order_was_recently_updated = lambda order: 1000 if order is sibling else 0
    await executor.execute_order_plan(bot, [], plan)

    if deferred_sibling:
        assert bot.created == [entry]
        assert close["_churn_gate_reason"] == "allowance_exhausted"
    else:
        assert bot.created == [close]
        assert close["_churn_gate_reason"] == "uncovered_close_exempt"
        assert entry["_churn_gate_reason"] == "batch_capacity"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dirty_stage", ["before_execution", "configuration", "market_refresh"]
)
async def test_account_invalidation_after_planning_defers_all_ordinary_creates(
    execution_shell, monkeypatch, dirty_stage
):
    from types import SimpleNamespace
    from live import reconciler
    from live.freshness import FreshnessLedger

    wave, events = execution_shell
    bot = _PlanBot()
    ledger = FreshnessLedger()
    ledger.begin_epoch()
    bot._ensure_freshness_ledger = lambda: ledger
    bot._request_authoritative_confirmation = (
        lambda surfaces, **kwargs: bot.confirmations.append(set(surfaces))
    )
    bot._current_planning_snapshot = SimpleNamespace(account_invalidation_generation=0)
    desired = _order("desired")

    def invalidate():
        # A different symbol's fill still changes account balance/exposure.
        reconciler.mark_account_critical_state_dirty(
            bot, reason="order_ws_fill", symbols=["ETH/USDT:USDT"], source="order_ws"
        )

    async def configure(symbols):
        if dirty_stage == "configuration":
            invalidate()
        return set(symbols)

    async def market_refresh(_bot, orders, **kwargs):
        if dirty_stage == "market_refresh":
            invalidate()
        return orders

    bot.update_exchange_configs = configure
    monkeypatch.setattr(
        Passivbot, "_filter_fresh_market_snapshot_creations", market_refresh
    )
    if dirty_stage == "before_execution":
        invalidate()

    await executor.execute_order_plan(bot, [], [desired])

    assert bot.created == []
    assert wave["skipped_create"] == 1
    assert bot.confirmations == [{"balance", "positions", "open_orders", "fills"}]
    assert any(
        event["reason_code"] == ReasonCodes.STATE_CHANGE_DETECTED for event in events
    )

    # A newly planned authoritative cohort may trade again; invalidations do not latch.
    bot._current_planning_snapshot.account_invalidation_generation = (
        bot._account_invalidation_generation
    )
    bot.update_exchange_configs = _PlanBot.update_exchange_configs.__get__(bot)

    async def fresh_market(_bot, orders, **kwargs):
        return orders

    monkeypatch.setattr(
        Passivbot, "_filter_fresh_market_snapshot_creations", fresh_market
    )
    await executor.execute_order_plan(bot, [], [desired])
    assert bot.created == [desired]


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_route", ["ccxt", "base", "hyperliquid"])
@pytest.mark.parametrize("invalidate_at", ["batch_yield", "first_connector"])
@pytest.mark.parametrize(
    "order_kind", ["entry", "market_entry", "normal_panic", "dedicated_panic"]
)
async def test_account_invalidation_rechecked_inside_each_connector_task(
    execution_shell, monkeypatch, batch_route, invalidate_at, order_kind
):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import Mock
    from exchanges.ccxt_bot import CCXTBot
    from exchanges.hyperliquid import HyperliquidBot
    from live import reconciler
    from live.freshness import FreshnessLedger

    class Bot(_PlanBot, Passivbot):
        execute_orders_parent = Passivbot.execute_orders_parent
        _execute_order_and_record_ack = HyperliquidBot._execute_order_and_record_ack
        did_create_order = Passivbot.did_create_order

    _wave, filter_events = execution_shell
    dedicated_panic = order_kind == "dedicated_panic"
    bot = Bot()
    # Exercise each adapter's guarded write against a changing admission fact.
    # Full account/quote validation is covered by the owner integration suite.
    from live import hsl_live

    admitted_generation = getattr(bot, "_account_invalidation_generation", 0)
    admission = SimpleNamespace(
        _write_lock=asyncio.Lock(),
        admit=lambda order, action=None: getattr(
            bot, "_account_invalidation_generation", 0
        )
        == admitted_generation,
    )
    monkeypatch.setattr(hsl_live, "owner", lambda bot: admission)
    bot._current_planning_snapshot = SimpleNamespace(account_invalidation_generation=0)
    bot._order_churn_gate_state = OrderChurnGateState()
    bot._health_orders_placed = 0
    bot.get_exchange_time = lambda: 1_000_000
    bot.live_value = lambda key: {
        "max_n_creations_per_batch": 10,
        "order_replacement_churn_gate_activation_count": 10,
        "order_replacement_churn_gate_window_minutes": 10.0,
        "order_replacement_churn_gate_market_distance_fraction": 0.005,
    }[key]
    ledger = FreshnessLedger()
    ledger.begin_epoch()
    bot._ensure_freshness_ledger = lambda: ledger
    bot._request_authoritative_confirmation = lambda surfaces, **kwargs: None
    for name in (
        "log_order_action",
        "_log_order_action_summary",
        "_log_market_execution_notice",
        "add_to_recent_order_executions",
        "add_new_order",
        "_monitor_record_event",
        "_monitor_order_payload",
        "_emit_execution_connector_call_started_event",
        "_schedule_forager_candidate_candle_refresh",
    ):
        setattr(bot, name, Mock())
    recorded_orders = Mock()
    monkeypatch.setattr(Passivbot, "_record_emitted_order_custom_id", recorded_orders)
    order_events = []
    monkeypatch.setattr(
        Passivbot,
        "_emit_execution_order_event",
        lambda *args, **kwargs: order_events.append(kwargs),
    )
    failures = []

    async def handle_failures(items):
        failures.extend(items)

    bot._handle_order_write_failures = handle_failures

    def invalidate():
        reconciler.mark_account_critical_state_dirty(
            bot, reason="order_ws_fill", symbols=["ETH/USDT:USDT"], source="order_ws"
        )

    calls = []

    async def create_order(**params):
        calls.append(params)
        if invalidate_at == "first_connector" and len(calls) == 1:
            invalidate()
        return {"id": str(len(calls)), "status": "open"}

    bot.cca = SimpleNamespace(create_order=create_order)
    route = {
        "ccxt": CCXTBot.execute_orders,
        "base": Passivbot.execute_orders,
        "hyperliquid": HyperliquidBot.execute_orders,
    }[batch_route]

    async def execute_orders(orders):
        # The coroutine is entered only after the executor's batch-level check.
        if invalidate_at == "batch_yield":
            asyncio.get_running_loop().call_soon(invalidate)
        return await route(bot, orders)

    bot.execute_orders = execute_orders
    orders = [
        _order(
            str(i),
            execution_type="limit" if order_kind == "entry" else "market",
            panic=order_kind.endswith("panic"),
        )
        for i in range(2)
    ]
    from live.fresh_entry_eligibility import FreshEntryEligibilityTrace

    trace = FreshEntryEligibilityTrace()
    if not order_kind.endswith("panic"):
        for order in orders:
            order["pb_order_type"] = "entry_initial_normal_long"
    trace.record_ideal_orders(orders)
    trace.record_evaluated(orders[0]["symbol"], "long")
    bot._fresh_entry_eligibility_trace = trace
    eligibility = []
    monkeypatch.setattr(
        Passivbot,
        "_emit_initial_entry_eligibility_event",
        lambda _bot, *, data, wave=None: eligibility.append(data),
    )
    await executor.execute_order_plan(
        bot, [], orders, configure_creations=not dedicated_panic
    )

    expected_calls = int(invalidate_at == "first_connector")
    assert len(calls) == expected_calls
    assert len(eligibility) == 1
    assert sum(row["eligible_count"] for row in eligibility[0]["records"]) == (
        0 if order_kind.endswith("panic") else expected_calls
    )
    assert (
        sum(
            event["event_type"] == EventTypes.EXECUTION_CREATE_SENT
            for event in order_events
        )
        == expected_calls
    )
    assert len(bot._order_churn_gate_state.action_attempt_timestamps) == expected_calls
    assert (
        sum(
            call.kwargs.get("status") == "submitted"
            for call in recorded_orders.call_args_list
        )
        == expected_calls
    )
    assert failures == []
    assert not any(
        event["event_type"] == EventTypes.EXECUTION_AMBIGUOUS for event in order_events
    )
    assert (
        sum(
            event["event_type"] == EventTypes.EXECUTION_CREATE_SKIPPED
            for event in filter_events
        )
        == 2 - expected_calls
    )


@pytest.mark.parametrize("response, requires_fills", [
    ({"status": "canceled", "filled": "0"}, False),
    ({"status": "canceled", "filled": "0.25"}, True),
    ({"status": "closed"}, True),
    ({"status": "partially_filled"}, True),
    ({"filled": "unavailable"}, True),
    ({"_passivbot_cancel_requires_full_authoritative_confirmation": True}, True),
])
def test_cancel_fill_evidence_controls_full_confirmation(response, requires_fills):
    assert Passivbot._cancel_result_requires_full_authoritative_confirmation(None, response) is requires_fills


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["rejected", "raw_rejection", "uncertain", "generation", "symbol"])
async def test_postponed_cancel_after_priority_submission(execution_shell, monkeypatch, outcome):
    bot, ledger = _hyperliquid_capacity_bot()
    close = _limit_close("priority")
    stale = dict(_limit_close("stale"), symbol="LTC/USDT:USDT")
    bot.fetched_open_orders = [stale]
    _capture_close_capacity_snapshot(bot, ledger)
    bot.log_order_action = bot._log_order_action_summary = lambda *a, **kw: None
    bot.did_create_order = lambda result: False
    bot._resolve_pb_order_type = lambda order: order["pb_order_type"]
    monkeypatch.setattr(Passivbot, "_emit_execution_order_event", lambda *a, **kw: None)
    bot.execute_orders_parent = lambda orders: executor.execute_orders_parent(bot, orders)

    async def submit(orders):
        assert orders == [close]
        if outcome == "generation":
            bot._account_invalidation_generation += 1
        if outcome == "symbol":
            bot.state_change_detected_by_symbol.add(close["symbol"])
        if outcome == "raw_rejection":
            return [{"info": {"ordStatus": "Rejected"}}]
        return [{} if outcome == "uncertain" else {"status": "rejected"}]

    async def unacknowledged_cancel(orders):
        bot.cancelled.extend(orders)
        return []

    bot.execute_orders = submit
    bot.execute_cancellations_parent = unacknowledged_cancel
    await executor.execute_order_plan(bot, [stale], [close])
    assert bot.cancelled == ([stale] if outcome in {"rejected", "raw_rejection"} else [])
    if outcome in {"rejected", "uncertain"}:
        assert "fills" in bot.confirmations[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome, cancels", [
    ({"info": {"orderStatus": "Rejected"}}, 1),
    ({"status": "rejected"}, 1),
    ({"id": "1", "status": "canceled", "filled": 0.0}, 1),
    ({"id": "1", "status": "failed", "info": {"cumExecQty": "0"}}, 1),
    ({"id": "1", "status": "canceled", "filled": 0.5}, 0),
    ({"id": "1", "status": "expired", "filled": "0.25"}, 0),
    ({"id": "1", "status": "canceled"}, 0),
    ({"id": "1", "status": "rejected"}, 0),
    ({"status": "rejected", "info": {"ordId": "1"}}, 0),
    ({"status": "failed", "info": {"cumQty": "NaN"}}, 0),
    ({"status": "rejected", "filled": "Infinity"}, 0),
    ({"status": "canceled", "filled": "0", "info": {"accFillSz": "0.01"}}, 0),
    ({"status": "canceled", "filled": "0", "info": {"status": "PART_FILLED_CANCELED"}}, 0),
    (InvalidOrder('okx {"code":"51016","msg":"too many orders"}'), 0),
    (InvalidOrder('okx {"sCode":"51011"}'), 0),
    (InvalidOrder('binanceusdm {"code":-4116}'), 0),
    (InvalidOrder('bybit {"retCode":170141}'), 0),
    (InvalidOrder('bybit {"retCode":110072}'), 0),
    (DuplicateOrderId("Too many open orders"), 0),
    (OrderNotFound("Order was never placed, already canceled, or filled."), 0),
    (OrderNotCached("too many orders"), 0),
    (InvalidOrder("unknown order error"), 0),
    (ExchangeError("unclassified exchange error"), 0),
    (InsufficientFunds("client order id already exists"), 0),
    (ExchangeNotAvailable("too many orders"), 0),
    (DDoSProtection("too many orders"), 0),
    (RateLimitExceeded("too many orders"), 0),
    pytest.param(InvalidOrder("Bitunix error 30099"), 0, id="pending-unrecognized-bitunix"),
    pytest.param(InsufficientFunds("Bitunix error 20003"), 0, id="pending-bitunix-veto"),
    pytest.param({"status": "expired", "id": "1", "filled": 0}, 0, id="gateio-ack"),
    (ExchangeError('okx {"sCode":"51025"}'), 1),
    (ExchangeError('kucoin {"code":"126011"}'), 1),
    (OperationRejected('binanceusdm {"code":-2025}'), 1),
    (InvalidOrder("order count exceeds the limit"), 1),
    (InsufficientFunds("insufficient funds"), 1),
    pytest.param(None, 1, id="proven-bitunix-rejection"),
    (ExchangeError("Too many open orders"), 1),
    (NetworkError("offline"), 0),
    (RequestTimeout("timeout"), 0),
    ({}, 0),
    ({"status": "open"}, 0),
])
async def test_priority_close_connector_confirmation(
    execution_shell, monkeypatch, request, outcome, cancels
):
    from test_hsl_runtime import NOW, bot as make_account

    bot, ledger = _hyperliquid_capacity_bot()
    vars(bot).update(vars(make_account()))
    bot._ensure_freshness_ledger = lambda: ledger
    bot.config["bot"]["long"]["risk"]["hsl"]["enabled"] = False
    close = dict(_limit_close("priority"), symbol=next(iter(bot.positions)))
    bot.add_to_recent_order_cancellations = lambda order: None
    bot.add_to_recent_order_executions = lambda order: bot.created.append(order)
    stale = dict(_limit_close("stale"), symbol="LTC/USDT:USDT", id="stale")
    bot.open_orders = {stale["symbol"]: [stale]}
    bot.fetched_open_orders = [stale]
    _capture_close_capacity_snapshot(bot, ledger)
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    for surface, state in ledger.surfaces.items():
        ledger.stamp(surface, state.signature, now_ms=NOW)
    monkeypatch.setattr("utils.utc_ms", lambda: NOW)
    owner = hsl_live.owner(bot)
    wave = hsl_live.Wave(
        NOW, NOW, (), (), (), hsl_runtime.observe_positions(bot).payload,
        hsl_runtime.observe_open_orders(bot), bot.get_raw_balance(), 0,
    )
    owner.capture = lambda **kwargs: wave
    owner.bind(wave, [stale], [close])
    calls = []
    recovery = SimpleNamespace(pending=False)
    pending_bitunix = isinstance(outcome, Exception) and "Bitunix" in str(outcome)
    confirmations = []

    def request_confirmation(surfaces):
        confirmations.append((list(calls), set(surfaces)))
        Passivbot._request_authoritative_confirmation(bot, surfaces)

    async def fetch(action, method):
        calls.append(action)
        if action == "cancel":
            assert not getattr(bot, "_authoritative_pending_confirmations", {})
            return {"id": "stale"}
        if outcome is None:
            BitunixClient._raise_api_error("30003", "placement rejected", placement_rejected=True)
        if isinstance(outcome, Exception):
            recovery.pending = pending_bitunix
            raise outcome
        return outcome

    bot.cca = SimpleNamespace(fetch=fetch, ordinary_create_recovery=recovery)
    bot._ordinary_create_recovery_pending = lambda: recovery.pending
    bot._request_authoritative_confirmation = request_confirmation
    bot.log_order_action = bot._log_order_action_summary = lambda *a, **kw: None
    gateio_ack = request.node.callspec.id == "gateio-ack"
    did_create_order = GateIOBot.did_create_order if gateio_ack else Passivbot.did_create_order
    bot.did_create_order = did_create_order.__get__(bot)
    bot._health_orders_placed = 0
    bot.add_new_order = lambda order, *, source: None
    bot._monitor_record_event = lambda *args, **kwargs: None
    bot._monitor_order_payload = lambda order, *, source: order
    bot._resolve_pb_order_type = lambda order: order["pb_order_type"]
    monkeypatch.setattr(Passivbot, "_emit_execution_order_event", lambda *a, **kw: None)
    bot.execute_orders_parent = lambda orders: executor.execute_orders_parent(bot, orders)

    @hsl_live.connector_write("create")
    async def create(bot, order):
        return await bot.cca.fetch("create", "POST")

    @hsl_live.connector_write("cancel")
    async def cancel(bot, order):
        return await bot.cca.fetch("cancel", "DELETE")

    async def submit(orders):
        results = await asyncio.gather(*(create(bot, order) for order in orders), return_exceptions=True)
        assert bool(getattr(bot, "_authoritative_pending_confirmations", {})) == (cancels == 0)
        return results

    async def cancel_orders(orders):
        return [await cancel(bot, order) for order in orders]

    bot.execute_orders = submit
    bot.execute_cancellations_parent = cancel_orders
    await executor.execute_order_plan(bot, [stale], [close])
    assert calls == ["create"] + ["cancel"] * cancels
    full = {"balance", "positions", "open_orders", "fills"}
    if gateio_ack:
        # An acknowledged but expired create is not resting and needs fills.
        assert confirmations[0] == (["create"], full)
    elif cancels:
        # The clean postponed cancel requests open orders at transport and at
        # cancel-first finalization; the rejected priority close needs fills.
        assert confirmations == [
            (["create", "cancel"], {"open_orders"}),
            (["create", "cancel"], {"open_orders"}),
            (["create", "cancel"], full),
        ]
    else:
        assert confirmations[0] == (["create"], full)
    if isinstance(outcome, Exception):
        assert bot.created == ([] if cancels else [close])
    if gateio_ack:
        assert bot._health_orders_placed == 1
    assert bot._authoritative_pending_confirmations["open_orders"] > ledger.epoch


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["missing", "stale", "invalid", "failed_refresh", "missing_at_plan"])
async def test_missing_flat_quote_allows_held_close_to_reach_submission(
    execution_shell, monkeypatch, damage
):
    from live import market_data
    from live.market_snapshot import MarketSnapshot, MarketSnapshotUnavailable
    from live.planning_snapshot import PlanningMarketSnapshot
    from utils import utc_ms

    bot, ledger = _hyperliquid_capacity_bot(cap=2)
    bot.exchange = "bybit"
    close = _limit_close("take-profit")
    entry = dict(_order("entry"), symbol="ETH/USDT:USDT")
    held, flat = close["symbol"], entry["symbol"]
    now = utc_ms()
    quotes = {
        symbol: MarketSnapshot(symbol, 100, 100, 100, now, "test")
        for symbol in (held, flat)
    }
    snapshot = _capture_close_capacity_snapshot(bot, ledger)
    bot._current_planning_snapshot = replace(
        snapshot, symbols=(held, flat), market_snapshots=tuple(
            PlanningMarketSnapshot.from_snapshot(row) for row in quotes.values()
            if damage != "missing_at_plan" or row.symbol == held
        )
    )
    bot.config = {}
    bot._market_snapshot_signature = lambda symbols, rows: market_data.market_snapshot_signature(bot, symbols, rows)
    bot._record_market_snapshot_surface = lambda symbols, rows: market_data.record_market_snapshot_surface(bot, symbols, rows)
    bot._market_snapshot_signature_invalid = lambda symbols: market_data.market_snapshot_signature_invalid(bot, symbols)
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._log_symbols = Passivbot._log_symbols
    bot._log_compact_symbol_payload = str
    bot._emit_execution_create_filter_event = lambda **kwargs: execution_shell[1].append(kwargs)
    from live.planning_gates import current_planning_snapshot_invalid_for_creations
    bot._current_planning_snapshot_invalid_for_creations = (
        lambda symbols: current_planning_snapshot_invalid_for_creations(bot, symbols)
    )
    if damage == "missing":
        del quotes[flat]
    elif damage == "invalid":
        quotes[flat] = replace(quotes[flat], bid=0)
    elif damage == "stale":
        quotes[flat] = replace(quotes[flat], fetched_ms=now - 20_000)

    async def read(symbols, **_):
        if damage == "failed_refresh" and flat in symbols:
            raise MarketSnapshotUnavailable("flat quote unavailable")
        return {s: quotes[s] for s in symbols if s in quotes}

    bot._get_live_market_snapshots = read
    monkeypatch.setattr(Passivbot, "_filter_fresh_market_snapshot_creations",
                        market_data.filter_fresh_market_snapshot_creations)
    await executor.execute_order_plan(bot, [], [entry, close])
    assert bot.created == [close]
    assert any(event.get("symbols") == [flat] for event in execution_shell[1])


@pytest.mark.parametrize(
    "change",
    [
        "withdrawn", "partial", "residual", "oversized", "different_role", "unknown",
        "multiple_resting", "multiple_planned", "wrong_id", "ambiguous", "flat",
        "panic", "risk", "loss_unknown", "unconfirmed",
    ],
)
def test_close_cancel_keeps_precedence_without_proven_ordinary_reprice(change):
    bot, ledger = _hyperliquid_capacity_bot()
    old = dict(_limit_close("old"), id="old", price=102.0)
    replacement = dict(_limit_close("new"), price=101.0)
    entry = _order("entry")
    creates = [replacement]
    bot.fetched_open_orders = [old, entry]
    if change == "withdrawn":
        creates.clear()
    elif change == "partial":
        old["_working_partial"] = True
    elif change == "residual":
        replacement["residual_order_ref"] = "old"
    elif change == "oversized":
        old["qty"] = 1.1
    elif change == "different_role":
        old["pb_order_type"] = "close_trailing_long"
    elif change == "unknown":
        old["pb_order_type"] = "unknown"
    elif change == "multiple_resting":
        bot.fetched_open_orders.append(dict(old, id="sibling"))
    elif change == "multiple_planned":
        creates.append(dict(replacement, price=103.0))
    elif change == "wrong_id":
        bot.fetched_open_orders[0] = dict(old, id="other")
    elif change == "ambiguous":
        bot.fetched_open_orders.append(dict(entry, side=None))
    elif change == "flat":
        bot.positions[old["symbol"]]["long"]["size"] = 0.0
    elif change == "panic":
        creates.append(_order("panic", panic=True))
    elif change == "risk":
        replacement["execution_priority"] = "risk_critical"
    elif change == "loss_unknown":
        bot._loss_gate_enabled = lambda: True
    snapshot = _capture_close_capacity_snapshot(bot, ledger)
    if change == "unconfirmed":
        bot._authoritative_pending_confirmations = {"fills": ledger.epoch + 1}
    cancels = [entry, old]
    priority, blockers, reprices = executor._ordinary_close_priorities(bot, cancels, creates, snapshot)
    assert not priority and not blockers and not reprices
    assert executor._rank_cancels(bot, cancels, blockers, reprices) == [old, entry]


@pytest.mark.parametrize("hedge", [False, True])
@pytest.mark.parametrize("covered", [False, True])
def test_close_dependency_uses_exchange_scope_and_preserves_distance_order(hedge, covered):
    bot, ledger = _hyperliquid_capacity_bot()
    bot.hedge_mode = hedge
    old = dict(_limit_close("old"), id="old", price=102.0)
    opposite = dict(_order("opposite"), position_side="short", side="sell")
    unrelated = [dict(_order(symbol), symbol=symbol) for symbol in ("Z", "B")]
    cancels = [*unrelated, opposite]
    if covered:
        cancels.insert(0, old)
    bot.fetched_open_orders = cancels
    snapshot = _capture_close_capacity_snapshot(bot, ledger)
    new = dict(_limit_close("new"), price=101.0)
    priority, blockers, reprices = executor._ordinary_close_priorities(bot, cancels, [new], snapshot)
    assert priority == ([new] if hedge and not covered else [])
    ranked = executor._rank_cancels(bot, cancels, blockers, reprices)
    assert ranked == (cancels if hedge else [opposite, *([old] if covered else []), *unrelated])


def test_uncovered_prerequisite_precedes_other_reprices_but_not_unsafe_retirement():
    bot, ledger = _hyperliquid_capacity_bot()
    symbol = "AAA/USDT:USDT"
    bot.positions[symbol] = {"long": {"size": 1.0}}
    unsafe = dict(_limit_close("retire"), symbol="BBB/USDT:USDT")
    old = dict(_limit_close("old"), id="old", price=102.0)
    reprice = _limit_close("new")
    uncovered = dict(_limit_close("uncovered"), symbol=symbol)
    dependency = dict(_order("dependency"), symbol=symbol)
    unrelated = dict(_order("unrelated"), symbol="CCC/USDT:USDT")
    cancels = [unrelated, old, unsafe, dependency]
    bot.fetched_open_orders = cancels
    snapshot = _capture_close_capacity_snapshot(bot, ledger)
    priority, blockers, reprices = executor._ordinary_close_priorities(
        bot, cancels, [reprice, uncovered], snapshot
    )
    assert not priority
    assert executor._rank_cancels(bot, cancels, blockers, reprices) == [
        unsafe, dependency, old, unrelated
    ]
    bot.PB_modes = {"long": {unrelated["symbol"]: "tp_only_with_active_entry_cancellation"}}
    assert executor._rank_cancels(bot, cancels, blockers, reprices) == [
        unrelated, unsafe, dependency, old
    ]
