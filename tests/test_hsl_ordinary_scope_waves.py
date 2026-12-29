import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from exchanges.ccxt_bot import CCXTBot
from exchanges.gateio import GateIOBot
from live import executor, hsl_live, hsl_runtime, market_data, realized_close_admission
from live.create_failure_guard import CreateFailureGuard
from live.event_bus import EventTypes, ReasonCodes
from live.market_snapshot import MarketSnapshot
from live.planning_snapshot import PlanningSnapshot
from passivbot import Passivbot
from test_hsl_runtime import NOW, bot as make_account
from test_order_churn_cancel_first import _limit_close, _order, _PlanBot, execution_shell


SYMBOL = "AAA/USDT:USDT"
OTHER = "BBB/USDT:USDT"
FULL = {"balance", "positions", "open_orders", "fills"}


class ScopeWaveBot(_PlanBot):
    exchange = "fixture"
    execute_orders_parent = Passivbot.execute_orders_parent
    execute_cancellations_parent = Passivbot.execute_cancellations_parent
    execute_order_plan_to_exchange = Passivbot.execute_order_plan_to_exchange
    execute_order = Passivbot.execute_order
    execute_cancellation = Passivbot.execute_cancellation
    execute_orders = CCXTBot.execute_orders
    execute_cancellations = CCXTBot.execute_cancellations
    _create_order_is_post_only = Passivbot._create_order_is_post_only
    _limit_orders_are_post_only = Passivbot._limit_orders_are_post_only
    _staged_planner_required_surfaces = Passivbot._staged_planner_required_surfaces
    _market_snapshot_signature = Passivbot._market_snapshot_signature
    _market_snapshot_signature_invalid = Passivbot._market_snapshot_signature_invalid
    _record_market_snapshot_surface = Passivbot._record_market_snapshot_surface
    _current_planning_snapshot_invalid_for_creations = lambda *_, **__: []

    def _build_order_params(self, order):
        return {"clientOrderId": order["id"]}

    def live_value(self, key):
        return {
            "execution_delay_seconds": 0.1,
            "max_n_creations_per_batch": 3,
            "max_n_cancellations_per_batch": 3,
            "time_in_force": self.tif,
        }[key]

    def _request_authoritative_confirmation(self, surfaces):
        super()._request_authoritative_confirmation(surfaces)
        Passivbot._request_authoritative_confirmation(self, surfaces)


@pytest.fixture
def scope_bot(monkeypatch, execution_shell):
    bot = ScopeWaveBot()
    vars(bot).update(vars(make_account()))
    bot.config["bot"]["long"]["risk"]["hsl"]["enabled"] = False
    bot.tif = "post_only"
    ledger = bot._ensure_freshness_ledger()
    bot.freshness_ledger = ledger
    ledger.stamp("open_orders", now_ms=NOW)
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._health_orders_placed = bot._health_orders_cancelled = 0
    bot._resolve_pb_order_type = lambda order: order["pb_order_type"]
    bot._emit_execution_connector_call_started_event = lambda **_: None
    bot._monitor_record_event = lambda *_, **__: None
    bot._monitor_order_payload = lambda *_, **__: {}
    bot.log_order_action = bot._log_order_action_summary = lambda *_, **__: None
    bot._log_market_execution_notice = lambda *_, **__: None
    bot.add_to_recent_order_executions = bot.add_to_recent_order_cancellations = lambda _: None
    bot.add_new_order = lambda order, **_: bot.created.append(order["id"])
    bot.remove_order = lambda order, **_: bot.cancelled.append(order["id"])
    bot.emitted_order_custom_ids = {}
    bot.get_exchange_time = lambda: NOW
    monkeypatch.setattr("utils.utc_ms", lambda: NOW)
    monkeypatch.setattr(Passivbot, "_emit_execution_order_event", lambda *_, **__: None)
    monkeypatch.setattr(Passivbot, "_record_emitted_order_custom_id", lambda *_, **__: None)
    monkeypatch.setattr(Passivbot, "_record_order_churn_allowance_attempts", lambda *_, **__: None)

    async def failures(failures):
        assert not failures

    bot._handle_order_write_failures = failures
    bot.restart_bot_on_too_many_errors = lambda: pytest.fail("unexpected write failure")
    owner = hsl_live.owner(bot)
    owner.quotes = {
        symbol: MarketSnapshot(symbol, 99.0, 101.0, 100.0, NOW, "fixture")
        for symbol in (SYMBOL, OTHER)
    }
    return bot, owner, execution_shell[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role, scenario, expected_ages",
    [
        ("entry", "at_limit", [10_000]),
        ("entry", "expired", []),
        ("entry", "renewed", [2]),
        ("entry", "missing", []),
        ("entry", "invalid", []),
        ("entry", "unrelated", [9_999]),
        ("dca", "expired", []),
        ("dca", "renewed", [2]),
        ("close", "expired", []),
        ("close", "renewed", [2]),
        ("close", "at_limit", [10_000]),
        ("risk", "expired", [10_001]),
    ],
)
async def test_single_create_rechecks_current_quote_after_queue(
    scope_bot, monkeypatch, role, scenario, expected_ages
):
    bot, owner, events = scope_bot
    bot.positions = {}
    if role != "entry":
        bot.positions[SYMBOL] = {
            "long": {"size": 2.0, "price": 98.0}, "short": {"size": 0.0, "price": 0.0},
        }
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    guard = bot._create_failure_guard = CreateFailureGuard()
    now = NOW
    monkeypatch.setattr("utils.utc_ms", lambda: now)
    monkeypatch.setattr("passivbot.utc_ms", lambda: now)
    monkeypatch.setattr(
        Passivbot, "_filter_fresh_market_snapshot_creations",
        market_data.filter_fresh_market_snapshot_creations,
    )
    initial = replace(owner.quotes[SYMBOL], fetched_ms=NOW - 9_999)
    wave = owner.capture({SYMBOL: initial})
    make_order = _limit_close if role in {"close", "risk"} else _order
    order = dict(make_order(role), symbol=SYMBOL, id=role, custom_id=role)
    if role == "entry":
        order["pb_order_type"] = "entry_initial_normal_long"
    elif role == "risk":
        order.update(execution_priority="risk_critical", pb_order_type="close_auto_reduce_wel_long")
    owner.bind(wave, [], [order], ordinary=True)
    bot._record_market_snapshot_surface([SYMBOL], owner.quotes)
    ledger = bot._ensure_freshness_ledger()
    surfaces = ("balance", "positions", "open_orders", "market_snapshot")
    snapshot = PlanningSnapshot.capture(
        ts_ms=NOW, exchange=bot.exchange, user="fixture", ledger=ledger,
        symbols=[SYMBOL], market_snapshots={SYMBOL: initial},
        market_snapshot_max_age_ms=bot._live_market_snapshot_max_age_ms(),
        required_surfaces=surfaces, min_epochs={k: ledger.surface_epoch(k) for k in surfaces},
    )
    assert not snapshot.invalid_details(now_ms=NOW)
    assert snapshot.invalid_details(now_ms=NOW + 2)[0]["reason"] == "snapshot_too_old"
    queued, sent = [], []

    async def read(symbols, **kwargs):
        assert symbols == [SYMBOL]
        return {SYMBOL: replace(initial, fetched_ms=NOW) if scenario == "renewed" else initial}

    async def create_order(*, symbol, **kwargs):
        nonlocal now
        assert hsl_live.active_ordinary_scope_wave(bot) is None
        queued.append(symbol)
        if scenario == "missing":
            del owner.quotes[symbol]
        elif scenario == "invalid":
            owner.quotes[symbol] = replace(initial, bid=initial.ask + 1)
        elif scenario == "unrelated":
            del owner.quotes[OTHER]
        else:
            now += 1 if scenario == "at_limit" else 2
        return await bot.cca.fetch(role, method="POST")

    async def fetch(url, method):
        quote = owner.quotes.get(SYMBOL)
        sent.append(now - quote.fetched_ms if quote else None)
        return {"id": role, "symbol": SYMBOL, "status": "open", "filled": 0}

    bot._get_live_market_snapshots = read
    bot.cca = SimpleNamespace(create_order=create_order, fetch=fetch)
    assert await owner._service_ordinary(
        ([], [order], snapshot, wave), {"ordinary_execute": 0}, now=NOW
    ) is None
    assert queued == [SYMBOL]
    if not expected_ages:
        [skip] = [e for e in events if e["event_type"] == EventTypes.EXECUTION_CREATE_SKIPPED]
        assert skip["data"]["denial_stage"] == "pre_transport"
        assert skip["data"]["denial_predicate"] == "quote_not_fresh"
    assert sent == expected_ages
    assert bool(bot.confirmations) == bool(sent)
    assert not guard.failures and not guard.in_flight
    assert bool(guard.entry_confirmations) == (bool(sent) and not order["reduce_only"])


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "cancel"])
@pytest.mark.parametrize(
    "scenario", [
        "clean", "ambiguous", "rejected", "fill", "raw_fill", "wrong_symbol", "duplicate_reply",
        "invalidated", "expired_quote", "expired_account", "deadline", "new_hsl",
        "new_hsl_unrelated", "risk", "panic", "loss", "one_way", "gtc_sparse",
        "slow_wire", "bitunix", "id_only", "id_only_post_only", "ws_echo", "echo_row", "resting_id",
        "malformed_bucket", "raw_error", "gateio_canceled", "gateio_canceled_fill",
        "gateio_canceled_nan_fill", "gateio_canceled_remaining_fill",
        "singleton_list_fill", "client_mismatch", "echo_conflict", "echo_client_conflict",
        "expired_partial", "lighter_rejected_partial",
    ],
)
async def test_scope_wave_wire_admission(scope_bot, monkeypatch, action, scenario):
    create_reply_scenarios = {
        "id_only", "id_only_post_only", "ws_echo", "echo_row", "resting_id", "raw_error",
        "gateio_canceled", "gateio_canceled_fill", "gateio_canceled_nan_fill",
        "gateio_canceled_remaining_fill", "singleton_list_fill", "expired_partial", "lighter_rejected_partial",
        "client_mismatch", "echo_conflict", "echo_client_conflict",
    }
    if action == "cancel" and scenario in create_reply_scenarios:
        pytest.skip("create reply identity scenario")
    bot, owner, events = scope_bot
    guard = bot._create_failure_guard = CreateFailureGuard()
    orders = [
        dict(_order(name), symbol=symbol, position_side=side, id=name, custom_id=name)
        for name, symbol, side in (
            ("first", SYMBOL, "long"),
            ("same-scope", SYMBOL, "long"),
            ("other-side", SYMBOL, "short"),
            ("other-symbol", OTHER, "long"),
        )
    ]
    creates, cancels = (orders, []) if action == "create" else ([], orders)
    if action == "cancel":
        replacement = dict(_order("replacement"), id="replacement", symbol=SYMBOL)
        creates = [replacement]
    if scenario == "risk":
        # A critical create anywhere in the plan rules out both wave types.
        creates[-1]["execution_priority"] = "risk_critical"
    elif scenario == "panic":
        creates[-1].update(pb_order_type="close_panic_long", reduce_only=True)
    elif scenario == "loss":
        orders[-1].update(reduce_only=True, pb_order_type="close_grid_long")
        bot._loss_gate_enabled = lambda: True
        monkeypatch.setattr(realized_close_admission, "spends_headroom", lambda *_, **__: True)
    elif scenario == "one_way":
        bot.hedge_mode = False
    elif scenario in {"gtc_sparse", "id_only"}:
        bot.tif = "gtc"
    elif scenario == "bitunix":
        bot.exchange = "bitunix"
    elif scenario in {
        "gateio_canceled",
        "gateio_canceled_fill",
        "gateio_canceled_nan_fill",
        "gateio_canceled_remaining_fill",
    }:
        # Gate.io accepts any reply with a non-rejected status.
        bot.did_create_order = GateIOBot.did_create_order.__get__(bot)

    bot.open_orders = {}
    for order in cancels:
        bot.open_orders.setdefault(order["symbol"], []).append(order.copy())
    if scenario == "malformed_bucket":
        # Reconciliation scopes a malformed bucket to its own symbol.
        bot.open_orders["CCC/USDT:USDT"] = 1
    if scenario == "resting_id":
        # An order already resting before the wave cannot acknowledge a new create.
        bot.open_orders[SYMBOL] = [
            dict(_order("resting"), symbol=SYMBOL, position_side="short", id="other-side")
        ]
    observation = hsl_live.Wave(
        NOW, NOW, (), (), (), hsl_runtime.observe_positions(bot).payload,
        hsl_runtime.observe_open_orders(bot), bot.get_raw_balance(), 0,
    )
    current = observation
    owner.capture = lambda **_: current
    owner.bind(observation, cancels, creates, ordinary=True)
    sent = []

    standalone = {"risk", "panic", "loss", "bitunix"}

    async def fetch(url, method):
        guarded_wave = hsl_live.active_ordinary_scope_wave(bot)
        assert (guarded_wave is None) is (scenario in standalone)
        name, symbol = url.split("|", 1)
        sent.append(name)
        assert bot.confirmations == []
        result = {
            "id": name, "symbol": symbol, "filled": 0,
            "status": "open" if action == "create" else "canceled",
        }
        if scenario in {"id_only", "id_only_post_only"}:
            # Many venues acknowledge a create without fill or amount fields.
            return {"id": name, "clientOrderId": name}
        if name == "other-side":
            if scenario == "ambiguous":
                return {}
            if scenario in {"ws_echo", "echo_row"}:
                # The private stream, or a concurrent open-order read, can
                # report the order before its create reply is classified.
                order = next(order for order in orders if order["id"] == name)
                echo = dict(
                    result, clientOrderId=name, amount=order["qty"], remaining=order["qty"],
                    **{key: order[key] for key in ("side", "position_side", "price")},
                )
                assert Passivbot._ws_order_update_is_self_echo(bot, [echo])
                if scenario == "echo_row":
                    bot.open_orders.setdefault(symbol, []).append(echo)
            if scenario == "echo_conflict":
                # A concurrent open-order read shows this venue ID resting
                # for a different client order.
                bot.open_orders.setdefault(symbol, []).append(
                    dict(result, clientOrderId="foreign")
                )
            if scenario == "echo_client_conflict":
                # A concurrent open-order read shows our client ID resting
                # under a different venue ID.
                bot.open_orders.setdefault(symbol, []).append(
                    dict(result, id="other-venue-id", clientOrderId=name)
                )
            if scenario == "rejected":
                result["status"] = "rejected"
            elif scenario == "raw_error":
                result.update(clientOrderId=name, info={"status": "error"})
            elif scenario == "gateio_canceled":
                result["status"] = "canceled"
            elif scenario == "lighter_rejected_partial":
                result.update(
                    status="rejected", filled=0.125, clientOrderId=name,
                    info={"status": "canceled-margin-not-allowed", "filled_base_amount": "0.125"},
                )
            elif scenario == "expired_partial":
                result.update(status="expired", filled=0.125)
            elif scenario == "gateio_canceled_fill":
                result.update(status="canceled", filled=0.125)
            elif scenario == "gateio_canceled_nan_fill":
                result.update(status="canceled", filled=0, info={"cumExecQty": "NaN"})
            elif scenario == "gateio_canceled_remaining_fill":
                del result["filled"]
                result.update(status="canceled", amount=1.0, remaining=0.875)
            elif scenario == "singleton_list_fill":
                result["filled"] = 0.125
                return [result]
            elif scenario == "client_mismatch":
                result["clientOrderId"] = "foreign"
            elif scenario == "fill":
                result["filled"] = 0.125
            elif scenario == "raw_fill":
                result["info"] = {"cumExecQty": "0.125"}
            elif scenario == "wrong_symbol":
                result["symbol"] = OTHER
            elif scenario == "duplicate_reply":
                result["id"] = "first"
            elif scenario == "gtc_sparse":
                del result["filled"]
            elif scenario == "slow_wire":
                await asyncio.sleep(0.2)
        return result

    async def queued(name, symbol):
        nonlocal current
        if name == "other-side":
            if scenario == "invalidated":
                bot._account_invalidation_generation = 1
            elif scenario == "expired_quote":
                # Unrelated pending fills must not be presented as the cause.
                bot._authoritative_pending_confirmations = {"fills": 1}
                owner.quotes[symbol] = replace(owner.quotes[symbol], fetched_ms=NOW - 10_001)
            elif scenario == "expired_account":
                bot._ensure_freshness_ledger().stamp("balance", now_ms=NOW - 10_001)
            elif scenario == "deadline":
                await asyncio.Future()
            elif scenario in {"new_hsl", "new_hsl_unrelated"}:
                bot.config["bot"]["long"]["risk"]["hsl"]["enabled"] = True
                scope = (
                    hsl_runtime.Scope("coin", "short", SYMBOL) if scenario == "new_hsl"
                    else hsl_runtime.Scope("coin", "long", OTHER)
                )
                current = replace(observation, decisions=(
                    SimpleNamespace(scope=scope, action="panic", execution_type="market"),
                ))
        return await bot.cca.fetch(f"{name}|{symbol}", method="POST")

    async def create_order(*, symbol, params, **_):
        return await queued(params["clientOrderId"], symbol)

    bot.cca = SimpleNamespace(
        fetch=fetch, create_order=create_order, cancel_order=queued,
    )
    snapshot = SimpleNamespace(account_invalidation_generation=0)
    wave_results = []
    execute_wave = executor._execute_scope_wave_serially

    async def record_wave(*args):
        wave_results.extend(await execute_wave(*args))
        return wave_results

    monkeypatch.setattr(executor, "_execute_scope_wave_serially", record_wave)
    assert await owner._service_ordinary(
        (cancels, creates, snapshot, observation), {"ordinary_execute": 0}, now=NOW
    ) is None

    # A reply that names no order, another order, a failure or a terminal state
    # without a fill cannot acknowledge the submitted create.
    unidentified = {
        "ambiguous", "wrong_symbol", "duplicate_reply", "resting_id", "raw_error",
        "gateio_canceled", "gateio_canceled_nan_fill", "expired_partial", "lighter_rejected_partial",
        "client_mismatch", "echo_conflict", "echo_client_conflict",
    }
    ambiguous = unidentified | {
        "rejected", "fill", "raw_fill", "gateio_canceled_fill",
        "gateio_canceled_remaining_fill", "singleton_list_fill",
    }
    continued = {"clean", "one_way", "id_only_post_only", "ws_echo", "malformed_bucket"}
    expected = ["first"]
    stopped = {"gtc_sparse", "slow_wire", "echo_row"}
    if scenario in (ambiguous | continued | stopped) - {"one_way"}:
        expected.append("other-side")
    if scenario in continued or (action, scenario) == ("cancel", "gtc_sparse"):
        expected.append("other-symbol")
    if (action, scenario) in {("create", "risk"), ("cancel", "loss")}:
        expected = ["other-symbol"]
    assert sent == expected
    if action == "create" and scenario in {"expired_quote", "expired_account", "invalidated", "deadline"}:
        skipped = [event for event in events if event["event_type"] == EventTypes.EXECUTION_CREATE_SKIPPED]
        assert [event["reason_code"] for event in skipped] == [
            ReasonCodes.STATE_CHANGE_DETECTED, ReasonCodes.ORDINARY_CREATE_WAVE_STOPPED,
        ]
        assert skipped[0]["data"]["denial_stage"] == "pre_transport"
        assert skipped[0]["data"]["denial_predicate"] == {
            "expired_quote": "quote_not_fresh",
            "expired_account": "current_account_inputs_unavailable",
            "invalidated": "account_facts_changed",
            "deadline": "wave_deadline",
        }[scenario]
        if scenario == "expired_quote":
            assert skipped[0]["data"]["pending_confirmations"] == ["fills"]
        assert "denial_predicate" not in (skipped[1]["data"] or {})
    if scenario in standalone:
        assert bot.confirmations
        if expected == ["other-symbol"]:
            assert FULL in bot.confirmations
    else:
        assert bot.confirmations == [FULL if scenario in ambiguous else {"open_orders"}]
    assert hsl_live.active_ordinary_scope_wave(bot) is None
    if action == "create" and scenario not in standalone:
        # An accepted create keeps its exchange reply, even when it stops the
        # wave or needs full confirmation. Only an unidentified reply is ambiguous.
        assert [isinstance(result, RuntimeError) for result in wave_results[: len(sent)]] == [
            scenario in unidentified and name == "other-side" for name in sent
        ]
        if scenario in unidentified | {"rejected"}:
            assert bot.created == ["first"]
        else:
            assert bot.created == sent
        # The failure streak follows the validated reply. An unidentified reply
        # waits for exact client-ID confirmation instead of clearing the streak,
        # while an accepted wave reply (including fill-bearing canceled or
        # singleton-list replies) clears the streak.
        unconfirmed = unidentified
        assert guard.failures == (scenario in unconfirmed | {"rejected"})
        assert list(guard.unconfirmed_ids) == (
            [(SYMBOL, "other-side")] if scenario in unconfirmed else []
        )
        if scenario in {"expired_partial", "lighter_rejected_partial"}:
            # The wave still stops. Its ambiguous-create accounting is separate
            # from tracking a known execution for stale-position protection.
            tracked = guard.entry_confirmations[(SYMBOL, ("other-side", "other-side"))]
            assert tracked.terminal_qty == 0.125 and tracked.fill_evidence
        if scenario in {"gtc_sparse", "id_only"}:
            # A stopped wave still requires exact zero-fill proof for each create.
            assert len(bot._write_fill_proofs) == len(sent)
    if scenario in continued:
        assert getattr(bot, "created" if action == "create" else "cancelled") == sent
        assert len(bot._write_fill_proofs) == len(sent)
        if action == "cancel":
            assert not bot.created
            assert any(event["event_type"] == EventTypes.EXECUTION_CANCEL_FIRST_BARRIER for event in events)


@pytest.mark.asyncio
@pytest.mark.parametrize("idle", [False, True])
async def test_owner_races_preparation_and_preserves_idle_delay(scope_bot, idle):
    bot, owner, _ = scope_bot
    started, release, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def prepare():
        await release.wait()
        return None

    async def sleep(delay, *, stage):
        assert delay == bot.live_value("execution_delay_seconds")
        assert stage == "hsl_execution_delay"
        started.set()
        await completed.wait()

    bot._sleep_unless_shutdown = sleep
    ordinary = owner._ordinary = asyncio.create_task(prepare())
    wait = asyncio.create_task(owner._wait_for_next_cycle({
        "updated": True, "ordinary_completed": idle,
    }))
    try:
        await asyncio.wait_for(started.wait(), 1)
        release.set()
        await asyncio.wait_for(ordinary, 1)
        if idle:
            await asyncio.sleep(0)
            assert not wait.done()
            completed.set()
        await asyncio.wait_for(wait, 1)
    finally:
        ordinary.cancel()
        wait.cancel()
        await asyncio.gather(ordinary, wait, return_exceptions=True)


@pytest.mark.asyncio
async def test_priority_closes_with_postponed_cancels_release_cancels_on_rejection(scope_bot):
    from test_order_churn_cancel_first import _capture_close_capacity_snapshot, _limit_close

    bot, owner, _ = scope_bot
    third = "CCC/USDT:USDT"
    bot.positions = {
        SYMBOL: {"long": {"size": 1.0, "price": 100.0}, "short": {"size": 0.0, "price": 0.0}},
        OTHER: {"long": {"size": 1.0, "price": 100.0}, "short": {"size": 0.0, "price": 0.0}},
        third: {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
    }
    owner.quotes[third] = MarketSnapshot(third, 99.0, 101.0, 100.0, NOW, "fixture")
    creates = [
        dict(_limit_close("close-a"), symbol=SYMBOL, id="close-a"),
        dict(_limit_close("close-b"), symbol=OTHER, id="close-b"),
    ]
    stale = dict(_order("stale"), symbol=third, position_side="long", id="stale")
    bot.open_orders = {third: [stale.copy()]}
    bot.fetched_open_orders = [stale.copy()]
    bot._account_invalidation_generation = 0
    ledger = bot._ensure_freshness_ledger()
    snapshot = _capture_close_capacity_snapshot(bot, ledger)
    for surface, state in ledger.surfaces.items():
        ledger.stamp(surface, state.signature, now_ms=NOW)
    observation = hsl_live.Wave(
        NOW, NOW, (), (), (), hsl_runtime.observe_positions(bot).payload,
        hsl_runtime.observe_open_orders(bot), bot.get_raw_balance(), 0,
    )
    owner.capture = lambda **_: observation
    owner.bind(observation, [stale], creates, ordinary=True)

    calls = []
    confirmations = []

    def record_confirmation(surfaces):
        confirmations.append((list(calls), set(surfaces)))
        Passivbot._request_authoritative_confirmation(bot, surfaces)

    bot._request_authoritative_confirmation = record_confirmation

    async def fetch(url, method):
        name, symbol = url.split("|", 1)
        calls.append(name)
        if name == "stale":
            assert not getattr(bot, "_authoritative_pending_confirmations", {})
            return {"id": name, "symbol": symbol, "filled": 0, "status": "canceled"}
        assert hsl_live.active_ordinary_scope_wave(bot) is None
        return {"id": name, "symbol": symbol, "filled": 0, "status": "rejected"}

    async def create_order(*, symbol, params, **_):
        return await bot.cca.fetch(f"{params['clientOrderId']}|{symbol}", method="POST")

    async def cancel_order(order_id, symbol):
        return await bot.cca.fetch(f"{order_id}|{symbol}", method="DELETE")

    bot.cca = SimpleNamespace(fetch=fetch, create_order=create_order, cancel_order=cancel_order)
    assert await owner._service_ordinary(
        ([stale], creates, snapshot, observation), {"ordinary_execute": 0}, now=NOW
    ) is None
    assert calls == ["close-a", "close-b", "stale"]
    assert bot.cancelled == ["stale"]
    assert bot.created == []
    assert confirmations[0] == (["close-a", "close-b", "stale"], {"open_orders"})
    assert confirmations[-1] == (["close-a", "close-b", "stale"], FULL)


@pytest.mark.asyncio
async def test_scope_cancel_wave_prefers_reduce_only_and_stamps_last_write_wave(scope_bot):
    bot, owner, _ = scope_bot
    entry = dict(_order("entry-cancel"), symbol=SYMBOL, position_side="long", id="entry-cancel")
    close = dict(
        _order("close-cancel"),
        symbol=SYMBOL,
        position_side="long",
        id="close-cancel",
        reduce_only=True,
        pb_order_type="close_grid_long",
    )
    other = dict(_order("other-cancel"), symbol=OTHER, position_side="long", id="other-cancel")
    cancels = [entry, close, other]
    bot.open_orders = {
        SYMBOL: [entry.copy(), close.copy()],
        OTHER: [other.copy()],
    }
    observation = hsl_live.Wave(
        NOW, NOW, (), (), (), hsl_runtime.observe_positions(bot).payload,
        hsl_runtime.observe_open_orders(bot), bot.get_raw_balance(), 0,
    )
    owner.capture = lambda **_: observation
    owner.bind(observation, cancels, [], ordinary=True)
    token = cancels[0]["_hsl_wave"]
    sent = []

    async def fetch(url, method):
        name, symbol = url.split("|", 1)
        sent.append(name)
        return {"id": name, "symbol": symbol, "filled": 0, "status": "canceled"}

    async def cancel_order(order_id, symbol):
        return await bot.cca.fetch(f"{order_id}|{symbol}", method="DELETE")

    bot.cca = SimpleNamespace(fetch=fetch, cancel_order=cancel_order)
    snapshot = SimpleNamespace(account_invalidation_generation=0)
    assert await owner._service_ordinary(
        (cancels, [], snapshot, observation), {"ordinary_execute": 0}, now=NOW
    ) is None
    assert sent == ["close-cancel", "other-cancel"]
    assert owner._last_write_wave == token


@pytest.mark.asyncio
async def test_scope_wave_permits_sub_tolerance_raw_balance_jitter_for_independent_writes(
    scope_bot, monkeypatch
):
    """Serial scope waves tolerate sub-tolerance raw-only ticks for independent writes only."""
    bot, owner, _ = scope_bot
    bot.balance_hysteresis_snap_fraction = 0.01
    bot.balance_threshold = 0.0
    bot.open_orders = {}
    first_entry = dict(
        _order("first-entry"),
        symbol=SYMBOL,
        position_side="long",
        id="first-entry",
        custom_id="first-entry",
        reduce_only=False,
        pb_order_type="entry_initial_normal_long",
    )
    second_entry = dict(
        _order("second-entry"),
        symbol=OTHER,
        position_side="long",
        id="second-entry",
        custom_id="second-entry",
        reduce_only=False,
        pb_order_type="entry_initial_normal_long",
    )
    creates = [first_entry, second_entry]
    observation = hsl_live.Wave(
        NOW,
        NOW,
        (),
        (),
        (),
        hsl_runtime.observe_positions(bot).payload,
        hsl_runtime.observe_open_orders(bot),
        bot.get_raw_balance(),
        0,
        snapped_balance=bot.get_hysteresis_snapped_balance(),
    )
    owner.capture = lambda **_: observation
    owner.bind(observation, [], creates, ordinary=True)

    sent = []
    recheck_permitted = []

    async def fetch(url, method):
        name, symbol = url.split("|", 1)
        sent.append(name)
        return {"id": name, "symbol": symbol, "filled": 0, "status": "open"}

    async def queued(name, symbol):
        if name == "second-entry":
            # Raw-only sub-tolerance tick (1000 -> 999.1, -0.09%) before transport recheck.
            bot.get_raw_balance = lambda: 999.1
            active = hsl_live.active_ordinary_scope_wave(bot)
            assert active is not None
            recheck_permitted.append(active.permits(bot, second_entry, "create"))
        return await bot.cca.fetch(f"{name}|{symbol}", method="POST")

    async def create_order(*, symbol, params, **_):
        return await queued(params["clientOrderId"], symbol)

    bot.cca = SimpleNamespace(fetch=fetch, create_order=create_order)
    snapshot = SimpleNamespace(account_invalidation_generation=0)
    assert (
        await owner._service_ordinary(
            ([], creates, snapshot, observation), {"ordinary_execute": 0}, now=NOW
        )
        is None
    )
    assert recheck_permitted == [True]
    assert sent == ["first-entry", "second-entry"]
    assert bot.created == ["first-entry", "second-entry"]

    # Direct OrdinaryScopeWave.permits() verification under the same 1000 -> 999.1 tick.
    bot.get_raw_balance = lambda: 1000.0
    bot.get_hysteresis_snapped_balance = lambda: 1000.0
    bot._current_planning_snapshot = snapshot
    independent_entry = dict(second_entry, id="indep-entry", custom_id="indep-entry")
    independent_cancel = dict(second_entry, id="indep-cancel", custom_id="indep-cancel")
    unstuck_create = dict(
        _order("unstuck-create"),
        symbol=OTHER,
        position_side="short",
        id="unstuck-create",
        custom_id="unstuck-create",
        reduce_only=True,
        pb_order_type="close_unstuck_short",
    )
    loss_close = dict(
        _order("loss-close"),
        symbol=SYMBOL,
        position_side="short",
        id="loss-close",
        custom_id="loss-close",
        reduce_only=True,
        pb_order_type="close_grid_short",
    )
    twel_long_close = dict(
        _order("twel-long-close"),
        symbol=SYMBOL,
        position_side="long",
        id="twel-long-close",
        custom_id="twel-long-close",
        reduce_only=True,
        pb_order_type="close_auto_reduce_twel_long",
    )
    twel_short_close = dict(
        _order("twel-short-close"),
        symbol=OTHER,
        position_side="short",
        id="twel-short-close",
        custom_id="twel-short-close",
        reduce_only=True,
        pb_order_type="close_auto_reduce_twel_short",
    )
    owner.bind(
        observation,
        [independent_cancel],
        [independent_entry, unstuck_create, loss_close, twel_long_close, twel_short_close],
        ordinary=True,
    )
    token = independent_entry["_hsl_wave"]
    deadline = asyncio.get_running_loop().time() + 10.0
    create_wave = hsl_live.OrdinaryScopeWave(
        "create",
        token,
        snapshot,
        owner._ordinary_account_cohort(),
        deadline,
        {
            id(independent_entry): (OTHER, "long"),
            id(unstuck_create): (OTHER, "short"),
            id(loss_close): (SYMBOL, "short"),
            id(twel_long_close): (SYMBOL, "long"),
            id(twel_short_close): (OTHER, "short"),
        },
    )
    cancel_wave = hsl_live.OrdinaryScopeWave(
        "cancel",
        token,
        snapshot,
        owner._ordinary_account_cohort(),
        deadline,
        {id(independent_cancel): (OTHER, "long")},
    )

    bot.get_raw_balance = lambda: 999.1
    assert create_wave.permits(bot, independent_entry, "create") is True
    assert cancel_wave.permits(bot, independent_cancel, "cancel") is True

    # Exact-balance creates are rejected by both the cohort matcher and wave permits().
    assert (
        owner._ordinary_account_cohort_matches(
            create_wave.account_cohort, require_exact_raw_balance=True
        )
        is False
    )
    assert create_wave.permits(bot, unstuck_create, "create") is False
    assert realized_close_admission.requires_exact_raw_balance(bot, twel_long_close) is True
    assert realized_close_admission.requires_exact_raw_balance(bot, twel_short_close) is True
    assert create_wave.permits(bot, twel_long_close, "create") is False
    assert create_wave.permits(bot, twel_short_close, "create") is False

    bot._loss_gate_enabled = lambda: True
    monkeypatch.setattr(realized_close_admission, "proven_profitable_passive_close", lambda *_: False)
    monkeypatch.setattr(realized_close_admission, "spends_headroom", lambda *_, **__: True)
    assert realized_close_admission.requires_exact_raw_balance(bot, loss_close) is True
    assert create_wave.permits(bot, loss_close, "create") is False
    bot._loss_gate_enabled = lambda: False

    # Above-tolerance raw tick, snapped-balance shift, threshold crossing, and cohort changes reject.
    bot.get_raw_balance = lambda: 999.0
    assert create_wave.permits(bot, independent_entry, "create") is False

    bot.get_raw_balance = lambda: 999.1
    bot.get_hysteresis_snapped_balance = lambda: 990.0
    assert create_wave.permits(bot, independent_entry, "create") is False
    bot.get_hysteresis_snapped_balance = lambda: 1000.0

    bot.balance_threshold = 999.5
    assert create_wave.permits(bot, independent_entry, "create") is False
    bot.balance_threshold = 0.0

    bot._account_invalidation_generation = 1
    assert create_wave.permits(bot, independent_entry, "create") is False
    bot._account_invalidation_generation = 0

    bot._ensure_freshness_ledger().stamp("balance", now_ms=NOW)
    assert create_wave.permits(bot, independent_entry, "create") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("timing", ["before_ack", "after_ack"])
@pytest.mark.parametrize("update", ["zero", "partial", "mixed", "unknown", "raw_conflict", "raw_status"])
async def test_cancel_stream_during_guarded_wave(scope_bot, timing, update):
    """Parse a private order update and exercise the next transport admission."""
    import ccxt.pro as ccxt
    from exchanges.bybit import BybitBot

    bot, owner, _ = scope_bot
    bot.exchange = "bybit"
    bot.recent_order_cancellations = []
    bot.add_to_recent_order_cancellations = Passivbot.add_to_recent_order_cancellations.__get__(bot)
    bot.order_matches_bot_cancellation = Passivbot.order_matches_bot_cancellation.__get__(bot)
    bot._ws_order_update_is_self_echo = Passivbot._ws_order_update_is_self_echo.__get__(bot)
    bot._summarize_order_update_batch = Passivbot._summarize_order_update_batch.__get__(bot)
    bot._mark_account_critical_state_dirty = Passivbot._mark_account_critical_state_dirty.__get__(bot)
    bot._request_authoritative_confirmation = Passivbot._request_authoritative_confirmation.__get__(bot)
    orders = [
        dict(_order(name), symbol=symbol, id=name, custom_id=name)
        for name, symbol in (("first", SYMBOL), ("second", OTHER))
    ]
    bot.open_orders = {row["symbol"]: [row.copy()] for row in orders}
    wave = hsl_live.Wave(
        NOW, NOW, (), (), (), hsl_runtime.observe_positions(bot).payload,
        hsl_runtime.observe_open_orders(bot), bot.get_raw_balance(), 0,
    )
    owner.capture = lambda **_: wave
    owner.bind(wave, orders, [], ordinary=True)
    raw = dict(
        orderId="first", orderLinkId="first", symbol="AAAUSDT", orderType="Limit",
        qty="1", price="100", side="Buy", orderStatus="Cancelled", positionIdx=1,
        cumExecQty="0.25" if update == "partial" else "0", leavesQty="0",
    )
    if update == "unknown":
        del raw["cumExecQty"]
    market = dict(symbol=SYMBOL, type="swap", contract=True, linear=True, contractSize=1)
    parsed = ccxt.bybit().parse_order(raw, market)
    if update == "raw_conflict":
        parsed["info"]["cumExecQty"] = "0.5"
    if update == "raw_status":
        parsed["info"]["orderStatus"] = "New"
    echo = BybitBot.__new__(BybitBot)._normalize_order_update(parsed)
    batch = [echo]
    if update == "mixed":
        batch.append(dict(echo, id="foreign"))
    sent = []

    async def fetch(url, method):
        sent.append(url)
        if url == "first" and timing == "before_ack":
            Passivbot.handle_order_update(bot, batch)
        return {"id": url, "status": "canceled", "filled": 0}

    async def cancel_order(order_id, symbol):
        if order_id == "second" and timing == "after_ack":
            Passivbot.handle_order_update(bot, batch)
        return await bot.cca.fetch(order_id, method="DELETE")

    bot.cca = SimpleNamespace(fetch=fetch, cancel_order=cancel_order)
    snapshot = SimpleNamespace(account_invalidation_generation=0)
    await owner._service_ordinary((orders, [], snapshot, wave), {"ordinary_execute": 0}, now=NOW)
    if update == "zero":
        assert sent == ["first", "second"]
        assert set(bot._authoritative_pending_confirmations) == {"open_orders"}
        assert len(bot._write_fill_proofs) == 2
        assert owner._account_facts_mismatch_reason(wave) is None
    else:
        assert sent == ["first"]
        assert set(bot._authoritative_pending_confirmations) == FULL
        assert owner._account_facts_mismatch_reason(wave) == "account_facts_changed"
        assert bot._account_dirty_last_log_key[:2] == ("order_ws", "order_ws_cancel_hint")


async def _native_reprice_plan(bot, symbols, ask):
    import passivbot_rust as pbr
    from live import reconciler
    from test_orchestrator_json_api import compute, make_input, make_symbol

    prices = dict.fromkeys(symbols, 100.0)
    inputs = make_input(balance=1000.0, symbols=[
        make_symbol(
            i, bid=100.0, ask=ask,
            long_pos_size=bot.positions[symbol]["long"]["size"],
            long_pos_price=bot.positions[symbol]["long"]["price"],
            long_mode="normal", long_bp={"n_positions": 5},
        ) for i, symbol in enumerate(symbols)
    ])
    inputs["global"]["global_bot_params"]["long"]["n_positions"] = 5
    rows = reconciler.validate_rust_orchestrator_output(
        compute(pbr, inputs), dict(enumerate(symbols)), inputs
    )
    tuples = {symbol: [] for symbol in symbols}
    for row in rows:
        role = row["order_type"]
        tuples[symbols[row["symbol_idx"]]].append((
            row["qty"], row["price"], role, pbr.order_type_snake_to_id(role),
            row["execution_type"], row["execution_priority"],
        ))
    ideals, _ = reconciler.to_executable_orders(bot, tuples, prices)
    return await reconciler.calc_orders_to_cancel_and_create_from_ideal(
        bot, ideals, sort_prices=prices, apply_mode_filters=False,
        collect_fresh_entry_eligibility=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [1, 5])
@pytest.mark.parametrize("covered", [True, False])
async def test_close_dependency_across_confirmed_plans(scope_bot, execution_shell, capacity, covered):
    """Only one cancel gets through per plan, even when five scopes fit."""
    import passivbot_rust as pbr
    from test_order_churn_cancel_first import _capture_close_capacity_snapshot

    bot, owner, events = scope_bot
    bot.tif = "good_till_cancelled"
    bot._order_churn_gate_enabled_for_connector = True
    bot._account_invalidation_generation = 0
    bot._create_failure_guard = CreateFailureGuard()
    deferred = []
    bot._emit_execution_cancel_filter_event = lambda **event: deferred.append(event)
    bot._build_order_params = lambda order: {"clientOrderId": order["custom_id"]}
    bot.format_custom_id_single = lambda kind: f"pb-0x{kind:04x}-new"
    for method in (
        "_snapshot_actual_orders", "_reconcile_symbol_orders", "_annotate_order_deltas",
        "_apply_order_match_tolerance", "_sort_orders_at_market_prices", "_finalize_reduce_only_orders",
    ):
        setattr(bot, method, getattr(Passivbot, method).__get__(bot))
    live_value = bot.live_value
    settings = {"max_n_cancellations_per_batch": capacity, "order_match_tolerance_fraction": 0.0002}
    bot.live_value = lambda key: settings[key] if key in settings else live_value(key)
    symbols = [SYMBOL, OTHER, "CCC/USDT:USDT", "DDD/USDT:USDT", "EEE/USDT:USDT"]
    bot.positions = {}
    bot.open_orders = {}
    for i, symbol in enumerate(symbols):
        owner.quotes[symbol] = MarketSnapshot(symbol, 100.0, 101.0, 100.0, NOW, "fixture")
        bot.positions[symbol] = {
            "long": {"size": 0.0 if i else 1.0, "price": 0.0 if i else 100.0},
            "short": {"size": 0.0, "price": 0.0},
        }
        kind = "entry_initial_normal_long" if i else "entry_grid_normal_long"
        bot.open_orders[symbol] = [dict(
            _order("entry"), id=f"entry-{i}", symbol=symbol, price=100.0 - i if i else 90.0,
            clientOrderId=f"pb-0x{pbr.order_type_snake_to_id(kind):04x}-entry{i}",
        )]
    if covered:
        bot.open_orders[SYMBOL].append(dict(
            _order("close"), id="old", symbol=SYMBOL, side="sell", reduce_only=True,
            price=100.5, clientOrderId=f"pb-0x{pbr.order_type_snake_to_id('close_grid_long'):04x}-old",
        ))

    sent = []

    async def fetch(url, method):
        name, symbol = url.split("|", 1)
        sent.append(name)
        # Another account observation invalidates the plan before the next write.
        bot._account_invalidation_generation += 1
        return dict(id=name, symbol=symbol, filled=0, status="canceled" if method == "DELETE" else "open")

    async def cancel_order(order_id, symbol):
        return await bot.cca.fetch(f"{order_id}|{symbol}", method="DELETE")

    async def create_order(*, symbol, side, price, **_):
        assert (symbol, side, price) == (SYMBOL, "sell", 102.0)
        return await bot.cca.fetch(f"new|{symbol}", method="POST")

    bot.cca = SimpleNamespace(fetch=fetch, create_order=create_order, cancel_order=cancel_order)
    expected = ["entry-0"] + (["old"] if covered else []) + ["new"]
    for index, name in enumerate(expected):
        wave = execution_shell[0]
        wave.update(cancel_sent=0, cancel_selected=0, cancel_deferrals={})
        # Refresh the exchange view and compute a fresh native plan each time.
        bot.fetched_open_orders = [o.copy() for rows in bot.open_orders.values() for o in rows]
        ledger = bot._ensure_freshness_ledger()
        snapshot = _capture_close_capacity_snapshot(bot, ledger)
        for surface, state in ledger.surfaces.items():
            ledger.stamp(surface, state.signature, now_ms=NOW)
        cancels, creates = await _native_reprice_plan(
            bot, symbols, ask=102.0 if name == "new" else 101.0
        )
        assert len(cancels) == 5 + int(covered) - index
        if not index:
            assert cancels[-1]["id"] == "entry-0"
        observation = hsl_live.Wave(
            NOW, NOW, (), (), (), hsl_runtime.observe_positions(bot).payload,
            hsl_runtime.observe_open_orders(bot), bot.get_raw_balance(),
            bot._account_invalidation_generation,
        )
        owner.capture = lambda **_: observation
        owner.bind(observation, cancels, creates, ordinary=True)
        assert await owner._service_ordinary(
            (cancels, creates, snapshot, observation), {"ordinary_execute": 0}, now=NOW
        ) is None
        assert sent == expected[:index + 1]
        if name != "new":
            assert bot.cancelled == sent
            assert bot.created == []
            assert wave["cancel_selected"] == capacity
            if len(cancels) > capacity:
                assert deferred[-1]["data"]["requested_count"] == len(cancels)
                assert deferred[-1]["data"]["selected_count"] == capacity
                assert deferred[-1]["data"]["submitted_count"] == capacity
            assert wave["cancel_sent"] == wave["cancel_posted"] == 1
            assert wave["cancel_deferrals"] == (
                {"cancel_admission_denied": 1, "ordinary_cancel_wave_stopped": 3}
                if capacity == 5 else {}
            )
            assert events[-1]["event_type"] == EventTypes.EXECUTION_CANCEL_FIRST_BARRIER
            bot.open_orders[SYMBOL] = [o for o in bot.open_orders[SYMBOL] if o["id"] != name]
    assert bot.created == ["new"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["admission", "pre_transport"])
async def test_gtc_close_still_requires_fill_confirmation_at_submission(scope_bot, stage, monkeypatch):
    bot, owner, events = scope_bot
    bot.tif = "good_till_cancelled"
    bot._loss_gate_enabled = lambda: True
    bot.positions = {
        SYMBOL: {"long": {"size": 1.0, "price": 100.0}, "short": {"size": 0.0, "price": 0.0}}
    }
    bot.open_orders = {}
    close = dict(_limit_close("close"), symbol=SYMBOL, id="close", price=110.0)
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    ledger.stamp("fills", now_ms=NOW)
    observation = hsl_live.Wave(
        NOW, NOW, (), (), (), hsl_runtime.observe_positions(bot).payload,
        hsl_runtime.observe_open_orders(bot), bot.get_raw_balance(), 0,
        fill_write_facts=owner._fill_write_facts(),
    )
    owner.capture = lambda **_: observation
    owner.bind(observation, [], [close], ordinary=True)
    assert owner.admit(close, "create")
    ledger.stamp("open_orders", now_ms=NOW)
    requests = {"fills": ledger.epoch + 1, "open_orders": ledger.epoch, "unknown": 999}

    async def queued(**_):
        assert stage == "pre_transport"
        bot._authoritative_pending_confirmations = requests
        return await bot.cca.fetch("fixture", method="POST")

    bot.cca = SimpleNamespace(
        create_order=queued, fetch=lambda *_args, **_kwargs: pytest.fail("GTC reached transport")
    )
    if stage == "admission":
        bot._authoritative_pending_confirmations = requests
        assert not owner.admit(close, "create")
    else:
        # Isolate the transport recheck from the independent realized-close reservation.
        monkeypatch.setattr(realized_close_admission, "permits", lambda *_: True)
    assert await bot.execute_orders_parent([close]) == []
    assert events[-1]["event_type"] == EventTypes.EXECUTION_CREATE_SKIPPED
    assert events[-1]["reason_code"] == ReasonCodes.STATE_CHANGE_DETECTED
    assert events[-1]["data"]["pending_confirmations"] == ["fills"]
    assert events[-1]["data"]["denial_stage"] == stage
    assert events[-1]["data"]["denial_predicate"] == "fill_write_unconfirmed"
    assert bot.created == []


@pytest.mark.asyncio
async def test_create_denial_is_local_to_one_check_and_attempt(scope_bot):
    bot, owner, events = scope_bot
    order = dict(_order("entry"), symbol=SYMBOL, id="entry", position_side="long")
    observation = hsl_live.Wave(
        NOW, NOW, (), (), (SimpleNamespace(scope=hsl_runtime.Scope("coin", "long", SYMBOL)),),
        hsl_runtime.observe_positions(bot).payload, hsl_runtime.observe_open_orders(bot),
        bot.get_raw_balance(), 0,
    )
    captures = []

    def capture(**kwargs):
        captures.append(kwargs)
        return observation

    owner.capture = capture
    owner.bind(observation, [], [order], ordinary=True)
    owner.quotes[SYMBOL] = replace(owner.quotes[SYMBOL], fetched_ms=NOW - 10_001)
    bot.cca = SimpleNamespace(create_order=lambda **_: pytest.fail("unexpected submission"))
    assert await bot.execute_orders_parent([order]) == []
    assert events[-1]["data"]["denial_stage"] == "admission"
    assert events[-1]["data"]["denial_predicate"] == "quote_not_fresh"
    # With both failures present, account invalidation short-circuits capture.
    bot._account_invalidation_generation = 1
    assert await bot.execute_orders_parent([order]) == []
    assert events[-1]["data"]["denial_predicate"] == "account_facts_changed"
    assert len(captures) == 1
    assert bot.created == []
