"""Offline integration of the staged hsl owner with the real bot and Rust."""
from config.universe import require_side_universe_sources

from hsl_fixture import set_risk_memory_spans, mutable_runtime_fixture

import argparse
import json

import hjson
import pytest

from test_run_fake_live import REPO_ROOT, _cleanup_fake_user_state
from config_utils import load_config
from config import prepare_config
from config.hsl import generated_template
from live import hsl_live
from live.hsl_continuity import ScopeReplay
import tools.run_fake_live as runner


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize(
    "path",
    [
        "wave",
        "loop",
        "cancel_first",
        "recovered_before_write",
        "malformed_before_write",
        "slow_projection",
        "slow_sink",
        "scoped_quotes",
        "flat_order_quote_gap",
        "flat_order_reason_gap",
    ],
)
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
async def test_hsl_protective_wave_uses_actual_executor_without_history(
    tmp_path, monkeypatch, mode, path, side
):
    import passivbot_rust as pbr

    assert not getattr(pbr, "__is_stub__", False)
    user = f"fake_hsl_live_{tmp_path.name}"
    _cleanup_fake_user_state(user)
    legacy = prepare_config(
        load_fake_hsl_config(), target="canonical", runtime=None, verbose=False
    )
    cfg = generated_template(mutable_runtime_fixture(legacy), mode)
    if side == "short":
        from copy import deepcopy

        cfg["bot"]["short"] = deepcopy(cfg["bot"]["long"])
        cfg["bot"]["long"]["risk"]["hsl"]["enabled"] = False
        cfg["bot"]["long"]["risk"].update(
            max_positions=0, total_wallet_exposure_limit_ratio=0.0
        )
    blocks = [cfg["bot"]["portfolio"]["risk"]["hsl"]] if mode == "portfolio" else [cfg["bot"][side]["risk"]["hsl"]]
    for block in blocks:
        block.update(
            enabled=True,
            drawdown_threshold_fraction=0.06,
            # Execution/admission fixtures isolate the connector from EMA warmup.
            drawdown_fraction_ema_span_minutes=1.0,
            panic_close_order_type="market",
        )
    set_risk_memory_spans(cfg, 288.0)
    cfg = {key: value for key, value in cfg.items() if not key.startswith("_")}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg))
    scenario = hjson.loads(
        (REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text()
    )
    scenario.pop("assertions", None)
    scenario["account"]["fills"] = []
    scenario["account"]["positions"][0]["position_side"] = side
    scenario["run_initial_cycle"] = True
    scenario_path = tmp_path / "scenario.hjson"
    scenario_path.write_text(hjson.dumps(scenario))
    completed = []

    async def exercise(bot):
        symbol = "BTC/USDT:USDT"
        bot.cca.now_ms += 60_000
        bot.cca.get_current_step()["prices"][symbol] = 90.0 if side == "long" else 110.0
        if path == "cancel_first":
            bot.cca._load_boot_order(
                dict(
                    id="pending-entry",
                    symbol=symbol,
                    position_side=side,
                    side="buy" if side == "long" else "sell",
                    amount=1.0,
                    price=80.0 if side == "long" else 120.0,
                )
            )
        bot.market_snapshot_provider._cache.clear()
        if path in {"flat_order_quote_gap", "flat_order_reason_gap"}:
            # A separate flat scope has no history, metadata or market quote.
            # Its ordinary resting order must not block the held scope's RED.
            bot.cca._load_boot_order(
                dict(
                    id="unquoted-flat",
                    symbol="RETIRED/USDT:USDT",
                    position_side=side,
                    side="buy" if side == "long" else "sell",
                    amount=1.0,
                    price=1.0,
                )
            )
        await bot.refresh_protective_authoritative_state(require_balance=True)
        if path in {"flat_order_quote_gap", "flat_order_reason_gap"}:
            await bot.refresh_protective_authoritative_state(require_balance=True)
        instance = hsl_live.owner(bot)
        instance.poll_inputs()
        instance.sources.clear()  # Exercise total historical loss after startup.
        bot._pnls_manager = None
        if path in {"flat_order_quote_gap", "flat_order_reason_gap"}:
            from ccxt.base.errors import NetworkError

            original_quotes = bot._get_orchestrator_market_snapshots

            async def scoped_quote_gap(symbols, **kwargs):
                if "RETIRED/USDT:USDT" in symbols:
                    raise NetworkError("flat market unavailable")
                return await original_quotes(symbols, **kwargs)

            bot._get_orchestrator_market_snapshots = scoped_quote_gap
            if path == "flat_order_reason_gap":
                from types import SimpleNamespace
                from test_hsl_inputs import event

                bot._pnls_manager = SimpleNamespace(
                    get_events=lambda **_: [
                        event(symbol="RETIRED/USDT:USDT", position_side=side, timestamp=0)
                    ]
                )
        if path in {"recovered_before_write", "malformed_before_write"}:
            from live import market_data
            from live.hsl_runtime import InvalidHslOutput

            original_filter = market_data.filter_fresh_market_snapshot_creations
            native = ScopeReplay.evaluate_decoded_grids
            boundary_reached = []

            async def change_at_boundary(current_bot, orders, **kwargs):
                boundary_reached.append(True)
                if path == "recovered_before_write":
                    bot.cca.get_current_step()["prices"][symbol] = 100.0
                    bot.market_snapshot_provider._cache.clear()
                result = await original_filter(current_bot, orders, **kwargs)
                if path == "malformed_before_write":
                    monkeypatch.setattr(
                        ScopeReplay,
                        "evaluate_decoded_grids",
                        lambda _self, value, grids, **kwargs: {"decision": None},
                    )
                return result

            monkeypatch.setattr(
                market_data,
                "filter_fresh_market_snapshot_creations",
                change_at_boundary,
            )
            try:
                if path == "malformed_before_write":
                    with pytest.raises(InvalidHslOutput):
                        await instance.protect()
                else:
                    await instance.protect()
            finally:
                monkeypatch.setattr(ScopeReplay, "evaluate_decoded_grids", native)
                monkeypatch.setattr(
                    market_data,
                    "filter_fresh_market_snapshot_creations",
                    original_filter,
                )
            assert boundary_reached
            assert not any(
                c["method"] == "create_order" for c in bot.cca.export_request_log()
            )
        elif path in {
            "wave",
            "slow_projection",
            "slow_sink",
            "scoped_quotes",
            "flat_order_quote_gap",
            "flat_order_reason_gap",
        }:
            report_calls = []
            clock_offset = [0]
            if path == "scoped_quotes":
                from types import SimpleNamespace
                from unittest.mock import AsyncMock
                from live.market_data import market_snapshot_ticker_strategy

                provider = bot.market_snapshot_provider
                provider._ticker_strategy = market_snapshot_ticker_strategy(
                    SimpleNamespace(exchange="bitunix", config={"live": {}})
                )
                provider._fetch_tickers = AsyncMock(
                    side_effect=AssertionError("unrelated bulk wait")
                )
            if path.startswith("slow_"):
                import utils
                from live import hsl_diagnostics as reporting

                original_clock = utils.utc_ms
                monkeypatch.setattr(
                    utils, "utc_ms", lambda: original_clock() + clock_offset[0]
                )
                original_report = (
                    reporting._row
                    if path == "slow_projection"
                    else bot._emit_live_event
                )

                def slow_report(*args, **kwargs):
                    from live.event_bus import EventTypes

                    if path == "slow_sink" and args[0] != EventTypes.HSL_STATUS:
                        return original_report(*args, **kwargs)
                    report_calls.append(
                        any(
                            c["method"] == "create_order"
                            for c in bot.cca.export_request_log()
                        )
                    )
                    clock_offset[0] += 20_000
                    return original_report(*args, **kwargs)

                if path == "slow_projection":
                    monkeypatch.setattr(reporting, "_row", slow_report)
                else:
                    bot._emit_live_event = slow_report
                bot._hsl_diagnostic_event = None
            assert await instance.protect()
            if path in {"flat_order_quote_gap", "flat_order_reason_gap"}:
                # Cancelling the now-unneeded flat-scope order invalidates the
                # account receipt. Reconfirm before the held-scope close write.
                for _ in range(4):
                    if bot.cca.positions[symbol, side]["size"] == 0.0:
                        break
                    await bot.refresh_protective_authoritative_state(
                        require_balance=True
                    )
                    await instance.protect()
            if path == "scoped_quotes":
                provider._fetch_tickers.assert_not_awaited()
            if path.startswith("slow_"):
                assert report_calls and all(report_calls)
                clock_offset[0] = 0
            from live.hsl_diagnostics import snapshot
            from utils import utc_ms

            diagnostics = snapshot(bot, now_ms=int(utc_ms()))
            assert diagnostics["engine"] == "hsl"
            assert diagnostics["signal_mode"] == mode
            assert diagnostics["counts"]["red"] >= 1
            if mode == "portfolio":
                assert diagnostics["scope_count"] == 1
                assert diagnostics["scopes"][0]["pside"] is None
        elif path == "cancel_first":
            # Discovering an external order and later confirming its cancellation
            # invalidate account cohorts. Bounded subsequent polls must finish
            # protection without awaiting history or ordinary planning.
            for _ in range(4):
                await bot.refresh_protective_authoritative_state(require_balance=True)
                await instance.protect()
                if bot.cca.positions[symbol, side]["size"] == 0.0:
                    break
            assert any(
                c["method"] == "cancel_order" for c in bot.cca.export_request_log()
            )
        else:
            import asyncio

            entered = asyncio.Event()
            released = asyncio.Event()

            async def stalled_history(**kwargs):
                entered.set()
                await released.wait()
                return False

            async def stalled_preparation():
                await released.wait()

            bot.update_pnls = stalled_history
            bot.prepare_planning_universe = stalled_preparation

            async def stalled_candles(*args, **kwargs):
                await released.wait()
                return []

            bot.cm.get_candles = stalled_candles
            # Start GREEN. The loss arrives only after repair has stalled.
            bot.cca.get_current_step()["prices"][symbol] = 100.0
            bot.market_snapshot_provider._cache.clear()
            cycles = []

            async def step(*args, **kwargs):
                if kwargs.get("stage") != "hsl_execution_delay":
                    await asyncio.sleep(0.01)
                    return
                cycles.append(True)
                await asyncio.sleep(0.01)
                if len(cycles) == 1:
                    assert entered.is_set()
                    bot.cca.now_ms += 60_000
                    bot.cca.get_current_step()["prices"][symbol] = (
                        90.0 if side == "long" else 110.0
                    )
                    bot.market_snapshot_provider._cache.clear()
                elif bot.positions[symbol][side]["size"] == 0.0:
                    bot.stop_signal_received = True
                assert len(cycles) < 10

            original_sleep = bot._sleep_unless_shutdown
            bot._sleep_unless_shutdown = step
            try:
                await asyncio.wait_for(bot.run_execution_loop(), 10.0)
                assert entered.is_set() and not released.is_set()
            finally:
                released.set()
                bot._sleep_unless_shutdown = original_sleep
            bot.stop_signal_received = False
        await bot.refresh_protective_authoritative_state()
        if path.endswith("before_write"):
            assert abs(bot.positions[symbol][side]["size"]) == 5.0
            assert bot.cca.fills == []
        else:
            assert bot.positions[symbol][side]["size"] == 0.0
            assert any(f.get("reduceOnly") for f in bot.cca.fills)
        if path == "wave":
            # A just-observed position delta can require one newer confirmation.
            await bot.refresh_protective_authoritative_state()
            monitor = await bot._build_monitor_snapshot()
            expected_equity = bot.get_raw_balance() + sum(
                position["upnl"]
                for sides in monitor["positions"].values()
                for position in sides.values()
                if position["size"] != 0.0
            )
            assert monitor["account"]["equity"] == pytest.approx(expected_equity)
            assert monitor["health"]["equity"] == pytest.approx(expected_equity)
        assert not hasattr(bot, "_hsl_protection_health")
        completed.append(True)
        return {"hsl_closed": True}

    monkeypatch.setattr(runner, "_run_fake_cycle", exercise)
    try:
        args = argparse.Namespace(
            config=str(config_path),
            scenario=str(scenario_path),
            user=user,
            max_steps=1,
            output_dir=str(tmp_path),
            log_level=1,
            snapshot_each_step=False,
        )
        assert await runner._async_main(args) == 0
        assert completed
    finally:
        _cleanup_fake_user_state(user)


@pytest.mark.parametrize(
    "change",
    [
        "balance",
        "position",
        "quote",
        "stale_quote",
        "policy",
        "disabled",
        "generation",
        "restart",
        "open_orders",
    ],
)
def test_hsl_wave_is_not_execution_authority_after_inputs_change(monkeypatch, change):
    from dataclasses import replace
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL
    import utils

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._ensure_freshness_ledger().stamp("open_orders", now_ms=NOW - 200)
    instance = hsl_live.owner(bot)
    wave = instance.capture(quotes())
    order = {"symbol": SYMBOL, "position_side": "long"}
    instance.bind(wave, (), (order,))
    assert instance.admit(order)
    if change == "open_orders":
        bot.open_orders[SYMBOL] = [dict(id="new-order", qty=1.0, price=100.0)]
    elif change == "balance":
        bot.get_raw_balance = lambda: 999.0
    elif change == "position":
        bot.positions[SYMBOL]["long"]["size"] = 9.0
    elif change == "quote":
        instance.quotes[SYMBOL] = replace(
            quotes()[SYMBOL], last=110.0, bid=110.0, ask=110.0
        )
    elif change == "stale_quote":
        instance.quotes[SYMBOL] = replace(quotes()[SYMBOL], fetched_ms=NOW - 10_001)
    elif change == "policy":
        bot.config["bot"]["long"]["risk"]["hsl"]["drawdown_threshold_fraction"] = 0.99
    elif change == "disabled":
        bot.config["bot"]["long"]["risk"]["hsl"]["enabled"] = False
    elif change == "generation":
        bot._account_invalidation_generation = 1
    else:
        instance = hsl_live.Owner(bot)
        instance.quotes.update(quotes())
    assert not instance.admit(order)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("raw_balance_drift", [False, True])
@pytest.mark.parametrize("execution", ["direct", "owner_refresh_drift"])
async def test_hsl_green_can_plan_entries_without_hsl_history(
    tmp_path, monkeypatch, mode, raw_balance_drift, execution
):
    import asyncio

    user = f"fake_hsl_green_{tmp_path.name}"
    _cleanup_fake_user_state(user)
    legacy = prepare_config(
        load_fake_hsl_config(), target="canonical", runtime=None, verbose=False
    )
    cfg = generated_template(mutable_runtime_fixture(legacy), mode)
    for side in ("long", "short"):
        cfg["bot"][side]["risk"]["unstuck"]["enabled"] = False
        cfg["bot"][side]["entry_cooldown"]["base_duration_minutes"] = 0.0
    cfg["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"]["enabled"] = False
    cfg['bot']["long"]['universe']['approved_coins'] = ["BTC"]
    set_risk_memory_spans(cfg, 288.0)
    policy = cfg["bot"]["portfolio"]["risk"]["hsl"] if mode == "portfolio" else cfg["bot"]["long"]["risk"]["hsl"]
    policy.update(enabled=True, drawdown_fraction_ema_span_minutes=1.0, drawdown_threshold_fraction=0.5)
    cfg = {key: value for key, value in cfg.items() if not key.startswith("_")}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg))
    scenario = hjson.loads(
        (REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text()
    )
    scenario.pop("assertions", None)
    scenario["account"].update(positions=[], fills=[])
    scenario["run_initial_cycle"] = True
    scenario_path = tmp_path / "scenario.hjson"
    scenario_path.write_text(hjson.dumps(scenario))
    completed = []

    async def exercise(bot):
        instance = hsl_live.owner(bot)
        instance.poll_inputs()
        instance.sources.clear()
        bot._pnls_manager = None
        bot._hsl_fill_capture_interval = None
        ledger = bot._ensure_freshness_ledger()
        ledger.surfaces["fills"].epoch = -1
        assert "fills" not in bot._staged_planner_required_surfaces()
        await bot.refresh_protective_authoritative_state()
        plan = await instance._ordinary_plan()
        assert plan is not None
        assert bot.active_symbols, (
            bot.approved_coins,
            bot.approved_coins_minus_ignored_coins,
            require_side_universe_sources(bot.config, 'approved_coins'),
        )
        cancels, creates, snapshot, wave = plan
        assert any(not order["reduce_only"] for order in creates)
        if raw_balance_drift:
            raw, strategy = bot.get_raw_balance(), bot.get_hysteresis_snapped_balance()
            bot.cca.balance_total += 0.5
            assert await bot.refresh_protective_authoritative_state(
                require_balance=True
            )
            assert bot.get_raw_balance() != raw
            assert bot.get_hysteresis_snapped_balance() == strategy
        bot._current_planning_snapshot = snapshot
        if execution == "direct":
            await bot.execute_order_plan_to_exchange(cancels, creates)
        else:
            # Exercise the production owner, with every subsequent confirming
            # account read changing raw balance materially inside the same sizing band.
            async def ready():
                return plan

            instance._ordinary = asyncio.create_task(ready())
            await instance._ordinary
            refresh = bot.refresh_protective_authoritative_state

            async def drifting_refresh(**kwargs):
                bot.cca.balance_total += 0.5
                return await refresh(**kwargs)

            monkeypatch.setattr(
                bot, "refresh_protective_authoritative_state", drifting_refresh
            )
            result = await instance.cycle()
            assert result["ordinary_completed"]
        assert any(
            call["method"] == "create_order" for call in bot.cca.export_request_log()
        ) == (not raw_balance_drift)
        completed.append(True)
        return {"green_entries": True}

    monkeypatch.setattr(runner, "_run_fake_cycle", exercise)
    try:
        args = argparse.Namespace(
            config=str(config_path),
            scenario=str(scenario_path),
            user=user,
            max_steps=1,
            output_dir=str(tmp_path),
            log_level=1,
            snapshot_each_step=False,
        )
        assert await runner._async_main(args) == 0
        assert completed
    finally:
        _cleanup_fake_user_state(user)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "expired",
        "during_refresh",
        "balance_changed",
        "position_changed",
        "refresh_failed",
        "pending_before_refresh",
        "expired_again",
    ],
)
async def test_disabled_hsl_ordinary_plan_handoff(tmp_path, monkeypatch, case):
    """A plan whose account receipts age out between cycles survives one refresh.

    With HSL disabled the owner prepares ordinary plans ahead of the cycle that
    submits them. A ready plan that waited longer than the account freshness bound
    must be rechecked after the scheduled refresh instead of being discarded, while
    any changed or unconfirmed account fact still rejects it.
    """
    import asyncio

    user = f"fake_disabled_hsl_{tmp_path.name}"
    _cleanup_fake_user_state(user)
    legacy = prepare_config(
        load_fake_hsl_config(), target="canonical", runtime=None, verbose=False
    )
    cfg = generated_template(mutable_runtime_fixture(legacy), "coin")
    for side in ("long", "short"):
        cfg["bot"][side]["risk"]["unstuck"]["enabled"] = False
        cfg["bot"][side]["entry_cooldown"]["base_duration_minutes"] = 0.0
        cfg["bot"][side]["risk"]["hsl"]["enabled"] = False
    cfg["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"]["enabled"] = False
    cfg["bot"]["long"]["universe"]["approved_coins"] = ["BTC"]
    set_risk_memory_spans(cfg, 288.0)
    cfg = {key: value for key, value in cfg.items() if not key.startswith("_")}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg))
    scenario = hjson.loads(
        (REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text()
    )
    scenario.pop("assertions", None)
    scenario["account"].update(positions=[], fills=[])
    scenario["run_initial_cycle"] = True
    scenario_path = tmp_path / "scenario.hjson"
    scenario_path.write_text(hjson.dumps(scenario))
    observed = []

    async def exercise(bot):
        instance = hsl_live.owner(bot)
        assert not hsl_live.runtime.enabled(bot)
        instance.poll_inputs()
        assert await bot.refresh_protective_authoritative_state(require_balance=True)
        plan = await instance._ordinary_plan()
        assert plan is not None and plan[1], "expected ordinary entries to submit"
        ledger = bot._ensure_freshness_ledger()
        max_age = bot._live_market_snapshot_max_age_ms()
        for surface in ("balance", "positions", "open_orders"):
            ledger.surfaces[surface].updated_ms -= max_age + 14_000
        pending = instance._ordinary = asyncio.get_running_loop().create_future()
        if case != "during_refresh":
            pending.set_result(plan)
        if case == "pending_before_refresh":
            bot._request_authoritative_confirmation({"open_orders"})
        refresh = bot.refresh_protective_authoritative_state

        async def confirm(**kwargs):
            if case == "refresh_failed":
                return False
            if case == "balance_changed":
                bot.cca.balance_total += 0.5
            updated = await refresh(**kwargs)
            if case == "position_changed":
                bot.positions[bot.active_symbols[0]]["long"]["size"] = 1.0
            if case == "expired_again":
                ledger.surfaces["balance"].updated_ms -= max_age + 14_000
            if case == "during_refresh":
                pending.set_result(plan)
            return updated

        monkeypatch.setattr(bot, "refresh_protective_authoritative_state", confirm)
        result = await instance.cycle()
        expected_write = case in {"expired", "during_refresh"}
        assert result["ordinary_completed"]
        assert result["ordinary_executed"] is expected_write
        writes = [
            call
            for call in bot.cca.export_request_log()
            if call["method"] == "create_order"
        ]
        assert len(writes) == int(expected_write)
        observed.append(result)
        return {"disabled_hsl_handoff": case}

    monkeypatch.setattr(runner, "_run_fake_cycle", exercise)
    try:
        args = argparse.Namespace(
            config=str(config_path),
            scenario=str(scenario_path),
            user=user,
            max_steps=1,
            output_dir=str(tmp_path),
            log_level=1,
            snapshot_each_step=False,
        )
        assert await runner._async_main(args) == 0
    finally:
        _cleanup_fake_user_state(user)
    assert len(observed) == 1
    events = json.loads(next(tmp_path.rglob("live_events.json")).read_text())
    ordinary_discards = [
        row["data"] for row in events
        if row["event_type"] == "planning.unavailable"
        and row["data"].get("context", "").startswith("ordinary after_protection: ")
    ]
    if observed[0]["ordinary_executed"]:
        assert ordinary_discards == []
        if case == "expired":
            [cycle] = [row["data"] for row in events if row["event_type"] == "cycle.completed"]
            assert cycle["ordinary_executed"] is True
            assert cycle["ordinary_admission"]["handoff"] == "ready_at_entry"
            assert cycle["ordinary_admission"]["reason"] == "current_account_inputs_unavailable"
        return
    expected_reason = {
        "balance_changed": "raw_balance_changed",
        "position_changed": "account_facts_changed",
        "refresh_failed": "current_account_inputs_unavailable",
        "pending_before_refresh": "current_account_inputs_unavailable",
        "expired_again": "current_account_inputs_unavailable",
    }[case]
    [discard] = ordinary_discards
    assert discard["defer_reason"] == expected_reason


@pytest.mark.asyncio
async def test_ordinary_discards_survive_staged_readiness_throttle(monkeypatch, caplog):
    import asyncio

    import passivbot
    from live.event_bus import EventTypes, ListEventSink, LiveEventPipeline
    from live.planning_gates import StagedPlannerInputsUnavailable

    now = 10_000
    monkeypatch.setattr(passivbot, "utc_ms", lambda: now)
    bot = passivbot.Passivbot.__new__(passivbot.Passivbot)
    instance = hsl_live.owner(bot)
    sink = ListEventSink()
    console = ListEventSink()
    pipeline = bot._live_event_pipeline = LiveEventPipeline(
        structured_sinks=[sink], console_sink=console,
    )
    caplog.set_level("DEBUG")

    def discard_staged(epoch):
        surface = "market_snapshot"
        task = instance._ordinary = asyncio.get_running_loop().create_future()
        task.set_exception(StagedPlannerInputsUnavailable(
            "test precondition failure",
            context="rust order calculation",
            details={
                "epoch": epoch,
                "required": [surface],
                "min_epochs": {surface: epoch},
                "missing": [surface],
                "invalid": {surface: [{"reason": "stale", "age_ms": epoch * 10_000}] * 9},
            },
        ))
        assert instance._collect_completed_ordinary(now) == (None, None)

    generic = {"context": "protective panic order calculation", "missing": ["market_snapshot"]}
    try:
        for now in (10_000, 11_000):
            bot._log_staged_execution_defer(generic)
        # The second discard crosses the console sink's 60-second boundary.
        for now in (69_000, 70_000):
            instance._defer_ordinary("market_inputs_unavailable", phase="preparation")
        for now, epoch in ((71_000, 7), (72_000, 8)):
            discard_staged(epoch)
        assert pipeline.flush()
    finally:
        pipeline.close()

    records = [event for event in sink.events if event.event_type == EventTypes.PLANNING_UNAVAILABLE]
    assert [event.ts_ms for event in records] == [10_000, 69_000, 70_000, 71_000, 72_000]
    assert [event.ts_ms for event in console.events] == [10_000, 71_000]
    assert [event.data["defer_reason"] for event in records] == [
        None, "market_inputs_unavailable", "market_inputs_unavailable",
        "staged_planner_inputs_not_fresh", "staged_planner_inputs_not_fresh",
    ]
    for event, epoch in zip(records[-2:], (7, 8)):
        assert event.data["min_epochs"] == {"market_snapshot": epoch}
        assert event.data["invalid_counts"] == {"market_snapshot": 9}
        details = event.data["invalid"]["market_snapshot"]
        assert len(details) == 8
        assert details[0]["age_ms"] == epoch * 10_000
    assert caplog.text.count("staged planning deferred | context=") == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("obstacle", ["unfilled_limit", "missing_quote"])
async def test_hsl_other_coin_closes_while_first_coin_is_pending(
    tmp_path, monkeypatch, obstacle
):
    from copy import deepcopy
    from live.market_snapshot import MarketSnapshotUnavailable

    user = f"fake_hsl_fair_{tmp_path.name}"
    _cleanup_fake_user_state(user)
    legacy = prepare_config(
        load_fake_hsl_config(), target="canonical", runtime=None, verbose=False
    )
    cfg = generated_template(mutable_runtime_fixture(legacy), "coin")
    cfg["bot"]["long"]["risk"]["hsl"].update(
        enabled=True,
        drawdown_fraction_ema_span_minutes=1.0,
        drawdown_threshold_fraction=0.06,
        panic_close_order_type="limit",
    )
    set_risk_memory_spans(cfg, 288.0)
    cfg = {key: value for key, value in cfg.items() if not key.startswith("_")}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg))
    scenario = hjson.loads(
        (REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text()
    )
    scenario.pop("assertions", None)
    scenario["account"]["fills"] = []
    scenario["run_initial_cycle"] = True
    first, second = "BTC/USDT:USDT", "ETH/USDT:USDT"
    scenario["symbols"][second] = deepcopy(scenario["symbols"][first])
    scenario["replay"]["symbols"][second] = deepcopy(
        scenario["replay"]["symbols"][first]
    )
    scenario["account"]["positions"].append(
        dict(symbol=second, position_side="long", qty=5.0, price=100.0)
    )
    scenario_path = tmp_path / "scenario.hjson"
    scenario_path.write_text(hjson.dumps(scenario))
    completed = []

    async def exercise(bot):
        instance = hsl_live.owner(bot)
        instance.poll_inputs()
        instance.sources.clear()
        bot._pnls_manager = None
        bot.coin_overrides[second] = {
            "bot": {"long": {"risk": {"hsl": {"panic_close_order_type": "market"}}}}
        }
        crossed = bot.cca._limit_crossed_now
        # Model a venue leaving the aggressive limit unfilled. The fake client
        # still owns acknowledgements, open orders, and subsequent fills.
        bot.cca._limit_crossed_now = lambda order: (
            False if order["symbol"] == first else crossed(order)
        )
        bot.cca.now_ms += 60_000
        bot.cca.get_current_step()["prices"].update({first: 90.0, second: 100.0})
        bot.market_snapshot_provider._cache.clear()
        await bot.refresh_protective_authoritative_state()
        assert await instance.protect()
        await bot.refresh_protective_authoritative_state()
        assert bot.positions[first]["long"]["size"] == 5.0
        assert bot.open_orders[first]
        if obstacle == "missing_quote":
            original_quotes = bot._get_orchestrator_market_snapshots

            async def quotes(symbols, **kwargs):
                if first in symbols:
                    raise MarketSnapshotUnavailable("offline quote outage")
                return await original_quotes(symbols, **kwargs)

            bot._get_orchestrator_market_snapshots = quotes
        bot.cca.get_current_step()["prices"][second] = 80.0
        bot.market_snapshot_provider._cache.clear()
        assert await instance.protect()
        await bot.refresh_protective_authoritative_state()
        assert bot.positions[second]["long"]["size"] == 0.0
        assert bot.positions[first]["long"]["size"] == 5.0
        completed.append(True)
        return {"independent_scope_protected": True}

    monkeypatch.setattr(runner, "_run_fake_cycle", exercise)
    try:
        args = argparse.Namespace(
            config=str(config_path),
            scenario=str(scenario_path),
            user=user,
            max_steps=1,
            output_dir=str(tmp_path),
            log_level=1,
            snapshot_each_step=False,
        )
        assert await runner._async_main(args) == 0
        assert completed
    finally:
        _cleanup_fake_user_state(user)


@pytest.mark.asyncio
async def test_resistant_quote_read_is_bounded_and_does_not_suspend_peer():
    import asyncio
    from collections import Counter
    from types import SimpleNamespace
    from test_hsl_runtime import quotes, SYMBOL

    release = asyncio.Event()
    calls = Counter()

    async def read(symbols, *, record_surface):
        assert record_surface is False
        (symbol,) = symbols
        calls[symbol] += 1
        if symbol == "blocked":
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            return {}
        return quotes()

    instance = hsl_live.Owner(SimpleNamespace(_get_orchestrator_market_snapshots=read))
    try:
        for _ in range(2):
            result = await asyncio.wait_for(
                instance.acquire_quotes({"blocked", SYMBOL}), 1.0
            )
            assert SYMBOL in result
        assert calls["blocked"] == 1
        assert len(instance._quote_tasks) == 1
    finally:
        release.set()
        await asyncio.gather(*instance._quote_tasks.values())


@pytest.mark.asyncio
async def test_quote_read_can_finish_after_the_wave_time_slice():
    import asyncio
    from types import SimpleNamespace
    from test_hsl_runtime import quotes, SYMBOL

    release = asyncio.Event()
    started = 0

    async def read(symbols, *, record_surface):
        assert record_surface is False
        nonlocal started
        started += 1
        await release.wait()
        return quotes()

    instance = hsl_live.Owner(SimpleNamespace(_get_orchestrator_market_snapshots=read))
    assert await instance.acquire_quotes({SYMBOL}) == {}
    task = instance._quote_tasks[SYMBOL]
    assert not task.done() and not task.cancelling()
    release.set()
    result = await instance.acquire_quotes({SYMBOL})
    assert SYMBOL in result and started == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["position_side", "portfolio"])
@pytest.mark.parametrize("network_error", [False, True], ids=["unavailable", "network"])
async def test_hsl_reuses_held_quote_after_transient_refresh_failure_until_expiry(
    monkeypatch, mode, network_error
):
    from dataclasses import replace
    from ccxt.base.errors import NetworkError
    from live.market_snapshot import MarketSnapshotUnavailable
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL
    import utils

    peer = "PEER/USDT:USDT"
    symbols = {SYMBOL, peer}
    max_age_ms = 10_000
    now = NOW
    error = NetworkError if network_error else MarketSnapshotUnavailable
    refresh_failed = False
    sample = quotes()[SYMBOL]

    async def read(symbols, *, record_surface):
        assert record_surface is False
        (symbol,) = symbols
        if symbol == SYMBOL and refresh_failed:
            raise error("offline quote outage")
        return {symbol: replace(sample, symbol=symbol, fetched_ms=now - 100)}

    monkeypatch.setattr(utils, "utc_ms", lambda: now)
    bot = make_bot(mode)
    bot.get_exchange_time = lambda: now
    bot.approved_coins_minus_ignored_coins = {"long": symbols, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: max_age_ms
    bot._get_orchestrator_market_snapshots = read
    bot.positions[peer] = {"long": dict(size=1.0, price=100.0)}
    bot.c_mults[peer] = 1.0
    bot.qty_steps[peer] = 0.1
    ledger = bot._ensure_freshness_ledger()
    instance = hsl_live.owner(bot)

    async def capture():
        for surface in ("balance", "positions", "open_orders"):
            ledger.stamp(surface, now_ms=now - 200)
        return instance.capture(await instance.acquire_quotes(symbols))

    assert (await capture()).permission(SYMBOL, "long")[0] == "panic"
    old_quote = instance.quotes[SYMBOL]

    refresh_failed = True
    now = old_quote.fetched_ms + max_age_ms
    wave = await capture()
    assert instance.quotes[SYMBOL] is old_quote
    assert old_quote.fetched_ms in wave.mark_observed_ms
    assert wave.permission(peer, "long")[0] == "panic"
    order = {"symbol": peer, "position_side": "long"}
    instance.bind(wave, (), (order,))
    assert instance.admit(order)

    now += 1
    assert not instance.admit(order)
    wave = await capture()
    assert wave.permission(peer, "long")[0] == "unavailable"
    assert [item.reason for item in wave.unavailable] == ["current_mark_unavailable"]

    refresh_failed = False
    wave = await capture()
    assert instance.quotes[SYMBOL].fetched_ms > old_quote.fetched_ms
    assert wave.permission(peer, "long")[0] == "panic"


def test_planner_flat_padding_does_not_invalidate_an_unchanged_protective_position(
    monkeypatch,
):
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL
    import utils

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._ensure_freshness_ledger().stamp("open_orders", now_ms=NOW - 200)
    instance = hsl_live.owner(bot)
    wave = instance.capture(quotes())
    order = {"symbol": SYMBOL, "position_side": "long"}
    instance.bind(wave, (), (order,))
    # Ordinary universe preparation materializes flat account-response absences.
    bot.positions["CANDIDATE/USDT:USDT"] = {
        side: dict(size=0.0, price=0.0) for side in ("long", "short")
    }
    assert instance.admit(order)


def test_pending_history_request_does_not_erase_an_unchanged_remote_receipt():
    from test_hsl_runtime import bot as make_bot, NOW
    from test_hsl_inputs import event
    from live.hsl_runtime import observe_fills, observed_fill_interval, capture_fills

    events = []
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot._pnls_manager.get_events = lambda **kwargs: events
    bot._hsl_fill_observation = observe_fills(bot, (NOW - 150, NOW - 50))

    def interval():
        return observed_fill_interval(
            bot, capture_fills(events, bot.c_mults), NOW - 86_400_000, NOW
        )

    assert interval() == (NOW - 150, NOW - 50)
    bot._hsl_fill_capture_interval = None  # Next remote request begins.
    assert interval() == (NOW - 150, NOW - 50)
    events.append(event(timestamp=NOW - 60_000, c_mult=1.0))
    assert interval() is None
    bot._hsl_fill_capture_interval = (NOW - 150, NOW - 50)
    assert interval() is None  # Old metadata cannot certify the correction.
    bot._hsl_fill_observation = observe_fills(bot, (NOW - 30, NOW - 10))
    assert interval() == (NOW - 30, NOW - 10)
    bot._pnls_manager = None
    assert interval() is None


@pytest.mark.parametrize(
    "change",
    ["correction", "replacement", "duplicate", "expiry", "expired_correction", "order"],
)
def test_fill_receipt_is_atomic_and_clipped_before_first_consumer(change):
    from dataclasses import replace
    from types import SimpleNamespace
    from live.hsl_runtime import observe_fills, observed_fill_interval, capture_fills
    from test_hsl_runtime import bot as make_bot, NOW
    from test_hsl_inputs import event

    start = NOW - 86_400_000
    events = [
        event(timestamp=start, c_mult=1.0),
        event(id="later", timestamp=NOW - 60_000, c_mult=1.0),
    ]
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot._pnls_manager.get_events = lambda **kwargs: events
    bot._hsl_fill_observation = observe_fills(bot, (NOW - 150, NOW - 50))
    if change == "correction":
        events[-1] = replace(events[-1], pnl=-100.0)
    elif change == "replacement":
        bot._pnls_manager = SimpleNamespace(get_events=lambda **kwargs: events)
    elif change == "duplicate":
        events.append(events[-1])
    elif change == "expiry":
        events.pop(0)
        start += 1
    elif change == "expired_correction":
        events[0] = replace(events[0], pnl=-100.0)
        start += 1
    else:
        events.reverse()
    actual = observed_fill_interval(bot, capture_fills(events, bot.c_mults), start, NOW)
    assert actual == (
        (NOW - 150, NOW - 50)
        if change in {"expiry", "expired_correction", "order"}
        else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("cooldown_minutes", [2.0, 4.0])
@pytest.mark.parametrize("partial", [False, True])
async def test_hsl_real_close_reconstructs_halt_on_fresh_bot_then_expires(
    tmp_path, monkeypatch, mode, cooldown_minutes, partial
):
    import asyncio
    from copy import deepcopy

    symbol = "BTC/USDT:USDT"
    legacy = prepare_config(
        load_fake_hsl_config(), target="canonical", runtime=None, verbose=False
    )
    cfg = generated_template(mutable_runtime_fixture(legacy), mode)
    set_risk_memory_spans(cfg, 288.0)
    cfg["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"]["enabled"] = False
    for side in ("long", "short"):
        cfg["bot"][side]["risk"]["unstuck"]["enabled"] = False
        cfg["bot"][side]["entry_cooldown"]["base_duration_minutes"] = 0.0
    block = cfg["bot"]["portfolio"]["risk"]["hsl"] if mode == "portfolio" else cfg["bot"]["long"]["risk"]["hsl"]
    block.update(
        enabled=True,
        drawdown_threshold_fraction=0.06,
        drawdown_fraction_ema_span_minutes=1.0,
        panic_close_order_type="market",
        cooldown_after_red_minutes=cooldown_minutes,
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")})
    )
    scenario = hjson.loads(
        (REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text()
    )
    scenario.pop("assertions", None)
    scenario["account"]["fills"] = [
        dict(
            id="1",
            order="1",
            timestamp="2026-01-01T00:00:00Z",
            symbol=symbol,
            position_side="long",
            side="buy",
            amount=5.0,
            price=100.0,
            pnl=0.0,
        )
    ]
    scenario["run_initial_cycle"] = True
    state = None
    completed = []

    async def settled_wave(bot):
        instance = hsl_live.owner(bot)
        # The fake replay clock otherwise freezes on the fill's timestamp even
        # while UTC advances. Move exchange time past the fill before reading
        # account/fill snapshots, as an exchange would on a subsequent poll.
        bot.cca.now_ms += 1_000
        # Real account + remote fill reads. The first fill change may invalidate
        # the account cohort; reacquire it instead of forging receipt timestamps.
        for _ in range(2):
            await bot.refresh_protective_authoritative_state(require_balance=True)
            instance.remember_position()
            bot.cca.now_ms += 5_000  # shared post-position settling before fetch
            await asyncio.sleep(0.002)
            await bot.update_pnls(source="hsl")
        await bot.refresh_protective_authoritative_state(require_balance=True)
        marks = await instance.acquire_quotes({symbol})
        return instance.capture(marks)

    async def exercise_first(bot):
        nonlocal state
        bot.cca.now_ms += 60_000
        bot.cca.get_current_step()["prices"][symbol] = 90.0
        bot.market_snapshot_provider._cache.clear()
        await bot.refresh_protective_authoritative_state(require_balance=True)
        instance = hsl_live.owner(bot)
        fill = bot.cca._fill_order
        if partial:

            def partial_ioc(order, *, fill_price, liquidity):
                fill(
                    order, fill_price=fill_price, liquidity=liquidity,
                    execution_qty=order["amount"] / 2.0,
                )
                order["status"] = "canceled"  # IOC expires its unfilled remainder.

            bot.cca._fill_order = partial_ioc
        try:
            assert await instance.protect()
        finally:
            bot.cca._fill_order = fill
        wave = await settled_wave(bot)
        assert not wave.unavailable
        assert wave.permission(symbol, "long")[0] == (
            "panic" if partial else "halted"
        ), wave
        state = bot.cca.export_state()
        assert state["balance_total"] == (175.0 if partial else 150.0)
        assert (
            state["positions"][0]["size"] if partial else len(state["positions"])
        ) == (2.5 if partial else 0)
        completed.append("closed")
        return {"closed": True}

    async def exercise_restart(bot):
        assert not hasattr(bot, "_hsl_protection_health")
        if (
            partial
            and bot.positions.get(symbol, {}).get("long", {}).get("size", 0.0) != 0.0
        ):
            wave = await settled_wave(bot)
            assert wave.permission(symbol, "long")[0] == "panic", wave
            assert await hsl_live.owner(bot).protect()
        wave = await settled_wave(bot)
        assert not wave.unavailable
        assert wave.permission(symbol, "long")[0] == "halted", [json.loads(d.payload) for d in wave.decisions]
        (decision,) = [
            d for d in wave.decisions if hsl_live.matches(d.scope, symbol, "long")
        ]
        flat_at = bot.cca.fills[-1]["timestamp"]
        assert json.loads(decision.payload)["decision"]["flat_at"] == flat_at
        if partial:
            # Fresh process, recovered price, no journal: remaining quantity is
            # still closed from exchange history, never a retained panic flag.
            creates = [
                c for c in bot.cca.export_request_log() if c["method"] == "create_order"
            ]
            assert creates and all(
                c["amount"] == 2.5 and c["reduce_only"] for c in creates
            )
            assert bot.cca.balance_total == 175.0
        # The authored finite deadline expires from the actual flatten fact.
        bot.cca.now_ms = flat_at + int(cooldown_minutes * 60_000) + 1
        bot.market_snapshot_provider._cache.clear()
        wave = await settled_wave(bot)
        assert not wave.unavailable
        assert wave.permission(symbol, "long")[0] in (None, "normal"), wave
        completed.append("reconstructed_and_expired")
        return {"reconstructed_and_expired": True}

    for phase, callback in enumerate((exercise_first, exercise_restart)):
        user = f"fake_hsl_restart_{tmp_path.name}_{phase}"
        _cleanup_fake_user_state(user)
        if phase:
            scenario = deepcopy(scenario)
            positions = [
                dict(
                    symbol=p["symbol"],
                    position_side=p["position_side"],
                    qty=p["size"],
                    price=p["entry_price"],
                )
                for p in state["positions"]
            ]
            scenario["account"] = dict(
                balance=state["balance_total"],
                positions=positions,
                fills=state["fills"],
                open_orders=[],
            )
            scenario["boot_index"] = 3  # One minute after the actual close.
            if partial:
                for candle in scenario["replay"]["symbols"][symbol]["candles"][3:]:
                    candle[1:5] = [100.0] * 4
        scenario_path = tmp_path / f"scenario-{phase}.hjson"
        scenario_path.write_text(hjson.dumps(scenario))
        monkeypatch.setattr(runner, "_run_fake_cycle", callback)
        try:
            args = argparse.Namespace(
                config=str(config_path),
                scenario=str(scenario_path),
                user=user,
                max_steps=1,
                output_dir=str(tmp_path / f"run-{phase}"),
                log_level=1,
                snapshot_each_step=False,
            )
            assert await runner._async_main(args) == 0
        finally:
            _cleanup_fake_user_state(user)
    assert completed == ["closed", "reconstructed_and_expired"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize(
    "stage",
    [
        "warmup_trading_ready_candles",
        "_exchange_config_write_ready",
        "update_exchange_config",
        "warmup_transient_failure",
    ],
)
async def test_hsl_startup_services_new_red_during_stalled_warmup(
    tmp_path, monkeypatch, mode, stage
):
    import asyncio
    from passivbot import Passivbot

    user = f"fake_hsl_startup_{tmp_path.name}"
    _cleanup_fake_user_state(user)
    legacy = prepare_config(
        load_fake_hsl_config(), target="canonical", runtime=None, verbose=False
    )
    cfg = generated_template(mutable_runtime_fixture(legacy), mode)
    set_risk_memory_spans(cfg, 288.0)
    block = cfg["bot"]["portfolio"]["risk"]["hsl"] if mode == "portfolio" else cfg["bot"]["long"]["risk"]["hsl"]
    block.update(
        enabled=True,
        drawdown_threshold_fraction=0.06,
        drawdown_fraction_ema_span_minutes=1.0,
        panic_close_order_type="market",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")})
    )
    scenario = hjson.loads(
        (REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text()
    )
    scenario.pop("assertions", None)
    scenario["account"]["fills"] = []
    scenario["run_initial_cycle"] = True
    scenario_path = tmp_path / "scenario.hjson"
    scenario_path.write_text(hjson.dumps(scenario))
    symbol = "BTC/USDT:USDT"
    warmup_entered = []

    async def stalled_warmup(bot):
        assert bot.cca.positions[symbol, "long"]["size"] == 5.0
        warmup_entered.append(True)
        # The generic harness suppresses writes during startup. This regression
        # explicitly exercises production startup writes against its fake client.
        bot.debug_mode = False
        bot.cca.now_ms += 60_000
        bot.cca.get_current_step()["prices"][symbol] = 90.0
        bot.market_snapshot_provider._cache.clear()

        async def observe_close():
            while bot.cca.positions[symbol, "long"]["size"] != 0.0:
                await asyncio.sleep(0.01)

        # Warmup cannot finish until protection closes the position. A startup
        # implementation which awaits all preparation first fails this deadline.
        try:
            await asyncio.wait_for(observe_close(), 5.0)
        finally:
            # Retain the harness's start_bot return boundary; otherwise normal
            # startup would enter the perpetual production execution loop.
            bot.debug_mode = True
        # A transient failure after protection must still let startup continue.
        if stage == "warmup_transient_failure":
            from ccxt.base.errors import NetworkError

            raise NetworkError("offline simulated candle outage")
        # The dependency is now released; ordinary warmup/configuration behavior
        # has separate coverage. This dependency only controls completion time.
        return True

    async def verify(bot):
        assert warmup_entered
        assert bot.cca.positions[symbol, "long"]["size"] == 0.0
        assert any(f["reduceOnly"] for f in bot.cca.fills)
        return {"protected_during_startup": True}

    from exchanges.fake import FakeBot

    monkeypatch.setattr(
        FakeBot,
        (
            "warmup_trading_ready_candles"
            if stage == "warmup_transient_failure"
            else stage
        ),
        stalled_warmup,
    )
    monkeypatch.setattr(runner, "_run_fake_cycle", verify)
    try:
        args = argparse.Namespace(
            config=str(config_path),
            scenario=str(scenario_path),
            user=user,
            max_steps=1,
            output_dir=str(tmp_path),
            log_level=1,
            snapshot_each_step=False,
        )
        assert await runner._async_main(args) == 0
    finally:
        _cleanup_fake_user_state(user)


def test_fresh_owner_cannot_recycle_an_old_orders_permission(monkeypatch):
    from dataclasses import replace
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL
    import utils

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._ensure_freshness_ledger().stamp("open_orders", now_ms=NOW - 200)
    old_owner = hsl_live.owner(bot)
    old_wave = old_owner.capture(quotes())
    old_order = {"symbol": SYMBOL, "position_side": "long"}
    old_owner.bind(old_wave, (), (old_order,))
    assert old_owner.admit(old_order)
    fresh_owner = hsl_live.Owner(bot)
    fresh_wave = fresh_owner.capture(
        {SYMBOL: replace(quotes()[SYMBOL], last=100.0, bid=100.0, ask=100.0)}
    )
    fresh_order = {"symbol": SYMBOL, "position_side": "long"}
    fresh_owner.bind(fresh_wave, (), (fresh_order,))
    assert fresh_owner.admit(fresh_order)
    assert not fresh_owner.admit(old_order)


@pytest.mark.parametrize("expires", ["account", "mark"])
def test_synchronous_reconstruction_must_not_outlive_current_input_freshness(
    monkeypatch, expires
):
    from dataclasses import replace
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL
    from live import hsl_runtime
    import utils

    clock = [NOW]
    monkeypatch.setattr(utils, "utc_ms", lambda: clock[0])
    bot = make_bot()
    bot.get_exchange_time = lambda: clock[0]
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._ensure_freshness_ledger().stamp("open_orders", now_ms=NOW - 200)
    instance = hsl_live.owner(bot)
    marks = quotes()
    if expires == "mark":
        marks = {SYMBOL: replace(marks[SYMBOL], fetched_ms=NOW - 9_500)}
    wave = instance.capture(marks)
    order = {"symbol": SYMBOL, "position_side": "long"}
    instance.bind(wave, (), (order,))
    evaluate = hsl_runtime.evaluate

    def slow_evaluation(requests):
        result = evaluate(requests)
        clock[0] += 10_000 if expires == "account" else 1_000
        return result

    monkeypatch.setattr(hsl_runtime, "evaluate", slow_evaluation)
    assert not instance.admit(order)


@pytest.mark.parametrize(
    "change", ["undated", "unattributed", "quality_only", "new_pair_undated"]
)
def test_fill_receipt_rejects_completeness_changes(change):
    from dataclasses import replace
    from test_hsl_runtime import bot as make_bot, NOW
    from test_hsl_inputs import event
    from live.hsl_runtime import observe_fills, observed_fill_interval, capture_fills

    rows = [event(timestamp=NOW - 60_000, c_mult=1.0)]
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot._pnls_manager.get_events = lambda **kwargs: rows
    bot._hsl_fill_observation = observe_fills(bot, (NOW - 150, NOW - 50))
    if change == "quality_only":
        rows[0] = replace(rows[0], fee_quality="estimated")
    elif change == "unattributed":
        rows.append(replace(rows[0], symbol=""))
    else:
        rows.append(
            replace(
                rows[0],
                timestamp=0,
                symbol=(
                    "OTHER/USDT:USDT"
                    if change == "new_pair_undated"
                    else rows[0].symbol
                ),
            )
        )
    assert (
        observed_fill_interval(
            bot, capture_fills(rows, bot.c_mults), NOW - 86_400_000, NOW
        )
        is None
    )
    bot._hsl_fill_observation = observe_fills(bot, (NOW - 30, NOW - 10))
    assert observed_fill_interval(
        bot, capture_fills(rows, bot.c_mults), NOW - 86_400_000, NOW
    ) == (NOW - 30, NOW - 10)


@pytest.mark.asyncio
async def test_hourly_preparation_does_not_start_another_protective_writer():
    import asyncio
    from types import SimpleNamespace

    instance = hsl_live.Owner(SimpleNamespace())
    instance._running = True
    entered, release = asyncio.Event(), asyncio.Event()

    async def metadata():
        entered.set()
        await release.wait()
        return "updated"

    task = asyncio.create_task(instance.during_preparation(metadata()))
    await asyncio.wait_for(entered.wait(), 1.0)
    assert not task.done()
    release.set()
    # A second protection loop would access nonexistent account methods above.
    assert await task == "updated"


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [ValueError, hsl_live.runtime.InvalidHslOutput])
async def test_completed_planner_failure_surfaces_while_account_refresh_is_blocked(
    error_type,
):
    import asyncio
    from types import SimpleNamespace

    count = 0

    async def refresh(**kwargs):
        nonlocal count
        count += 1
        assert (
            count < 3
        ), "fatal planner error was hidden behind unavailable account inputs"
        return count == 1

    async def fail():
        raise error_type("invalid producer")

    async def noop(*args, **kwargs):
        await asyncio.sleep(0)

    bot = SimpleNamespace(
        stop_signal_received=False,
        _begin_live_event_cycle=lambda **kwargs: None,
        refresh_protective_authoritative_state=refresh,
        _sleep_unless_shutdown=noop,
        _maybe_log_health_summary=lambda: None,
        _maybe_log_trailing_status=lambda: None,
        live_value=lambda key: 0.05,
    )
    instance = hsl_live.Owner(bot)
    instance.remember_position = lambda: None
    instance.schedule_history = instance.schedule_sources = lambda: None
    instance.protect = noop
    instance._ordinary_plan = fail
    with pytest.raises(error_type, match="invalid producer"):
        await instance.run()
    assert count == 1
    assert not instance._running


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", ["base", "ccxt"])
@pytest.mark.parametrize("action", ["create", "cancel"])
@pytest.mark.parametrize("outcome", ["ok", "ambiguous"])
async def test_hsl_batch_waits_for_write_then_requires_new_account(
    monkeypatch, batch, action, outcome
):
    import asyncio
    from types import SimpleNamespace
    from passivbot import Passivbot
    from exchanges.ccxt_bot import CCXTBot
    from live import executor
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL
    import utils

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot("portfolio")
    for method_name in (
        "_orchestrator_uses_realized_pnl",
        "_loss_gate_enabled",
        "_unstuck_uses_realized_pnl",
        "did_create_order",
        "did_cancel_order",
        "_cancel_result_requires_full_authoritative_confirmation",
    ):
        setattr(bot, method_name, getattr(Passivbot, method_name).__get__(bot))
    bot._is_market_execution_order = Passivbot._is_market_execution_order
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    ledger = bot._ensure_freshness_ledger()
    ledger.stamp("open_orders", now_ms=NOW - 200)
    bot._request_authoritative_confirmation = (
        Passivbot._request_authoritative_confirmation.__get__(bot)
    )
    instance = hsl_live.owner(bot)
    wave = instance.capture(quotes())
    orders = [
        dict(
            id=str(i),
            symbol=SYMBOL,
            position_side="long",
            side="sell",
            qty=1.0,
            price=90.0,
            type="market",
        )
        for i in range(2)
    ]
    instance.bind(
        wave, orders if action == "cancel" else (), orders if action == "create" else ()
    )
    entered, release = asyncio.Event(), asyncio.Event()
    calls, records = [], []

    async def connector(*args, **kwargs):
        calls.append(kwargs)
        entered.set()
        await release.wait()
        if outcome == "ambiguous":
            raise OSError("offline transport failure")
        # A cancel acknowledgment names the order it cancelled.
        return {"id": args[0] if args else "ack"}

    bot.cca = SimpleNamespace(create_order=connector, cancel_order=connector)
    bot._build_order_params = lambda order: {}
    bot._emit_execution_connector_call_started_event = lambda **kwargs: None
    monkeypatch.setattr(
        executor,
        "record_create_connector_admission",
        lambda bot, order: records.append(order["id"]),
    )
    monkeypatch.setattr(
        executor,
        "record_cancel_connector_admission",
        lambda bot, order: records.append(order["id"]),
    )
    bot.execute_order = Passivbot.execute_order.__get__(bot)
    bot.execute_cancellation = Passivbot.execute_cancellation.__get__(bot)
    bot.execute_multiple = Passivbot.execute_multiple.__get__(bot)

    async def handle(failures):
        assert len(failures) == int(outcome == "ambiguous")

    bot._handle_order_write_failures = handle
    cls = Passivbot if batch == "base" else CCXTBot
    method = cls.execute_orders if action == "create" else cls.execute_cancellations
    pending = asyncio.create_task(method(bot, orders))
    await asyncio.wait_for(entered.wait(), 1.0)
    # Both batch tasks have been scheduled, but only one has entered the connector.
    await asyncio.sleep(0)
    assert len(calls) == 1
    release.set()
    results = await pending
    deferred = (
        executor.DeferredOrderCreation
        if action == "create"
        else executor.DeferredOrderCancellation
    )
    assert isinstance(results[1], deferred)
    assert records == ["0"]
    # A clean cancel proves an open-order change; market fills and uncertain
    # outcomes require the complete account and fill cohort.
    assert set(bot._authoritative_pending_confirmations) == (
        {"open_orders"}
        if action == "cancel" and outcome == "ok"
        else {"balance", "positions", "open_orders", "fills"}
    )
    # The next confirmed cohort may admit a new plan; no permanent write latch.
    ledger.begin_epoch(now_ms=NOW)
    for surface in ("balance", "positions", "open_orders"):
        ledger.stamp(surface, now_ms=NOW)
    assert instance.admit(orders[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", ["base", "okx", "hyperliquid"])
async def test_deferred_cancellation_has_no_submission_provenance(monkeypatch, adapter):
    from types import SimpleNamespace
    from passivbot import Passivbot
    from exchanges.okx import OKXBot
    from exchanges.hyperliquid import HyperliquidBot
    from live import executor
    from live.event_bus import EventTypes
    from test_hsl_runtime import bot as make_bot, NOW, SYMBOL

    events, calls, recorded = [], [], []
    bot = make_bot()
    # No receipt: a stale or unplanned cancellation must be deferred, including
    # when passed through the full parent bookkeeping and adapter override.
    bot.live_value = lambda key: 10
    bot.add_to_recent_order_cancellations = lambda order: recorded.append(order)
    bot.log_order_action = lambda *args, **kwargs: None
    bot._log_order_action_summary = lambda *args: None
    bot.state_change_detected_by_symbol = set()
    bot.get_exchange_time = lambda: NOW

    async def cancel(*args, **kwargs):
        calls.append(args)
        return {"id": "old"}

    bot.cca = SimpleNamespace(cancel_order=cancel)
    cls = {"base": Passivbot, "okx": OKXBot, "hyperliquid": HyperliquidBot}[adapter]
    bot.execute_cancellation = cls.execute_cancellation.__get__(bot)
    bot.execute_multiple = Passivbot.execute_multiple.__get__(bot)
    bot.execute_cancellations = Passivbot.execute_cancellations.__get__(bot)

    async def handle(failures):
        assert not failures

    bot._handle_order_write_failures = handle
    monkeypatch.setattr(
        Passivbot,
        "_emit_execution_order_event",
        lambda *args, **kwargs: events.append(kwargs["event_type"]),
    )
    order = dict(
        id="old", symbol=SYMBOL, position_side="long", side="sell", qty=1.0, price=100.0
    )
    assert await executor.execute_cancellations_parent(bot, [order]) == []
    assert not calls and not recorded
    assert EventTypes.EXECUTION_CANCEL_SENT not in events
    assert not bot.state_change_detected_by_symbol


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["universe", "market", "reconcile", "after_rust"])
@pytest.mark.parametrize(
    "change",
    [
        "position",
        "balance",
        "strategy_balance",
        "order",
        "fill_pnl",
        "fill_fee",
        "unchanged_confirmation",
    ],
)
async def test_pending_planner_requires_unchanged_account_facts(stage, change):
    import asyncio
    from test_hsl_runtime import bot as make_bot, NOW, SYMBOL

    bot = make_bot()
    bot._staged_planner_required_surfaces = lambda **kwargs: {"fills"}
    instance = hsl_live.owner(bot)
    entered, release = asyncio.Event(), asyncio.Event()
    reached = []

    async def step(name):
        reached.append(name)
        if stage == name:
            entered.set()
            await release.wait()
        return True

    bot.prepare_planning_universe = lambda: step("universe")
    bot.refresh_market_state_if_needed = lambda **kwargs: step("market")
    bot._staged_execution_ready_state = lambda **kwargs: (True, {})
    bot._current_planning_snapshot = object()

    async def reconcile():
        await step("reconcile")
        from types import SimpleNamespace

        bot._hsl_planning_wave = hsl_live.Wave(
            NOW, NOW, (), (), (), "", (), bot.get_raw_balance(), 0,
            ordinary_receipts=instance.ordinary_receipts(),
        )
        await step("after_rust")
        return [], []

    bot.calc_orders_to_cancel_and_create = reconcile
    task = asyncio.create_task(instance._ordinary_plan())
    await asyncio.wait_for(entered.wait(), 1.0)
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch(now_ms=NOW + 1)
    ledger.stamp("positions", now_ms=NOW + 1)
    if change == "position":
        bot.positions["NEW/USDT:USDT"] = {"long": dict(size=1.0, price=100.0)}
    elif change == "balance":
        bot.get_raw_balance = lambda: 900.0
    elif change == "strategy_balance":
        bot.get_hysteresis_snapped_balance = lambda: 900.0
    elif change == "order":
        bot.open_orders[SYMBOL] = [dict(id="expected-own-order", qty=1.0, price=100.0)]
    elif change.startswith("fill_"):
        ledger.stamp("fills", signature=((change, -10.0),), now_ms=NOW + 1)
    else:
        # Harmless confirming reads and planner flat padding must not starve a
        # slow, otherwise coherent plan; only changed account facts invalidate it.
        bot.positions["FLAT/USDT:USDT"] = {"long": dict(size=0.0, price=0.0)}
        bot.open_orders["FLAT/USDT:USDT"] = []
    release.set()
    result = await task
    allowed = change == "unchanged_confirmation" or (
        change == "balance" and stage != "after_rust"
    )
    assert (result is not None) == allowed
    if not allowed and stage in {"universe", "market"}:
        assert "reconcile" not in reached


@pytest.mark.asyncio
async def test_next_planner_cannot_run_while_previous_plan_is_writing():
    import asyncio
    from types import SimpleNamespace

    plans = []

    async def noop(*args, **kwargs):
        await asyncio.sleep(0)
        return True

    bot = SimpleNamespace(
        stop_signal_received=False,
        _begin_live_event_cycle=lambda **kwargs: None,
        refresh_protective_authoritative_state=noop,
        _sleep_unless_shutdown=noop,
        _maybe_log_health_summary=lambda: None,
        _maybe_log_trailing_status=lambda: None,
        live_value=lambda key: 0.05,
    )
    instance = hsl_live.Owner(bot)
    instance._account_mismatch_reason = lambda *args: None
    instance.remember_position = lambda: None
    instance.schedule_history = instance.schedule_sources = lambda: None
    instance.protect = noop

    async def plan():
        plans.append(True)
        return [], [dict(symbol="TEST/USDT:USDT")], object(), hsl_live.Wave(
            0, 0, (), (), (), "", (), 0.0, 0
        )

    async def write(*args):
        assert len(plans) == 1
        await asyncio.sleep(0)
        # The old scheduling order started a second planner during this await.
        assert len(plans) == 1
        bot.stop_signal_received = True

    instance._ordinary_plan = plan
    bot.execute_order_plan_to_exchange = write
    await asyncio.wait_for(instance.run(), 1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_stage", ["fetch", "commit"])
async def test_hsl_account_refresh_serializes_startup_and_protection(blocked_stage):
    import asyncio
    from types import SimpleNamespace
    from live import state_refresh

    entered, release = asyncio.Event(), asyncio.Event()
    calls, commits = [], []

    async def fetch(plan):
        calls.append(len(calls) + 1)
        number = calls[-1]
        if number == 1 and blocked_stage == "fetch":
            entered.set()
            await release.wait()
        return dict(balance=1000.0, positions=[number], open_orders=[number])

    async def apply_orders(rows, **kwargs):
        if rows == [1] and blocked_stage == "commit":
            entered.set()
            await release.wait()
        return True

    bot = SimpleNamespace(
        config={"live": {}},
        stop_signal_received=False,
        positions={},
        _begin_authoritative_refresh_epoch=lambda: None,
        _fetch_authoritative_state_staged_snapshot=fetch,
        _prepare_balance_snapshot=lambda balance: {"balance": balance},
        _apply_open_orders_snapshot=apply_orders,
        _apply_positions_snapshot=lambda rows: (commits.append(rows[0]), rows),
        _commit_balance_snapshot=lambda snapshot: None,
        _record_authoritative_surface=lambda *args: None,
        get_hysteresis_snapped_balance=lambda: 1000.0,
        _positions_signature=tuple,
        _update_entry_cooldown_position_delta_guard=lambda *args, **kwargs: None,
        get_exchange_time=lambda: 1000,
        _finalize_authoritative_refresh_consistency=lambda plan: None,
    )
    first = asyncio.create_task(state_refresh.refresh_authoritative_state(bot))
    await asyncio.wait_for(entered.wait(), 1.0)
    second = asyncio.create_task(
        state_refresh.refresh_protective_authoritative_state(bot)
    )
    await asyncio.sleep(0)
    assert calls == [1]
    # A writer must not admit against a partly committed or still-pending cohort.
    assert not hsl_live.owner(bot)._account_matches(None, 1000)
    release.set()
    assert await first and await second
    assert calls == commits == [1, 2]
    assert not hsl_live.owner(bot)._refresh_lock.locked()


@pytest.mark.parametrize(
    "ordinary,required", [(True, True), (True, False), (False, True)]
)
@pytest.mark.parametrize("change", ["pnl", "fee", "confirmation", "pending"])
def test_fill_enrichment_rechecks_only_required_ordinary_receipts(
    monkeypatch, ordinary, required, change
):
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL
    import utils

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._staged_planner_required_surfaces = lambda **kwargs: (
        {"fills"} if required else set()
    )
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    ledger.stamp("open_orders", now_ms=NOW - 200)
    original = (("execution", -1.0, -0.1),)
    ledger.stamp("fills", signature=original, now_ms=NOW - 200)
    instance = hsl_live.owner(bot)
    wave = instance.capture(quotes())
    order = dict(symbol=SYMBOL, position_side="long")
    instance.bind(wave, (), (order,), ordinary=ordinary)
    assert instance.admit(order)
    if change == "pending":
        bot._authoritative_pending_confirmations = {"fills": ledger.epoch + 1}
    else:
        signature = (
            original
            if change == "confirmation"
            else (("execution", -2.0 if change == "pnl" else -1.0, -0.2),)
        )
        ledger.begin_epoch()
        ledger.stamp("fills", signature=signature, now_ms=NOW)
    assert instance.admit(order) == (
        change == "confirmation" or not (ordinary and required)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["network", "cache", "candle", "programmer"])
async def test_hsl_startup_warmup_failure_policy(failure, caplog):
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError
    from candlestick_manager import OhlcvFetchError

    errors = dict(
        network=NetworkError,
        cache=OSError,
        candle=OhlcvFetchError,
        programmer=ValueError,
    )

    async def warmup():
        raise errors[failure]("test failure")

    instance = hsl_live.Owner(SimpleNamespace(warmup_trading_ready_candles=warmup))
    if failure == "programmer":
        with pytest.raises(ValueError):
            await instance.warmup()
    else:
        import logging

        with caplog.at_level(logging.INFO):
            await instance.warmup()
        assert "trading-ready candle warmup skipped" in caplog.text


@pytest.mark.asyncio
async def test_stalled_startup_acquires_late_cached_history_before_remote_receipt(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import utils
    from test_hsl_inputs import event
    from test_hsl_runtime import bot, NOW, SYMBOL

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    events, reads = [], []
    value = bot(events=events)
    value.positions = {}
    value.get_exchange_time = lambda: NOW
    value._live_market_snapshot_max_age_ms = lambda: 10_000
    value.approved_coins_minus_ignored_coins = {"long": {"FLAT"}, "short": set()}
    value._ensure_freshness_ledger().stamp("open_orders", now_ms=NOW)
    instance = hsl_live.Owner(value)
    instance._schedule_clock = lambda: 10.0
    release = asyncio.Event()
    passes = 0

    async def refresh(**kwargs):
        nonlocal passes
        passes += 1
        if passes == 2:
            assert instance._source_task is instance._source_cache_task is None
            assert instance._next_sources == 0.0
            events.append(event(timestamp=NOW - 500, c_mult=1.0))
        elif passes == 3:
            assert reads == [(SYMBOL, False), (SYMBOL, True), (SYMBOL, False)]
            assert instance.sources[SYMBOL].failures
        elif passes == 4:
            assert len(reads) == 3
            instance._next_sources = 0.0
        return True

    async def read(symbol, *, allow_remote_fetch, **kwargs):
        reads.append((symbol, allow_remote_fetch))
        if len(reads) == 2:
            raise OSError("transient")
        if len(reads) == 4:
            release.set()
        return []

    value.refresh_protective_authoritative_state = refresh
    value.cm = SimpleNamespace(exchange=SimpleNamespace(timeframes={"1m": 1}), get_candles=read)
    instance.schedule_history = instance.schedule_account_reporting = lambda: None
    instance.report = lambda wave: None
    try:
        await asyncio.wait_for(instance.during_preparation(release.wait()), 6.0)
        await instance._source_task
        assert reads[3:] == [(SYMBOL, True)]
        assert not instance.sources[SYMBOL].failures
    finally:
        instance.cancel_inputs()


@pytest.mark.asyncio
async def test_source_retry_does_not_replace_resistant_task_or_hide_late_failure():
    import asyncio
    from types import SimpleNamespace

    from live.hsl_candles import Sources
    from test_hsl_runtime import bot, NOW

    value = bot()
    value.get_exchange_time = lambda: NOW
    instance = hsl_live.Owner(value)
    entered, release = asyncio.Event(), asyncio.Event()
    reads = []

    async def acquire(symbol, *, allow_remote_fetch, **kwargs):
        assert symbol == "test"
        reads.append(allow_remote_fetch)
        if not allow_remote_fetch:
            return Sources((), (), 0)
        entered.set()
        await release.wait()
        raise ValueError("malformed producer")

    instance._reader = SimpleNamespace(acquire=acquire)
    instance.schedule_sources(["test"])
    original = instance._source_task
    await asyncio.wait_for(entered.wait(), 1)
    instance._next_sources = 0.0
    instance.schedule_sources(["test"])
    assert instance._source_task is original and reads == [False, True]
    release.set()
    await asyncio.wait((original,))
    # Even before the next retry deadline, a completed programming failure must
    # be retrieved and propagated; neither retry nor the clock may hide it.
    instance._next_sources = float("inf")
    with pytest.raises(ValueError, match="malformed producer"):
        instance.schedule_sources({"test"})
    assert instance._source_task is original


@pytest.mark.asyncio
async def test_failed_account_refresh_releases_hsl_transaction(monkeypatch):
    from types import SimpleNamespace
    from live import state_refresh
    from ccxt.base.errors import NetworkError

    bot = SimpleNamespace(config={"live": {}})
    calls = []

    async def refresh(bot, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise NetworkError("offline simulated account outage")
        return True

    monkeypatch.setattr(
        state_refresh, "_refresh_protective_authoritative_state", refresh
    )
    with pytest.raises(NetworkError):
        await state_refresh.refresh_protective_authoritative_state(bot)
    assert not hsl_live.owner(bot)._refresh_lock.locked()
    assert await state_refresh.refresh_protective_authoritative_state(bot)


@pytest.mark.asyncio
@pytest.mark.parametrize("required", [True, False])
@pytest.mark.parametrize("failure", ["incomplete", "network", "cache", "fill_data"])
async def test_failed_fill_refresh_revokes_only_required_consumers_until_repaired(
    monkeypatch, required, failure
):
    from types import MethodType
    from ccxt.base.errors import NetworkError
    from passivbot import Passivbot
    from passivbot_exceptions import FillEventDataError
    from live.planning_gates import staged_planner_precondition_state
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL
    import utils

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    surfaces = {"balance", "positions", "open_orders"} | (
        {"fills"} if required else set()
    )
    bot._staged_planner_required_surfaces = lambda **kwargs: surfaces
    bot._staged_planner_surface_min_epochs = MethodType(
        Passivbot._staged_planner_surface_min_epochs, bot
    )
    bot._request_authoritative_confirmation = MethodType(
        Passivbot._request_authoritative_confirmation, bot
    )
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    for surface in ("balance", "positions", "open_orders", "fills"):
        ledger.stamp(
            surface,
            signature=("old tape",) if surface == "fills" else None,
            now_ms=NOW - 200,
        )
    calls = []

    async def refresh(**kwargs):
        calls.append(True)
        if len(calls) == 1:
            if failure == "incomplete":
                return False
            raise {
                "network": NetworkError,
                "cache": OSError,
                "fill_data": FillEventDataError,
            }[failure]("offline failure")
        ledger.stamp("fills", signature=("repaired tape",), now_ms=NOW)
        return True

    bot.update_pnls = refresh
    instance = hsl_live.owner(bot)
    wave = instance.capture(quotes())
    ordinary = dict(symbol=SYMBOL, position_side="long")
    protective = dict(ordinary)
    instance.bind(wave, (), (ordinary,), ordinary=True)
    instance.bind(wave, (), (protective,))
    assert staged_planner_precondition_state(bot, include_market_snapshot=False)[0]
    assert await instance._refresh_history({}) is False
    ready, details = staged_planner_precondition_state(
        bot, include_market_snapshot=False
    )
    assert ready == (not required)
    assert details["missing"] == (["fills"] if required else [])
    assert instance.admit(ordinary) == (not required)
    assert instance.admit(protective)
    # The next owner account pass advances the shared epoch; only an actual
    # successful fill refresh can stamp the required fill confirmation there.
    ledger.begin_epoch()
    assert await instance._refresh_history({}) is True
    assert staged_planner_precondition_state(bot, include_market_snapshot=False)[0]
    fresh = dict(symbol=SYMBOL, position_side="long")
    instance.bind(instance.capture(), (), (fresh,), ordinary=True)
    assert instance.admit(fresh)
    assert instance.admit(protective)


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_write_admission_evaluates_only_its_authorizing_scope(monkeypatch, mode):
    import utils
    import passivbot_rust as pbr
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL
    from dataclasses import replace

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot(mode)
    other = "PEER/USDT:USDT"
    bot.positions[other] = {"long": dict(size=2.0, price=100.0)}
    bot.c_mults[other], bot.qty_steps[other] = 1.0, 0.1
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL, other}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._ensure_freshness_ledger().stamp("open_orders", now_ms=NOW - 200)
    owner = hsl_live.owner(bot)
    wave = owner.capture({**quotes(), other: replace(quotes()[SYMBOL], symbol=other)})
    order = {"symbol": SYMBOL, "position_side": "long"}
    owner.bind(wave, (), (order,))
    diagnostic_before = object()
    bot._hsl_diagnostic_observation = diagnostic_before
    native = ScopeReplay.evaluate_decoded_grids
    calls = []

    def evaluate(replay, metadata, grids, **kwargs):
        calls.append(json.loads(metadata)["snapshot"])
        return native(replay, metadata, grids, **kwargs)

    monkeypatch.setattr(ScopeReplay, "evaluate_decoded_grids", evaluate)
    assert owner.admit(order)
    assert len(calls) == 1
    assert bot._hsl_diagnostic_observation is diagnostic_before
    assert {pair["symbol"] for pair in calls[0]["pairs"]} == (
        {SYMBOL} if mode == "coin" else {SYMBOL, other}
    )
    # Scoping risk does not waive complete account-cohort confirmation.
    bot.positions[other]["long"]["size"] += 1
    assert not owner.admit(order)
    assert len(calls) == 1


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize(
    "change",
    ["raw_only", "strategy", "risk_action", "stale_balance", "pending_balance"],
)
def test_ordinary_admission_rejects_changed_risk_inputs(
    monkeypatch, mode, side, change
):
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL
    import utils

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot(mode, side=side)
    block = (
        bot.config["bot"]["portfolio"]["risk"]["hsl"]
        if mode == "portfolio"
        else bot.config["bot"][side]["risk"]["hsl"]
    )
    block["drawdown_threshold_fraction"] = 0.2
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {
        s: {SYMBOL} if s == side else set() for s in ("long", "short")
    }
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._staged_planner_required_surfaces = lambda **kwargs: set()
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    ledger.stamp("open_orders", now_ms=NOW - 200)
    instance = hsl_live.owner(bot)
    wave = instance.capture(quotes(side))
    assert wave.permission(SYMBOL, side)[0] == "normal"
    order = dict(symbol=SYMBOL, position_side=side, reduce_only=True)
    instance.bind(wave, (), (order,), ordinary=True)
    assert instance.admit(order)
    bot.get_raw_balance = lambda: 999.0
    if change == "strategy":
        bot.get_hysteresis_snapped_balance = lambda: 990.0
    elif change == "risk_action":
        # Even with unchanged strategy sizing, fresh raw balance changes the
        # Rust HSL action. An old ordinary close must not replace panic intent.
        bot.get_raw_balance = lambda: 100.0
        assert instance.capture().permission(SYMBOL, side)[0] == "panic"
    elif change == "stale_balance":
        ledger.surfaces["balance"].updated_ms = NOW - 10_001
    elif change == "pending_balance":
        bot._authoritative_pending_confirmations = {"balance": ledger.epoch + 1}
    assert not instance.admit(order)


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("change", ["account_confirmation", "required_fills"])
@pytest.mark.parametrize("entrypoint", ["cycle", "fake_runner"])
async def test_completed_plan_invalidated_by_fill_confirmation_is_replanned(
    monkeypatch, empty, change, entrypoint
):
    import asyncio
    import utils
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._staged_planner_required_surfaces = lambda **kwargs: set()
    bot._begin_live_event_cycle = lambda **kwargs: None
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    ledger.stamp("open_orders", now_ms=NOW)
    ledger.stamp("fills", now_ms=NOW)
    instance = hsl_live.owner(bot)
    wave = instance.capture(quotes())
    order = dict(symbol=SYMBOL, position_side="long", reduce_only=True)
    from dataclasses import replace

    bot._staged_planner_required_surfaces = lambda **kwargs: {"fills"}
    wave = replace(wave, required_fills=instance.required_fill_facts())
    instance.bind(wave, (), (order,), ordinary=True)
    assert instance._account_matches(wave, NOW)

    async def prepared():
        return (
            [],
            [] if empty else [order],
            object(),
            replace(wave, required_fills=instance.required_fill_facts()),
        )

    instance._ordinary = asyncio.create_task(prepared())
    await instance._ordinary
    calls = []
    invalidated = False

    async def protect(**kwargs):
        nonlocal invalidated
        if invalidated:
            return False
        invalidated = True
        # A delayed fill observation requires another account confirmation.
        if change == "account_confirmation":
            bot._authoritative_pending_confirmations = {"balance": ledger.epoch + 1}
        else:
            ledger.stamp("fills", signature=("changed-required-fills",), now_ms=NOW)
        return False

    async def refresh(**kwargs):
        calls.append("refresh")
        if entrypoint == "cycle":
            return False
        ledger.begin_epoch(now_ms=NOW)
        for surface in ("balance", "positions", "open_orders"):
            ledger.stamp(surface, now_ms=NOW)
        return True

    async def execute(*args):
        calls.append("write")

    instance.protect = protect
    instance._ordinary_plan = prepared
    instance.schedule_history = instance.schedule_sources = lambda: None
    bot.refresh_protective_authoritative_state = refresh
    bot.execute_order_plan_to_exchange = execute
    try:
        if entrypoint == "cycle":
            result = await instance.cycle()
            assert result["ordinary_completed"] and not result["ordinary_executed"]
            assert instance._ordinary is None
            assert calls == ["refresh"]
        else:
            result = await runner._run_fake_cycle_ready(bot)
            assert result["passes"] == 2 and result["ordinary_executed"]
            assert calls == ["refresh", "write", "refresh"]
    finally:
        instance.cancel_inputs()
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["before", "quotes", "reconcile"])
@pytest.mark.parametrize("flag", ["stop_signal_received", "_shutdown_in_progress"])
async def test_shutdown_during_ready_protection_prevents_further_service(
    monkeypatch, stage, flag
):
    import asyncio
    import utils
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._begin_live_event_cycle = lambda **kwargs: None
    bot._record_market_snapshot_surface = lambda *args: None
    instance = hsl_live.owner(bot)
    wave = instance.capture(quotes())
    assert wave.permission(SYMBOL, "long")[0] == "panic"
    calls = []

    async def acquire(symbols):
        calls.append("quotes")
        await asyncio.sleep(0)
        if stage == "quotes":
            setattr(bot, flag, True)
        return quotes()

    async def reconcile(**kwargs):
        calls.append("reconcile")
        await asyncio.sleep(0)
        if stage == "reconcile":
            setattr(bot, flag, True)
        return [], [dict(symbol=SYMBOL, position_side="long")]

    async def execute(*args, **kwargs):
        calls.append("write")

    async def refresh(**kwargs):
        calls.append("refresh")
        return True

    async def prepared():
        return [], [], object(), wave

    instance.schedule_sources = lambda symbols: calls.append(("sources", symbols))
    instance.acquire_quotes = acquire
    bot.calc_protective_panic_orders_to_cancel_and_create = reconcile
    bot.execute_order_plan_to_exchange = execute
    bot.refresh_protective_authoritative_state = refresh
    instance.report = lambda wave: None
    instance._ordinary = asyncio.create_task(prepared())
    await instance._ordinary
    if stage == "before":
        setattr(bot, flag, True)
    result = await instance.cycle()
    assert not result["ordinary_executed"] and not result["updated"]
    assert "write" not in calls and "refresh" not in calls
    assert calls == {
        "before": [],
        "quotes": ["quotes"],
        "reconcile": ["quotes", ("sources", [SYMBOL]), "reconcile"],
    }[stage]
    assert instance._ordinary is None


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "cancel"])
@pytest.mark.parametrize("flag", ["stop_signal_received", "_shutdown_in_progress"])
async def test_shutdown_rejects_connector_work_queued_on_write_lock(
    monkeypatch, action, flag
):
    import asyncio
    import utils
    from live import executor
    from test_hsl_runtime import bot as make_bot, quotes, NOW, SYMBOL

    monkeypatch.setattr(utils, "utc_ms", lambda: NOW)
    bot = make_bot()
    bot.get_exchange_time = lambda: NOW
    bot.approved_coins_minus_ignored_coins = {"long": {SYMBOL}, "short": set()}
    bot._live_market_snapshot_max_age_ms = lambda: 10_000
    bot._ensure_freshness_ledger().stamp("open_orders", now_ms=NOW)
    instance = hsl_live.owner(bot)
    wave = instance.capture(quotes())
    order = dict(symbol=SYMBOL, position_side="long")
    instance.bind(wave, (), (order,))
    assert instance.admit(order)
    calls = []

    @hsl_live.connector_write(action)
    async def connector(bot, order):
        calls.append(order)

    await instance._write_lock.acquire()
    task = asyncio.create_task(connector(bot, order))
    await asyncio.sleep(0)
    assert not task.done()
    setattr(bot, flag, True)
    instance._write_lock.release()
    result = await task
    expected = (
        executor.DeferredOrderCreation
        if action == "create"
        else executor.DeferredOrderCancellation
    )
    assert isinstance(result, expected) and not calls


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["stop_signal_received", "_shutdown_in_progress"])
async def test_hsl_run_exits_on_each_canonical_shutdown_flag(flag):
    from types import SimpleNamespace

    bot = SimpleNamespace(stop_signal_received=False)
    instance = hsl_live.Owner(bot)
    calls = []

    async def cycle():
        calls.append("cycle")
        setattr(bot, flag, True)
        return {"updated": True}

    async def sleep(*args, **kwargs):
        assert calls == ["cycle"]

    instance.cycle = cycle
    bot._maybe_log_health_summary = lambda: None
    bot._maybe_log_trailing_status = lambda: None
    bot._sleep_unless_shutdown = sleep
    bot.live_value = lambda key: 0.05
    await instance.run()
    assert calls == ["cycle"] and not instance._running


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
@pytest.mark.parametrize("fresh_owner", [False, True])
async def test_partial_panic_recovery_retires_resting_close_without_ordinary_planning(
    tmp_path, monkeypatch, mode, fresh_owner
):
    import asyncio

    symbol = "BTC/USDT:USDT"
    user = f"fake_hsl_recovery_{tmp_path.name}"
    _cleanup_fake_user_state(user)
    legacy = prepare_config(
        load_fake_hsl_config(), target="canonical", runtime=None, verbose=False
    )
    cfg = generated_template(mutable_runtime_fixture(legacy), mode)
    set_risk_memory_spans(cfg, 288.0)
    block = cfg["bot"]["portfolio"]["risk"]["hsl"] if mode == "portfolio" else cfg["bot"]["long"]["risk"]["hsl"]
    block.update(
        enabled=True,
        drawdown_threshold_fraction=0.06,
        drawdown_fraction_ema_span_minutes=1.0,
        panic_close_order_type="market",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")})
    )
    scenario = hjson.loads(
        (REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text()
    )
    scenario.pop("assertions", None)
    scenario["account"]["fills"] = [
        dict(
            id="1",
            order="1",
            timestamp="2026-01-01T00:00:00Z",
            symbol=symbol,
            position_side="long",
            side="buy",
            amount=5.0,
            price=100.0,
            pnl=0.0,
        )
    ]
    scenario["run_initial_cycle"] = True
    scenario_path = tmp_path / "scenario.hjson"
    scenario_path.write_text(hjson.dumps(scenario))
    completed = []

    async def observe(bot):
        bot.cca.now_ms += 1000
        bot.market_snapshot_provider._cache.clear()
        instance = hsl_live.owner(bot)
        for _ in range(2):
            await bot.refresh_protective_authoritative_state(require_balance=True)
            instance.remember_position()
            bot.cca.now_ms += 5_000  # shared post-position settling before fetch
            await asyncio.sleep(0.002)
            await bot.update_pnls(source="hsl")
        await bot.refresh_protective_authoritative_state(require_balance=True)
        instance.poll_inputs()
        return instance.capture(await instance.acquire_quotes({symbol}))

    async def exercise(bot):
        bot.cca.now_ms += 60000
        bot.cca.get_current_step()["prices"][symbol] = 90.0
        wave = await observe(bot)
        assert wave.permission(symbol, "long")[0] == "panic"
        fill = bot.cca._fill_order

        def half_close(order, *, fill_price, liquidity):
            fill(
                order, fill_price=fill_price, liquidity=liquidity,
                execution_qty=order["amount"] / 2.0,
            )
            order["status"] = "canceled"

        bot.cca._fill_order = half_close
        try:
            assert await hsl_live.owner(bot).protect()
        finally:
            bot.cca._fill_order = fill
        wave = await observe(bot)
        assert bot.positions[symbol]["long"]["size"] == 2.5
        assert wave.permission(symbol, "long")[0] == "panic"
        # Resting remainder is exchange evidence, not a saved HSL permission.
        from passivbot_rust import order_type_snake_to_id

        bot.cca._load_boot_order(
            dict(
                id="resting-panic",
                symbol=symbol,
                position_side="long",
                side="sell",
                amount=2.5,
                price=120.0,
                reduce_only=True,
                custom_id=bot.format_custom_id_single(
                    order_type_snake_to_id("close_panic_long")
                ),
            )
        )
        bot.cca.get_current_step()["prices"][symbol] = 110.0
        if fresh_owner:
            del bot._hsl_live
        wave = await observe(bot)
        assert wave.permission(symbol, "long")[0] == "normal"
        creates_before = sum(
            r["method"] == "create_order" for r in bot.cca.export_request_log()
        )
        # No ordinary planning call is needed to retire the now-unwanted panic.
        assert any(
            o["id"] == "resting-panic"
            and bot._resolve_pb_order_type(o) == "close_panic_long"
            for o in bot.open_orders[symbol]
        ), bot.open_orders
        for mode_override in ("panic", "manual"):
            bot.config["live"]["modes"]["long"] = mode_override
            assert not await hsl_live.owner(bot).protect()
            assert "resting-panic" in bot.cca.open_orders
        bot.config["live"]["modes"]["long"] = None
        assert await hsl_live.owner(bot).protect()
        assert "resting-panic" not in bot.cca.open_orders
        assert (
            sum(r["method"] == "create_order" for r in bot.cca.export_request_log())
            == creates_before
        )
        assert bot.cca.positions[(symbol, "long")]["size"] == 2.5
        completed.append(True)
        return {"recovered": True}

    monkeypatch.setattr(runner, "_run_fake_cycle", exercise)
    try:
        args = argparse.Namespace(
            config=str(config_path),
            scenario=str(scenario_path),
            user=user,
            max_steps=1,
            output_dir=str(tmp_path / "run"),
            log_level=1,
            snapshot_each_step=False,
        )
        assert await runner._async_main(args) == 0
        assert completed
    finally:
        _cleanup_fake_user_state(user)


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["trailing", "unstuck"])
async def test_hsl_status_console_failure_does_not_stop_execution(broken):
    from types import SimpleNamespace

    bot = SimpleNamespace(stop_signal_received=False)
    instance = hsl_live.Owner(bot)
    calls = []

    async def cycle():
        calls.append("cycle")
        return {"updated": True}

    async def sleep(*args, **kwargs):
        bot.stop_signal_received = True

    def broken_console():
        calls.append("console")
        raise OSError("optional sink")

    instance.cycle = cycle
    bot._maybe_log_health_summary = lambda: None
    bot._maybe_log_trailing_status = (
        broken_console if broken == "trailing" else lambda: calls.append("trailing")
    )
    bot._maybe_log_unstuck_status = (
        broken_console if broken == "unstuck" else lambda: calls.append("unstuck")
    )
    bot._sleep_unless_shutdown = sleep
    bot.live_value = lambda key: 0.05
    await instance.run()
    assert calls == (
        ["cycle", "console", "unstuck"]
        if broken == "trailing"
        else ["cycle", "trailing", "console"]
    )
    assert not instance._running


from hsl_fixture import load_fake_hsl_config


@pytest.mark.asyncio
@pytest.mark.parametrize("span", [1.0, 43200.0])
async def test_disabled_hsl_owner_keeps_ordinary_fill_refresh_without_hsl_window(
    span,
):
    from test_hsl_runtime import bot

    value = bot()
    for side in ("long", "short"):
        value.config["bot"][side]["risk"]["hsl"]["enabled"] = False
    set_risk_memory_spans(value.config, span)
    owner = hsl_live.Owner(value)
    calls = []

    async def update_pnls(**kwargs):
        calls.append(kwargs)
        return True

    value.update_pnls = update_pnls
    owner.schedule_sources({"test"})
    assert owner._source_task is owner._source_cache_task is None
    owner.schedule_history()
    assert await owner._fill_task
    assert calls == [{"source": "hsl"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
async def test_disabled_hsl_protection_does_not_acquire_quotes(mode):
    from test_hsl_runtime import bot, SYMBOL

    value = bot(mode)
    for side in ("long", "short"):
        value.config["bot"][side]["risk"]["hsl"]["enabled"] = False
    if mode == "portfolio":
        value.config["bot"]["portfolio"]["risk"]["hsl"]["enabled"] = False
    value.open_orders = {SYMBOL: [{"id": "resting"}]}
    instance = hsl_live.Owner(value)

    async def forbidden(*args, **kwargs):
        pytest.fail("disabled HSL must not acquire protective quotes")

    instance.acquire_quotes = forbidden
    assert not await instance.protect()


@pytest.mark.asyncio
async def test_coin_override_keeps_protective_quote_acquisition_enabled():
    from test_hsl_runtime import bot, SYMBOL

    value = bot()
    for side in ("long", "short"):
        value.config["bot"][side]["risk"]["hsl"]["enabled"] = False
    value.coin_overrides[SYMBOL] = {"bot": {"long": {"risk": {"hsl": {"enabled": True}}}}}
    instance = hsl_live.Owner(value)

    class QuotesRequested(Exception):
        pass

    async def acquire(symbols):
        assert SYMBOL in symbols
        raise QuotesRequested

    instance.acquire_quotes = acquire
    with pytest.raises(QuotesRequested):
        await instance.protect()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", ["ready", "not_ready", "io_failure", "sink_failure", "shutdown_protect"]
)
async def test_hsl_completed_pass_does_not_complete_pending_ordinary_work(
    monkeypatch, outcome
):
    import asyncio
    from types import SimpleNamespace
    from ccxt.base.errors import NetworkError
    from live.event_bus import EventTypes

    events = []

    def emit(event_type, **kwargs):
        if outcome == "sink_failure":
            raise OSError("sink unavailable")
        events.append((event_type, kwargs))

    bot = SimpleNamespace(
        execution_scheduled=False,
        _emit_live_event=emit,
        freshness_ledger=SimpleNamespace(epoch=1),
    )
    bot._begin_live_event_cycle = lambda **kwargs: setattr(
        bot, "_live_event_current_cycle_id", "cy_1"
    )

    async def refresh(**kwargs):
        if outcome == "io_failure":
            raise NetworkError("private transport details")
        return outcome != "not_ready"

    bot.refresh_protective_authoritative_state = refresh
    instance = hsl_live.Owner(bot)
    instance.poll_inputs = lambda: None
    instance.remember_position = lambda: None
    instance.schedule_history = lambda: None
    instance.schedule_sources = lambda: None

    async def protect(**kwargs):
        if outcome == "shutdown_protect":
            bot.stop_signal_received = True
        return False

    async def prepare():
        await asyncio.Event().wait()

    instance.protect = protect
    instance._ordinary_plan = prepare
    try:
        result = await instance.cycle()
        assert result["updated"] is (
            outcome in ("ready", "sink_failure", "shutdown_protect")
        )
        completions = [
            data for kind, data in events if kind == EventTypes.CYCLE_COMPLETED
        ]
        if outcome == "ready":
            assert len(completions) == 1
            data = completions[0]["data"]
            assert data["execution_owner"] == "hsl"
            assert data["ordinary_pending"] is True
            assert data["ordinary_pending_age_ms"] >= 0
            assert set(data["timings_ms"]) == {
                "authoritative",
                "protection",
                "ordinary_execute",
            }
            assert not instance._ordinary.done()
            assert bot._live_event_current_cycle_id == "cy_1"
        else:
            assert not completions
        assert not instance._cycle_running
    finally:
        if instance._ordinary is not None:
            instance._ordinary.cancel()
            await asyncio.gather(instance._ordinary, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("damage", ["empty", "undated", "unidentified"])
async def test_flat_unselected_order_only_panic_is_retired_by_protective_executor(
    tmp_path, monkeypatch, side, damage
):
    from copy import deepcopy
    from passivbot_rust import order_type_snake_to_id

    symbol = "BTC/USDT:USDT"
    user = f"fake_hsl_order_only_{tmp_path.name}"
    _cleanup_fake_user_state(user)
    cfg = generated_template(mutable_runtime_fixture(load_fake_hsl_config()))
    if side == "short":
        cfg["bot"]["short"] = deepcopy(cfg["bot"]["long"])
        cfg["bot"]["long"]["risk"]["hsl"]["enabled"] = False
        cfg["bot"]["long"]["risk"].update(
            max_positions=0, total_wallet_exposure_limit_ratio=0.0
        )
    cfg["bot"][side]["risk"]["hsl"].update(enabled=True)
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")})
    )
    scenario = hjson.loads(
        (REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text()
    )
    scenario.pop("assertions", None)
    scenario["account"].update(positions=[], fills=[])
    scenario["run_initial_cycle"] = True
    scenario_path = tmp_path / "scenario.hjson"
    scenario_path.write_text(hjson.dumps(scenario))
    completed = []

    async def exercise(bot):
        bot.cca._load_boot_order(
            dict(
                id="resting-panic",
                symbol=symbol,
                position_side=side,
                side="sell" if side == "long" else "buy",
                amount=5.0,
                price=120.0 if side == "long" else 80.0,
                reduce_only=True,
                custom_id=bot.format_custom_id_single(
                    order_type_snake_to_id(f"close_panic_{side}")
                ),
            )
        )
        instance = hsl_live.owner(bot)
        instance.sources.clear()
        bot._pnls_manager = None
        bot.approved_coins_minus_ignored_coins = {"long": set(), "short": set()}

        async def unavailable_ordinary_plan(*args, **kwargs):
            raise AssertionError(
                "panic retirement must not depend on ordinary planning"
            )

        bot.prepare_planning_universe = unavailable_ordinary_plan
        bot.calc_orders = unavailable_ordinary_plan
        bot.market_snapshot_provider._cache.clear()
        # Newly discovered external orders invalidate the account cohort.
        for _ in range(2):
            await bot.refresh_protective_authoritative_state(require_balance=True)

        async def no_quotes(symbols):
            return {}

        instance.quotes.clear()
        instance.acquire_quotes = no_quotes
        if damage != "empty":
            from types import SimpleNamespace
            from test_hsl_inputs import event

            row = event(
                symbol=symbol,
                position_side=side,
                timestamp=0 if damage == "undated" else int(bot.get_exchange_time()) - 1000,
                id="" if damage == "unidentified" else "undated-row",
            )
            bot._pnls_manager = SimpleNamespace(get_events=lambda **_: [row])
        wave = instance.capture()
        assert wave.permission(symbol, side)[0] == "normal", wave.unavailable
        assert ("unidentified_or_undated_fill" in wave.decisions[0].reasons) == (
            damage != "empty"
        )
        assert bot.positions.get(symbol, {}).get(side, {}).get("size", 0.0) == 0.0
        assert "resting-panic" in bot.cca.open_orders
        creates_before = sum(
            r["method"] == "create_order" for r in bot.cca.export_request_log()
        )
        assert await instance.protect()
        assert "resting-panic" not in bot.cca.open_orders
        assert any(r["method"] == "cancel_order" for r in bot.cca.export_request_log())
        assert (
            sum(r["method"] == "create_order" for r in bot.cca.export_request_log())
            == creates_before
        )
        completed.append(True)
        return {"order_only_panic_retired": True}

    monkeypatch.setattr(runner, "_run_fake_cycle", exercise)
    try:
        args = argparse.Namespace(
            config=str(config_path),
            scenario=str(scenario_path),
            user=user,
            max_steps=1,
            output_dir=str(tmp_path / "run"),
            log_level=1,
            snapshot_each_step=False,
        )
        assert await runner._async_main(args) == 0
        assert completed
    finally:
        _cleanup_fake_user_state(user)


def _ordinary_churn_fixture(monkeypatch, *, hsl_enabled=False):
    from dataclasses import replace
    from types import SimpleNamespace
    from live.freshness import FreshnessLedger
    from live.market_snapshot import MarketSnapshot

    now = 100_000
    monkeypatch.setattr("utils.utc_ms", lambda: now)
    monkeypatch.setattr(hsl_live.runtime, "enabled", lambda bot: hsl_enabled)
    ledger = FreshnessLedger()
    ledger.begin_epoch()
    for surface in ("balance", "positions", "open_orders", "fills"):
        ledger.stamp(surface, now_ms=now)
    events = []
    bot = SimpleNamespace(
        positions={
            symbol: {"long": {"size": 2, "price": 100}} for symbol in ("A", "B")
        },
        open_orders={},
        _ensure_freshness_ledger=lambda: ledger,
        _live_market_snapshot_max_age_ms=lambda: 10_000,
        _staged_planner_required_surfaces=lambda **_: set(),
        _loss_gate_enabled=lambda: False,
        get_forced_PB_mode=lambda *_: "normal",
        _emit_live_event=lambda name, **event: events.append((name, event)),
        _log_staged_execution_defer=lambda *_args, **_kwargs: None,
        get_raw_balance=lambda: 1000,
        get_hysteresis_snapped_balance=lambda: 1000,
        debug_mode=False,
    )
    instance = hsl_live.Owner(bot)
    instance.quotes = {
        symbol: MarketSnapshot(symbol, 100, 101, 100.5, now, "test")
        for symbol in ("A", "B")
    }
    receipt = instance.ordinary_receipts()
    wave = hsl_live.Wave(
        now,
        now,
        (),
        (),
        (),
        hsl_live.runtime.observe_positions(bot).payload,
        (),
        1000,
        0,
        ordinary_receipts=receipt,
        ordinary=True,
        snapped_balance=1000,
        plan_symbols=frozenset({"A", "B"}),
    )
    instance.capture = lambda *args, **kwargs: replace(wave, ordinary_receipts=None)
    closes = [
        dict(
            symbol=symbol,
            position_side="long",
            side="sell",
            type="limit",
            reduce_only=True,
            qty=1,
            price=102,
            pb_order_type="close_grid_long",
        )
        for symbol in ("A", "B")
    ]
    return instance, wave, closes, now, events


@pytest.mark.asyncio
async def test_raw_balance_ticks_keep_unchanged_reduce_only_closes(monkeypatch):
    from types import SimpleNamespace

    instance, wave, closes, now, events = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    writes = []

    async def execute(cancels, creates):
        assert not cancels
        for order in creates:
            assert instance.admit(order, "create")
            writes.append(order["symbol"])

    bot.execute_order_plan_to_exchange = execute
    entry = dict(closes[0], side="buy", reduce_only=False)
    for balance in (998.0, 1002.0, 997.0):
        bot.get_raw_balance = lambda: balance
        plan = ([], [*closes, entry], SimpleNamespace(exchange="test", user=""), wave)
        assert (
            await instance._service_ordinary(plan, {"ordinary_execute": 0}, now=now)
            is None
        )
    assert writes == ["A", "B"] * 3
    assert instance._ordinary_deferral_count == 3


@pytest.mark.asyncio
async def test_ordinary_starvation_handoff_keeps_only_unchanged_scope(monkeypatch):
    from types import SimpleNamespace
    from live.event_bus import EventTypes, LiveEvent, format_console_event

    instance, wave, closes, now, events = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    writes = []

    async def execute(cancels, creates):
        assert not cancels
        assert creates == [closes[1]]
        assert instance.admit(creates[0], "create")
        bot.open_orders["B"] = [dict(id="new", symbol="B", qty=0.1)]
        assert not instance.admit(creates[0], "create")
        writes.extend(creates)

    bot.execute_order_plan_to_exchange = execute
    bot.positions["A"]["long"]["size"] = 1.5
    plan = ([], closes, SimpleNamespace(exchange="test", user=""), wave)
    for _ in range(2):
        reason = await instance._service_ordinary(
            plan, {"ordinary_execute": 0}, now=now
        )
        assert reason == "account_facts_changed"
        instance._defer_ordinary(reason, phase="after_protection")
    assert (
        await instance._service_ordinary(plan, {"ordinary_execute": 0}, now=now) is None
    )
    assert len(writes) == 1
    [(name, alarm)] = events
    assert name == EventTypes.ORDINARY_PLANNING_STARVED
    assert alarm["level"] == "warning"
    assert alarm["data"]["deferral_count"] == 3
    assert "ordinary planning starved" in format_console_event(LiveEvent(name, **alarm))


@pytest.mark.parametrize("receipt_source", ["fills", "candles"])
def test_replaced_hsl_receipts_use_the_new_decision(monkeypatch, receipt_source):
    from dataclasses import replace

    instance, wave, closes, now, _ = _ordinary_churn_fixture(
        monkeypatch, hsl_enabled=True
    )
    if receipt_source == "fills":
        instance.bot._hsl_fill_observation = object()
    else:
        instance.sources["A"] = object()
    assert instance._account_mismatch_reason(wave, now) is None

    scope = hsl_live.runtime.Scope("coin", "long", "A")
    decision = hsl_live.runtime.Decision(0.1, scope, "panic", "market", "", ())
    instance.capture = lambda *args, **kwargs: replace(wave, decisions=(decision,))
    assert instance._account_mismatch_reason(wave, now) == (
        "hsl_fill_receipt_replaced"
        if receipt_source == "fills"
        else "hsl_candle_receipt_replaced"
    )


def test_unavailable_hsl_allows_close_and_entry_cancellation_only(monkeypatch):
    from dataclasses import replace
    from live.reconciler import extract_order_reduce_only

    instance, wave, closes, now, _ = _ordinary_churn_fixture(
        monkeypatch, hsl_enabled=True
    )
    scope = hsl_live.runtime.Scope("coin", "long", "A")
    wave = replace(wave, unavailable=(hsl_live.runtime.Unavailable(scope, "missing"),))
    instance.capture = lambda *args, **kwargs: wave
    bot = instance.bot
    bot._canonical_open_order_reduce_only = extract_order_reduce_only
    bot.get_forced_PB_mode = lambda *_: "normal"
    close = closes[0]
    entry = dict(close, side="buy", reduce_only=False)
    instance.bind(wave, (entry,), (close,), ordinary=True)
    assert instance.admit(close, "create")
    assert instance.admit(entry, "cancel")
    assert not instance.admit(entry, "create")
    assert not instance.admit(close, "cancel")
    bot.get_forced_PB_mode = lambda *_: "manual"
    assert not instance.admit(close, "create")
    assert not instance.admit(entry, "cancel")


def test_fill_dependent_write_rechecks_even_without_global_requirement(monkeypatch):
    from dataclasses import replace

    instance, wave, closes, now, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    bot._entry_cooldown_horizon = lambda *_: 5
    bot._loss_gate_enabled = lambda: True
    bot.live_value = lambda _: "post_only"
    from passivbot import Passivbot

    bot._limit_orders_are_post_only = Passivbot._limit_orders_are_post_only.__get__(bot)
    bot._create_order_is_post_only = Passivbot._create_order_is_post_only.__get__(bot)
    bot._get_exchange_fee_fractions = lambda _: (0.001, 0.002)
    bot.price_steps = {"A": 0.1, "B": 0.1}
    tp = closes[0]
    losing = dict(closes[1], price=99.0)
    entry = dict(tp, side="buy", reduce_only=False)
    wave = replace(wave, fill_write_facts=instance._fill_write_facts())
    instance.bind(wave, (), (tp, losing, entry), ordinary=True)
    assert all(instance.admit(order, "create") for order in (tp, losing, entry))
    ledger = bot._ensure_freshness_ledger()
    bot._authoritative_pending_confirmations = {"fills": ledger.epoch + 1}
    assert instance.admit(tp, "create")
    assert not instance.admit(losing, "create")
    assert not instance.admit(entry, "create")
    ledger.begin_epoch()
    ledger.stamp("fills", ("new fill",), now_ms=now)
    assert instance.admit(tp, "create")
    assert not instance.admit(losing, "create")
    assert not instance.admit(entry, "create")


@pytest.mark.asyncio
async def test_partial_quotes_can_omit_flat_symbol_but_require_resting_order_scope(
    monkeypatch,
):
    from types import SimpleNamespace

    instance, _, _, _, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    bot.exchange = "test"
    # Consumption follows the fixture's 10s safety TTL, not this fetch TTL.
    bot._live_market_snapshot_fetch_max_age_ms = lambda: 5_000
    bot.market_snapshot_provider = SimpleNamespace(
        get_cached_snapshots=lambda *a, **k: None
    )
    calls = []

    async def get_quotes(symbols, *, refresh, record_surface):
        calls.append((symbols, refresh, record_surface))
        return instance.quotes

    bot._get_ordinary_market_snapshots = get_quotes
    symbols = ["A", "B", "FLAT"]
    quotes = await instance._acquire_ordinary_quotes(symbols, refresh=True)
    preparation = SimpleNamespace(
        strategy=SimpleNamespace(symbols=symbols), quotes=quotes
    )
    assert instance._ready_ordinary_quotes(preparation) == quotes
    assert calls == [(symbols, True, False)]
    bot.open_orders["FLAT"] = [dict(id="resting", symbol="FLAT")]
    assert instance._ready_ordinary_quotes(preparation) is None


@pytest.mark.asyncio
async def test_starved_late_calculation_reuses_strategy_for_unchanged_close(
    monkeypatch,
):
    from dataclasses import replace
    from types import SimpleNamespace

    instance, wave, closes, now, events = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    before = instance.account_facts()
    bot.active_symbols = ["A", "B"]
    bot._completed_candle_health_now_ms = lambda: now
    bot._staged_execution_ready_state = lambda **_: (True, {})

    async def prepare_universe():
        bot.positions["A"]["long"]["size"] = 1.5

    async def prepare_strategy(symbols):
        return SimpleNamespace(symbols=symbols)

    async def refresh_market(**kwargs):
        return True

    async def acquire_quotes(symbols, **kwargs):
        return instance.quotes

    bot.prepare_planning_universe = prepare_universe
    bot.refresh_market_state_if_needed = refresh_market
    bot._prepare_orchestrator_inputs = prepare_strategy
    bot._get_ordinary_market_snapshots = acquire_quotes
    bot._orchestrator_preparation_is_current = lambda _: True
    bot._get_last_position_change_anchors = dict
    bot._record_market_snapshot_surface = lambda *_: None
    instance._require_ordinary_quotes = lambda _: instance.quotes
    bot._current_planning_snapshot = SimpleNamespace(exchange="test", user="")

    async def consume(**kwargs):
        return None

    async def reconcile(strategy, quotes, receipts):
        assert strategy is preparation.strategy
        assert bot.positions["A"]["long"]["size"] == 1.5
        bot._hsl_planning_wave = replace(
            wave,
            positions=hsl_live.runtime.observe_positions(bot).payload,
            ordinary_receipts=receipts,
        )
        return [], closes

    bot.update_trailing_data = consume
    bot._reconcile_prepared_ordinary = reconcile
    for _ in range(2):
        instance._record_ordinary_deferral("account_facts_changed_during_preparation")
    preparation = await instance._acquire_ordinary_inputs()
    assert preparation.account == before
    result = await instance._plan_with_current_account(
        preparation, instance._ordinary_account_cohort()
    )
    assert result[:2] == ([], [closes[1]])
    assert result[3].close_only
    assert events[0][1]["reason_code"] == "account_facts_changed_during_preparation"


@pytest.mark.asyncio
async def test_gateio_multi_currency_balance_jitter_does_not_starve_ordinary_planning(
    monkeypatch,
):
    """Routine sub-tolerance multi-currency rounding jitter preserves ordinary plans."""
    from dataclasses import replace
    from types import SimpleNamespace
    from exchanges.gateio import GateIOBot

    instance, base_wave, closes, now, events = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    bot.balance_hysteresis_snap_fraction = 0.01

    gate = GateIOBot.__new__(GateIOBot)
    gate.exchange = "gateio"
    gate.quote = "USDT"
    gate.uid = "existing"
    gate.cca = SimpleNamespace(uid="existing")
    gate.ccp = None
    gate.log_once = lambda msg: None

    def gate_balance(available, initial_margin, order_margin, unrealised_pnl):
        return gate._get_balance(
            {
                "USDT": {"total": 0.0},
                "info": [
                    {
                        "user": 16770081,
                        "currency": "USDT",
                        "margin_mode_name": "multi_currency",
                        "cross_available": str(available),
                        "cross_initial_margin": str(initial_margin),
                        "cross_order_margin": str(order_margin),
                        "cross_unrealised_pnl": str(unrealised_pnl),
                    }
                ],
            }
        )

    initial_raw = gate_balance("724.95615", "12.5", "3.25", "1.5")
    snapped = initial_raw
    bot.get_raw_balance = lambda: initial_raw
    bot.get_hysteresis_snapped_balance = lambda: snapped
    bot._current_planning_snapshot = SimpleNamespace(exchange="gateio", user="test")
    entry = dict(closes[0], side="buy", reduce_only=False)
    cancel = dict(closes[1], id="resting-1", side="buy", reduce_only=False)

    writes = []

    async def execute(cancels, creates):
        for order in cancels:
            assert instance.admit(order, "cancel")
        for order in creates:
            assert instance.admit(order, "create")
        writes.append((len(cancels), len(creates)))

    bot.execute_order_plan_to_exchange = execute

    # Simulate repeated ~0.01%-0.05% mark-to-market rounding jitter across 4 cycles.
    jitter_payloads = [
        ("725.03", "12.5", "3.25", "1.5"),      # +0.010%
        ("724.75", "12.5", "3.25", "1.5"),      # -0.028%
        ("725.32", "12.5", "3.25", "1.5"),      # +0.049%
        ("724.62", "12.5", "3.25", "1.5"),      # -0.045%
    ]
    for payload in jitter_payloads:
        bot.get_raw_balance = lambda: initial_raw
        account = instance.account_facts()
        wave = replace(
            base_wave,
            balance=initial_raw,
            snapped_balance=snapped,
            ordinary_receipts=instance.ordinary_receipts(),
        )
        bot._hsl_planning_wave = wave
        instance.capture = lambda *args, _w=wave, **kwargs: replace(
            _w, ordinary_receipts=None
        )
        jittered = gate_balance(*payload)
        assert jittered != initial_raw
        assert abs(jittered - initial_raw) / initial_raw < 0.001
        bot.get_raw_balance = lambda _b=jittered: _b

        frozen = instance._freeze_ordinary_plan(account, [cancel], [*closes, entry])
        assert frozen is not None
        assert not frozen[3].close_only
        instance.bind(frozen[3], frozen[0], frozen[1], ordinary=True)
        assert (
            await instance._service_ordinary(frozen, {"ordinary_execute": 0}, now=now)
            is None
        )

    assert writes == [(1, 3)] * len(jitter_payloads)
    assert instance._ordinary_deferral_count == 0
    assert events == []

    # A material raw-balance shift (>= 0.1%) still invalidates even if snapped is unchanged.
    bot.get_raw_balance = lambda: initial_raw
    account = instance.account_facts()
    wave = replace(
        base_wave,
        balance=initial_raw,
        snapped_balance=snapped,
        ordinary_receipts=instance.ordinary_receipts(),
    )
    bot._hsl_planning_wave = wave
    material = initial_raw * 1.0015
    bot.get_raw_balance = lambda: material
    assert instance._account_facts_mismatch_reason(wave) == "raw_balance_changed"
    # Entry-only plan cannot degrade to close-only and defers as raw_balance_changed.
    defers = []
    bot._log_staged_execution_defer = lambda details, **_: defers.append(details)
    assert instance._freeze_ordinary_plan(account, [], [entry]) is None
    assert defers[-1]["defer_reason"] == "raw_balance_changed"


def test_ordinary_raw_balance_invalidation_boundaries(monkeypatch):
    """Snapped changes, threshold crossings, zero hysteresis, and protective waves stay strict."""
    from dataclasses import replace

    instance, wave, _, _, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    bot.balance_hysteresis_snap_fraction = 0.01

    # Sub-tolerance raw tick (< 0.1%) is accepted when snapped balance is unchanged.
    bot.get_raw_balance = lambda: 1000.5
    assert instance._account_facts_mismatch_reason(wave) is None

    # Snapped balance change invalidates immediately even for a tiny raw tick.
    bot.get_raw_balance = lambda: 1000.01
    bot.get_hysteresis_snapped_balance = lambda: 1010.0
    assert instance._account_facts_mismatch_reason(wave) == "account_facts_changed"
    bot.get_hysteresis_snapped_balance = lambda: 1000

    # Disabling hysteresis (snap fraction == 0) restores exact raw-balance matching.
    bot.balance_hysteresis_snap_fraction = 0.0
    bot.get_raw_balance = lambda: 1000.01
    assert instance._account_facts_mismatch_reason(wave) == "raw_balance_changed"

    # A smaller snap fraction caps the raw-balance tolerance.
    bot.balance_hysteresis_snap_fraction = 0.0004
    bot.get_raw_balance = lambda: 1000.3
    assert instance._account_facts_mismatch_reason(wave) is None
    bot.get_raw_balance = lambda: 1000.5
    assert instance._account_facts_mismatch_reason(wave) == "raw_balance_changed"
    bot.balance_hysteresis_snap_fraction = 0.01

    # Crossing balance_threshold invalidates even for a sub-tolerance tick.
    bot.balance_threshold = 999.9
    bot.get_raw_balance = lambda: 999.8
    assert instance._account_facts_mismatch_reason(wave) == "raw_balance_changed"
    bot.balance_threshold = 0.0

    # Non-finite or zero/sign-crossing balance always invalidates.
    for bad in (float("nan"), float("inf"), 0.0, -0.01):
        bot.get_raw_balance = lambda _b=bad: _b
        assert instance._account_facts_mismatch_reason(wave) == "raw_balance_changed"

    # Protective waves (ordinary=False, no ordinary_receipts) stay exact.
    protective = replace(wave, ordinary=False, ordinary_receipts=None, snapped_balance=None)
    bot.get_raw_balance = lambda: 1000.001
    assert instance._account_facts_mismatch_reason(protective) == "raw_balance_changed"


@pytest.mark.asyncio
async def test_sub_tolerance_raw_balance_decrease_rejects_loss_spending_close_but_admits_independent_ordinary_writes(
    monkeypatch,
):
    """A -0.09% raw-balance decrease rejects stale loss-spending closes while preserving independent writes."""
    from dataclasses import replace
    from types import SimpleNamespace
    import passivbot_rust as native
    from passivbot import Passivbot
    from live import executor, realized_close_admission as admission
    from rust_utils import verify_loaded_runtime_extension

    if getattr(native, "__is_stub__", False):
        pytest.skip("requires the real Rust close projector")
    verify_loaded_runtime_extension()

    assert native.calc_loss_gate_headroom_v9(1000.0, True, 0.001, 1.0005) > 0.0
    assert native.calc_loss_gate_headroom_v9(999.1, True, 0.001, 1.0005) == 0.0

    instance, base_wave, closes, now, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    bot._hsl_live = instance
    bot.balance_hysteresis_snap_fraction = 0.01
    bot._loss_gate_enabled = lambda: True
    from live.create_failure_guard import CreateFailureGuard
    bot._create_failure_guard = CreateFailureGuard()
    bot.get_exchange_time = lambda: now
    bot._pnls_manager = SimpleNamespace(get_events=lambda **_: [])
    bot._realized_loss_memory_diagnostics = {"now": now}
    bot._canonical_open_order_reduce_only = hsl_live.reconciler.extract_order_reduce_only
    bot._get_exchange_fee_fractions = lambda _: (0.0002, 0.0005)
    bot.price_steps = {"A": 0.1, "B": 0.1}
    bot.live_value = lambda key: {
        "time_in_force": "post_only",
        "order_match_tolerance_fraction": 0.01,
    }[key]
    bot._limit_orders_are_post_only = Passivbot._limit_orders_are_post_only.__get__(bot)
    bot._create_order_is_post_only = Passivbot._create_order_is_post_only.__get__(bot)
    bot.get_raw_balance = lambda: 1000.0
    bot.get_hysteresis_snapped_balance = lambda: 1000.0
    bot._current_planning_snapshot = SimpleNamespace(
        exchange="test",
        user="",
        symbols=("A", "B"),
        invalid_details=lambda *, now_ms: [],
    )
    bot.cca = SimpleNamespace()
    bot.open_orders = {}
    bot.did_create_order = lambda res: isinstance(res, dict) and bool(res.get("id"))
    bot.did_cancel_order = lambda res, _o: isinstance(res, dict) and bool(res.get("id"))
    bot._cancel_result_requires_full_authoritative_confirmation = lambda _r: False
    bot._is_market_execution_order = lambda _o: False
    bot._request_authoritative_confirmation = lambda _s: None

    tp_close = dict(closes[0], symbol="A", price=105.0, custom_id="tp-a")
    lossy_close = dict(closes[1], symbol="B", price=99.0, qty=0.5, custom_id="lossy-b")
    zero_loss_close = dict(
        closes[0], symbol="A", price=100.0, qty=0.2, custom_id="zero-a"
    )
    entry = dict(closes[0], symbol="A", side="buy", reduce_only=False, custom_id="entry-a")
    cancel = dict(closes[1], symbol="B", id="resting-1", side="buy", reduce_only=False)

    exchange = {
        "qty_step": 0.1,
        "price_step": 0.1,
        "min_qty": 0.1,
        "min_cost": 0.0,
        "c_mult": 1.0,
        "maker_fee_fraction": 0.0,
        "taker_fee_fraction": 0.0,
    }
    admission.bind(
        bot,
        {
            "global": {
                "loss_gate_enabled": True,
                "loss_gate_max_drawdown_fraction": 0.001,
                "realized_pnl_drawdown": 1.0005,
                "limit_orders_post_only": True,
                "auto_unstuck_allowed": True,
            },
            "balance_raw": 1000.0,
            "symbols": [
                {
                    "symbol": sym,
                    "symbol_idx": idx,
                    "exchange": exchange,
                    "order_book": {"bid": 99.0, "ask": 101.0},
                    "long": {"position": {"size": 2.0, "price": 100.0}},
                    "short": {"position": {"size": 0.0, "price": 0.0}},
                }
                for idx, sym in enumerate(("A", "B"))
            ],
        },
        [
            {
                "outcome": "admitted",
                "symbol_idx": 1,
                "pside": "long",
                "order_type": lossy_close["pb_order_type"],
                "final_qty": -lossy_close["qty"],
                "price": lossy_close["price"],
                "execution_type": "limit",
                "estimated_loss": 0.0004,
            },
            {
                "outcome": "admitted",
                "symbol_idx": 0,
                "pside": "long",
                "order_type": zero_loss_close["pb_order_type"],
                "final_qty": -zero_loss_close["qty"],
                "price": zero_loss_close["price"],
                "execution_type": "limit",
                "estimated_loss": 0.0,
            },
        ],
        bot._current_planning_snapshot,
    )

    wave = replace(
        base_wave,
        balance=1000.0,
        snapped_balance=1000.0,
        fill_write_facts=instance._fill_write_facts(),
        ordinary_receipts=instance.ordinary_receipts(),
    )
    bot._hsl_planning_wave = wave
    instance.capture = lambda *args, **kwargs: replace(wave, ordinary_receipts=None)
    account = instance.account_facts()
    instance.bind(
        wave, [cancel], [lossy_close, tp_close, zero_loss_close, entry], ordinary=True
    )

    # Exact bound raw balance admits both the loss-spending close and independent writes.
    assert instance.admit(lossy_close, "create")
    assert admission.permits(bot, lossy_close)
    assert instance.admit(entry, "create")
    assert instance.admit(tp_close, "create")
    assert instance.admit(zero_loss_close, "create")
    assert instance.admit(cancel, "cancel")

    # Sub-tolerance raw-balance decrease (1000 -> 999.1, -0.09%) drops native headroom to 0.
    bot.get_raw_balance = lambda: 999.1
    assert instance._account_facts_mismatch_reason(wave) is None

    # Both connector guards reject the stale loss-spending close.
    assert not instance.admit(lossy_close, "create")
    assert not admission.permits(bot, lossy_close)

    # Independent non-loss-spending ordinary writes remain admitted.
    assert instance.admit(entry, "create")
    assert admission.permits(bot, entry)
    assert instance.admit(tp_close, "create")
    assert admission.permits(bot, tp_close)
    assert instance.admit(zero_loss_close, "create")
    assert admission.permits(bot, zero_loss_close)
    assert instance.admit(cancel, "cancel")

    # Verify the full connector_write guard path blocks lossy_close and submits entry.
    sent = []

    @hsl_live.connector_write("create")
    async def submit_create(_bot, order):
        sent.append(order["custom_id"])
        return {"id": f"ex-{order['custom_id']}", "symbol": order["symbol"]}

    assert isinstance(
        await submit_create(bot, lossy_close), executor.DeferredOrderCreation
    )
    assert sent == []
    res = await submit_create(bot, entry)
    assert res["id"] == "ex-entry-a"
    assert sent == ["entry-a"]

    # A loss-spending-only plan defers cleanly as raw_balance_changed at freeze/service.
    defers = []
    bot._log_staged_execution_defer = lambda details, **_: defers.append(details)
    bot._hsl_planning_wave = replace(wave, ordinary_receipts=instance.ordinary_receipts())
    assert instance._freeze_ordinary_plan(account, [], [lossy_close]) is None
    assert defers[-1]["defer_reason"] == "raw_balance_changed"
    assert (
        await instance._service_ordinary(
            ([], [lossy_close], bot._current_planning_snapshot, wave),
            {"ordinary_execute": 0},
            now=now,
        )
        == "raw_balance_changed"
    )


@pytest.mark.asyncio
async def test_sub_tolerance_raw_balance_decrease_rejects_standalone_unstuck_with_loss_gate_disabled(
    monkeypatch,
):
    """Standalone unstuck (loss gate disabled) requires exact raw balance on a -0.09% tick."""
    from dataclasses import replace
    from types import SimpleNamespace
    from passivbot import Passivbot
    from live import executor, realized_close_admission as admission

    instance, base_wave, closes, now, _ = _ordinary_churn_fixture(monkeypatch)
    bot = instance.bot
    bot._hsl_live = instance
    bot.balance_hysteresis_snap_fraction = 0.01
    bot._loss_gate_enabled = lambda: False
    bot._create_failure_guard = SimpleNamespace()
    bot._pnls_manager = SimpleNamespace(get_events=lambda **_: [])
    bot._realized_loss_memory_diagnostics = {"now": now}
    bot._canonical_open_order_reduce_only = hsl_live.reconciler.extract_order_reduce_only
    bot.live_value = lambda key: {
        "time_in_force": "post_only",
        "order_match_tolerance_fraction": 0.01,
    }[key]
    bot._limit_orders_are_post_only = Passivbot._limit_orders_are_post_only.__get__(bot)
    bot._create_order_is_post_only = Passivbot._create_order_is_post_only.__get__(bot)
    bot.get_raw_balance = lambda: 1000.0
    bot.get_hysteresis_snapped_balance = lambda: 1000.0
    bot._current_planning_snapshot = SimpleNamespace(
        exchange="test",
        user="",
        symbols=("A", "B"),
        invalid_details=lambda *, now_ms: [],
    )
    bot.cca = SimpleNamespace()
    bot.open_orders = {}
    bot.did_create_order = lambda res: isinstance(res, dict) and bool(res.get("id"))
    bot._cancel_result_requires_full_authoritative_confirmation = lambda _r: False
    bot._is_market_execution_order = lambda _o: False
    bot._request_authoritative_confirmation = lambda _s: None

    unstuck_close = dict(
        closes[0],
        symbol="A",
        price=99.0,
        qty=0.5,
        pb_order_type="close_unstuck_long",
        custom_id="unstuck-a",
    )
    ordinary_close = dict(closes[1], symbol="B", price=105.0, custom_id="tp-b")
    entry = dict(closes[1], symbol="B", side="buy", reduce_only=False, custom_id="entry-b")
    cancel = dict(closes[1], symbol="B", id="resting-2", side="buy", reduce_only=False)

    exchange = {
        "qty_step": 0.1,
        "price_step": 0.1,
        "min_qty": 0.1,
        "min_cost": 0.0,
        "c_mult": 1.0,
        "maker_fee_fraction": 0.0,
        "taker_fee_fraction": 0.0,
    }

    def bind_unstuck(balance_raw):
        admission.bind(
            bot,
            {
                "global": {
                    "loss_gate_enabled": False,
                    "loss_gate_max_drawdown_fraction": None,
                    "realized_pnl_drawdown": 0.0,
                    "limit_orders_post_only": True,
                    "auto_unstuck_allowed": True,
                },
                "balance_raw": balance_raw,
                "symbols": [
                    {
                        "symbol": "A",
                        "symbol_idx": 0,
                        "exchange": exchange,
                        "order_book": {"bid": 99.0, "ask": 101.0},
                        "long": {"position": {"size": 2.0, "price": 100.0}},
                        "short": {"position": {"size": 0.0, "price": 0.0}},
                    }
                ],
            },
            [
                {
                    "outcome": "admitted",
                    "symbol_idx": 0,
                    "pside": "long",
                    "order_type": "close_unstuck_long",
                    "final_qty": -unstuck_close["qty"],
                    "price": unstuck_close["price"],
                    "execution_type": "limit",
                    "estimated_loss": 0.5,
                }
            ],
            bot._current_planning_snapshot,
        )

    bind_unstuck(1000.0)
    wave = replace(
        base_wave,
        balance=1000.0,
        snapped_balance=1000.0,
        fill_write_facts=instance._fill_write_facts(),
        ordinary_receipts=instance.ordinary_receipts(),
    )
    bot._hsl_planning_wave = wave
    instance.capture = lambda *args, **kwargs: replace(wave, ordinary_receipts=None)
    account = instance.account_facts()
    instance.bind(wave, [cancel], [unstuck_close, ordinary_close, entry], ordinary=True)

    assert instance.admit(unstuck_close, "create")
    assert admission.permits(bot, unstuck_close)

    # Sub-tolerance decrease (1000 -> 999.1, -0.09%) rejects stale unstuck on both guards.
    bot.get_raw_balance = lambda: 999.1
    assert instance._account_facts_mismatch_reason(wave) is None
    assert not instance.admit(unstuck_close, "create")
    assert not admission.permits(bot, unstuck_close)

    # Independent ordinary writes on the same wave remain admitted.
    assert instance.admit(ordinary_close, "create")
    assert admission.permits(bot, ordinary_close)
    assert instance.admit(entry, "create")
    assert admission.permits(bot, entry)
    assert instance.admit(cancel, "cancel")

    sent = []

    @hsl_live.connector_write("create")
    async def submit_create(_bot, order):
        sent.append(order["custom_id"])
        return {"id": f"ex-{order['custom_id']}", "symbol": order["symbol"]}

    assert isinstance(
        await submit_create(bot, unstuck_close), executor.DeferredOrderCreation
    )
    assert sent == []
    res = await submit_create(bot, ordinary_close)
    assert res["id"] == "ex-tp-b"
    assert sent == ["tp-b"]

    # Standalone unstuck-only plan defers cleanly as raw_balance_changed.
    defers = []
    bot._log_staged_execution_defer = lambda details, **_: defers.append(details)
    bot._hsl_planning_wave = replace(wave, ordinary_receipts=instance.ordinary_receipts())
    assert instance._freeze_ordinary_plan(account, [], [unstuck_close]) is None
    assert defers[-1]["defer_reason"] == "raw_balance_changed"
    assert (
        await instance._service_ordinary(
            ([], [unstuck_close], bot._current_planning_snapshot, wave),
            {"ordinary_execute": 0},
            now=now,
        )
        == "raw_balance_changed"
    )

    # A fresh Rust plan bound at 999.1 restores admission.
    bind_unstuck(999.1)
    fresh_wave = replace(
        wave,
        balance=999.1,
        ordinary_receipts=instance.ordinary_receipts(),
    )
    instance.bind(fresh_wave, [], [unstuck_close], ordinary=True)
    assert instance.admit(unstuck_close, "create")
    assert admission.permits(bot, unstuck_close)
    res = await submit_create(bot, unstuck_close)
    assert res["id"] == "ex-unstuck-a"
    assert sent == ["tp-b", "unstuck-a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "drift_stage", ["before_freeze", "before_service", "during_execute"]
)
@pytest.mark.parametrize(
    "exact_kind",
    [
        "unstuck_loss_gate_off",
        "loss_spending_loss_gate_on",
        "twel_long_loss_gate_off",
        "twel_short_loss_gate_off",
    ],
)
async def test_mixed_plan_filters_stale_exact_raw_balance_creates_before_batch_capacity(
    monkeypatch, drift_stage, exact_kind
):
    """A stale unstuck, TWEL auto-reduce, or loss-spending create must not steal batch_capacity from independent entries."""
    from dataclasses import replace
    from types import SimpleNamespace
    from passivbot import Passivbot
    from live import executor, realized_close_admission as admission
    from live.create_failure_guard import CreateFailureGuard
    from test_hsl_ordinary_scope_waves import ScopeWaveBot

    instance, base_wave, closes, now, _ = _ordinary_churn_fixture(monkeypatch)
    loss_gate_enabled = exact_kind == "loss_spending_loss_gate_on"
    bot = ScopeWaveBot()
    vars(bot).update(vars(instance.bot))
    bot._hsl_live = instance
    instance.bot = bot
    bot.balance_hysteresis_snap_fraction = 0.01
    bot.balance_threshold = 0.0
    bot.tif = "post_only"
    bot.live_value = lambda key: {
        "execution_delay_seconds": 0.1,
        "max_n_creations_per_batch": 1,
        "max_n_cancellations_per_batch": 1,
        "time_in_force": "post_only",
        "order_match_tolerance_fraction": 0.01,
    }[key]
    bot._loss_gate_enabled = lambda: loss_gate_enabled
    bot._create_failure_guard = CreateFailureGuard()
    bot._pnls_manager = SimpleNamespace(get_events=lambda **_: [])
    bot._realized_loss_memory_diagnostics = {"now": now}
    bot._canonical_open_order_reduce_only = hsl_live.reconciler.extract_order_reduce_only
    bot._health_orders_placed = bot._health_orders_cancelled = 0
    bot._resolve_pb_order_type = lambda order: order["pb_order_type"]
    bot._emit_execution_connector_call_started_event = lambda **_: None
    bot._monitor_record_event = lambda *_, **__: None
    bot._monitor_order_payload = lambda *_, **__: {}
    bot.log_order_action = bot._log_order_action_summary = lambda *_, **__: None
    bot._log_market_execution_notice = lambda *_, **__: None
    bot.add_to_recent_order_executions = bot.add_to_recent_order_cancellations = (
        lambda _: None
    )
    bot.add_new_order = lambda order, **_: bot.created.append(order["custom_id"])
    bot.remove_order = lambda order, **_: bot.cancelled.append(order["id"])
    bot.emitted_order_custom_ids = {}
    bot.get_exchange_time = lambda: now
    bot._request_authoritative_confirmation = lambda _s: None
    bot._cancel_result_requires_full_authoritative_confirmation = lambda _r: False
    bot._is_market_execution_order = lambda _o: False
    bot.did_create_order = lambda res: isinstance(res, dict) and bool(res.get("id"))
    bot.open_orders = {}
    is_twel = exact_kind in {"twel_long_loss_gate_off", "twel_short_loss_gate_off"}
    planned_raw_balance = 999.1 if is_twel else 1000.0
    drifted_raw_balance = 1000.0 if is_twel else 999.1
    close_pside = "short" if exact_kind == "twel_short_loss_gate_off" else "long"
    close_side = "buy" if close_pside == "short" else "sell"
    bot.positions = {
        "A": {
            "long": {
                "size": 2.0 if close_pside == "long" else 0.0,
                "price": 100.0 if close_pside == "long" else 0.0,
            },
            "short": {
                "size": -2.0 if close_pside == "short" else 0.0,
                "price": 100.0 if close_pside == "short" else 0.0,
            },
        },
        "B": {"long": {"size": 0.0, "price": 0.0}, "short": {"size": 0.0, "price": 0.0}},
    }
    bot.get_raw_balance = lambda: planned_raw_balance
    bot.get_hysteresis_snapped_balance = lambda: 1000.0
    bot._current_planning_snapshot = SimpleNamespace(
        exchange="test",
        user="",
        symbols=("A", "B"),
        account_invalidation_generation=0,
        invalid_details=lambda *, now_ms: [],
    )

    async def fail_write(failures):
        assert not failures

    bot._handle_order_write_failures = fail_write
    bot.restart_bot_on_too_many_errors = lambda: pytest.fail("unexpected write failure")
    monkeypatch.setattr(Passivbot, "_emit_execution_order_event", lambda *_, **__: None)
    monkeypatch.setattr(Passivbot, "_record_emitted_order_custom_id", lambda *_, **__: None)
    monkeypatch.setattr(
        Passivbot, "_record_order_churn_allowance_attempts", lambda *_, **__: None
    )

    exact_order_type = {
        "unstuck_loss_gate_off": "close_unstuck_long",
        "loss_spending_loss_gate_on": "close_grid_long",
        "twel_long_loss_gate_off": "close_auto_reduce_twel_long",
        "twel_short_loss_gate_off": "close_auto_reduce_twel_short",
    }[exact_kind]
    stale_close = dict(
        closes[0],
        symbol="A",
        side=close_side,
        position_side=close_pside,
        price=99.0 if close_pside == "long" else 101.0,
        qty=0.5,
        reduce_only=True,
        pb_order_type=exact_order_type,
        id="exact-a",
        custom_id="exact-a",
        type="limit",
    )
    independent_entry = dict(
        closes[1],
        symbol="B",
        side="buy",
        position_side="long",
        price=99.0,
        qty=0.5,
        reduce_only=False,
        pb_order_type="entry_initial_normal_long",
        id="entry-b",
        custom_id="entry-b",
        type="limit",
    )

    exchange = {
        "qty_step": 0.1,
        "price_step": 0.1,
        "min_qty": 0.1,
        "min_cost": 0.0,
        "c_mult": 1.0,
        "maker_fee_fraction": 0.0,
        "taker_fee_fraction": 0.0,
    }
    admission.bind(
        bot,
        {
            "global": {
                "loss_gate_enabled": loss_gate_enabled,
                "loss_gate_max_drawdown_fraction": 0.05 if loss_gate_enabled else None,
                "realized_pnl_drawdown": 0.0,
                "limit_orders_post_only": True,
                "auto_unstuck_allowed": not loss_gate_enabled,
            },
            "balance_raw": planned_raw_balance,
            "symbols": [
                {
                    "symbol": "A",
                    "symbol_idx": 0,
                    "exchange": exchange,
                    "order_book": {"bid": 99.0, "ask": 101.0},
                    "long": {"position": bot.positions["A"]["long"]},
                    "short": {"position": bot.positions["A"]["short"]},
                }
            ],
        },
        [
            {
                "outcome": "admitted",
                "symbol_idx": 0,
                "pside": close_pside,
                "order_type": exact_order_type,
                "final_qty": -stale_close["qty"] if close_pside == "long" else stale_close["qty"],
                "price": stale_close["price"],
                "execution_type": "limit",
                "estimated_loss": 0.5,
            }
        ],
        bot._current_planning_snapshot,
    )

    wave = replace(
        base_wave,
        positions=hsl_live.runtime.observe_positions(bot).payload,
        open_orders=hsl_live.runtime.observe_open_orders(bot),
        balance=planned_raw_balance,
        snapped_balance=1000.0,
        fill_write_facts=instance._fill_write_facts(),
        ordinary_receipts=instance.ordinary_receipts(),
    )
    bot._hsl_planning_wave = wave
    instance.capture = lambda *args, **kwargs: replace(wave, ordinary_receipts=None)
    account = instance.account_facts()
    creates = [stale_close, independent_entry]
    instance.bind(wave, [], creates, ordinary=True)

    sent = []

    async def fetch(url, method):
        cid, symbol = url.split("|", 1)
        sent.append(cid)
        return {"id": f"ex-{cid}", "symbol": symbol, "filled": 0, "status": "open"}

    async def create_order(*, symbol, params, **_):
        return await bot.cca.fetch(f"{params['clientOrderId']}|{symbol}", method="POST")

    bot.cca = SimpleNamespace(fetch=fetch, create_order=create_order)

    if drift_stage == "during_execute":
        async def drift_during_market_filter(_bot, orders, *, planning_snapshot=None):
            bot.get_raw_balance = lambda: drifted_raw_balance
            return list(orders)

        monkeypatch.setattr(
            Passivbot,
            "_filter_fresh_market_snapshot_creations",
            drift_during_market_filter,
        )
    else:
        async def passthrough_market_filter(_bot, orders, *, planning_snapshot=None):
            return list(orders)

        monkeypatch.setattr(
            Passivbot,
            "_filter_fresh_market_snapshot_creations",
            passthrough_market_filter,
        )

    if drift_stage == "before_freeze":
        bot.get_raw_balance = lambda: drifted_raw_balance

    frozen = instance._freeze_ordinary_plan(account, [], creates)
    assert frozen is not None
    if drift_stage == "before_freeze":
        assert [order["custom_id"] for order in frozen[1]] == ["entry-b"]
        assert ("A", close_pside) in frozen[3].omitted_close_scopes
    else:
        assert [order["custom_id"] for order in frozen[1]] == ["exact-a", "entry-b"]

    if drift_stage == "before_service":
        bot.get_raw_balance = lambda: drifted_raw_balance

    result = await instance._service_ordinary(frozen, {"ordinary_execute": 0}, now=now)
    assert result is None
    assert sent == ["entry-b"]
    assert bot.created == ["entry-b"]
    assert bot.execution_scheduled is True
    assert bot._held_close_deferrals[("A", close_pside)][1] == "raw_balance_changed"
