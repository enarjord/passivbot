"""Offline release checks for order-class-specific planning degradation."""

import argparse
from copy import deepcopy
import json
from types import SimpleNamespace

import hjson
import pytest

from config.hsl import generated_template
from hsl_fixture import load_fake_hsl_config, mutable_runtime_fixture
from live import hsl_live
from test_run_fake_live import REPO_ROOT, _cleanup_fake_user_state
import tools.run_fake_live as runner


async def _submit_close_with_flat_quote_missing(bot, monkeypatch, symbol, flat):
    provider = bot.market_snapshot_provider
    provider._cache.clear()
    fetch = provider._fetch_validated

    async def missing_flat(*args, **kwargs):
        tickers = await fetch(*args, **kwargs)
        return {name: ticker for name, ticker in tickers.items() if name != flat}

    monkeypatch.setattr(provider, "_fetch_validated", missing_flat)
    assert hsl_live.runtime.enabled(bot)
    owner = hsl_live.owner(bot)
    prepared = await owner._acquire_ordinary_inputs()
    assert symbol in bot.effective_min_cost and flat not in bot.effective_min_cost
    assert flat in prepared.strategy.symbols
    assert set(prepared.quotes) == {symbol}
    assert owner._prepared_ordinary_quotes_current(prepared)
    plan = await owner._plan_with_current_account(prepared, owner._ordinary_account_cohort())
    cancels, creates, snapshot, wave = plan
    assert snapshot.symbols == (symbol,)
    closes = [order for order in creates if order["reduce_only"]]
    assert closes and all(order["symbol"] == symbol and order["price"] > 100 for order in closes)
    owner.bind(wave, cancels, creates, ordinary=True)
    bot._authoritative_pending_confirmations["fills"] = bot._ensure_freshness_ledger().epoch + 1
    assert all(owner.admit(order, "create") for order in closes)
    bot._current_planning_snapshot = snapshot
    offset = len(bot.cca.export_request_log())
    await bot.execute_order_plan_to_exchange(cancels, creates)
    submitted = [
        row for row in bot.cca.export_request_log()[offset:] if row["method"] == "create_order"
    ]
    assert submitted and all(
        row["symbol"] == symbol and row["reduce_only"] and row["price"] > 100 for row in submitted
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["fill_gap", "hsl", "manual_hsl", "flat_quote"])
async def test_degraded_ordinary_planner_preserves_profitable_close(tmp_path, monkeypatch, damage):
    import passivbot_rust as native

    symbol = "BTC/USDT:USDT"
    user = f"fake_degraded_{tmp_path.name}"
    cfg = generated_template(mutable_runtime_fixture(load_fake_hsl_config()))
    for side in ("long", "short"):
        cfg["bot"][side]["risk"]["hsl"]["enabled"] = False
    cfg["bot"]["long"]["entry_cooldown"]["base_duration_minutes"] = 5.0
    gate = cfg["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"]
    gate.update(enabled=True, max_realized_drawdown_fraction=0.1)
    flat = "ETH/USDT:USDT"
    cfg["live"]["execution"]["time_in_force"] = "post_only"
    if damage == "flat_quote":
        cfg["bot"]["long"]["universe"]["approved_coins"] = ["BTC", "ETH"]
        cfg["bot"]["long"]["risk"]["hsl"].update(enabled=True, drawdown_threshold_fraction=0.5)
    if damage == "manual_hsl":
        cfg["live"]["modes"]["long"] = "manual"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}))
    scenario = hjson.loads((REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text())
    if damage == "flat_quote":
        for markets in (scenario["symbols"], scenario["replay"]["symbols"]):
            markets[flat] = deepcopy(markets[symbol])
    scenario.pop("assertions")
    scenario["run_initial_cycle"] = True
    scenario_path = tmp_path / "scenario.hjson"
    scenario_path.write_text(hjson.dumps(scenario))
    completed = []

    async def exercise(bot):
        await bot.refresh_protective_authoritative_state(require_balance=True)
        if damage == "fill_gap":
            monkeypatch.setattr(bot, "_fill_history_coverage_status",
                                lambda **_: {"ready": False, "reason": "uncovered"})
        elif damage == "flat_quote":
            await _submit_close_with_flat_quote_missing(bot, monkeypatch, symbol, flat)
            completed.append(True)
            return {}
        else:
            monkeypatch.setattr(hsl_live.Wave, "permission", lambda *_: ("unavailable", None))
        native_inputs = []
        compute = native.compute_ideal_orders_json

        def capture(payload):
            native_inputs.append(json.loads(payload))
            return compute(payload)

        monkeypatch.setattr(native, "compute_ideal_orders_json", capture)
        _, creates = await bot.calc_orders_to_cancel_and_create()
        inputs = native_inputs[-1]
        mode = next(row["long"]["mode"] for row in inputs["symbols"] if row["symbol"] == symbol)
        if damage == "manual_hsl":
            assert mode == "manual" and not creates
        else:
            assert mode == "tp_only"
            closes = [order for order in creates if order["symbol"] == symbol]
            assert closes and all(order["reduce_only"] and order["price"] > 100 for order in closes)
            entry = {"position_side": "long", "reduce_only": False}
            cancels, _ = bot._apply_mode_filters(symbol, [entry], [])
            # Unproven cooldown history pauses new entries but keeps resting
            # ones; unavailable HSL permission actively cancels them.
            assert cancels == ([] if damage == "fill_gap" else [entry])
            if damage == "hsl":
                owner = hsl_live.owner(bot)
                entry.update(symbol=symbol, side="buy")
                owner.bind(bot._hsl_planning_wave, [entry], closes, ordinary=True)
                assert all(owner.admit(order, "create") for order in closes)
                assert owner.admit(entry, "cancel")
                assert not owner.admit(entry, "create")
            if damage == "fill_gap":
                assert inputs["global"]["auto_unstuck_allowed"] is False
                assert inputs["global"]["loss_gate_max_drawdown_fraction"] == 0.0
                # Turn the same grid close into a fee-adjusted loss.
                monkeypatch.setattr(bot, "_get_exchange_fee_fractions", lambda _: (0.25, 0.25))
                _, losing_creates = await bot.calc_orders_to_cancel_and_create()
                assert not any(order["reduce_only"] for order in losing_creates)
        completed.append(True)
        return {}

    monkeypatch.setattr(runner, "_run_fake_cycle", exercise)
    try:
        args = argparse.Namespace(config=str(config_path), scenario=str(scenario_path), user=user,
                                  max_steps=1, output_dir=str(tmp_path), log_level=1,
                                  snapshot_each_step=False)
        assert await runner._async_main(args) == 0
        assert completed
    finally:
        _cleanup_fake_user_state(user)

@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True])
async def test_partial_ordinary_quotes_keep_all_managed_symbols(managed):
    from live.market_snapshot import MarketSnapshot, MarketSnapshotUnavailable
    from passivbot import Passivbot
    from utils import utc_ms

    bot = Passivbot.__new__(Passivbot)
    held, flat = "BTC/USDT:USDT", "ETH/USDT:USDT"
    bot.positions = {held: {"long": {"size": 1.0}, "short": {"size": 0.0}}}
    bot.open_orders = {flat: [{"id": "resting"}]} if managed else {}
    row = MarketSnapshot(held, 100, 100, 100, utc_ms(), "fixture")

    async def read(group, **_):
        if flat in group:
            raise MarketSnapshotUnavailable("market unavailable")
        return {held: row}

    bot._get_orchestrator_market_snapshots = read
    if managed:
        with pytest.raises(MarketSnapshotUnavailable):
            await bot._get_ordinary_market_snapshots([held, flat])
    else:
        assert await bot._get_ordinary_market_snapshots([held, flat]) == {held: row}
        assert not bot._market_snapshot_signature_invalid([held])


@pytest.mark.asyncio
async def test_missing_quote_console_warnings_on_change_and_after_one_minute(monkeypatch):
    from live.event_bus import ListEventSink, LiveEventPipeline
    from live.market_snapshot import MarketSnapshot
    from passivbot import Passivbot
    from utils import utc_ms

    bot = Passivbot.__new__(Passivbot)
    held, flat, other = "BTC", "ETH", "SOL"
    symbols = [held, flat, other]
    missing = {flat}
    bot.positions = {held: {"long": {"size": 1.0}}}
    bot.open_orders = {}
    bot.get_symbols_approved_or_has_pos = lambda: symbols
    bot._calc_effective_min_cost_at_price = lambda symbol, price: price
    now = 100.0
    monkeypatch.setattr("passivbot.time", SimpleNamespace(monotonic=lambda: now))
    console = ListEventSink()
    bot._live_event_pipeline = LiveEventPipeline(console_sink=console, start=False)

    async def read_prices(group, **kwargs):
        return {symbol: 100.0 for symbol in group if symbol not in missing}

    async def read_quotes(group, **kwargs):
        return {
            symbol: MarketSnapshot(symbol, price, price, price, utc_ms(), "fixture")
            for symbol, price in (await read_prices(group)).items()
        }

    bot._get_live_last_prices = read_prices
    bot._get_orchestrator_market_snapshots = read_quotes

    async def check(expected_symbols=None):
        await bot.update_effective_min_cost()
        await bot._get_ordinary_market_snapshots(symbols, record_surface=False)
        if expected_symbols is None:
            assert console.events == []
        else:
            assert [event.reason_code for event in console.events] == [
                "effective_min_cost_quote_unavailable", "flat_symbol_quote_unavailable",
            ]
            for event in console.events:
                assert (event.event_type, event.level) == ("risk.input.status", "warning")
                assert event.data["symbols"] == expected_symbols
                assert event.data["symbol_count"] == len(expected_symbols)
        console.events.clear()

    await check([flat])
    now += 59
    await bot.update_effective_min_cost(held)
    await check()
    now += 1
    await check([flat])
    missing.add(other)
    await check([flat, other])
    missing.remove(flat)
    await check([other])
    missing.clear()
    await check()
    missing.add(other)
    await check([other])


def test_cooldown_coverage_uses_each_symbol_side_horizon(monkeypatch):
    from passivbot import Passivbot

    bot = Passivbot.__new__(Passivbot)
    now = 60 * 60_000
    ledger = bot._ensure_freshness_ledger()
    ledger.begin_epoch()
    ledger.stamp("fills", now_ms=now)
    horizons = {("A", "long"): 10.0, ("B", "long"): 2.0}
    monkeypatch.setattr(Passivbot, "_entry_cooldown_horizon",
                        lambda _, side, symbol: horizons.get((symbol, side), 0.0))
    bot._fill_history_coverage_status = lambda *, start_ms, end_ms: {
        "ready": start_ms >= now - 5 * 60_000, "reason": "window"
    }
    modes = {side: dict.fromkeys(("A", "B"), "normal") for side in ("long", "short")}
    bot._restrict_uncovered_entry_cooldowns(["A", "B"], modes, now)
    assert modes == {
        "long": {"A": "tp_only", "B": "normal"},
        "short": {"A": "normal", "B": "normal"},
    }


@pytest.mark.parametrize("reason, expected", [
    ("not active", "tp_only"), ("ineligible on hyperliquid", "tp_only"),
    ("unknown eligibility", "tp_only"), ("wrong quote", "manual"),
    ("not swap", "manual"), ("not linear", "manual"),
])
def test_held_ineligible_market_mode(reason, expected):
    from passivbot import Passivbot

    bot = Passivbot.__new__(Passivbot)
    symbol = "BTC/USDT:USDT"
    bot.config_get = lambda *_: None
    bot.markets_dict = {symbol: {"active": True}}
    bot.positions = {symbol: {"long": {"size": 1.0}}}
    bot.ineligible_symbols = {symbol: reason}
    assert bot._orchestrator_mode_override("long", symbol) == expected


@pytest.mark.asyncio
async def test_held_position_close_executes_during_rest_ticker_outage_via_degraded_candle_fallback(
    tmp_path, monkeypatch
):
    import numpy as np
    from ccxt.base.errors import RequestTimeout
    from candlestick_manager import CANDLE_DTYPE
    from live import market_data
    from live.event_bus import EventTypes, ReasonCodes

    symbol = "BTC/USDT:USDT"
    flat = "ETH/USDT:USDT"
    user = f"fake_rest_ticker_outage_{tmp_path.name}"
    cfg = generated_template(mutable_runtime_fixture(load_fake_hsl_config()))
    for side in ("long", "short"):
        cfg["bot"][side]["risk"]["hsl"]["enabled"] = False
    cfg["bot"]["long"]["universe"]["approved_coins"] = ["BTC", "ETH"]
    cfg["bot"]["short"]["enabled"] = True
    cfg["bot"]["short"]["universe"]["approved_coins"] = ["BTC", "ETH"]
    cfg["bot"]["short"]["risk"]["max_positions"] = 1
    cfg["bot"]["short"]["risk"]["total_wallet_exposure_limit_ratio"] = 1.0
    cfg["live"]["execution"]["time_in_force"] = "post_only"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}))
    scenario = hjson.loads((REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text())
    for markets in (scenario["symbols"], scenario["replay"]["symbols"]):
        markets[flat] = deepcopy(markets[symbol])
    scenario.pop("assertions")
    scenario["run_initial_cycle"] = True
    scenario_path = tmp_path / "scenario.hjson"
    scenario_path.write_text(hjson.dumps(scenario))
    completed = []

    async def exercise(bot):
        import passivbot as pb
        from live import market_snapshot

        await bot.refresh_protective_authoritative_state(require_balance=True)
        now_ms = int(pb.utc_ms())
        last_final = (now_ms // 60_000) * 60_000 - 60_000
        # Seed a recent authoritative completed 1m candle for both symbols.
        fresh_row = np.array(
            [(last_final, 99.5, 100.5, 99.0, 100.0, 25.0)], dtype=CANDLE_DTYPE
        )
        bot.cm._cache[symbol] = fresh_row.copy()
        bot.cm._cache[flat] = fresh_row.copy()

        # Simulate a complete REST ticker outage (both bulk and per-symbol fail).
        provider = bot.market_snapshot_provider
        provider._cache.clear()

        async def fail_rest(*_args, **_kwargs):
            raise RequestTimeout("synthetic rest ticker outage")

        monkeypatch.setattr(provider, "_fetch_tickers", fail_rest)
        monkeypatch.setattr(provider, "_fetch_tickers_for_symbols", fail_rest)
        monkeypatch.setattr(provider, "_fetch_fallback_tickers_for_symbols", fail_rest)
        monkeypatch.setattr(provider, "_fetch_market_tickers_for_symbols", None)
        monkeypatch.setattr(pb, "utc_ms", lambda: now_ms)
        monkeypatch.setattr(market_snapshot, "utc_ms", lambda: now_ms)

        emitted_events = []
        original_emit = bot._emit_live_event

        def capture_emit(event_type, **kwargs):
            emitted_events.append((event_type, kwargs))
            return original_emit(event_type, **kwargs)

        monkeypatch.setattr(bot, "_emit_live_event", capture_emit)

        owner = hsl_live.owner(bot)
        prepared = await owner._acquire_ordinary_inputs()
        assert set(prepared.quotes) == {symbol}
        assert prepared.quotes[symbol].source == market_data.DEGRADED_QUOTE_SOURCE_RECENT_1M
        assert owner._prepared_ordinary_quotes_current(prepared)

        cancels, creates, snapshot, wave = await owner._plan_with_current_account(
            prepared, owner._ordinary_account_cohort()
        )
        assert snapshot.symbols == (symbol,)
        closes = [order for order in creates if order["reduce_only"]]
        assert closes and all(order["symbol"] == symbol and order["price"] > 100 for order in closes)
        owner.bind(wave, cancels, creates, ordinary=True)
        bot._current_planning_snapshot = snapshot
        offset = len(bot.cca.export_request_log())
        await bot.execute_order_plan_to_exchange(cancels, creates)
        submitted = [
            row
            for row in bot.cca.export_request_log()[offset:]
            if row["method"] == "create_order"
        ]
        assert submitted and all(
            row["symbol"] == symbol and row["reduce_only"] and row["price"] > 100
            for row in submitted
        )
        degraded_events = [
            kwargs
            for event_type, kwargs in emitted_events
            if event_type == EventTypes.RISK_INPUT_STATUS
            and kwargs.get("reason_code") == ReasonCodes.MARKET_QUOTE_DEGRADED_FALLBACK
            and kwargs.get("symbol") == symbol
        ]
        assert degraded_events
        assert degraded_events[0]["data"]["source"] == market_data.DEGRADED_QUOTE_SOURCE_RECENT_1M

        # Verify default mode (None -> Rust Normal) on BOTH a flat symbol with a resting order
        # AND the flat short side of the held hedge symbol clamps to graceful_stop during planning
        # so Rust NEVER emits an initial entry from a degraded candle quote.
        await bot.refresh_protective_authoritative_state(require_balance=True)
        bot.open_orders[flat] = [
            {
                "id": "resting-flat-entry",
                "symbol": flat,
                "side": "buy",
                "position_side": "long",
                "qty": 1.0,
                "price": 90.0,
                "reduce_only": False,
                "type": "limit",
                "custom_id": "0x0001flat",
            }
        ]
        bot.PB_modes["long"].pop(flat, None)
        bot.PB_modes["short"].pop(symbol, None)
        bot.PB_modes["short"].pop(flat, None)
        prepared_with_resting = await owner._acquire_ordinary_inputs()
        assert prepared_with_resting is not None
        assert set(prepared_with_resting.quotes) == {symbol, flat}
        assert prepared_with_resting.quotes[flat].source == market_data.DEGRADED_QUOTE_SOURCE_RECENT_1M
        _cancels2, creates2, _snap2, _wave2 = await owner._plan_with_current_account(
            prepared_with_resting, owner._ordinary_account_cohort()
        )
        assert not any(
            not order["reduce_only"]
            and (
                order["symbol"] == flat
                or (order["symbol"] == symbol and order["position_side"] == "short")
            )
            for order in creates2
        )
        # Resting flat entry on ETH is cancelled under graceful_stop, while BTC's resting long close is preserved.
        assert any(order.get("id") == "resting-flat-entry" for order in _cancels2)
        assert not any(
            order["symbol"] == symbol and order["position_side"] == "long" and order["reduce_only"]
            for order in _cancels2
        )
        completed.append(True)
        return {}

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
