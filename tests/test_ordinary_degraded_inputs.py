"""Offline release checks for order-class-specific planning degradation."""

import argparse
import json

import hjson
import pytest

from config.hsl import generated_template
from hsl_fixture import load_fake_hsl_config, mutable_runtime_fixture
from live import hsl_live
from test_run_fake_live import REPO_ROOT, _cleanup_fake_user_state
import tools.run_fake_live as runner


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["fill_gap", "hsl", "manual_hsl"])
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
    if damage == "manual_hsl":
        cfg["live"]["modes"]["long"] = "manual"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}))
    scenario = hjson.loads((REPO_ROOT / "scenarios/fake_live/hsl_long_red_restart.hjson").read_text())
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
            assert cancels == [entry]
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
        "long": {"A": "tp_only_with_active_entry_cancellation", "B": "normal"},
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
