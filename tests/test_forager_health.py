from types import SimpleNamespace

import pytest

from live import forager_health
from monitor_tui import _render_forager_panel
from passivbot import Passivbot


def test_startup_refresh_accumulates_attempts_per_side_and_latches():
    bot = SimpleNamespace()
    btc_tail = ("BTC/USDT:USDT", "1m")
    eth_tail = ("ETH/USDT:USDT", "1m")
    eth_history = ("ETH/USDT:USDT", "1m_history")
    requirements = {"long": {btc_tail, eth_tail, eth_history}, "short": {btc_tail}}
    Passivbot._record_forager_startup_refresh(bot, requirements, {btc_tail})
    assert bot._forager_startup_ready_sides == {"short"}
    Passivbot._record_forager_startup_refresh(bot, requirements, {eth_tail})
    assert bot._forager_startup_ready_sides == {"short"}
    # The first repair attempt counts even when the full window needs more pages.
    Passivbot._record_forager_startup_refresh(bot, requirements, {eth_history})
    assert bot._forager_startup_ready_sides == {"long", "short"}
    Passivbot._record_forager_startup_refresh(
        bot, {"long": {("SOL/USDT:USDT", "1m")}}, set()
    )
    assert bot._forager_startup_ready_sides == {"long", "short"}


def test_persistent_exclusion_warns_once_per_streak():
    bot = SimpleNamespace()
    exclusion = {"symbol": "BTC/USDT:USDT", "feature": "rms_directionality", "reason": "missing_rms"}
    selection = {
        "excluded_candidates": [exclusion],
        "forager_mode": True,
        "slots_to_fill": 1,
        "candidate_count": 3,
        "eligible_count": 2,
        "selected_symbol_indices": [0],
        "deferral_reason": None,
    }
    count = forager_health.EXCLUSION_WARNING_CYCLES
    for cycle in range(1, count + 2):
        state = forager_health.observe(bot, {"long": selection}, now_ms=cycle)["long"]
        assert state["persistent_exclusions"] == ([exclusion] if cycle == count else [])
    forager_health.observe(bot, {}, now_ms=count + 2)
    state = forager_health.observe(bot, {"long": selection}, now_ms=count + 3)["long"]
    assert state["persistent_exclusions"] == []


def test_entry_stall_warns_and_clears_on_a_working_initial_order():
    symbol = "BTC/USDT:USDT"
    bot = SimpleNamespace(
        config={"logging": {"forager_no_entries_warning_minutes": 1.0}},
        open_orders={},
    )
    selection = {
        "excluded_candidates": [],
        "forager_mode": True,
        "slots_to_fill": 1,
        "candidate_count": 3,
        "eligible_count": 2,
        "selected_symbol_indices": [0],
        "deferral_reason": None,
    }
    for now_ms in (0, 59_999, 60_000, 60_001):
        state = forager_health.observe(bot, {"long": selection}, now_ms=now_ms)["long"]
        assert state["stall_warning"] == (now_ms >= 60_000)
        assert state["stall_warning_due"] == (now_ms == 60_000)
    bot.open_orders[symbol] = [{"position_side": "long", "side": "buy"}]
    state = forager_health.observe(bot, {"long": selection}, now_ms=60_002)["long"]
    assert state["stall_ms"] == 0
    assert not state["stall_warning"]
    bot.open_orders.clear()
    state = forager_health.observe(bot, {"long": selection}, now_ms=120_003)["long"]
    assert state["stall_ms"] == 0
    selection["forager_mode"] = False
    state = forager_health.observe(bot, {"long": selection}, now_ms=180_004)["long"]
    assert not state["stall_warning"]


def test_entry_stall_repeats_when_all_candidates_are_excluded():
    bot = SimpleNamespace(config={"logging": {"forager_no_entries_warning_minutes": 1.0}})
    selection = {
        "excluded_candidates": [{
            "symbol": "BTC/USDT:USDT", "feature": "rms_directionality", "reason": "missing_rms",
        }],
        "forager_mode": True,
        "slots_to_fill": 1,
        "candidate_count": 1,
        "eligible_count": 0,
        "selected_symbol_indices": [],
        "deferral_reason": None,
    }
    for now_ms in (0, 59_999, 60_000, 60_001, 120_000):
        state = forager_health.observe(bot, {"long": selection}, now_ms=now_ms)["long"]
        assert state["stall_warning_due"] == (now_ms in (60_000, 120_000))


def test_entry_stall_counts_from_end_of_intentional_cooldown():
    bot = SimpleNamespace(config={"logging": {"forager_no_entries_warning_minutes": 1.0}})
    selection = {
        "excluded_candidates": [],
        "forager_mode": True,
        "slots_to_fill": 2,
        "candidate_count": 2,
        "eligible_count": 2,
        "selected_symbol_indices": [0, 1],
        "deferral_reason": None,
    }
    for now_ms in (0, 60_000, 120_000):
        state = forager_health.observe(
            bot, {"long": selection}, now_ms=now_ms, active_entry_cooldowns={(0, "long"), (1, "long")}
        )["long"]
        assert not state["stall_warning"]
    for now_ms in (120_001, 180_000, 180_001):
        state = forager_health.observe(
            bot, {"long": selection}, now_ms=now_ms, active_entry_cooldowns={(1, "long")}
        )["long"]
        assert state["stall_warning_due"] == (now_ms == 180_001)


def test_forager_monitor_renders_entry_stall():
    lines = _render_forager_panel({"forager": {"long": {
        "enabled": True,
        "entry_stall": {"duration_ms": 120_000, "reason": "no_entries_with_free_slots"},
    }}})
    assert any("free slots with no working entry for 2.0m" in line for line in lines)


def test_entry_stall_suppressed_when_twel_saturated_and_resumes_when_headroom_reopens():
    bot = SimpleNamespace(
        config={
            "logging": {"forager_no_entries_warning_minutes": 1.0},
            "bot": {"long": {"risk": {"total_wallet_exposure_limit_ratio": 1.5}}},
        },
        balance=1000.0,
        c_mults={"BTC/USDT:USDT": 1.0},
        positions={"BTC/USDT:USDT": {"long": {"size": 15.0, "price": 100.0}}},
        open_orders={},
    )
    selection = {
        "excluded_candidates": [],
        "forager_mode": True,
        "slots_to_fill": 2,
        "candidate_count": 3,
        "eligible_count": 3,
        "selected_symbol_indices": [1, 2],
        "deferral_reason": None,
    }
    for now_ms in (0, 60_000, 120_000):
        state = forager_health.observe(bot, {"long": selection}, now_ms=now_ms)["long"]
        assert state["stall_ms"] == 0
        assert not state["stall_warning"]
        assert not state["stall_warning_due"]

    # Reduce held exposure below TWEL so headroom reopens; timer starts fresh.
    bot.positions["BTC/USDT:USDT"]["long"]["size"] = 10.0
    for now_ms in (120_001, 180_000, 180_001):
        state = forager_health.observe(bot, {"long": selection}, now_ms=now_ms)["long"]
        assert state["stall_warning_due"] == (now_ms == 180_001)


def test_entry_stall_suppressed_by_orchestrator_input_twel_saturation(monkeypatch):
    from live.event_bus import EventTypes, ReasonCodes

    orchestrator_input = {
        "balance": 1000.0,
        "global": {
            "global_bot_params": {
                "long": {"total_wallet_exposure_limit_ratio": 1.0},
                "short": {"total_wallet_exposure_limit_ratio": 1.0},
            }
        },
        "symbols": [
            {
                "symbol_idx": 0,
                "exchange": {"c_mult": 1.0},
                "long": {"position": {"size": 10.0, "price": 100.0}},
                "short": {"position": {"size": -5.0, "price": 100.0}},
            }
        ],
    }
    saturated = forager_health.twel_saturated_from_orchestrator_input(orchestrator_input)
    assert saturated == {"long": True, "short": False}

    emitted = []
    clock_ns = [0]
    monkeypatch.setattr("passivbot.time.monotonic_ns", lambda: clock_ns[0])
    bot = SimpleNamespace(
        config={"logging": {"forager_no_entries_warning_minutes": 1.0}},
        positions={"BTC/USDT:USDT": {"long": {"size": 10.0, "price": 100.0}}},
        open_orders={},
        _emit_live_event=lambda kind, **fields: emitted.append((kind, fields)),
        _log_forager_selection_console=lambda *args, **kwargs: None,
    )
    out = {
        "diagnostics": {
            "forager_selections": [
                {
                    "pside": "long",
                    "slots_to_fill": 1,
                    "candidate_count": 2,
                    "eligible_count": 2,
                    "ranking_required": True,
                    "selected_symbol_indices": [1],
                    "incumbent_symbol_indices": [],
                    "excluded_candidates": [],
                    "deferral_reason": None,
                    "top_scores": [],
                    "hysteresis_events": [],
                }
            ]
        }
    }
    idx_to_symbol = {0: "BTC/USDT:USDT", 1: "ETH/USDT:USDT"}
    for ms in (0, 60_000, 120_000):
        clock_ns[0] = ms * 1_000_000
        Passivbot._log_forager_selection_diagnostics(
            bot, out, idx_to_symbol, orchestrator_input=orchestrator_input
        )
    assert emitted
    assert all(
        kind == EventTypes.FORAGER_SELECTION
        and fields["level"] == "info"
        and fields["reason_code"] != ReasonCodes.NO_ENTRIES_WITH_FREE_SLOTS
        for kind, fields in emitted
    )


@pytest.mark.parametrize("twel_enforcer_enabled", [False, True])
def test_effective_twel_entry_cap_threshold_below_one_parity_with_rust(
    monkeypatch, twel_enforcer_enabled
):
    import passivbot_rust as pbr
    from live.event_bus import EventTypes, ReasonCodes
    from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

    if getattr(pbr, "__is_stub__", False):
        pytest.fail("requires real passivbot_rust extension; stub detected")

    long_bp = {
        "entry_initial_qty_fraction": 0.1,
        "entry_initial_ema_distance_fraction": -0.01,
        "entry_grid_threshold_base": 0.02,
        "entry_grid_reentry_qty_multiplier": 10.0,
        "total_wallet_exposure_limit_ratio": 1.0,
        "wallet_exposure_limit_ratio": 0.5,
        "risk_we_excess_allowance_fraction": 0.25,
        "risk_twel_enforcer_enabled": twel_enforcer_enabled,
        "risk_twel_enforcer_threshold_ratio": 0.9,
        "n_positions": 2,
    }
    global_bp = bot_params_pair(long_overrides=long_bp)
    held_sym = make_symbol(
        0,
        bid=100.0,
        ask=100.0,
        long_mode="tp_only",
        long_pos_size=9.8,
        long_pos_price=100.0,
        long_bp=long_bp,
    )
    flat_sym_1 = make_symbol(
        1,
        bid=100.0,
        ask=100.0,
        long_bp=long_bp,
    )
    flat_sym_2 = make_symbol(
        2,
        bid=100.0,
        ask=100.0,
        long_bp=long_bp,
    )
    orchestrator_input = make_input(
        balance=1_000.0,
        global_bp=global_bp,
        symbols=[held_sym, flat_sym_1, flat_sym_2],
    )

    out = compute(pbr, orchestrator_input)
    # Rust rejects flat candidates because effective TWEL entry cap is 0.9 < 0.98.
    assert not any(
        o["symbol_idx"] in (1, 2) and o["order_type"].startswith("entry_")
        for o in out["orders"]
    )
    assert out["diagnostics"]["forager_selections"]
    assert forager_health.effective_twel_entry_cap(1.0, 0.9) == pytest.approx(0.9)
    assert forager_health.effective_twel_entry_cap(1.0, 1.2) == pytest.approx(1.0)
    assert forager_health.effective_twel_entry_cap(1.0, 0.0) == pytest.approx(1.0)
    assert forager_health.twel_saturated_from_orchestrator_input(orchestrator_input)["long"] is True

    emitted = []
    clock_ns = [0]
    monkeypatch.setattr("passivbot.time.monotonic_ns", lambda: clock_ns[0])
    bot = SimpleNamespace(
        config={
            "logging": {"forager_no_entries_warning_minutes": 1.0},
            "bot": {
                "long": {
                    "risk": {
                        "total_wallet_exposure_limit_ratio": 1.0,
                        "total_exposure_enforcer": {
                            "enabled": twel_enforcer_enabled,
                            "threshold_ratio": 0.9,
                        },
                    }
                }
            },
        },
        balance=1_000.0,
        c_mults={"BTC/USDT:USDT": 1.0, "ETH/USDT:USDT": 1.0, "SOL/USDT:USDT": 1.0},
        positions={"BTC/USDT:USDT": {"long": {"size": 9.8, "price": 100.0}}},
        open_orders={},
        is_forager_mode=lambda pside: True,
        approved_coins_minus_ignored_coins={
            "long": ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
        },
        _emit_live_event=lambda kind, **fields: emitted.append((kind, fields)),
        _log_forager_selection_console=lambda *args, **kwargs: None,
    )
    idx_to_symbol = {0: "BTC/USDT:USDT", 1: "ETH/USDT:USDT", 2: "SOL/USDT:USDT"}
    for ms in (0, 60_000, 120_000):
        clock_ns[0] = ms * 1_000_000
        Passivbot._log_forager_selection_diagnostics(
            bot, out, idx_to_symbol, orchestrator_input=orchestrator_input
        )
    assert emitted
    assert all(
        kind == EventTypes.FORAGER_SELECTION
        and fields["level"] == "info"
        and fields["reason_code"] != ReasonCodes.NO_ENTRIES_WITH_FREE_SLOTS
        for kind, fields in emitted
    )

    # Fallback path (direct observe without orchestrator_input) also honors effective cap.
    assert forager_health._twel_saturated(bot, "long", {"twel_ratio": 0.95}) is True
    assert forager_health._twel_saturated(bot, "long", {"twel_ratio": 0.85}) is False
    selection = {
        "excluded_candidates": [],
        "forager_mode": True,
        "slots_to_fill": 1,
        "candidate_count": 2,
        "eligible_count": 2,
        "selected_symbol_indices": [1],
        "deferral_reason": None,
    }
    bot._forager_health_state = {}
    for now_ms in (0, 60_000, 120_000):
        state = forager_health.observe(bot, {"long": selection}, now_ms=now_ms)["long"]
        assert not state["stall_warning"]
        assert state["stall_ms"] == 0

    # Dropping exposure below 0.90 reopens headroom and starts a fresh stall timer.
    bot.positions["BTC/USDT:USDT"]["long"]["size"] = 8.5
    for now_ms in (120_001, 180_000, 180_001):
        state = forager_health.observe(bot, {"long": selection}, now_ms=now_ms)["long"]
        assert state["stall_warning_due"] == (now_ms == 180_001)


def test_two_sided_effective_twel_cap_suppresses_saturated_side_while_alerting_headroom_side(
    monkeypatch,
):
    import passivbot_rust as pbr
    from live.event_bus import EventTypes, ReasonCodes
    from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

    if getattr(pbr, "__is_stub__", False):
        pytest.fail("requires real passivbot_rust extension; stub detected")

    side_bp = {
        "entry_initial_qty_fraction": 0.1,
        "entry_initial_ema_distance_fraction": -0.01,
        "entry_grid_threshold_base": 0.02,
        "entry_grid_reentry_qty_multiplier": 10.0,
        "total_wallet_exposure_limit_ratio": 1.0,
        "wallet_exposure_limit_ratio": 0.5,
        "risk_we_excess_allowance_fraction": 0.25,
        "risk_twel_enforcer_enabled": False,
        "risk_twel_enforcer_threshold_ratio": 0.9,
        "n_positions": 2,
    }
    global_bp = bot_params_pair(long_overrides=side_bp, short_overrides=side_bp)
    held_sym = make_symbol(
        0,
        bid=100.0,
        ask=100.0,
        long_mode="tp_only",
        long_pos_size=9.8,
        long_pos_price=100.0,
        long_bp=side_bp,
        short_mode="tp_only",
        short_pos_size=-5.0,
        short_pos_price=100.0,
        short_bp=side_bp,
    )
    flat_sym_1 = make_symbol(
        1,
        bid=100.0,
        ask=100.0,
        long_bp=side_bp,
        short_bp=side_bp,
    )
    flat_sym_2 = make_symbol(
        2,
        bid=100.0,
        ask=100.0,
        long_bp=side_bp,
        short_bp=side_bp,
    )
    orchestrator_input = make_input(
        balance=1_000.0,
        global_bp=global_bp,
        symbols=[held_sym, flat_sym_1, flat_sym_2],
    )

    out = compute(pbr, orchestrator_input)
    # Parity check with Rust: long flat candidates are blocked (TWE 0.98 >= cap 0.9),
    # while short flat candidate still has headroom (TWE 0.50 < cap 0.9) and gets an entry.
    assert not any(
        o["symbol_idx"] in (1, 2)
        and o["pside"] == "long"
        and o["order_type"].startswith("entry_")
        for o in out["orders"]
    )
    assert any(
        o["symbol_idx"] in (1, 2)
        and o["pside"] == "short"
        and o["order_type"].startswith("entry_")
        for o in out["orders"]
    )
    assert {s["pside"] for s in out["diagnostics"]["forager_selections"]} == {"long", "short"}
    assert forager_health.twel_saturated_from_orchestrator_input(orchestrator_input) == {
        "long": True,
        "short": False,
    }

    emitted = []
    clock_ns = [0]
    monkeypatch.setattr("passivbot.time.monotonic_ns", lambda: clock_ns[0])
    bot = SimpleNamespace(
        config={"logging": {"forager_no_entries_warning_minutes": 1.0}},
        positions={
            "BTC/USDT:USDT": {
                "long": {"size": 9.8, "price": 100.0},
                "short": {"size": -5.0, "price": 100.0},
            }
        },
        open_orders={},
        is_forager_mode=lambda pside: True,
        approved_coins_minus_ignored_coins={
            "long": ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
            "short": ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
        },
        _emit_live_event=lambda kind, **fields: emitted.append((kind, fields)),
        _log_forager_selection_console=lambda *args, **kwargs: None,
    )
    idx_to_symbol = {0: "BTC/USDT:USDT", 1: "ETH/USDT:USDT", 2: "SOL/USDT:USDT"}
    for ms in (0, 60_000):
        clock_ns[0] = ms * 1_000_000
        Passivbot._log_forager_selection_diagnostics(
            bot, out, idx_to_symbol, orchestrator_input=orchestrator_input
        )

    stall_warnings = [
        fields
        for kind, fields in emitted
        if kind == EventTypes.FORAGER_SELECTION
        and fields["reason_code"] == ReasonCodes.NO_ENTRIES_WITH_FREE_SLOTS
    ]
    assert len(stall_warnings) == 1
    assert stall_warnings[0]["pside"] == "short"
    assert stall_warnings[0]["level"] == "warning"


def test_near_twel_saturation_suppresses_when_headroom_below_min_entry_parity_with_rust(
    monkeypatch,
):
    import passivbot_rust as pbr
    from live.event_bus import EventTypes, ReasonCodes
    from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

    if getattr(pbr, "__is_stub__", False):
        pytest.fail("requires real passivbot_rust extension; stub detected")

    long_bp = {
        "entry_initial_qty_fraction": 0.2,
        "entry_initial_ema_distance_fraction": -0.01,
        "entry_grid_threshold_base": 0.005,
        "entry_grid_reentry_qty_multiplier": 10.0,
        "total_wallet_exposure_limit_ratio": 2.5,
        "wallet_exposure_limit_ratio": 0.5,
        "risk_we_excess_allowance_fraction": 0.25,
        "risk_twel_enforcer_enabled": False,
        "risk_twel_enforcer_threshold_ratio": 1.0,
        "n_positions": 5,
    }
    global_bp = bot_params_pair(long_overrides=long_bp)
    # 2.441 / 2.50 = 97.64% of TWEL -> remaining headroom = 0.059 (5.9 quote on 100 balance).
    # Candidate effective_min_cost = 8.0 quote -> min_entry_exposure = 0.08 > 0.059.
    held_sym = make_symbol(
        0,
        bid=100.0,
        ask=100.0,
        long_mode="tp_only",
        long_pos_size=2.441,
        long_pos_price=100.0,
        long_bp=long_bp,
        effective_min_cost=8.0,
    )
    held_sym["exchange"].update({"min_cost": 8.0, "qty_step": 0.01, "min_qty": 0.01})
    flat_sym_1 = make_symbol(
        1, bid=100.0, ask=100.0, long_bp=long_bp, effective_min_cost=8.0
    )
    flat_sym_1["exchange"].update({"min_cost": 8.0, "qty_step": 0.01, "min_qty": 0.01})
    flat_sym_2 = make_symbol(
        2, bid=100.0, ask=100.0, long_bp=long_bp, effective_min_cost=8.0
    )
    flat_sym_2["exchange"].update({"min_cost": 8.0, "qty_step": 0.01, "min_qty": 0.01})
    orchestrator_input = make_input(
        balance=100.0,
        global_bp=global_bp,
        symbols=[held_sym, flat_sym_1, flat_sym_2],
    )

    out = compute(pbr, orchestrator_input)
    # Rust cannot open any flat candidate because remaining headroom (0.059) < min entry exposure (0.08).
    assert not any(
        o["symbol_idx"] in (1, 2) and o["order_type"].startswith("entry_")
        for o in out["orders"]
    )
    assert forager_health.twel_saturated_from_orchestrator_input(orchestrator_input)[
        "long"
    ] is True

    emitted = []
    clock_ns = [0]
    monkeypatch.setattr("passivbot.time.monotonic_ns", lambda: clock_ns[0])
    bot = SimpleNamespace(
        config={"logging": {"forager_no_entries_warning_minutes": 1.0}},
        positions={"BTC/USDT:USDT": {"long": {"size": 2.441, "price": 100.0}}},
        open_orders={},
        is_forager_mode=lambda pside: True,
        approved_coins_minus_ignored_coins={
            "long": ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
        },
        _emit_live_event=lambda kind, **fields: emitted.append((kind, fields)),
        _log_forager_selection_console=lambda *args, **kwargs: None,
    )
    idx_to_symbol = {0: "BTC/USDT:USDT", 1: "ETH/USDT:USDT", 2: "SOL/USDT:USDT"}
    for ms in (0, 60_000, 120_000):
        clock_ns[0] = ms * 1_000_000
        Passivbot._log_forager_selection_diagnostics(
            bot, out, idx_to_symbol, orchestrator_input=orchestrator_input
        )
    assert emitted
    assert all(
        fields["reason_code"] != ReasonCodes.NO_ENTRIES_WITH_FREE_SLOTS
        for _, fields in emitted
    )

    # Non-over-gating check: when one candidate fits inside remaining headroom (min_cost=4.0 -> 0.04 <= 0.059),
    # Rust DOES emit a trimmed entry and forager_health MUST NOT consider the side saturated.
    flat_sym_2["effective_min_cost"] = 4.0
    flat_sym_2["exchange"]["min_cost"] = 4.0
    out_open = compute(pbr, orchestrator_input)
    assert any(
        o["symbol_idx"] == 2 and o["order_type"].startswith("entry_")
        for o in out_open["orders"]
    )
    assert forager_health.twel_saturated_from_orchestrator_input(orchestrator_input)[
        "long"
    ] is False


def test_near_twel_saturation_accounts_for_closer_planned_held_reentry_parity_with_rust():
    import passivbot_rust as pbr
    from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

    if getattr(pbr, "__is_stub__", False):
        pytest.fail("requires real passivbot_rust extension; stub detected")

    long_bp = {
        "entry_initial_qty_fraction": 0.2,
        "entry_initial_ema_distance_fraction": 0.05,
        "entry_grid_threshold_base": 0.005,
        "entry_grid_reentry_qty_multiplier": 10.0,
        "total_wallet_exposure_limit_ratio": 2.5,
        "wallet_exposure_limit_ratio": 3.0,
        "risk_we_excess_allowance_fraction": 0.25,
        "risk_twel_enforcer_enabled": False,
        "risk_twel_enforcer_threshold_ratio": 1.0,
        "n_positions": 5,
    }
    global_bp = bot_params_pair(long_overrides=long_bp)
    # 2.441 / 2.50 = 97.64% TWEL; held reentry is closer to market than the flat candidate
    # and consumes 0.05841 of the 0.059 headroom, leaving 0.00059 < 0.005 min_entry_exposure.
    held_sym = make_symbol(
        0,
        bid=99.0,
        ask=99.0,
        long_mode="normal",
        long_pos_size=24.41,
        long_pos_price=100.0,
        long_bp=long_bp,
        effective_min_cost=5.0,
    )
    held_sym["exchange"].update({"min_cost": 5.0, "qty_step": 0.01, "min_qty": 0.01})
    flat_sym = make_symbol(
        1, bid=100.0, ask=100.0, long_bp=long_bp, effective_min_cost=5.0
    )
    flat_sym["exchange"].update({"min_cost": 5.0, "qty_step": 0.01, "min_qty": 0.01})
    orchestrator_input = make_input(
        balance=1000.0,
        global_bp=global_bp,
        symbols=[held_sym, flat_sym],
    )

    out = compute(pbr, orchestrator_input)
    entry_orders = [o for o in out["orders"] if o["order_type"].startswith("entry_")]
    assert len(entry_orders) == 1 and entry_orders[0]["symbol_idx"] == 0
    # Without planned_orders, raw remaining headroom (0.059) >= min_entry_exposure (0.005) -> False.
    assert forager_health.twel_saturated_from_orchestrator_input(orchestrator_input)[
        "long"
    ] is False
    # With planned_orders from the same Rust pass, remaining headroom after the held reentry is < 0.005 -> True.
    assert forager_health.twel_saturated_from_orchestrator_input(
        orchestrator_input,
        selected_symbol_indices={"long": [1]},
        planned_orders=out["orders"],
    )["long"] is True


def test_near_twel_does_not_suppress_when_passive_entry_below_touch_fits_parity_with_rust(
    monkeypatch,
):
    import passivbot_rust as pbr
    from live.event_bus import EventTypes, ReasonCodes
    from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

    if getattr(pbr, "__is_stub__", False):
        pytest.fail("requires real passivbot_rust extension; stub detected")

    long_bp = {
        "entry_initial_qty_fraction": 0.05,
        "entry_initial_ema_distance_fraction": 0.05,
        "entry_grid_threshold_base": 0.005,
        "entry_grid_reentry_qty_multiplier": 1.0,
        "total_wallet_exposure_limit_ratio": 1.0,
        "wallet_exposure_limit_ratio": 0.5,
        "risk_we_excess_allowance_fraction": 0.0,
        "risk_twel_enforcer_enabled": False,
        "risk_twel_enforcer_threshold_ratio": 1.0,
        "n_positions": 2,
    }
    global_bp = bot_params_pair(long_overrides=long_bp)
    # 0.903 / 1.00 = 90.3% TWEL -> remaining headroom = 9.70 quote on 100.0 balance.
    # Candidate has bid=100, min_qty=0.1 (touch cost=10.0 > 9.70), min_cost=5.0,
    # and passive long entry at 95.0 (cost=9.50 <= 9.70) which Rust admits.
    held_sym = make_symbol(
        0,
        bid=100.0,
        ask=100.0,
        long_mode="tp_only",
        long_pos_size=0.903,
        long_pos_price=100.0,
        long_bp=long_bp,
        effective_min_cost=10.0,
    )
    held_sym["exchange"].update({"min_cost": 5.0, "qty_step": 0.1, "min_qty": 0.1})
    flat_sym = make_symbol(
        1, bid=100.0, ask=100.0, long_bp=long_bp, effective_min_cost=10.0
    )
    flat_sym["exchange"].update({"min_cost": 5.0, "qty_step": 0.1, "min_qty": 0.1})
    orchestrator_input = make_input(
        balance=100.0,
        global_bp=global_bp,
        symbols=[held_sym, flat_sym],
    )

    out = compute(pbr, orchestrator_input)
    flat_entries = [
        o for o in out["orders"] if o["symbol_idx"] == 1 and o["order_type"].startswith("entry_")
    ]
    assert len(flat_entries) == 1
    assert flat_entries[0]["price"] <= 95.0 + 1e-9
    assert flat_entries[0]["qty"] * flat_entries[0]["price"] <= 9.70 + 1e-9

    # Touch-price min_qty cost (10.0) must NOT falsely mark the side saturated.
    assert forager_health.twel_saturated_from_orchestrator_input(orchestrator_input)[
        "long"
    ] is False
    assert forager_health.twel_saturated_from_orchestrator_input(
        orchestrator_input,
        selected_symbol_indices={"long": [1]},
        planned_orders=out["orders"],
    )["long"] is False

    # If no working entry exists over two warning intervals, the stall warning MUST fire.
    emitted = []
    clock_ns = [0]
    monkeypatch.setattr("passivbot.time.monotonic_ns", lambda: clock_ns[0])
    bot = SimpleNamespace(
        config={"logging": {"forager_no_entries_warning_minutes": 1.0}},
        positions={"BTC/USDT:USDT": {"long": {"size": 0.903, "price": 100.0}}},
        open_orders={},
        is_forager_mode=lambda pside: True,
        approved_coins_minus_ignored_coins={"long": ["BTC/USDT:USDT", "ETH/USDT:USDT"]},
        _emit_live_event=lambda kind, **fields: emitted.append((kind, fields)),
        _log_forager_selection_console=lambda *args, **kwargs: None,
    )
    idx_to_symbol = {0: "BTC/USDT:USDT", 1: "ETH/USDT:USDT"}
    for ms in (0, 60_000, 120_000):
        clock_ns[0] = ms * 1_000_000
        Passivbot._log_forager_selection_diagnostics(
            bot, out, idx_to_symbol, orchestrator_input=orchestrator_input
        )
    stall_warnings = [
        fields
        for kind, fields in emitted
        if kind == EventTypes.FORAGER_SELECTION
        and fields["reason_code"] == ReasonCodes.NO_ENTRIES_WITH_FREE_SLOTS
    ]
    assert len(stall_warnings) >= 1
    assert stall_warnings[0]["pside"] == "long"
    assert stall_warnings[0]["level"] == "warning"


def test_fallback_twel_saturated_uses_bot_min_costs_without_over_suppressing():
    bot = SimpleNamespace(
        config={
            "logging": {"forager_no_entries_warning_minutes": 1.0},
            "bot": {"long": {"risk": {"total_wallet_exposure_limit_ratio": 2.5}}},
        },
        balance=100.0,
        c_mults={"BTC/USDT:USDT": 1.0},
        positions={"BTC/USDT:USDT": {"long": {"size": 2.441, "price": 100.0}}},
        approved_coins_minus_ignored_coins={
            "long": ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
        },
        min_costs={"ETH/USDT:USDT": 8.0, "SOL/USDT:USDT": 10.0},
        effective_min_cost={"ETH/USDT:USDT": 12.0, "SOL/USDT:USDT": 12.0},
        open_orders={},
    )
    # Remaining headroom is 0.059 < min(0.08, 0.10) -> saturated.
    assert forager_health._twel_saturated(bot, "long", {}) is True
    # If one candidate's price-independent min_cost fits (0.04 <= 0.059), not saturated
    # even when touch-price effective_min_cost is higher (12.0).
    bot.min_costs["ETH/USDT:USDT"] = 4.0
    assert forager_health._twel_saturated(bot, "long", {}) is False
    # If any candidate lacks a known min_cost, do not over-suppress.
    bot.min_costs = {"ETH/USDT:USDT": 8.0}
    assert forager_health._twel_saturated(bot, "long", {}) is False


@pytest.mark.parametrize(
    ("market_near_touch_fraction", "expected_exec_type", "expected_saturated"),
    [
        (0.01, "market", False),
        (0.0, "limit", True),
    ],
)
def test_near_twel_short_reentry_matches_native_market_vs_limit_price_basis_parity_with_rust(
    monkeypatch, market_near_touch_fraction, expected_exec_type, expected_saturated
):
    import passivbot_rust as pbr
    from live.event_bus import EventTypes, ReasonCodes
    from test_orchestrator_json_api import bot_params_pair, compute, make_input, make_symbol

    if getattr(pbr, "__is_stub__", False):
        pytest.fail("requires real passivbot_rust extension; stub detected")

    short_bp = {
        "entry_initial_qty_fraction": 0.05,
        "entry_initial_ema_distance_fraction": 0.05,
        "entry_grid_threshold_base": 0.005,
        "entry_grid_reentry_qty_multiplier": 10.0,
        "total_wallet_exposure_limit_ratio": 2.69,
        "wallet_exposure_limit_ratio": 3.0,
        "risk_we_excess_allowance_fraction": 0.0,
        "risk_twel_enforcer_enabled": False,
        "risk_twel_enforcer_threshold_ratio": 1.0,
        "n_positions": 2,
    }
    global_bp = bot_params_pair(short_overrides=short_bp)
    # 24.4 * 100 / 1000 = 2.44 TWE; cap = 2.69 -> 0.25 (250 quote) headroom.
    # Held short reentry qty = -2.45 at reported price 102 (bid=101, ask=102):
    # - market: valued at bid 101 -> 247.45 quote -> 2.55 quote left > 1.00 min_cost (NOT saturated)
    # - limit:  valued at price 102 -> 249.90 quote -> 0.10 quote left < 1.00 min_cost (saturated)
    held_sym = make_symbol(
        0,
        bid=101.0,
        ask=102.0,
        short_mode="normal",
        short_pos_size=-24.4,
        short_pos_price=100.0,
        short_bp=short_bp,
        effective_min_cost=1.0,
    )
    held_sym["exchange"].update({"min_cost": 1.0, "qty_step": 0.05, "min_qty": 0.05})
    flat_sym = make_symbol(
        1, bid=101.0, ask=102.0, short_bp=short_bp, effective_min_cost=1.0
    )
    flat_sym["exchange"].update({"min_cost": 1.0, "qty_step": 0.01, "min_qty": 0.01})
    orchestrator_input = make_input(
        balance=1000.0,
        global_bp=global_bp,
        symbols=[held_sym, flat_sym],
    )
    orchestrator_input["global"].update(
        market_orders_allowed=market_near_touch_fraction > 0.0,
        market_order_near_touch_fraction=market_near_touch_fraction,
    )

    out = compute(pbr, orchestrator_input)
    held_entries = [
        o
        for o in out["orders"]
        if o["symbol_idx"] == 0
        and o["pside"] == "short"
        and o["order_type"].startswith("entry_")
    ]
    assert len(held_entries) == 1
    assert held_entries[0]["execution_type"] == expected_exec_type
    assert abs(held_entries[0]["qty"]) == pytest.approx(2.45, abs=1e-9)
    assert held_entries[0]["price"] == pytest.approx(102.0, abs=1e-9)

    assert forager_health.twel_saturated_from_orchestrator_input(
        orchestrator_input,
        selected_symbol_indices={"short": [1]},
        planned_orders=out["orders"],
    )["short"] is expected_saturated

    emitted = []
    clock_ns = [0]
    monkeypatch.setattr("passivbot.time.monotonic_ns", lambda: clock_ns[0])
    bot = SimpleNamespace(
        config={"logging": {"forager_no_entries_warning_minutes": 1.0}},
        positions={"BTC/USDT:USDT": {"short": {"size": -24.4, "price": 100.0}}},
        open_orders={},
        is_forager_mode=lambda pside: pside == "short",
        approved_coins_minus_ignored_coins={"short": ["BTC/USDT:USDT", "ETH/USDT:USDT"]},
        _emit_live_event=lambda kind, **fields: emitted.append((kind, fields)),
        _log_forager_selection_console=lambda *args, **kwargs: None,
    )
    idx_to_symbol = {0: "BTC/USDT:USDT", 1: "ETH/USDT:USDT"}
    for ms in (0, 60_000, 120_000):
        clock_ns[0] = ms * 1_000_000
        Passivbot._log_forager_selection_diagnostics(
            bot, out, idx_to_symbol, orchestrator_input=orchestrator_input
        )
    stall_warnings = [
        fields
        for kind, fields in emitted
        if kind == EventTypes.FORAGER_SELECTION
        and fields["pside"] == "short"
        and fields["reason_code"] == ReasonCodes.NO_ENTRIES_WITH_FREE_SLOTS
    ]
    if expected_saturated:
        assert stall_warnings == []
    else:
        assert len(stall_warnings) >= 1
        assert stall_warnings[0]["level"] == "warning"
