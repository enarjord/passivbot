import json

import pytest

from tools import trailing_inspect


def _params():
    return {
        "entry": {
            "threshold_base_fraction": 0.02,
            "threshold_exposure_ratio_slope": 0.5,
            "threshold_log_range_1h_slope": 2.0,
            "threshold_log_range_1m_slope": 10.0,
            "retracement_base_fraction": 0.005,
            "retracement_exposure_ratio_slope": 0.1,
            "retracement_log_range_1h_slope": 1.0,
            "retracement_log_range_1m_slope": 3.0,
        },
        "close": {
            "threshold_base_fraction": 0.01,
            "threshold_exposure_ratio_slope": -0.02,
            "threshold_log_range_1h_slope": 1.0,
            "threshold_log_range_1m_slope": 2.0,
            "retracement_base_fraction": 0.004,
            "retracement_log_range_1h_slope": 4.0,
            "retracement_log_range_1m_slope": 5.0,
        },
    }


def disable_retracement(params, leg):
    for key in params[leg]:
        if key.startswith("retracement_"):
            params[leg][key] = 0.0


def _inspect(pside="long"):
    return trailing_inspect.inspect_trailing(
        symbol="COIN",
        pside=pside,
        position_size=150.0,
        position_price=20.0,
        wallet_exposure=0.6,
        effective_wallet_exposure_limit_ratio=0.9,
        log_range_ema_1m=0.007,
        log_range_ema_1h=0.0033,
        params=_params(),
        parameter_source="test",
    )


def _context(
    *,
    active=True,
    cooldown=1.5,
    forced_mode="normal",
    enforcer_enabled=False,
    enforcer_threshold=0.8,
    total_enforcer=False,
    total_enforcer_threshold=0.9,
    total_enforcer_policy="reduce_portfolio",
    unstuck_enabled=False,
    unstuck_loss_allowance_fraction=0.0,
    unstuck_exposure_trigger_ratio=0.0,
    unstuck_ema_gating_enabled=False,
    loss_gate_enabled=False,
    loss_gate_max_drawdown_fraction=None,
    hsl_enabled=False,
    hedge_mode=False,
):
    return {
        "active": active,
        "total_wallet_exposure_limit_ratio": 1.0 if active else 0.0,
        "max_positions": 1,
        "forced_mode": forced_mode,
        "hsl_enabled": hsl_enabled,
        "hsl_enabled_global": hsl_enabled,
        "hsl_enabled_override_symbols": [],
        "hsl_scope": "coin",
        "hedge_mode": hedge_mode,
        "coin_strategy_override_symbols": [],
        "coin_context_override_descriptions": [],
        "loss_gate_enabled": loss_gate_enabled,
        "loss_gate_max_drawdown_fraction": loss_gate_max_drawdown_fraction,
        "position_exposure_enforcer_enabled": enforcer_enabled,
        "position_exposure_enforcer_threshold_ratio": enforcer_threshold,
        "total_exposure_enforcer_enabled": total_enforcer,
        "total_exposure_enforcer_threshold_ratio": total_enforcer_threshold,
        "total_exposure_enforcer_policy": total_enforcer_policy,
        "unstuck_enabled": unstuck_enabled,
        "unstuck_loss_allowance_fraction": unstuck_loss_allowance_fraction,
        "unstuck_exposure_trigger_ratio": unstuck_exposure_trigger_ratio,
        "unstuck_ema_gating_enabled": unstuck_ema_gating_enabled,
        "entry_cooldown_minutes": cooldown,
        "entry_ema_gate_mode": "all",
        "entry_initial_ema_distance_fraction": 0.01,
        "entry_initial_qty_fraction": 0.02,
        "entry_reentry_qty_multiplier": 1.5,
        "close_qty_fraction": 0.25,
        "log_range_ema_span_minutes": 100.0,
        "log_range_ema_span_1h_candles": 200.0,
    }


def test_inspect_trailing_matches_current_entry_and_close_formulas():
    result = _inspect()

    we_ratio = 0.6 / 0.9
    entry_threshold_adjustment = 0.0033 * 2.0 + 0.007 * 10.0 + we_ratio * 0.5
    entry_retracement_adjustment = 0.0033 * 1.0 + 0.007 * 3.0 + we_ratio * 0.1
    close_threshold = 0.01 + we_ratio * -0.02 + 0.0033 * 1.0 + 0.007 * 2.0
    close_retracement_adjustment = 0.0033 * 4.0 + 0.007 * 5.0

    assert result["wallet_exposure_ratio"] == pytest.approx(we_ratio)
    assert result["entry"]["threshold_adjustment"]["effective"] == pytest.approx(
        entry_threshold_adjustment
    )
    assert result["entry"]["threshold_fraction"] == pytest.approx(
        0.02 + entry_threshold_adjustment
    )
    assert result["entry"]["retracement_fraction"] == pytest.approx(
        0.005 + entry_retracement_adjustment
    )
    assert result["close"]["threshold_fraction"] == pytest.approx(close_threshold)
    assert result["close"]["retracement_fraction"] == pytest.approx(
        0.004 + close_retracement_adjustment
    )


def test_long_geometry_distinguishes_confirmation_from_order_reference():
    result = _inspect()
    entry = result["entry"]
    threshold = entry["threshold_fraction"]
    retracement = entry["retracement_fraction"]
    threshold_price = 20.0 * (1.0 - threshold)

    assert entry["geometry"]["threshold_direction"] == "below"
    assert entry["geometry"]["retracement_direction"] == "above"
    assert entry["geometry"]["threshold_price"] == pytest.approx(threshold_price)
    assert entry["geometry"]["nominal_confirmation_price"] == pytest.approx(
        threshold_price * (1.0 + retracement)
    )
    assert entry["geometry"]["order_reference_price"] == pytest.approx(
        20.0 * (1.0 - threshold + retracement)
    )
    assert entry["geometry"]["nominal_confirmation_price"] != pytest.approx(
        entry["geometry"]["order_reference_price"]
    )


def test_short_reverses_entry_and_close_directions():
    result = _inspect("short")

    assert result["entry"]["geometry"]["threshold_direction"] == "above"
    assert result["entry"]["geometry"]["retracement_direction"] == "below"
    assert result["close"]["geometry"]["threshold_direction"] == "below"
    assert result["close"]["geometry"]["retracement_direction"] == "above"


def test_non_positive_retracement_reports_passive_mode():
    params = _params()
    disable_retracement(params, "entry")
    disable_retracement(params, "close")

    result = trailing_inspect.inspect_trailing(
        symbol="COIN",
        pside="long",
        position_size=None,
        position_price=20.0,
        wallet_exposure=0.6,
        effective_wallet_exposure_limit_ratio=0.9,
        log_range_ema_1m=0.007,
        log_range_ema_1h=0.0033,
        params=params,
        parameter_source="test",
    )

    assert result["entry"]["trailing_enabled"] is False
    assert result["entry"]["retracement_fraction"] == 0.0
    assert result["close"]["trailing_enabled"] is False
    assert result["close"]["retracement_fraction"] == 0.0
    report = trailing_inspect.render_report(result)
    assert report.count("trailing disabled") == 2
    assert report.count("Passive analytical reference") == 2


def test_extract_strategy_params_requires_canonical_trailing_martingale():
    config = {
        "live": {},
        "bot": {
            "long": {"strategy": {"trailing_martingale": _params()}},
            "portfolio": {"strategy_kind": "trailing_martingale"},
        },
    }

    assert trailing_inspect._extract_strategy_params(config, "long") == _params()
    config['bot']["portfolio"]['strategy_kind'] = "ema_anchor"
    with pytest.raises(ValueError, match="supports only"):
        trailing_inspect._extract_strategy_params(config, "long")


def test_main_json_applies_parameter_override(monkeypatch, capsys):
    monkeypatch.setattr(
        trailing_inspect,
        "load_parameter_source",
        lambda config_path, pside: (_params(), "test defaults"),
    )

    assert (
        trailing_inspect.main(
            [
                "--position-price",
                "20",
                "--wallet-exposure",
                "0.6",
                "--effective-wallet-exposure-limit-ratio",
                "0.9",
                "--entry-threshold-base-fraction",
                "0.03",
                "--json",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["entry"]["threshold_base_fraction"] == pytest.approx(0.03)
    assert payload["overridden_parameters"] == ["entry.threshold_base_fraction"]


def test_main_rejects_non_positive_effective_limit(monkeypatch, capsys):
    monkeypatch.setattr(
        trailing_inspect,
        "load_parameter_source",
        lambda config_path, pside: (_params(), "test defaults"),
    )

    assert (
        trailing_inspect.main(
            [
                "--position-price",
                "20",
                "--wallet-exposure",
                "0.6",
                "--effective-wallet-exposure-limit-ratio",
                "0",
            ]
        )
        == 2
    )
    assert "must be greater than zero" in capsys.readouterr().err


@pytest.mark.parametrize(
    "state_args",
    (
        ("--wallet-exposure", "0.6"),
        ("--effective-wallet-exposure-limit-ratio", "0.9"),
        ("--log-range-ema-1m", "0.01"),
    ),
)
def test_detailed_mode_requires_both_exposure_inputs(state_args, capsys):
    assert trailing_inspect.main([*state_args, "--json"]) == 2
    assert (
        "requires both --wallet-exposure and --effective-wallet-exposure-limit-ratio"
        in capsys.readouterr().err
    )


def test_detailed_mode_requires_explicit_position_price(capsys):
    assert (
        trailing_inspect.main(
            [
                "--wallet-exposure",
                "0.6",
                "--effective-wallet-exposure-limit-ratio",
                "0.9",
                "--json",
            ]
        )
        == 2
    )
    assert "requires an explicit --position-price" in capsys.readouterr().err


def test_overview_scenario_grid_uses_formulas_and_side_geometry():
    result = trailing_inspect.build_overview(
        sources={
            "long": {"params": _params(), "context": _context()},
            "short": {"params": _params(), "context": _context(active=False)},
        },
        parameter_source="test config",
        price_anchor=100.0,
    )

    assert result["mode"] == "overview"
    assert len(result["sides"]["long"]["scenarios"]) == 9
    normal_half = next(
        row
        for row in result["sides"]["long"]["scenarios"]
        if row["log_range_label"] == "normal" and row["exposure_ratio"] == 0.5
    )
    expected_entry_threshold = 0.02 + (0.0025 * 2.0 + 0.005 * 10.0 + 0.5 * 0.5)
    expected_close_threshold = 0.01 + 0.5 * -0.02 + 0.0025 * 1.0 + 0.005 * 2.0
    assert normal_half["entry"]["threshold_fraction"] == pytest.approx(expected_entry_threshold)
    assert normal_half["entry"]["geometry"]["threshold_price"] == pytest.approx(
        100.0 * (1.0 - expected_entry_threshold)
    )
    assert normal_half["close"]["threshold_fraction"] == pytest.approx(expected_close_threshold)

    short_row = result["sides"]["short"]["scenarios"][0]
    assert short_row["entry"]["geometry"]["threshold_price"] > 100.0
    assert short_row["close"]["geometry"]["threshold_price"] < 100.0
    assert "dormant parameters" in " ".join(
        result["sides"]["short"]["classification"]["overall_comments"]
    )


def test_extract_side_context_includes_global_and_risk_paths():
    config = {
        "live": {"modes": {"long": "p"}},
        "bot": {
            "portfolio": {
                "hedge_mode": False,
                "risk": {
                    "hsl": {"scope": "coin"},
                    "loss_realization": {
                        "memory_ema_span_minutes": 43200.0,
                        "loss_gate": {"enabled": True, "max_realized_drawdown_fraction": 0.05},
                    },
                },
            },
            "long": {
                "entry_cooldown": {
                    "base_duration_minutes": 2.0,
                    "min_duration_minutes": 0.0,
                    "max_duration_minutes": None,
                    "weights_minutes": {
                        "exposure_ratio": 0.0,
                        "adverse_directionality": 0.0,
                    },
                },
                "risk": {
                    "total_wallet_exposure_limit_ratio": 1.0,
                    "max_positions": 1,
                    "position_exposure_enforcer": {
                        "enabled": True,
                        'threshold_ratio': 0.8,
                    },
                    "total_exposure_enforcer": {
                        "enabled": True,
                        'threshold_ratio': 0.9,
                        "policy": "reduce_portfolio",
                    },
                    "hsl": {"enabled": False},
                    "unstuck": {
                        "enabled": True,
                        "loss_allowance_fraction": 0.02,
                        "exposure_trigger_ratio": 0.7,
                    },
                },
                "strategy": {
                    "trailing_martingale": {
                        **_params(),
                        "log_range_ema_span_minutes": 100.0,
                        "log_range_ema_span_1h_candles": 200.0,
                    },
                },
            },
        },
    }

    context = trailing_inspect._extract_side_context(config, "long")
    assert context["forced_mode"] == "panic"
    assert context["position_exposure_enforcer_enabled"] is True
    assert context["position_exposure_enforcer_threshold_ratio"] == pytest.approx(0.8)
    assert context["total_exposure_enforcer_enabled"] is True
    assert context["total_exposure_enforcer_threshold_ratio"] == pytest.approx(0.9)
    assert context["total_exposure_enforcer_policy"] == "reduce_portfolio"
    assert context["unstuck_enabled"] is True
    assert context["unstuck_loss_allowance_fraction"] == pytest.approx(0.02)
    assert context["unstuck_exposure_trigger_ratio"] == pytest.approx(0.7)
    assert context["unstuck_ema_gating_enabled"] is False
    assert context["loss_gate_enabled"] is True
    assert context["loss_gate_max_drawdown_fraction"] == pytest.approx(0.05)


def test_extract_side_context_uses_global_portfolio_hsl_and_loss_gate():
    from config.schema import get_expanded_config_prototype

    config = get_expanded_config_prototype()
    config["bot"]["portfolio"]["risk"]["hsl"].update(scope="portfolio", enabled=True)
    config["bot"]["long"]["risk"]["hsl"]["enabled"] = False
    config["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"] = {
        "enabled": True, "max_realized_drawdown_fraction": 0.125,
    }
    config["bot"]["long"]["risk"]["max_positions"] = 3.0
    config["bot"]["long"]["risk"]["unstuck"]["exposure_trigger_ratio"] = 0.75

    context = trailing_inspect._extract_side_context(config, "long")

    assert context["hsl_scope"] == "portfolio"
    assert context["hsl_enabled_global"] is True
    assert context["loss_gate_enabled"] is True
    assert context["loss_gate_max_drawdown_fraction"] == 0.125
    assert context["max_positions"] == 3
    assert context["unstuck_exposure_trigger_ratio"] == 0.75
    assert "total_exposure_entry_gate_enabled" not in context


def test_extract_side_context_reports_hsl_and_omitted_coin_strategy_overrides():
    config = {
        "live": {"modes": {"long": "normal"}},
        "bot": {
            "portfolio": {
                "hedge_mode": False,
                "risk": {
                    "hsl": {"scope": "coin"},
                    "loss_realization": {
                        "memory_ema_span_minutes": 43200.0,
                        "loss_gate": {"enabled": False},
                    },
                },
            },
            "long": {
                "entry_cooldown": {
                    "base_duration_minutes": 0.0,
                    "min_duration_minutes": 0.0,
                    "max_duration_minutes": None,
                    "weights_minutes": {
                        "exposure_ratio": 0.0,
                        "adverse_directionality": 0.0,
                    },
                },
                "risk": {
                    "total_wallet_exposure_limit_ratio": 1.0,
                    "max_positions": 1,
                    "hsl": {"enabled": False},
                    "unstuck": {"enabled": False},
                },
                "strategy": {
                    "trailing_martingale": {
                        **_params(),
                        "log_range_ema_span_minutes": 100.0,
                        "log_range_ema_span_1h_candles": 200.0,
                    },
                },
            },
        },
        "coin_overrides": {
            "XRP": {
                "live": {"modes": {"long": "manual"}},
                "bot": {
                    "long": {
                        "risk": {"hsl": {"enabled": True}},
                        "entry_cooldown": {"base_duration_minutes": 9.0},
                        "strategy": {
                            "trailing_martingale": {
                                "entry": {"threshold_base_fraction": 0.2}
                            }
                        },
                    }
                },
            },
            "DOGE": {"bot": {"long": {"risk": {"hsl": {"enabled": False}}}}},
        },
    }

    context = trailing_inspect._extract_side_context(config, "long")

    assert context["hsl_enabled"] is True
    assert context["hsl_enabled_global"] is False
    assert context["hsl_enabled_override_symbols"] == ["XRP"]
    assert context["hsl_scope"] == "coin"
    assert context["coin_strategy_override_symbols"] == ["XRP"]
    assert context["coin_context_override_descriptions"] == [
        "DOGE (bot.long.risk)",
        "XRP (bot.long.entry_cooldown, bot.long.risk, live.modes.long)",
    ]


def test_overview_marks_hsl_runtime_paths_and_coin_override_omission():
    context = _context(hsl_enabled=True)
    context["coin_strategy_override_symbols"] = ["XRP"]
    context["coin_context_override_descriptions"] = [
        "XRP (bot.long.risk, live.modes.long)"
    ]
    result = trailing_inspect.build_overview(
        sources={"long": {"params": _params(), "context": context}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.0, 0.0),),
        exposure_ratios=(0.5,),
    )

    side = result["sides"]["long"]
    assert "HSL-dependent" in trailing_inspect._scenario_rows(side, "entry")[0][-1]
    assert "HSL-dependent" in trailing_inspect._scenario_rows(side, "close")[0][-1]
    comments = " ".join(side["classification"]["overall_comments"])
    assert "offline config report cannot know the current HSL permission or cooldown" in comments
    assert "explicitly omitted from these tables" in comments
    assert "non-strategy runtime overrides are also omitted" in comments
    assert "XRP" in comments


@pytest.mark.parametrize("forced_mode", ("panic", "manual"))
def test_hsl_runtime_precedes_static_forced_mode_labels(forced_mode):
    result = trailing_inspect.build_overview(
        sources={
            "long": {
                "params": _params(),
                "context": _context(
                    hsl_enabled=True,
                    forced_mode=forced_mode,
                    enforcer_enabled=True,
                    enforcer_threshold=0.4,
                ),
            }
        },
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.0, 0.0),),
        exposure_ratios=(0.5,),
    )

    side = result["sides"]["long"]
    entry_path = trailing_inspect._scenario_rows(side, "entry")[0][-1]
    close_path = trailing_inspect._scenario_rows(side, "close")[0][-1]
    assert entry_path == f"HSL-dependent / {forced_mode} fallback blocks entry / portfolio-dependent"
    assert close_path == f"WEL-first / HSL-dependent / {forced_mode} fallback"
    comments = " ".join(side["classification"]["overall_comments"])
    assert "HSL runtime state has precedence" in comments
    assert "Both tables below are dormant" not in comments


def test_extract_side_context_translates_invalid_forced_mode_to_value_error():
    config = {
        "live": {"modes": {"long": "not-a-mode"}},
        "bot": {
            "portfolio": {
                "hedge_mode": False,
                "risk": {
                    "hsl": {"scope": "coin"},
                    "loss_realization": {
                        "memory_ema_span_minutes": 43200.0,
                        "loss_gate": {"enabled": False},
                    },
                },
            },
            "long": {
                "risk": {
                    "total_wallet_exposure_limit_ratio": 1.0,
                    "max_positions": 1,
                    "hsl": {"enabled": False},
                    "unstuck": {"enabled": False},
                },
                "strategy": {
                    "trailing_martingale": {
                        **_params(),
                        "log_range_ema_span_minutes": 100.0,
                        "log_range_ema_span_1h_candles": 200.0,
                    },
                },
            },
        },
    }

    with pytest.raises(ValueError, match="invalid live.modes.long"):
        trailing_inspect._extract_side_context(config, "long")


@pytest.mark.parametrize(
    ("forced_mode", "expected"),
    (
        ("panic", "immediate panic close"),
        ("manual", "emits no strategy orders"),
        ("tp_only", "RE-ENTRY / ADD table is dormant and the CLOSE table applies"),
        ("graceful_stop", "blocks a new initial entry while flat"),
    ),
)
def test_overview_explains_global_forced_mode(forced_mode, expected):
    result = trailing_inspect.build_overview(
        sources={
            "long": {
                "params": _params(),
                "context": _context(forced_mode=forced_mode),
            }
        },
        parameter_source="test config",
        price_anchor=100.0,
    )

    comments = " ".join(result["sides"]["long"]["classification"]["overall_comments"])
    assert f"Global forced mode '{forced_mode}'" in comments
    assert expected in comments
    assert "Long is enabled" not in comments


def test_overview_marks_position_enforcer_before_close_geometry():
    result = trailing_inspect.build_overview(
        sources={
            "long": {
                "params": _params(),
                "context": _context(enforcer_enabled=True, enforcer_threshold=0.8),
            }
        },
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.005, 0.0025),),
        exposure_ratios=(0.5, 0.8, 0.9),
    )

    scenarios = result["sides"]["long"]["scenarios"]
    at_threshold = next(row for row in scenarios if row["exposure_ratio"] == 0.8)
    above_threshold = next(row for row in scenarios if row["exposure_ratio"] == 0.9)
    assert at_threshold["close"]["preceded_by"] is None
    assert above_threshold["close"]["preceded_by"] == "position_exposure_enforcer"
    assert (
        above_threshold["close"]["post_reduction_geometry"]
        == "requires_runtime_sizing_inputs"
    )

    report = trailing_inspect.render_overview(result)
    assert "Position-exposure enforcement is enabled at 80% WE / effective WEL" in report
    assert "WEL-first" in report
    assert "Expanded close generation simulates that reduction" in report
    assert "strategy closes recomputed at the lower exposure" in report
    assert "remains relevant" in report
    assert "post-WE varies" in report
    assert "post-reduction prices cannot be inferred" in report


def test_overview_marks_entries_portfolio_dependent_under_unconditional_cap():
    result = trailing_inspect.build_overview(
        sources={
            "long": {
                "params": _params(),
                "context": _context(),
            }
        },
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.005, 0.0025),),
        exposure_ratios=(0.5, 1.0),
    )

    report = trailing_inspect.render_overview(result)
    assert "side total-exposure entry cap applies unconditionally" in report
    assert "portfolio-dependent" in report
    assert "may crop or remove the order" in report
    assert "exposure-capped" in report


def test_overview_marks_closes_account_dependent_when_total_enforcer_enabled():
    result = trailing_inspect.build_overview(
        sources={
            "long": {
                "params": _params(),
                "context": _context(
                    total_enforcer=True,
                    total_enforcer_threshold=0.85,
                    total_enforcer_policy="reduce_overweight",
                ),
            }
        },
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.005, 0.0025),),
        exposure_ratios=(0.5,),
    )

    report = trailing_inspect.render_overview(result)
    assert "total-exposure enforcer is enabled at 85% of side TWEL" in report
    assert "policy 'reduce_overweight'" in report
    assert "TWEL-dependent" in report
    assert "may contribute a TWEL repair candidate" in report
    assert "requires full same-side portfolio state" in report


def test_overview_marks_unstuck_and_realized_loss_close_dependencies():
    result = trailing_inspect.build_overview(
        sources={
            "long": {
                "params": _params(),
                "context": _context(
                    unstuck_enabled=True,
                    unstuck_loss_allowance_fraction=0.02,
                    unstuck_exposure_trigger_ratio=0.7,
                    loss_gate_enabled=True,
                    loss_gate_max_drawdown_fraction=0.05,
                ),
            }
        },
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.005, 0.0025),),
        exposure_ratios=(0.8,),
    )

    report = trailing_inspect.render_overview(result)
    assert "Auto-unstuck sizes eligible closes toward the exposure trigger" in report
    assert "loss allowance 2%" in report
    assert "position threshold 70%" in report
    assert "unstuck-dependent" in report
    assert "EMA gating is disabled" in report
    assert "realized-loss gate is active at a maximum remembered drawdown ratio of 5%" in report
    assert "PnL-gated" in report
    assert "projected batch PnL" in report


def test_unstuck_requires_positive_threshold():
    context = _context(
        unstuck_enabled=True,
        unstuck_loss_allowance_fraction=0.02,
        unstuck_exposure_trigger_ratio=0.0,
    )
    result = trailing_inspect.build_overview(
        sources={"long": {"params": _params(), "context": context}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.0, 0.0),),
        exposure_ratios=(0.5,),
    )

    side = result["sides"]["long"]
    assert trailing_inspect._unstuck_active(context) is False
    assert "unstuck-dependent" not in trailing_inspect._scenario_rows(side, "close")[0][-1]
    assert "position threshold is non-positive" in trailing_inspect.render_overview(result)


def test_unstuck_runtime_label_requires_exposure_strictly_above_threshold():
    result = trailing_inspect.build_overview(
        sources={
            "long": {
                "params": _params(),
                "context": _context(
                    unstuck_enabled=True,
                    unstuck_loss_allowance_fraction=0.02,
                    unstuck_exposure_trigger_ratio=0.7,
                ),
            }
        },
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.0, 0.0),),
        exposure_ratios=(0.5, 0.7, 0.7001),
    )

    paths = {
        row["exposure_ratio"]: trailing_inspect._scenario_rows(
            {**result["sides"]["long"], "scenarios": [row]}, "close"
        )[0][-1]
        for row in result["sides"]["long"]["scenarios"]
    }
    assert "unstuck-dependent" not in paths[0.5]
    assert "unstuck-dependent" not in paths[0.7]
    assert "unstuck-dependent" in paths[0.7001]


@pytest.mark.parametrize("ema_gating_enabled", (False, True))
def test_unstuck_explanation_honors_ema_gating_toggle(ema_gating_enabled):
    result = trailing_inspect.build_overview(
        sources={
            "long": {
                "params": _params(),
                "context": _context(
                    unstuck_enabled=True,
                    unstuck_loss_allowance_fraction=0.02,
                    unstuck_exposure_trigger_ratio=0.7,
                    unstuck_ema_gating_enabled=ema_gating_enabled,
                ),
            }
        },
        parameter_source="test config",
        price_anchor=100.0,
    )

    report = trailing_inspect.render_overview(result)
    expected = "EMA gating is enabled" if ema_gating_enabled else "EMA gating is disabled"
    assert expected in report


def test_overview_without_config_marks_runtime_context_unknown():
    result = trailing_inspect.build_overview(
        sources={"long": {"params": _params(), "context": None}},
        parameter_source="Rust-owned defaults",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.005, 0.0025),),
        exposure_ratios=(0.5,),
    )

    report = trailing_inspect.render_overview(result)
    assert "only strategy defaults are known" in report
    assert report.count("context unknown") >= 3
    assert "runtime-path labels are intentionally marked" in report


def test_overview_separates_initial_entry_and_describes_close_qty_basis():
    result = trailing_inspect.build_overview(
        sources={"long": {"params": _params(), "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
    )

    report = trailing_inspect.render_overview(result)
    assert "RE-ENTRY / ADD" in report
    assert "reaches at least 80% of the calculated initial-entry quantity" in report
    assert "below that 80% boundary, it submits a partial initial entry" in report
    assert "one-way mode" in report
    assert "permit only one initial side" in report
    assert "Both initial paths bypass trailing threshold/retracement" in report
    assert "allowed full-position size × 25.00%" in report
    assert "adds any current position size above that allowed full size" in report


def test_overview_marks_entry_exposure_cap_with_exact_rust_boundaries():
    trailing = trailing_inspect.build_overview(
        sources={"long": {"params": _params(), "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.005, 0.0025),),
        exposure_ratios=(0.999, 1.0),
    )
    trailing_rows = trailing["sides"]["long"]["scenarios"]
    assert trailing_rows[0]["entry"]["inactive_reason"] is None
    assert trailing_rows[1]["entry"]["inactive_reason"] == "exposure_cap"
    assert "exposure-capped" in trailing_inspect.render_overview(trailing)

    passive_params = _params()
    disable_retracement(passive_params, "entry")
    passive = trailing_inspect.build_overview(
        sources={"long": {"params": passive_params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.005, 0.0025),),
        exposure_ratios=(0.999,),
    )
    assert passive["sides"]["long"]["scenarios"][0]["entry"]["inactive_reason"] == "exposure_cap"


def test_overview_marks_long_threshold_at_100_percent_unreachable():
    params = _params()
    params["entry"]["threshold_base_fraction"] = 1.0
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.0, 0.0),),
        exposure_ratios=(0.0,),
    )

    row = result["sides"]["long"]["scenarios"][0]
    assert row["entry"]["inactive_reason"] == "unreachable_long_threshold"
    report = trailing_inspect.render_overview(result)
    assert "unreachable" in report
    assert "threshold of at least 100%" in report
    assert "positive market cannot cross the trailing target" in report


def test_overview_marks_short_close_threshold_at_100_percent_unreachable():
    params = _params()
    params["close"]["threshold_base_fraction"] = 1.0
    params["close"]["threshold_exposure_ratio_slope"] = 0.0
    params["close"]["threshold_log_range_1m_slope"] = 0.0
    params["close"]["threshold_log_range_1h_slope"] = 0.0
    result = trailing_inspect.build_overview(
        sources={"short": {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.0, 0.0),),
        exposure_ratios=(0.0,),
    )

    row = result["sides"]["short"]["scenarios"][0]
    assert row["close"]["inactive_reason"] == "unreachable_short_threshold"
    report = trailing_inspect.render_overview(result)
    assert "unreachable" in report
    assert "short CLOSE row" in report
    assert "positive market cannot satisfy the trailing threshold" in report


def test_wel_reducer_precedes_unreachable_short_strategy_close():
    params = _params()
    params["close"].update(
        {
            "threshold_base_fraction": 1.0,
            "threshold_exposure_ratio_slope": 0.0,
            "threshold_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
        }
    )
    result = trailing_inspect.build_overview(
        sources={
            "short": {
                "params": params,
                "context": _context(enforcer_enabled=True, enforcer_threshold=0.8),
            }
        },
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.0, 0.0),),
        exposure_ratios=(0.9,),
    )

    side = result["sides"]["short"]
    row = side["scenarios"][0]["close"]
    table_row = trailing_inspect._scenario_rows(side, "close")[0]
    assert row["inactive_reason"] == "unreachable_short_threshold"
    assert row["preceded_by"] == "position_exposure_enforcer"
    assert table_row[4] == "post-WE varies"
    assert table_row[6:8] == ["post-WE varies"] * 2
    assert table_row[-1] == "WEL-first / strategy unreachable"


@pytest.mark.parametrize(
    ("pside", "kind", "inactive_reason"),
    (
        ("short", "entry", "unreachable_short_retracement"),
        ("long", "close", "unreachable_long_retracement"),
    ),
)
def test_overview_marks_100_percent_retracement_unreachable(
    pside, kind, inactive_reason
):
    params = _params()
    params[kind]["retracement_base_fraction"] = 1.0
    params[kind]["retracement_log_range_1m_slope"] = 0.0
    params[kind]["retracement_log_range_1h_slope"] = 0.0
    if kind == "entry":
        params[kind]["retracement_exposure_ratio_slope"] = 0.0
    result = trailing_inspect.build_overview(
        sources={pside: {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("normal", 0.0, 0.0),),
        exposure_ratios=(0.0,),
    )

    side = result["sides"][pside]
    row = side["scenarios"][0][kind]
    assert row["inactive_reason"] == inactive_reason
    assert trailing_inspect._scenario_rows(side, kind)[0][-1].endswith("unreachable")
    assert "retracement of at least 100%" in trailing_inspect.render_overview(result)


def test_overview_qualifies_full_position_passive_close_sizing():
    params = _params()
    disable_retracement(params, "close")
    params["close"]["threshold_exposure_ratio_slope"] = 0.0
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
    )

    comments = " ".join(result["sides"]["long"]["classification"]["overall_comments"])
    assert "ignores the configured close quantity percentage" in comments
    assert "targets the full remaining position" in comments
    assert "allowed full-position size × 25.00%" not in comments


def test_inspect_rejects_non_finite_derived_geometry():
    with pytest.raises(ValueError, match=r"derived value result\..* is not finite"):
        trailing_inspect.inspect_trailing(
            symbol="COIN",
            pside="long",
            position_size=None,
            position_price=100.0,
            wallet_exposure=0.5,
            effective_wallet_exposure_limit_ratio=1.0,
            log_range_ema_1m=1e308,
            log_range_ema_1h=0.0,
            params=_params(),
            parameter_source="test",
        )


@pytest.mark.parametrize("json_args", ((), ("--json",)))
def test_main_reports_derived_overflow_without_traceback(monkeypatch, capsys, json_args):
    monkeypatch.setattr(
        trailing_inspect,
        "load_overview_sources",
        lambda config_path, psides: (
            {pside: {"params": _params(), "context": _context()} for pside in psides},
            "test config",
        ),
    )

    assert (
        trailing_inspect.main(
            [
                "--side",
                "long",
                "--log-range-scenarios",
                "huge:1e308:0",
                *json_args,
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error: derived value" in captured.err
    assert "is not finite" in captured.err
    assert "Traceback" not in captured.err


def test_overview_qualifies_immediate_close_by_trailing_mode():
    result = trailing_inspect.build_overview(
        sources={"long": {"params": _params(), "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
    )

    report = trailing_inspect.render_overview(result)
    assert "With close trailing enabled, a non-positive threshold is immediate" in report
    assert "With close trailing disabled, the row is passive" in report
    assert "no extrema or reversal confirmation participate" in report


@pytest.mark.parametrize(
    ("cooldown", "expected"),
    [
        (0.0, "full recursive entry ladder simultaneously"),
        (5.0, "waits 5 minutes after an entry fill"),
    ],
)
def test_overview_explains_passive_entry_ladder_and_cooldown(cooldown, expected):
    params = _params()
    disable_retracement(params, "entry")
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context(cooldown=cooldown)}},
        parameter_source="test config",
        price_anchor=100.0,
    )

    comments = " ".join(result["sides"]["long"]["classification"]["entry_comments"])
    assert expected in comments


def test_overview_qualifies_negative_passive_threshold_touch_clamp():
    params = _params()
    disable_retracement(params, "entry")
    params["entry"].update(threshold_base_fraction=-0.1, threshold_exposure_ratio_slope=0.0,
                           threshold_log_range_1m_slope=0.0, threshold_log_range_1h_slope=0.0)
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context(cooldown=0.0)}},
        parameter_source="test config",
        price_anchor=100.0,
    )

    comments = " ".join(result["sides"]["long"]["classification"]["entry_comments"])
    assert "only one market-touch rung when" in comments
    assert "if that clamp does not bind" in comments
    assert "cannot know which case applies" in comments
    assert "full recursive entry ladder simultaneously" not in comments


def test_zero_passive_threshold_reports_touch_and_ema_clamp():
    params = _params()
    disable_retracement(params, "entry")
    params["entry"].update(threshold_base_fraction=0.0, threshold_exposure_ratio_slope=0.0,
                           threshold_log_range_1m_slope=0.0, threshold_log_range_1h_slope=0.0)
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context(cooldown=0.0)}},
        parameter_source="test config",
        price_anchor=100.0,
    )

    comments = " ".join(result["sides"]["long"]["classification"]["entry_comments"])
    assert "clamps the first add to bid/ask" in comments
    assert "enabled re-entry EMA gate may push it" in comments
    assert "one touch/EMA-clamped rung is emitted" in comments
    assert "at-position rung" not in comments


def test_main_positional_config_defaults_to_overview_and_accepts_price_anchor(
    monkeypatch, capsys
):
    monkeypatch.setattr(
        trailing_inspect,
        "load_overview_sources",
        lambda config_path, psides: (
            {
                pside: {"params": _params(), "context": _context()}
                for pside in psides
            },
            f"config {config_path}",
        ),
    )

    assert (
        trailing_inspect.main(
            ["config.json", "--side", "long", "--price-anchor", "250", "--json"]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "overview"
    assert payload["price_anchor"] == pytest.approx(250.0)
    assert list(payload["sides"]) == ["long"]


def test_render_overview_includes_formula_caveats_and_scenario_prices():
    result = trailing_inspect.build_overview(
        sources={"long": {"params": _params(), "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
    )

    report = trailing_inspect.render_overview(result)
    assert "Entry distance = base + max(0" in report
    assert "Close threshold = base +" in report
    assert "R confirm*" in report
    assert "Order ref*" in report
    assert "Trailing extrema reset after every fill" in report


def test_overview_single_custom_scenario_does_not_invent_sensitivity_comparison():
    result = trailing_inspect.build_overview(
        sources={"long": {"params": _params(), "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("stress", 0.02, 0.01),),
        exposure_ratios=(0.75,),
    )

    classification = result["sides"]["long"]["classification"]
    assert classification["entry_headline"].startswith("one log-range scenario shown")
    assert classification["basis"] == "Headlines use 'stress' log-range at 75% WE/WEL."
    assert "Only one exposure ratio is shown" in " ".join(classification["entry_comments"])


def test_overview_sizing_description_matches_current_position_formula():
    result = trailing_inspect.build_overview(
        sources={"long": {"params": _params(), "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
    )

    comments = " ".join(result["sides"]["long"]["classification"]["overall_comments"])
    assert "current absolute position size × 1.5" in comments
    assert "initial exposure slice converted to quantity at the re-entry order price" in comments
    assert "lower re-entry price therefore produces a larger quantity floor" in comments
    assert "minimum-quantity, rounding, and exposure-cropping rules" in comments
    assert "previous fill" not in comments


def test_overview_explains_protective_reducer_consolidation():
    result = trailing_inspect.build_overview(
        sources={
            "long": {
                "params": _params(),
                "context": _context(
                    enforcer_enabled=True,
                    total_enforcer=True,
                    unstuck_enabled=True,
                    unstuck_loss_allowance_fraction=0.02,
                    unstuck_exposure_trigger_ratio=0.7,
                ),
            }
        },
        parameter_source="test config",
        price_anchor=100.0,
    )

    report = trailing_inspect.render_overview(result)
    assert "at most one protective reducer per coin and position side" in report
    assert "Panic has precedence" in report
    assert "largest loss-admissible candidate" in report


def test_log_range_sensitivity_includes_retracement_changes():
    params = _params()
    for kind in ("entry", "close"):
        params[kind]["threshold_log_range_1m_slope"] = 0.0
        params[kind]["threshold_log_range_1h_slope"] = 0.0
        params[kind]["retracement_log_range_1m_slope"] = 100.0
        params[kind]["retracement_log_range_1h_slope"] = 100.0
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
    )

    classification = result["sides"]["long"]["classification"]
    assert classification["entry_headline"].startswith("very strong log-range sensitivity")
    assert classification["close_headline"].startswith("very strong log-range sensitivity")


def test_log_range_sensitivity_selects_extremes_independent_of_input_order():
    params = _params()
    params["entry"]["threshold_log_range_1m_slope"] = 20.0
    params["entry"]["threshold_log_range_1h_slope"] = 20.0
    params["entry"]["retracement_log_range_1m_slope"] = 0.0
    params["entry"]["retracement_log_range_1h_slope"] = 0.0
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(
            ("quiet", 0.001, 0.0005),
            ("extreme", 0.05, 0.025),
            ("normal", 0.005, 0.0025),
        ),
    )

    headline = result["sides"]["long"]["classification"]["entry_headline"]
    assert headline.startswith("very strong log-range sensitivity")
    assert "sensitivity spans all 3 displayed scenarios" in result["sides"]["long"][
        "classification"
    ]["basis"]


def test_log_range_sensitivity_includes_effective_middle_extreme():
    params = _params()
    params["entry"].update(
        {
            "threshold_log_range_1m_slope": 20.0,
            "threshold_log_range_1h_slope": 0.0,
            "retracement_log_range_1m_slope": 0.0,
            "retracement_log_range_1h_slope": 0.0,
        }
    )
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(
            ("quiet", 0.0, 0.0),
            ("large 1m effect", 0.05, 0.0),
            ("larger summed log-range", 0.0, 0.06),
        ),
    )

    headline = result["sides"]["long"]["classification"]["entry_headline"]
    assert headline.startswith("very strong log-range sensitivity")


@pytest.mark.parametrize(("pside", "expected_reference"), [("long", 98.0), ("short", 102.0)])
def test_passive_negative_close_threshold_keeps_rust_analytical_reference(
    pside, expected_reference
):
    params = _params()
    disable_retracement(params, "close")
    params["close"].update(
        {
            "threshold_base_fraction": -0.02,
            "threshold_exposure_ratio_slope": 0.0,
            "threshold_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
        }
    )
    result = trailing_inspect.build_overview(
        sources={pside: {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("only", 0.0, 0.0),),
        exposure_ratios=(0.0,),
    )

    close = result["sides"][pside]["scenarios"][0]["close"]
    assert close["geometry"]["threshold_price"] is None
    assert close["geometry"]["passive_reference_price"] == pytest.approx(expected_reference)
    table_row = trailing_inspect._scenario_rows(result["sides"][pside], "close")[0]
    assert table_row[4] == "n/a"
    assert table_row[7] == f"{expected_reference:.4f}"
    headline = result["sides"][pside]["classification"]["close_headline"]
    assert "passive" in headline
    assert "immediate" not in headline


def test_negative_threshold_exposure_change_uses_absolute_distance():
    params = _params()
    disable_retracement(params, "close")
    params["close"].update(
        {
            "threshold_base_fraction": -0.02,
            "threshold_exposure_ratio_slope": -0.1,
            "threshold_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
        }
    )
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("only", 0.0, 0.0),),
        exposure_ratios=(0.0, 0.9),
    )

    comments = " ".join(result["sides"]["long"]["classification"]["close_comments"])
    assert "widens the absolute close threshold distance from 2.0000% to 11.0000%" in comments
    assert "narrows the close threshold" not in comments


@pytest.mark.parametrize(
    ("pside", "expected_reference"), [("long", 102.0), ("short", 98.0)]
)
def test_passive_negative_entry_threshold_keeps_rust_analytical_reference(
    pside, expected_reference
):
    params = _params()
    disable_retracement(params, "entry")
    params["entry"].update(
        {
            "threshold_base_fraction": -0.02,
            "threshold_exposure_ratio_slope": 0.0,
            "threshold_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
        }
    )
    result = trailing_inspect.build_overview(
        sources={pside: {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("only", 0.0, 0.0),),
        exposure_ratios=(0.0,),
    )

    entry = result["sides"][pside]["scenarios"][0]["entry"]
    assert entry["threshold_fraction"] == pytest.approx(-0.02)
    assert entry["geometry"]["threshold_price"] is None
    assert entry["geometry"]["passive_reference_price"] == pytest.approx(expected_reference)
    table_row = trailing_inspect._scenario_rows(result["sides"][pside], "entry")[0]
    assert table_row[4] == "n/a"
    assert table_row[7] == f"{expected_reference:.4f}"
    headline = result["sides"][pside]["classification"]["entry_headline"]
    assert "passive" in headline
    assert "immediate" not in headline


def test_trailing_negative_entry_threshold_skips_threshold_gate():
    params = _params()
    params["entry"].update(
        {
            "retracement_base_fraction": 0.01,
            "threshold_base_fraction": -0.02,
            "threshold_exposure_ratio_slope": 0.0,
            "threshold_log_range_1m_slope": 0.0,
            "threshold_log_range_1h_slope": 0.0,
        }
    )

    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("only", 0.0, 0.0),),
        exposure_ratios=(0.0,),
    )

    entry = result["sides"]["long"]["scenarios"][0]["entry"]
    assert entry["trailing_enabled"] is True
    assert entry["threshold_base_fraction"] == -0.02
    assert entry["threshold_fraction"] == -0.02
    assert entry["geometry"]["threshold_price"] is None


def test_scenario_prices_preserve_precision_for_small_anchor():
    result = trailing_inspect.build_overview(
        sources={"long": {"params": _params(), "context": _context()}},
        parameter_source="test config",
        price_anchor=0.00001,
        log_range_scenarios=(("only", 0.005, 0.0025),),
        exposure_ratios=(0.5,),
    )

    row = trailing_inspect._scenario_rows(result["sides"]["long"], "entry")[0]
    for price in (row[4], row[6], row[7]):
        assert price != "0.0000"
        assert float(price) > 0.0


def test_scenario_inputs_preserve_small_custom_values():
    params = _params()
    params["entry"]["threshold_log_range_1m_slope"] = 100_000.0
    params["entry"]["threshold_exposure_ratio_slope"] = 100.0
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": _context()}},
        parameter_source="test config",
        price_anchor=100.0,
        log_range_scenarios=(("zero", 0.0, 0.0), ("tiny", 0.00001, 0.0)),
        exposure_ratios=(0.0, 0.004),
    )

    rows = trailing_inspect._scenario_rows(result["sides"]["long"], "entry")
    assert {row[1] for row in rows} == {"0/0%", "0.001/0%"}
    assert {row[2] for row in rows} == {"0%", "0.4%"}
    assert len({row[3] for row in rows}) == 4


def test_overview_rejects_duplicate_log_range_scenario_labels():
    with pytest.raises(ValueError, match="duplicate log-range scenario label.*same"):
        trailing_inspect.build_overview(
            sources={"long": {"params": _params(), "context": _context()}},
            parameter_source="test config",
            price_anchor=100.0,
            log_range_scenarios=(
                ("same", 0.001, 0.0005),
                ("same", 0.02, 0.01),
            ),
        )


@pytest.mark.parametrize(
    "base,floor,ceiling,weight,expected,absent",
    [
        (0, 5, None, 0, "waits 5 minutes", "full recursive entry ladder simultaneously"),
        (5, 0, 0, 0, "full recursive entry ladder simultaneously", "cooldown is positive"),
        (0, 0, 30, 10, "effective entry cooldown is state-dependent", "full recursive entry ladder simultaneously"),
        (5, 0, 30, 10, "effective entry cooldown is state-dependent", "waits 5 minutes"),
        (0, 5, 5, 10, "waits 5 minutes", "state-dependent"),
    ],
)
def test_overview_describes_effective_cooldown(base, floor, ceiling, weight, expected, absent):
    from config import get_template_config, prepare_config

    cfg = get_template_config()
    cfg["bot"]["long"].setdefault("entry_cooldown", {}).update(
        base_duration_minutes=base, min_duration_minutes=floor, max_duration_minutes=ceiling,
        weights_minutes={"exposure_ratio": weight, "adverse_directionality": 0.0},
    )
    cfg = prepare_config(cfg, verbose=False)
    context = trailing_inspect._extract_side_context(cfg, "long")
    params = _params()
    disable_retracement(params, "entry")
    result = trailing_inspect.build_overview(
        sources={"long": {"params": params, "context": context}},
        parameter_source="test config", price_anchor=100.0,
    )
    comments = " ".join(result["sides"]["long"]["classification"]["entry_comments"])
    assert expected in comments
    assert absent not in comments


def test_overview_exports_fractional_ema_horizons_with_explicit_units(tmp_path, capsys):
    from config.schema import get_template_config

    source = get_template_config()
    strategy = source["bot"]["long"].setdefault("strategy", {}).setdefault("trailing_martingale", {})
    strategy["log_range_ema_span_minutes"] = 31.5
    strategy["log_range_ema_span_1h_candles"] = 4.25
    path = tmp_path / "config.json"
    path.write_text(json.dumps(source))
    original = path.read_bytes()
    assert trailing_inspect.main([str(path), "--side", "long", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    context = result["sides"]["long"]["context"]
    assert context["log_range_ema_span_minutes"] == 31.5
    assert context["log_range_ema_span_1h_candles"] == 4.25
    assert not {"volatility_ema_span_1m", "volatility_ema_span_1h"} & context.keys()
    report = trailing_inspect.render_overview(result)
    assert "31.5 minutes" in report
    assert "4.25 one-hour candles" in report
    assert path.read_bytes() == original


@pytest.mark.parametrize("stem,section,leaf", [
    ("entry-threshold", "entry", "threshold_exposure_ratio_slope"),
    ("entry-retracement", "entry", "retracement_exposure_ratio_slope"),
    ("close-threshold", "close", "threshold_exposure_ratio_slope"),
])
def test_exposure_slope_flags_reach_the_actual_parameter_override(stem, section, leaf):
    parser = trailing_inspect.build_parser()
    args = parser.parse_args([f"--{stem}-exposure-ratio-slope", "0.375"])
    params, _ = trailing_inspect.load_parameter_source(None, "long")
    changed = trailing_inspect.apply_parameter_overrides(params, args)
    assert params[section][leaf] == 0.375
    assert len(changed) == 1 and leaf in changed[0]
    with pytest.raises(SystemExit):
        parser.parse_args([f"--{stem}-we-weight", "0.375"])
