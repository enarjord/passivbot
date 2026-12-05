"""Canonical policy transport into the real native simulator; no network I/O."""

from config.universe import set_side_universe_sources
from hsl_fixture import set_risk_memory_spans

from copy import deepcopy

import numpy as np
import pytest

from backtest import prep_backtest_args, build_backtest_payload
from config import prepare_config
from config.hsl import generated_template
from config.schema import get_expanded_config_prototype


@pytest.fixture(autouse=True)
def real_extension():
    import passivbot_rust

    assert not getattr(passivbot_rust, "__is_stub__", False)


def inputs(mode="coin"):
    cfg = generated_template(get_expanded_config_prototype(), mode)
    set_side_universe_sources(cfg, 'approved_coins', {'long': ['AAA'], 'short': []})
    set_side_universe_sources(cfg, 'ignored_coins', {'long': [], 'short': []})
    set_risk_memory_spans(cfg, 1440.0)
    cfg["backtest"]["starting_balance"] = 1000.0
    cfg["backtest"]["btc_collateral_target_ratio"] = 0.0
    cfg["backtest"]["limit_order_fill_buffer_fraction"] = 0.0
    cfg["optimize"]["bounds"] = {}
    for side in ("long", "short"):
        cfg["bot"][side]["enabled"] = True
        cfg["bot"][side]["universe"]["minimum_coin_age_days"] = 0.0
        cfg["bot"][side]["risk"]["hsl"].update(enabled=False)
        cfg["bot"][side]["risk"].update(max_positions=1, total_wallet_exposure_limit_ratio=1)
        # The fixture isolates HSL on a short history with a fixed entry cooldown.
        cfg["bot"][side]["entry_cooldown"].update(
            base_duration_minutes=24.1,
            min_duration_minutes=0.0,
            max_duration_minutes=None,
            weights_minutes={"adverse_directionality": 0.0, "exposure_ratio": 0.0},
        )
        cfg["bot"][side]["forager"]["score_weights"]["rms_directionality"] = 0.0
        # This minute-scale HSL fixture starts trading before an hourly candle
        # exists. Its strategy does not consume hourly volatility.
        strategy = cfg["bot"][side]["strategy"]["trailing_martingale"]
        for branch in ("entry", "close"):
            strategy[branch]["threshold_log_range_1h_slope"] = 0.0
            strategy[branch]["retracement_log_range_1h_slope"] = 0.0
    active = cfg["bot"]["portfolio"]["risk"]["hsl"] if mode == "portfolio" else cfg["bot"]["long"]["risk"]["hsl"]
    active.update(
        enabled=True,
        drawdown_threshold_fraction=0.01,
        drawdown_fraction_ema_span_minutes=1.5,
        cooldown_after_red_minutes=10,
        panic_close_order_type="market",
    )
    cfg = prepare_config(cfg, verbose=False, target="canonical", runtime=None)
    cfg["backtest"]["coins"] = {"binance": ["AAA"]}
    n = 160
    marks = np.concatenate([np.full(40, 100.0), np.linspace(100, 30, n - 40)])
    candles = np.array([[[p * 1.01, p * 0.99, p, 1000.0]] for p in marks])
    mss = {
        "AAA": dict(
            qty_step=0.001,
            price_step=0.01,
            min_qty=0.001,
            min_cost=1.0,
            c_mult=1.0,
            maker=0.0002,
            taker=0.0005,
            exchange="binance",
        )
    }
    return cfg, mss, candles


def payload(mode="coin", cfg=None, mss=None):
    base, markets, candles = inputs(mode)
    bot, strategy, exchange, params = prep_backtest_args(
        cfg or base, mss or markets, "binance"
    )
    params.update(
        first_timestamp_ms=1704067200000,
        requested_start_timestamp_ms=1704067200000,
        first_valid_indices=[0],
        last_valid_indices=[len(candles) - 1],
        warmup_minutes=[1],
        trade_start_indices=[1],
        global_warmup_bars=1,
        candle_interval_minutes=1,
    )
    return candles, np.full(len(candles), 50000.0), bot, strategy, exchange, params


def run(args):
    import passivbot_rust

    return passivbot_rust.run_backtest(*args)


@pytest.mark.parametrize("mode", ["coin", "position_side", "portfolio"])
def test_native_hsl_transport_and_report(mode):
    args = payload(mode)
    hsl = args[-1]["equity_hard_stop_loss"]
    selected = hsl["portfolio"] if mode == "portfolio" else hsl["sides"][0]
    assert selected["drawdown_fraction_ema_span_minutes"] == 1.5
    assert all("restart_after_red_policy" not in policy for policy in hsl["sides"])
    assert selected["memory_ema_span_minutes"] == 1440.0
    assert args[-1]["realized_loss_memory_ema_span_minutes"] == 1440.0
    assert "lookback_ema_span_minutes" not in args[-1]
    assert "realized_loss_gate_lookback_minutes" not in args[-1]
    assert not any(
        key.startswith("hsl_")
        for pair in args[2]
        for side in pair.values()
        for key in side
    )
    full = run(args)
    report = full[3]["hsl"]
    assert report["mode"] == ("pside" if mode == "position_side" else mode)
    assert report["summary"]["triggers"] > 0
    assert report["summary"]["panic_close_fills"] > 0
    assert any("panic" in str(fill[13]) for fill in full[0])
    assert "hard_stop_time_in_yellow_pct" not in full[2]
    assert "hard_stop_time_in_orange_pct" not in full[2]
    metadata = full[2]["metric_metadata"]
    assert metadata["definition_version"] == 2
    assert metadata["hsl_trigger_count"] == report["summary"]["triggers"]
    panic_losses = sum(max(-(float(fill[3]) + float(fill[4])), 0.0)
                       for fill in full[0] if "panic" in str(fill[13]))
    assert report["summary"]["panic_fill_loss_sum_usd"] == pytest.approx(panic_losses)
    assert metadata["hsl_execution_episode_count"] > 0
    assert full[2]["hsl_execution_episode_count"] == metadata["hsl_execution_episode_count"]
    assert full[2]["hsl_panic_episode_loss_max_fraction"] > 0
    assert full[2]["drawdown_max_fraction_strategy_equity"] > 0.0
    assert report["summary"]["signal_ema_max_fraction"] > 0.0
    assert "drawdown_max_fraction" not in full[2]
    compact_args = deepcopy(args)
    compact_args[-1]["metrics_only"] = True
    compact = run(compact_args)
    assert compact[0] is None and compact[1] is None
    assert "hsl" not in compact[3]
    assert compact[2] == full[2]


def test_effective_coin_override_has_single_authority():
    cfg, mss, _ = inputs()
    cfg["coin_overrides"] = {
        "AAA": {
            "bot": {
                "long": {
                    "risk": {
                        "hsl": {
                            "drawdown_fraction_ema_span_minutes": 2.75,
                            "drawdown_threshold_fraction": 0.4,
                            "panic_close_order_type": "limit",
                        },
                    },
                }
            }
        }
    }
    args = payload(cfg=cfg, mss=mss)
    hsl = args[-1]["equity_hard_stop_loss"]
    assert hsl["sides"][0]["drawdown_fraction_ema_span_minutes"] == 1.5
    assert hsl["coins"]["AAA"][0]["drawdown_fraction_ema_span_minutes"] == 2.75
    assert hsl["coins"]["AAA"][0]["panic_close_order_type"] == "limit"


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda p: p.update(engine="unknown"), "engine"),
        (lambda p: p.update(mode="unknown"), "signal mode"),
        (lambda p: p.update(intervention="manual"), "intervention"),
        (lambda p: p.update(tier_ratios={}), "unknown HSL"),
        (lambda p: p.update(sides=[]), "exactly long and short"),
        (
            lambda p: p["coins"]["AAA"][0].update(restart_after_red_policy=None),
            "unknown HSL field",
        ),
        (
            lambda p: p["coins"]["AAA"][0].update(drawdown_fraction_ema_span_minutes=float("nan")),
            "finite v9 risk domain",
        ),
        (
            lambda p: p["coins"]["AAA"][0].update(panic_close_order_type="bad"),
            "order type",
        ),
        (
            lambda p: p["coins"].update(UNKNOWN=deepcopy(p["sides"])),
            "outside the dataset",
        ),
    ],
)
def test_native_rejects_invalid_config_before_simulation(change, match):
    args = payload()
    change(args[-1]["equity_hard_stop_loss"])
    with pytest.raises(ValueError, match=match):
        run(args)


@pytest.mark.parametrize(
    "key,value,match",
    [("memory_ema_span_minutes", 0, "span"), ("candle_interval_minutes", 15, "1m")],
)
def test_native_requires_enabled_scope_temporal_contract(key, value, match):
    args = payload()
    if key == "memory_ema_span_minutes":
        args[-1]["equity_hard_stop_loss"]["coins"]["AAA"][0][key] = value
    else:
        args[-1][key] = value
    with pytest.raises(ValueError, match=match):
        run(args)


def test_portfolio_never_infers_policy_from_sides():
    args = payload("portfolio")
    args[-1]["equity_hard_stop_loss"]["portfolio"] = None
    with pytest.raises(ValueError, match="explicit portfolio HSL"):
        run(args)


def test_duplicate_bot_hsl_transport_is_rejected():
    args = payload()
    args[2][0]["long"]["hsl_enabled"] = False
    with pytest.raises(ValueError, match="belong only"):
        run(args)


def test_coin_override_controls_actual_execution():
    args = payload()
    args[-1]["equity_hard_stop_loss"]["coins"]["AAA"][0]["enabled"] = False
    result = run(args)
    assert result[3]["hsl"]["summary"]["triggers"] == 0
    assert result[3]["hsl"]["summary"]["panic_close_fills"] == 0
    assert not any("panic" in str(fill[13]) for fill in result[0])


def test_portfolio_ignores_conflicting_inactive_side_policies():
    args = payload("portfolio")
    expected = run(args)
    for policy in args[-1]["equity_hard_stop_loss"]["sides"]:
        policy.update(enabled=True, drawdown_threshold_fraction=0.9)
    actual = run(args)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_equal(actual[3]["hsl"], expected[3]["hsl"])


def test_disabled_hsl_scopes_keep_shared_realized_loss_gate():
    args = payload("position_side")
    for policy in args[-1]["equity_hard_stop_loss"]["sides"]:
        policy.update(enabled=False)
    args[-1]["loss_gate_enabled"] = True
    args[-1]["loss_gate_max_drawdown_fraction"] = 0.1
    result = run(args)
    assert result[3]["hsl"]["summary"]["triggers"] == 0
    assert result[3]["hsl"]["samples"] == []


def test_slow_decay_changes_hsl_memory_with_policy_local_span_transport():
    cfg, markets, _ = inputs()
    cfg["bot"]["long"]["risk"]["unstuck"]["enabled"] = False
    cfg["bot"]["long"]["risk"]["hsl"].update(drawdown_threshold_fraction=.03, drawdown_fraction_ema_span_minutes=1.0)
    cfg["bot"]["long"]["strategy"]["trailing_martingale"]["entry"].update(
        initial_qty_fraction=1.0, initial_ema_distance_fraction=0.0,
        ema_span_0_minutes=2.0, ema_span_1_minutes=3.0)
    counts = []
    for span in (1.0, 1440.0):
        cfg["bot"]["long"]["risk"]["hsl"]["memory_ema_span_minutes"] = span
        args = payload(cfg=cfg, mss=markets)
        assert args[-1]["equity_hard_stop_loss"]["coins"]["AAA"][0]["memory_ema_span_minutes"] == span
        assert args[-1]["realized_loss_memory_ema_span_minutes"] == 1440.0
        assert "realized_loss_gate_lookback_minutes" not in args[-1]
        counts.append(run(args)[2]["metric_metadata"]["hsl_trigger_count"])
    # At span1 each new minute forgets earlier currency loss. The same gradual
    # decline crosses RED only when the independently selected slow span retains
    # its accumulated loss. This is not the former finite-window boundary rule.
    assert counts[0] == 0 and counts[1] > 0


def test_fractional_finite_cooldown_deadline_survives_flat_green_observations():
    cfg, markets, _ = inputs()
    cooldown_minutes = 2.5
    cfg["bot"]["long"]["risk"]["hsl"]["cooldown_after_red_minutes"] = cooldown_minutes
    args = payload(cfg=cfg, mss=markets)
    args[-1]["hsl_detailed_report"] = True
    report = run(args)[3]["hsl"]
    flat_at = None
    checked = 0
    for row in report["events"]:
        if row["kind"] == "flat":
            flat_at = row["observed_at"]
        elif row["kind"] == "restart":
            assert flat_at is not None
            deadline = flat_at + int(cooldown_minutes * 60000)
            assert deadline <= row["observed_at"] < deadline + 60000
            checked += 1
    assert checked > 0


def test_cached_payload_cannot_change_effective_policy():
    cfg, mss, _ = inputs()
    args = payload()
    cached = deepcopy(args[-1])
    cached["equity_hard_stop_loss"]["coins"]["AAA"][0]["drawdown_threshold_fraction"] = 0.9
    with pytest.raises(ValueError, match="effective config"):
        prep_backtest_args(cfg, mss, "binance", backtest_params=cached)
    cached["equity_hard_stop_loss"]["engine"] = "legacy"
    with pytest.raises(ValueError, match="effective config"):
        prep_backtest_args(cfg, mss, "binance", backtest_params=cached)


def test_hsl_artifact_never_substitutes_btc_collateral_equity_for_strategy():
    from backtest import build_backtest_frames

    args = list(payload("portfolio"))
    args[-1]["btc_collateral_target_ratio"] = 0.5
    args[1] = np.linspace(50000.0, 90000.0, len(args[0]))
    result = run(args)
    assert result[1].shape[1] == 4
    assert np.ptp(result[1][:, 1]) > 1.0
    _, frame = build_backtest_frames(
        result[0], result[1]
    )
    expected = []
    for timestamp, *_ in result[1]:
        k = int((timestamp - args[-1]["first_timestamp_ms"]) / 60000) - 1
        # Completed close precedes next-bar fills carrying the same timestamp.
        fills = [row for row in result[0] if int(row[0]) <= k]
        realized = sum(float(row[3]) + float(row[4]) for row in fills)
        size, basis = (
            (float(fills[-1][11]), float(fills[-1][12])) if fills else (0.0, 0.0)
        )
        expected.append(1000.0 + realized + size * (args[0][k, 0, 2] - basis))
    np.testing.assert_allclose(result[1][:, 3], expected, rtol=1e-12, atol=1e-9)
    assert not np.allclose(result[1][:, 1], result[1][:, 3])
    assert frame["strategy_equity"].notna().all()


def test_strategy_equity_statistics_exclude_btc_collateral_even_without_fills():
    args = list(payload("portfolio"))
    args[-1]["btc_collateral_target_ratio"] = 0.5
    args[1] = np.linspace(50000.0, 90000.0, len(args[0]))
    args[0][:] = [100.0, 100.0, 100.0, 1000.0]
    result = run(args)
    assert len(result[0]) == 0
    assert result[1][-1, 1] > 1300.0
    np.testing.assert_allclose(result[1][:, 3], 1000.0)
    assert result[2]["cagr_fraction_strategy_equity"] == 0.0
    assert result[2]["drawdown_max_fraction_strategy_equity"] == 0.0
    assert "drawdown_max_fraction_strategy_equity_long" not in result[2]
    assert "drawdown_max_fraction_strategy_equity_short" not in result[2]


def test_general_strategy_metrics_survive_disabled_hsl():
    args = payload()
    for policy in args[-1]["equity_hard_stop_loss"]["coins"]["AAA"]:
        policy.update(enabled=False)
    result = run(args)
    assert result[2]["metric_metadata"]["hsl_trigger_count"] == 0
    assert result[2]["drawdown_max_fraction_strategy_equity"] > 0
    assert not result[2]["metric_metadata"]["hsl_enabled"]
    np.testing.assert_array_equal(result[1][:, 1], result[1][:, 3])
    assert result[1].shape[1] == 4


def prepared_payload(args):
    from backtest import BacktestPayload, _build_hlcvs_bundle

    params = args[-1]
    timestamps = (
        params["first_timestamp_ms"] + np.arange(len(args[0]), dtype=np.int64) * 60000
    )
    mss = {
        coin: dict(
            qty_step=0.001, price_step=0.01, min_qty=0.001, min_cost=1.0, c_mult=1.0
        )
        for coin in params["coins"]
    }
    bundle = _build_hlcvs_bundle(
        args[0],
        args[1],
        timestamps,
        "binance",
        mss,
        params["coins"],
        params["first_valid_indices"],
        params["last_valid_indices"],
        params["warmup_minutes"],
        params["trade_start_indices"],
        {
            "requested_start_timestamp_ms": params["first_timestamp_ms"],
            "effective_start_timestamp_ms": params["first_timestamp_ms"],
            "warmup_minutes_requested": 1,
            "warmup_minutes_provided": 1,
        },
    )
    return BacktestPayload(bundle, args[2], args[3], args[4], params)


@pytest.mark.parametrize("compact", [False, True])
def test_execute_backtest_preserves_hsl_report_and_shared_metrics(compact):
    from backtest import execute_backtest

    cfg, _, _ = inputs("portfolio")
    args = payload("portfolio")
    args[-1]["metrics_only"] = compact
    prepared = prepared_payload(args)
    _, _, analysis = execute_backtest(prepared, cfg)
    assert analysis["metric_metadata"]["hsl_trigger_count"] > 0
    assert "hard_stop_triggers_usd" not in analysis
    assert not any(
        "time_in_orange" in key or "time_in_yellow" in key for key in analysis
    )
    if compact:
        assert prepared.hard_stop_plot_data == {}
    else:
        assert (prepared.hard_stop_plot_data["hsl"]["summary"]["triggers"]
                == analysis["metric_metadata"]["hsl_trigger_count"])


def test_dataset_subset_preserves_only_selected_coin_policies():
    from backtest import subset_backtest_payload, execute_backtest

    args = list(payload())
    args[0] = np.repeat(args[0], 2, axis=1)
    for index in (2, 3, 4):
        args[index] = [deepcopy(args[index][0]), deepcopy(args[index][0])]
    params = args[-1]
    params["coins"] = ["AAA", "BBB"]
    for key in (
        "first_valid_indices",
        "last_valid_indices",
        "warmup_minutes",
        "trade_start_indices",
        "inception_timestamps_ms",
    ):
        params[key] *= 2
    hsl = params["equity_hard_stop_loss"]
    hsl["coins"]["BBB"] = deepcopy(hsl["coins"]["AAA"])
    prepared = prepared_payload(args)
    subset = subset_backtest_payload(prepared, coin_indices=[1])
    assert set(subset.backtest_params["equity_hard_stop_loss"]["coins"]) == {"BBB"}
    assert set(prepared.backtest_params["equity_hard_stop_loss"]["coins"]) == {
        "AAA",
        "BBB",
    }
    cfg, _, _ = inputs()
    _, _, analysis = execute_backtest(subset, cfg)
    assert analysis["metric_metadata"]["hsl_trigger_count"] > 0


@pytest.mark.parametrize("btc_cap", [0.0, 0.5])
def test_liquidation_keeps_strategy_observations_aligned_with_equities(btc_cap):
    args = list(payload())
    args[-1]["btc_collateral_target_ratio"] = btc_cap
    args[1] = np.full(len(args[0]), 50000.0)
    args[1][70:] = 25000.0
    # Gap through the floor rather than landing exactly on it.
    args[0][70:] *= np.array([0.5, 0.5, 0.5, 1.0])
    for policy in args[-1]["equity_hard_stop_loss"]["coins"]["AAA"]:
        policy["enabled"] = False
    args[-1]["equity_floor_fraction"] = 0.99
    result = run(args)
    assert result[2]["liquidated"]
    assert 0 < len(result[1]) < len(args[0]) - 3
    assert result[1].shape[1] == 4
    assert np.isfinite(result[1][:, 3]).all()
    assert result[2]["drawdown_max_fraction_strategy_equity"] > 0
    timestamp, account_equity, _, strategy_equity = result[1][-1]
    k = int((timestamp - args[-1]["first_timestamp_ms"]) / 60000) - 1
    fills = [row for row in result[0] if int(row[0]) <= k]
    assert fills
    realized = sum(float(row[3]) + float(row[4]) for row in fills)
    size, basis = float(fills[-1][11]), float(fills[-1][12])
    expected = 1000.0 + realized + size * (args[0][k, 0, 2] - basis)
    assert account_equity <= 990.0
    assert strategy_equity == pytest.approx(expected, abs=1e-9)
    if btc_cap == 0:
        assert strategy_equity == account_equity
    else:
        assert strategy_equity != pytest.approx(account_equity)


def test_disabled_hsl_zero_balance_rejects_required_trading_input():
    args = payload()
    args[-1]["starting_balance"] = 0.0
    for policy in args[-1]["equity_hard_stop_loss"]["coins"]["AAA"]:
        policy["enabled"] = False
    with pytest.raises(ValueError, match="NonFiniteInput.*balance"):
        run(args)


def test_no_positive_post_warmup_window_fails_explicitly():
    from passivbot_rust import NoEvaluatedIntervalError

    args = payload()
    args[-1]["global_warmup_bars"] = len(args[0])
    assert issubclass(NoEvaluatedIntervalError, ValueError)
    with pytest.raises(NoEvaluatedIntervalError, match="no positive evaluated interval"):
        run(args)


def test_native_boundary_rejects_explicit_legacy_engine():
    args = payload()
    args[-1]["equity_hard_stop_loss"]["engine"] = "legacy"
    with pytest.raises(ValueError, match="legacy HSL has been removed"):
        run(args)


def test_native_missing_selector_retains_exact_hsl_results():
    args = payload()
    selected = run(args)
    del args[-1]["equity_hard_stop_loss"]["engine"]
    implicit = run(args)
    np.testing.assert_array_equal(implicit[0], selected[0])
    assert implicit[2] == selected[2]
    np.testing.assert_equal(implicit[3], selected[3])


@pytest.mark.parametrize("slots", [1, 10])
def test_native_scaled_budget_preserves_one_slot_and_delays_multislot_panic(slots):
    cfg, markets, _ = inputs()
    cfg["backtest"]["dynamic_wel_by_tradability"] = False
    cfg["bot"]["long"]["risk"].update(
        max_positions=slots,
        total_wallet_exposure_limit_ratio=2.5,
        we_excess_allowance_fraction=0.44,
    )
    cfg["bot"]["long"]["risk"]["hsl"].update(drawdown_threshold_fraction=0.2, drawdown_fraction_ema_span_minutes=1)
    cfg["bot"]["long"]["strategy"]["trailing_martingale"]["entry"].update(
        initial_qty_fraction=1,
        initial_ema_distance_fraction=0,
        ema_span_0_minutes=2,
        ema_span_1_minutes=3,
    )
    if slots > 1:
        cfg["coin_overrides"] = {
            "AAA": {"bot": {"long": {"wallet_exposure_limit_ratio": 0.2}}}
        }
    ordinary = run(payload(cfg=cfg, mss=markets))
    cfg["bot"]["long"]["risk"]["hsl"]["scale_budget_with_excess_allowance"] = True
    scaled = run(payload(cfg=cfg, mss=markets))
    if slots == 1:
        np.testing.assert_array_equal(scaled[0], ordinary[0])
    else:
        panic_times = lambda result: [
            fill[1] for fill in result[0] if "panic" in str(fill[13])
        ]
        assert panic_times(scaled)[0] > panic_times(ordinary)[0]
    np.testing.assert_array_equal(run(payload(cfg=cfg, mss=markets))[0], scaled[0])


@pytest.mark.parametrize("old_value", ["bounded", "legacy_raw"])
def test_native_backtest_rejects_retired_producer_field(old_value):
    args = payload()
    args[2][0]["long"]["risk_we_excess_allowance_mode"] = old_value
    with pytest.raises(ValueError, match="retired.*current loader.*re-backtest"):
        run(args)


def test_later_btc_close_preserves_fill_decisions_budgets_and_cooldown():
    args = payload("portfolio")
    args[-1].update(btc_collateral_target_ratio=0.5, hsl_detailed_report=True)
    fills, _, _, reference = run(args)
    # A panic close fixes a real cooldown deadline within the compared prefix.
    panic = next(fill for fill in fills if "panic" in str(fill[13]))
    step, timestamp = int(panic[0]), int(panic[1])
    args[1][step] *= 4
    changed_fills, _, _, changed = run(args)
    np.testing.assert_array_equal(
        [f for f in fills if int(f[1]) <= timestamp],
        [f for f in changed_fills if int(f[1]) <= timestamp],
    )
    for key, clock in (("samples", "timestamp"), ("events", "observed_at")):
        earlier = lambda report: [row for row in report["hsl"][key] if row[clock] <= timestamp]
        assert earlier(reference) == earlier(changed)
    assert any(e["kind"] == "flat" and e["observed_at"] == timestamp
               for e in reference["hsl"]["events"])
    before, after = reference["hsl_trace"], changed["hsl_trace"]
    for key in ("timestamp", "sequence", "action", "budget_usd", "signal_ema_fraction"):
        np.testing.assert_equal(before[key][before["timestamp"] <= timestamp],
                                after[key][after["timestamp"] <= timestamp])


def test_collateral_mark_depletion_retains_completed_close_boundary():
    args = payload("portfolio")
    args[-1].update(btc_collateral_target_ratio=2.0, hsl_detailed_report=True)
    args[1][70:] = 10_000.0
    result = run(args)
    close_time = args[-1]["first_timestamp_ms"] + 71 * 60_000
    assert result[2]["liquidated"]
    assert result[1][-1, 0] == close_time
    assert result[1][-1, 1] < 0
    final = result[3]["hsl"]["samples"][-1]
    assert final["timestamp"] == close_time and final["phase"] == "bar_close"
