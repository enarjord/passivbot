"""V9 GPU policy transport does not retain v8 restart or mode aliases."""

from types import SimpleNamespace

import pytest

from optimization.gpu.hsl import pack_cooldown_ms, pack_params, project_bot


def _bot():
    return {
        "hsl_enabled": True,
        "hsl_scale_budget_with_excess_allowance": False,
        "hsl_drawdown_threshold_fraction": .1,
        "hsl_drawdown_fraction_ema_span_minutes": 3.5,
        "hsl_cooldown_minutes_after_red": 5.25,
        "hsl_memory_ema_span_minutes": 43200.5,
        "hsl_slot_count": 2,
    }


@pytest.mark.parametrize("mode,code", [("coin", 2), ("pside", 1), ("portfolio", 0)])
def test_policy_packs_independent_hsl_memory_and_ratio_spans(mode, code):
    packed = pack_params(_bot(), mode)
    assert packed["hsl_signal_mode"] == code
    assert packed["hsl_memory_ema_span_minutes"] == 43200.5
    assert packed["hsl_drawdown_fraction_ema_span_minutes"] == 3.5
    assert not any("restart" in key for key in packed)


@pytest.mark.parametrize("policy", ["always", "never"])
def test_v8_restart_field_requires_migration(policy):
    bot = _bot()
    bot["hsl_restart_after_red_policy"] = policy
    with pytest.raises(ValueError, match="migration"):
        pack_params(bot, "coin")


def test_old_portfolio_mode_name_is_not_a_runtime_alias():
    with pytest.raises(ValueError, match="portfolio"):
        pack_params(_bot(), "unified")


def test_projection_uses_explicit_portfolio_policy_memory():
    policy = {"enabled": True, "drawdown_threshold_fraction": .2, "drawdown_fraction_ema_span_minutes": 15.5, "memory_ema_span_minutes": 1234.5,
              "cooldown_minutes_after_red": 20.0, "panic_close_order_type": "market"}
    payload = SimpleNamespace(
        bot_params_list=[{"long": {"n_positions": 2}}],
        backtest_params={"realized_loss_memory_ema_span_minutes": 888.0,
                         "equity_hard_stop_loss": {"engine": "hsl", "mode": "portfolio",
                                                   "portfolio": policy}},
    )
    projected = project_bot(payload, 0, "long", {})
    assert projected["hsl_drawdown_threshold_fraction"] == .2
    assert projected["hsl_memory_ema_span_minutes"] == 1234.5


def test_coin_projection_preserves_policy_memory_and_budget_scaling():
    policy = {"enabled": True, "drawdown_threshold_fraction": .2,
              "drawdown_fraction_ema_span_minutes": 3.5, "memory_ema_span_minutes": 7.5,
              "scale_budget_with_excess_allowance": True,
              "cooldown_minutes_after_red": 2.0, "panic_close_order_type": "market"}
    payload = SimpleNamespace(
        bot_params_list=[{"long": {"n_positions": 2}}],
        backtest_params={"coins": ["BTC"], "dynamic_wel_by_tradability": True,
                         "realized_loss_memory_ema_span_minutes": 31.5,
                         "equity_hard_stop_loss": {"engine": "hsl", "mode": "coin",
                                                   "coins": {"BTC": [policy, policy]}}},
    )
    packed = pack_params(project_bot(payload, 0, "long", {}), "coin")
    assert packed["hsl_memory_ema_span_minutes"] == 7.5
    assert packed["hsl_drawdown_fraction_ema_span_minutes"] == 3.5
    assert packed["hsl_scale_budget_with_excess_allowance"] == 1.0


@pytest.mark.parametrize("span", [float("nan"), .5, 1e30])
def test_memory_span_cannot_silently_stop_decaying_during_packing(span):
    bot = _bot()
    bot["hsl_memory_ema_span_minutes"] = span
    with pytest.raises(ValueError, match="memory.*span"):
        pack_params(bot, "coin")


@pytest.mark.parametrize("duration", [0, (1 << 24) - 1, 1 << 24, (1 << 24) + 1, (1 << 48) - 1])
def test_exact_duration_limbs_preserve_carries(duration):
    low, high = pack_cooldown_ms(duration / 60000.0)
    assert int(low) + (int(high) << 24) == duration
    assert low < 1 << 24 and high < 1 << 24


def test_fractional_duration_keeps_f64_rounding_at_minute_boundary():
    low, high = pack_cooldown_ms(.99999165)
    assert int(low) + (int(high) << 24) == 59999


@pytest.mark.parametrize("minutes", [-1, float("nan"), float("inf"), (1 << 48) / 60000.0])
def test_unsupported_duration_fails_before_replay(minutes):
    with pytest.raises(ValueError, match="cooldown"):
        pack_cooldown_ms(minutes)


@pytest.mark.parametrize("name", ["MpsSingleCoinProxy", "MpsEmaAnchorProxy"])
def test_retired_directional_service_fails_before_device_or_input_access(name):
    from optimization.gpu import service

    assert not hasattr(service, name)


@pytest.mark.parametrize("name", ["MpsEmaAnchorRunner", "MpsTrailingMartingaleRunner"])
def test_retired_directional_runner_fails_before_device_or_input_access(name):
    pytest.importorskip("torch")
    from optimization.gpu import mps_kernel

    assert not hasattr(mps_kernel, name)


@pytest.mark.parametrize("option", ["--hsl-drawdown-fraction-ema-span-minutes", "--hsl-memory-ema-span-minutes"])
@pytest.mark.parametrize("span", ["1e9", "3.4028234663852886e38"])
def test_fixture_preflight_rejects_memory_that_rounds_to_no_decay(option, span):
    from tools.gpu_parity import build_parser, resolve_fixture_args

    args = build_parser().parse_args(["--fixture", "ema_anchor", option, span])
    with pytest.raises(ValueError, match=option):
        resolve_fixture_args(args)


def test_current_shared_replay_rejects_retired_layout_before_input_access():
    from optimization.gpu.service import SharedAccountReplay
    with pytest.raises(ValueError, match="Retired GPU replay layout"):
        SharedAccountReplay(config={}, hlcvs=None, mss={}, btc=None, timestamps=None,
                            exchange="fake", batch_size=1, needed_metrics=(), factual_hsl=False)


@pytest.mark.parametrize("metric", ["adg_strategy_eq_w", "adg_w_usd", "volume_pct_per_day_avg_w"])
def test_gpu_metric_contract_rejects_retired_weighted_suffixes(metric):
    pytest.importorskip("torch")
    from optimization.gpu.metrics import validate_gpu_metric_names
    with pytest.raises(ValueError, match=f"GPU core metrics are not implemented:.*{metric}"):
        validate_gpu_metric_names([metric])


@pytest.mark.parametrize("minutes,expected", [
    (8.333333333333332e-06, 0), (0.5 / 60_000, 1), (8.333333333333335e-06, 1),
])
def test_half_millisecond_boundary_matches_live_and_rust(minutes, expected):
    assert pack_cooldown_ms(minutes) == (expected, 0)
