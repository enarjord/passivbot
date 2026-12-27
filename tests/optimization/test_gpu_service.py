from copy import deepcopy
from config.universe import set_side_universe_sources
import sys
from functools import partial
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from config.shared_bot import flatten_shared_bot_side
from config.hsl import native_hsl_policy
from config.schema import get_template_config, get_expanded_config_prototype

from optimization.gpu.model import (
    EMA_ANCHOR_COIN_OVERRIDE_COLS,
    EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN,
    EMA_ANCHOR_MULTICOIN_PARAM_KEYS,
    EMA_ANCHOR_PARAM_KEYS,
    ProxyRun,
    TRAILING_MARTINGALE_COIN_OVERRIDE_COLS,
    TRAILING_MARTINGALE_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_INITIAL_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_REENTRY_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_PATHS,
    TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS,
    TRAILING_MARTINGALE_PARAM_KEYS,
    flatten_trailing_martingale_params,
    gpu_side_enabled,
    validate_hsl_signal_topology,
)
from optimization.gpu.coin_parameters import build_coin_override_parameters

from optimization.gpu.service import (
    MPS_MAX_DISPATCH_CANDIDATE_BARS,
    SharedAccountReplay,
    _hsl_lookback_bars,
    _gpu_proxy_execution_checkpoint_contract,
    _gpu_profile_unattributed_seconds,
    _add_gpu_terminal_profile,
    _hsl_params,
    _mps_dispatch_batch_size,
    _mps_multicoin_dispatch_plan,
    _new_gpu_dispatch_progress,
    _new_gpu_proxy_profile,
    _update_gpu_dispatch_progress,
    _add_gpu_runner_profile,
    _multicoin_exposure_eligible_coins,
    _position_exposure_enforcer_params,
    _require_exact_safe_proxy_candles,
    _require_no_internal_invalid_hsl_candles,
    _require_no_internal_invalid_multicoin_hsl_candles,
    _require_supported_multicoin_valid_tails,
    _candle_interval_minutes,
    _single_coin_exposure_params,
    _total_exposure_enforcer_params,
    _unstuck_params,
)


build_ema_coin_parameters = partial(build_coin_override_parameters, strategy_kind="ema_anchor")
build_tm_coin_parameters = partial(build_coin_override_parameters, strategy_kind="trailing_martingale")


def _complete_hsl_payload(payload):
    from copy import deepcopy

    defaults = native_hsl_policy(get_template_config()["bot"]["global"]["risk"]["hsl"])
    params = getattr(payload, "backtest_params", {})
    payload.backtest_params = params
    params.setdefault("coins", ["BTC", "ETH"][: len(payload.bot_params_list)])
    params.setdefault("dynamic_wel_by_tradability", True)
    params.setdefault("minimum_coin_age_days", [0.0, 0.0])
    params.setdefault("side_activation", {"long": True, "short": True})
    params.setdefault("forager_score_hysteresis", {"long": 0.0, "short": 0.0})
    params.setdefault("realized_loss_memory_ema_span_minutes", 1440.0)
    params.setdefault("loss_gate_enabled", False)
    params.setdefault("loss_gate_max_drawdown_fraction", None)
    old = params.get("equity_hard_stop_loss", {})
    if "mode" in old:
        return
    mode = old.get("signal_mode", "coin")
    policies = {}
    for coin, sides in zip(params["coins"], payload.bot_params_list):
        pair = []
        for side in ("long", "short"):
            bot = sides.get(side, {})
            policy = deepcopy(defaults)
            policy.update(
                {key: bot[f"hsl_{key}"] for key in defaults if f"hsl_{key}" in bot}
            )
            bot.setdefault("n_positions", 1)
            pair.append(policy)
        policies[coin] = pair
    params["equity_hard_stop_loss"] = {
        "engine": "hsl",
        "mode": mode,
        "coins": policies,
        "sides": next(iter(policies.values())),
        "portfolio": deepcopy(defaults),
    }


def test_hsl_payload_fixture_uses_native_threshold_names_and_retains_explicit_pins():
    payload = SimpleNamespace(bot_params_list=[{
        "long": {"hsl_drawdown_threshold_fraction": 0.27},
        "short": {},
    }])
    _complete_hsl_payload(payload)
    native = payload.backtest_params["equity_hard_stop_loss"]
    assert native["coins"]["BTC"][0]["drawdown_threshold_fraction"] == 0.27
    default_threshold = get_template_config()["bot"]["global"]["risk"]["hsl"]["drawdown_threshold_fraction"]
    assert native["coins"]["BTC"][1]["drawdown_threshold_fraction"] == default_threshold
    assert native["portfolio"]["drawdown_threshold_fraction"] == default_threshold
    for policy in [*native["coins"]["BTC"], *native["sides"], native["portfolio"]]:
        assert "red_threshold" not in policy


@pytest.mark.parametrize("proxy_cls", [SharedAccountReplay])
def test_proxy_constructors_reject_exact_only_metrics_before_setup(
    monkeypatch, proxy_cls
):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    config = get_expanded_config_prototype()
    for side in ("long", "short"):
        config["bot"][side]["risk"]["unstuck"]["enabled"] = False
    with pytest.raises(ValueError, match="GPU core metrics are not implemented"):
        proxy_cls(
            config=config,
            hlcvs=None,
            mss={},
            btc=None,
            timestamps=None,
            exchange="bybit",
            batch_size=1,
            needed_metrics={"fills_count"},
        )


@pytest.mark.parametrize("raw_interval", [5, 5.0, "5"])
def test_single_coin_candle_interval_accepts_positive_integers(raw_interval):
    assert (
        _candle_interval_minutes({"candle_interval_minutes": raw_interval})
        == 5
    )


@pytest.mark.parametrize("raw_interval", [0, -1, 1.5, float("nan"), None, "bad"])
def test_single_coin_candle_interval_rejects_invalid_values(raw_interval):
    with pytest.raises(ValueError, match="integer >= 1"):
        _candle_interval_minutes({"candle_interval_minutes": raw_interval})


def test_gpu_proxy_execution_checkpoint_contract_tracks_effective_inputs():
    backtest_params = {"side_activation": {"long": True, "short": True}, "minimum_coin_age_days": [0.0, 0.0],
        "coins": ["BTC"],
        "starting_balance": 10_000.0,
        "candle_interval_minutes": 1,
        "requested_start_timestamp_ms": 1_000,
        "first_timestamp_ms": 1_000,
        "first_valid_indices": [0],
        "last_valid_indices": [2],
        "trade_start_indices": [1],
        "global_warmup_bars": 1,
        "equity_floor_fraction": 0.05,
        "filter_by_min_effective_cost": {"long": False, "short": False},
        "dynamic_wel_by_tradability": True,
        "hedge_mode": False,
        "loss_gate_enabled": False,
        "loss_gate_max_drawdown_fraction": None,
        "realized_loss_memory_ema_span_minutes": 43200.0,
        "market_order_slippage_fraction": 0.0005,
        "market_orders_allowed": False,
        "market_order_near_touch_fraction": 0.001,
        "forager_score_hysteresis": {"long": 0.02, "short": 0.02},
    }
    market = {
        "qty_step": 0.001,
        "price_step": 0.1,
        "min_qty": 0.001,
        "min_cost": 5.0,
        "c_mult": 1.0,
        "maker_fee_fraction": 0.0004,
        "taker_fee_fraction": 0.00055,
    }
    original = _gpu_proxy_execution_checkpoint_contract(
        strategy_kind="ema_anchor",
        exchange="bybit",
        enabled_sides=["long"],
        hlcvs=np.arange(12, dtype=np.float64).reshape(3, 1, 4),
        timestamps=np.array([1_000, 2_000, 3_000], dtype=np.int64),
        backtest_params=backtest_params,
        exchange_params=[market],
        base_params={"long": {"offset_base": 0.01}},
    )
    changed_fee = dict(market, maker_fee_fraction=0.0005)
    changed = _gpu_proxy_execution_checkpoint_contract(
        strategy_kind="ema_anchor",
        exchange="bybit",
        enabled_sides=["long"],
        hlcvs=np.arange(12, dtype=np.float64).reshape(3, 1, 4),
        timestamps=np.array([1_000, 2_000, 3_000], dtype=np.int64),
        backtest_params=backtest_params,
        exchange_params=[changed_fee],
        base_params={"long": {"offset_base": 0.01}},
    )
    changed_timestamps = _gpu_proxy_execution_checkpoint_contract(
        strategy_kind="ema_anchor",
        exchange="bybit",
        enabled_sides=["long"],
        hlcvs=np.arange(12, dtype=np.float64).reshape(3, 1, 4),
        timestamps=np.array([1_000, 2_100, 3_000], dtype=np.int64),
        backtest_params=backtest_params,
        exchange_params=[market],
        base_params={"long": {"offset_base": 0.01}},
    )
    changed_hlcvs_values = np.arange(12, dtype=np.float64).reshape(3, 1, 4)
    changed_hlcvs_values[1, 0, 2] += 0.5
    changed_hlcvs = _gpu_proxy_execution_checkpoint_contract(
        strategy_kind="ema_anchor",
        exchange="bybit",
        enabled_sides=["long"],
        hlcvs=changed_hlcvs_values,
        timestamps=np.array([1_000, 2_000, 3_000], dtype=np.int64),
        backtest_params=backtest_params,
        exchange_params=[market],
        base_params={"long": {"offset_base": 0.01}},
    )
    changed_base_params = _gpu_proxy_execution_checkpoint_contract(
        strategy_kind="ema_anchor",
        exchange="bybit",
        enabled_sides=["long"],
        hlcvs=np.arange(12, dtype=np.float64).reshape(3, 1, 4),
        timestamps=np.array([1_000, 2_000, 3_000], dtype=np.int64),
        backtest_params=backtest_params,
        exchange_params=[market],
        base_params={"long": {"offset_base": 0.02}},
    )
    btc_prices = np.array([50_000.0, 51_000.0, 49_000.0])
    with_btc = _gpu_proxy_execution_checkpoint_contract(
        strategy_kind="ema_anchor",
        exchange="bybit",
        enabled_sides=["long"],
        hlcvs=np.arange(12, dtype=np.float64).reshape(3, 1, 4),
        timestamps=np.array([1_000, 2_000, 3_000], dtype=np.int64),
        backtest_params=backtest_params,
        exchange_params=[market],
        base_params={"long": {"offset_base": 0.01}},
        btc_prices=btc_prices,
    )
    changed_btc = _gpu_proxy_execution_checkpoint_contract(
        strategy_kind="ema_anchor",
        exchange="bybit",
        enabled_sides=["long"],
        hlcvs=np.arange(12, dtype=np.float64).reshape(3, 1, 4),
        timestamps=np.array([1_000, 2_000, 3_000], dtype=np.int64),
        backtest_params=backtest_params,
        exchange_params=[market],
        base_params={"long": {"offset_base": 0.01}},
        btc_prices=btc_prices + np.array([0.0, 1.0, 0.0]),
    )

    assert original["price_ema"] == "compensated_f32_v1"
    assert changed != original
    assert changed_timestamps != original
    assert changed_hlcvs != original
    assert changed_base_params != original
    assert "directional_hsl_rolling_capacity" not in original
    assert "btc_analysis" not in original
    assert changed_btc != with_btc
    assert original["timestamps"]["count"] == 3
    assert original["backtest"]["median_window_days"] == 30








def test_gpu_proxy_execution_checkpoint_contract_rejects_timestamp_shape_mismatch():
    with pytest.raises(ValueError, match="timestamp identity disagrees"):
        _gpu_proxy_execution_checkpoint_contract(
            strategy_kind="ema_anchor",
            exchange="bybit",
            enabled_sides=["long"],
            hlcvs=np.zeros((3, 1, 4), dtype=np.float64),
            timestamps=np.array([1_000, 2_000], dtype=np.int64),
            backtest_params={"coins": ["BTC"]},
            exchange_params=[],
            base_params={},
        )


@pytest.mark.parametrize("enabled,expected", [(True, 1), (False, 0)])
def test_forward_hsl_keeps_only_an_inert_binding(enabled, expected):
    assert (
        _hsl_lookback_bars({}, hsl_enabled=enabled)
        == expected
    )










@pytest.mark.parametrize(
    "strategy,batch,bars,sides,cap,metal_expected,cuda_expected",
    [
        ("trailing_martingale", 4096, 900000, 1, 1_000_000_000, (1024, 2048), (1024, 128)),
        ("trailing_martingale", 4096, 60000, 1, 1_000_000_000, (1024, 2048), (1024, 128)),
        ("trailing_martingale", 4096, 4320, 1, 1_000_000_000, (1024, 2048), (1024, 128)),
        ("trailing_martingale", 16, 900000, 1, 1_000_000_000, (16, 8192), (16, 128)),
        ("trailing_martingale", 4096, 900000, 2, 1_000_000_000, (1024, 2048), (1024, 128)),
        ("ema_anchor", 4096, 900000, 1, 1_000_000_000, (1024, 2048), (1024, 128)),
        ("trailing_martingale", 4096, 900000, 1, 100, (3, 1), (1, 3)),
        ("trailing_martingale", 4096, 900000, 2, 1000, (17, 1), (1, 17)),
    ],
)
@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_mps_multicoin_temporal_plan_preserves_work_limit(
    strategy, batch, bars, sides, cap, metal_expected, cuda_expected, device
):
    expected = (True, *(metal_expected if device == "mps" else cuda_expected))
    result = _mps_multicoin_dispatch_plan(
        strategy,
        batch,
        n_bars=bars,
        n_coins=29,
        n_sides=sides,
        max_candidate_bars=cap,
        device=device,
    )
    assert result == expected
    _, candidate_batch, history_chunk = result
    assert candidate_batch * history_chunk * 29 * sides <= cap


@pytest.mark.parametrize("sides", [1, 2])
@pytest.mark.parametrize("batch", [1, 64])
@pytest.mark.parametrize("bars,expected", [(8192, (True, 128)), (8193, (True, 128))])
def test_cuda_tm_long_history_has_interrupt_boundaries_below_work_cap(sides, batch, bars, expected):
    temporal, candidates, history = _mps_multicoin_dispatch_plan(
        "trailing_martingale", batch, n_bars=bars, n_coins=16,
        n_sides=sides, max_candidate_bars=500_000_000, device="cuda",
    )
    assert (temporal, history) == expected
    assert candidates == batch
    assert candidates * history * 16 * sides <= 500_000_000


@pytest.mark.parametrize("batch", [1, 17, 512, 513, 1024, 1025, 4096])
@pytest.mark.parametrize("device,limit", [("mps", 1024), ("cuda", 1024)])
def test_multicoin_temporal_plan_respects_requested_batch_and_state_cap(
    batch, device, limit
):
    temporal, candidates, history = _mps_multicoin_dispatch_plan(
        "trailing_martingale",
        batch,
        n_bars=2_500_000,
        n_coins=28,
        n_sides=1,
        max_candidate_bars=1_000_000_000,
        device=device,
    )
    assert candidates <= min(batch, limit)
    if temporal:
        assert candidates * history <= 2_097_152
    assert candidates * history * 28 <= 1_000_000_000


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("coins,sides", [(1, 1), (2, 2), (64, 1), (64, 2)])
def test_metal_plan_spends_small_work_budget_on_parallel_candidates(strategy, coins, sides):
    # There is room for all 512 candidates but only two bars per dispatch.
    cap = 512 * coins * sides * 2
    assert _mps_multicoin_dispatch_plan(
        strategy, 512, n_bars=2_500_000, n_coins=coins, n_sides=sides,
        max_candidate_bars=cap, device="mps",
    ) == (True, 512, 2)


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
def test_metal_plan_rejects_budget_that_cannot_fit_one_candidate_bar(strategy):
    with pytest.raises(ValueError, match="one GPU candidate exceeds"):
        _mps_multicoin_dispatch_plan(
            strategy, 1024, n_bars=2_500_000, n_coins=29, n_sides=2,
            max_candidate_bars=57, device="mps",
        )


@pytest.mark.parametrize("fused", [False, True])
def test_larger_metal_capacity_still_clamps_to_resident_scratch(fused):
    from optimization.gpu.native import NativeBacktestService

    _, capacity, _ = _mps_multicoin_dispatch_plan(
        "trailing_martingale", 4096, n_bars=2_500_000, n_coins=64,
        n_sides=2 if fused else 1, max_candidate_bars=500_000_000, device="mps",
    )
    assert capacity == 1024
    runner = SimpleNamespace(_history_batch_limit=lambda: 17)
    replay = SimpleNamespace(
        dispatch_batch_size=capacity,
        fused_runner=runner if fused else None,
        runners={} if fused else {"long": runner},
    )
    assert NativeBacktestService._dispatch_ceiling(replay) == 17


def test_mps_dispatch_batch_size_bounds_single_and_multicoin_work():
    n_bars = 1_923_175

    assert _mps_dispatch_batch_size(8192, n_bars=n_bars) == 519
    assert _mps_dispatch_batch_size(8192, n_bars=n_bars, n_coins=4) == 129
    assert _mps_dispatch_batch_size(8192, n_bars=n_bars, n_coins=4, n_sides=2) == 64
    assert (
        _mps_dispatch_batch_size(
            8192,
            n_bars=n_bars,
            max_candidate_bars=500_000_000,
        )
        == 259
    )
    assert _mps_dispatch_batch_size(32, n_bars=1000, n_coins=4) == 32
    with pytest.raises(ValueError, match="one GPU candidate exceeds"):
        _mps_dispatch_batch_size(8192, n_bars=3 * 10**9)
    with pytest.raises(ValueError, match="max_candidate_bars"):
        _mps_dispatch_batch_size(32, n_bars=1000, max_candidate_bars=0)
    assert MPS_MAX_DISPATCH_CANDIDATE_BARS == 1_000_000_000








def test_gpu_terminal_profile_rebases_recent_window_steps():
    torch = pytest.importorskip("torch")
    profile = {
        "terminal_candidate_count": 0,
        "terminal_without_equity_count": 0,
        "estimated_post_terminal_candidate_bars": 0,
        "_terminal_step_fractions": [],
        "side_count": 1,
    }

    _add_gpu_terminal_profile(
        profile,
        {
            "alive": torch.as_tensor([False]),
        },
        [{"metric_metadata": {"actual_end_timestamp_ms": 1_700_000_000_000 + 75 * 60_000}}],
        interval_ms=60_000,
        origin_timestamp_ms=1_700_000_000_000,
        effective_start_step=50,
        effective_end_step=100,
    )

    assert profile["terminal_candidate_count"] == 1
    assert profile["estimated_post_terminal_candidate_bars"] == 23
    assert profile["_terminal_step_fractions"] == [pytest.approx(25.0 / 48.0)]


def test_gpu_dispatch_progress_is_rate_limited_and_reports_eta(
    monkeypatch, caplog
):
    readings = iter((100.0, 120.0, 161.0, 222.0))
    monkeypatch.setattr(
        "optimization.gpu.service.time.monotonic", lambda: next(readings)
    )
    progress = _new_gpu_dispatch_progress(8, 2)

    _update_gpu_dispatch_progress(
        progress, completed_candidates=2, strategy="trailing_martingale"
    )
    assert not caplog.records

    with caplog.at_level("INFO"):
        _update_gpu_dispatch_progress(
            progress, completed_candidates=4, strategy="trailing_martingale"
        )
        _update_gpu_dispatch_progress(
            progress, completed_candidates=8, strategy="trailing_martingale"
        )

    assert "batches_done=2/4" in caplog.records[0].message
    assert "scenario_evals=4/8" in caplog.records[0].message
    assert "eta_group=" in caplog.records[0].message
    assert "batches_done=4/4" in caplog.records[1].message




def test_gpu_profile_candidate_bars_include_coin_and_side_topology():
    proxy = SimpleNamespace(
        batch_size=4,
        dispatch_batch_size=4,
        strategy_kind="ema_anchor",
    )
    runner = SimpleNamespace(
        n=100,
        n_coins=8,
        last_profile={
            "batch_size": 1,
            "dispatch_count": 1,
            "cold": False,
        },
    )
    profile = _new_gpu_proxy_profile(proxy, [{}], (runner,), coin_count=8, side_count=2)

    _add_gpu_runner_profile(profile, runner, side_count=2)

    assert profile["candidate_bars"] == 1_600
    assert profile["kernel_candidate_bars"] == 1_600


def test_gpu_profile_temporal_dispatches_count_replayed_steps_once():
    proxy = SimpleNamespace(
        batch_size=256, dispatch_batch_size=256, strategy_kind="trailing_martingale"
    )
    runner = SimpleNamespace(
        n=60_000,
        n_coins=29,
        last_profile={
            "batch_size": 256,
            "dispatch_count": 8,
            "cold": True,
            "kernel_candidate_steps": 256 * 59_999,
            "temporal_chunk_bars": 8192,
            "max_dispatch_seconds": 4.0,
            "replay_state_bytes_per_candidate": 29_296,
            "threads_per_threadgroup": 32,
        },
    )
    profile = _new_gpu_proxy_profile(
        proxy, [{}] * 256, (runner,), coin_count=29, side_count=1
    )
    _add_gpu_runner_profile(profile, runner)
    assert profile["kernel_candidate_bars"] == 256 * 59_999 * 29
    assert profile["dispatch_count"] == 8
    assert profile["cold_dispatch_count"] == 1
    assert profile["warm_dispatch_count"] == 7
    assert profile["temporal_dispatches"][0]["max_dispatch_seconds"] == 4.0
    assert profile["temporal_dispatches"][0]["threads_per_threadgroup"] == 32


def test_gpu_profile_candidate_bars_use_truncated_effective_steps():
    proxy = SimpleNamespace(
        batch_size=4,
        dispatch_batch_size=4,
        strategy_kind="ema_anchor",
    )
    runner = SimpleNamespace(
        n=100,
        n_coins=8,
        last_profile={
            "batch_size": 2,
            "dispatch_count": 1,
            "cold": False,
        },
    )
    profile = _new_gpu_proxy_profile(
        proxy, [{}, {}], (runner,), coin_count=8, side_count=2
    )

    _add_gpu_runner_profile(
        profile,
        runner,
        side_count=2,
        effective_candidate_steps=np.asarray([10, 20]),
    )

    assert profile["candidate_bars"] == 3_200
    assert profile["kernel_candidate_bars"] == 480


def test_gpu_profile_unattributed_seconds_excludes_nested_runner_and_transfer():
    timings = {
        "device_to_host": 3.0,
        "candidate_packing": 1.0,
        "upload_and_buffer_clear": 1.0,
        "cold_compilation": 1.0,
        "warm_library_lookup": 0.0,
        "kernel_execution": 2.0,
        "metric_reduction": 2.0,
    }

    assert _gpu_profile_unattributed_seconds(
        timings,
        12.0,
        device_to_host_before=1.0,
        runner_seconds_before=2.0,
    ) == pytest.approx(5.0)








def test_multicoin_exposure_eligibility_unions_fused_sides():
    long = np.zeros((3, 2), dtype=np.float32)
    short = np.zeros((3, 2), dtype=np.float32)
    short[1, 1] = 0.5
    short[2, 1] = np.nan

    eligible = _multicoin_exposure_eligible_coins(
        {"long": long, "short": short},
        ["long", "short"],
        1,
    )

    assert eligible.tolist() == [False, True, True]
































@pytest.mark.parametrize(
    (
        "strategy_kind",
        "runner_name",
        "override_cols",
        "proxy_mode",
        "interval_minutes",
    ),
    [
        (
            "ema_anchor",
            "MpsEmaAnchorMulticoinFusedRunner",
            EMA_ANCHOR_COIN_OVERRIDE_COLS,
            "shared-account-fused-ema-v1",
            1,
        ),
        (
            "trailing_martingale",
            "MpsTrailingMartingaleMulticoinFusedRunner",
            TRAILING_MARTINGALE_COIN_OVERRIDE_COLS,
            "shared-account-fused-tm-v1",
            1,
        ),
    ],
)
@pytest.mark.parametrize(
    (
        "needed_metrics",
        "tail_enabled",
        "raw_drawdown_enabled",
        "raw_tail_enabled",
        "recovery_distribution_enabled",
    ),
    [
        ({"hsl_red_time_fraction"}, False, False, False, False),
        ({"cagr_fraction_strategy_equity_ew"}, False, False, False, False),
        ({"drawdown_max_fraction_strategy_equity"}, False, False, False, False),
        ({"pain_index_fraction_strategy_equity"}, False, False, False, False),
        ({"peak_recovery_max_days_strategy_equity"}, False, False, False, False),
        ({"gross_turnover_ratio_per_day"}, False, False, False, False),
        ({"loss_profit_ratio"}, False, False, False, False),
        ({"position_exposure_utilization_rms_ratio_long"}, False, False, False, False),
    ],
)
@pytest.mark.parametrize("dynamic_wel_by_tradability", [True, False])
def test_multicoin_proxy_constructs_fused_shared_account_runner(
    monkeypatch,
    caplog,
    strategy_kind,
    runner_name,
    override_cols,
    proxy_mode,
    interval_minutes,
    needed_metrics,
    tail_enabled,
    raw_drawdown_enabled,
    raw_tail_enabled,
    recovery_distribution_enabled,
    dynamic_wel_by_tradability,
):
    torch = pytest.importorskip("torch")

    import optimization.gpu.mps_kernel as mps_kernel
    import optimization.gpu.service as gpu_service

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    backtest = ModuleType("backtest")
    backtest._get_backtest_coin_override = lambda *args, **kwargs: {}
    monkeypatch.setitem(sys.modules, "backtest", backtest)
    config = get_expanded_config_prototype()
    config['bot']["portfolio"]['strategy_kind'] = strategy_kind
    set_side_universe_sources(config, 'approved_coins', {'long': ['BTC'], 'short': ['ETH']})
    set_side_universe_sources(config, 'ignored_coins', {'long': ['ETH'], 'short': ['BTC']})
    config['bot']["portfolio"]['hedge_mode'] = False
    config["backtest"]["dynamic_wel_by_tradability"] = dynamic_wel_by_tradability
    for side in ("long", "short"):
        config["bot"][side]["enabled"] = True
        config['bot'][side]['risk'].update({'max_positions': 2, 'total_wallet_exposure_limit_ratio': 1.0, 'position_exposure_enforcer': {'enabled': strategy_kind == 'trailing_martingale', 'threshold_ratio': 0.7}, 'total_exposure_enforcer': {'enabled': True, 'policy': 'reduce_portfolio', 'threshold_ratio': 0.8}})
        config["bot"][side]["risk"]["unstuck"]["enabled"] = False
        config["bot"][side]["risk"]["hsl"]["enabled"] = True
        for key in ("ema_span_0_minutes", "ema_span_1_minutes"):
            strategy = config["bot"][side]["strategy"][strategy_kind]
            span = (
                strategy["entry"]
                if strategy_kind == "trailing_martingale"
                else strategy
            )[key]
            config["bot"][side]["risk"]["unstuck"][key] = span
            strategy_bounds = config["optimize"]["bounds"][side]["strategy"][
                strategy_kind
            ]
            (
                strategy_bounds["entry"]
                if strategy_kind == "trailing_martingale"
                else strategy_bounds
            )[key] = [
                span,
                span,
            ]
            config["optimize"]["bounds"][side]["risk"]["unstuck"][key] = [span, span]
        flat = flatten_shared_bot_side(config["bot"][side])

    def bot_payload(side, coin):
        flat = flatten_shared_bot_side(config["bot"][side])
        entry_eligible = (side, coin) in {("long", "BTC"), ("short", "ETH")}
        return {
            "entry_eligible": entry_eligible,
            "wallet_exposure_limit_ratio": -1.0 if entry_eligible else 0.0,
            "entry_cooldown_minutes": flat["risk_entry_cooldown_minutes"],
            "forager_volume_ema_span_minutes": flat["forager_volume_ema_span_minutes"],
            "forager_log_range_ema_span_minutes": flat["forager_log_range_ema_span_minutes"],
            "forager_score_weights": flat["forager_score_weights"],
            "n_positions": flat["n_positions"],
            "total_wallet_exposure_limit_ratio": flat["total_wallet_exposure_limit_ratio"],
            "risk_twel_entry_gate_enabled": True,
            "risk_twel_enforcer_enabled": flat["risk_twel_enforcer_enabled"],
            "risk_twel_enforcer_policy": flat["risk_twel_enforcer_policy"],
            "risk_twel_enforcer_threshold_ratio": flat["risk_twel_enforcer_threshold_ratio"],
            "risk_wel_enforcer_enabled": flat["risk_wel_enforcer_enabled"],
            "risk_wel_enforcer_threshold_ratio": flat["risk_wel_enforcer_threshold_ratio"],
            "unstuck_enabled": flat["unstuck_enabled"],
            "hsl_enabled": flat["hsl_enabled"],
        }

    payload = SimpleNamespace(
        bot_params_list=[
            {side: bot_payload(side, coin) for side in ("long", "short")}
            for coin in ("BTC", "ETH")
        ],
        strategy_params_list=[
            {
                side: deepcopy(config["bot"][side]["strategy"][strategy_kind])
                for side in ("long", "short")
            }
            for _ in range(2)
        ],
        exchange_params=[
            {
                "qty_step": 0.001,
                "price_step": 0.01,
                "min_qty": 0.001,
                "min_cost": 5.0,
                "c_mult": 1.0,
                "maker_fee_fraction": 0.0002,
                "taker_fee_fraction": 0.0006,
            }
            for _ in range(2)
        ],
        backtest_params={"side_activation": {"long": True, "short": True}, "minimum_coin_age_days": [0.0, 0.0],
            "candle_interval_minutes": interval_minutes,
            "dynamic_wel_by_tradability": dynamic_wel_by_tradability,
            "forager_score_hysteresis": {"long": 0.0, "short": 0.0},
            "last_valid_indices": [2, 3],
            "first_valid_indices": [0, 0],
            "equity_hard_stop_loss": {"signal_mode": "coin"},
            "coins": ["BTC", "ETH"],
            "starting_balance": 1_000.0,
            "global_warmup_bars": 1,
            "trade_start_indices": [1, 1],
            "requested_start_timestamp_ms": 0,
            "first_timestamp_ms": 0,
            "equity_floor_fraction": 0.05,
            "filter_by_min_effective_cost": {"long": True, "short": True},
            "loss_gate_enabled": False,
        "loss_gate_max_drawdown_fraction": None,
            "market_order_slippage_fraction": 0.0,
            "hedge_mode": config['bot']["portfolio"]['hedge_mode'],
        },
    )
    _complete_hsl_payload(payload)
    backtest.build_backtest_payload = lambda *args, **kwargs: payload
    backtest.prep_backtest_args = lambda *args, **kwargs: (
        payload.bot_params_list, payload.strategy_params_list,
        payload.exchange_params, payload.backtest_params,
    )
    built_data_kwargs = {}

    def fake_build_mps_multicoin_data(*args, **kwargs):
        built_data_kwargs.update(kwargs)
        return {
            "n": 4,
            "n_coins": 2,
            "n_days": 1,
            "ts0": 0,
        }

    monkeypatch.setattr(
        gpu_service,
        "build_mps_multicoin_data",
        fake_build_mps_multicoin_data,
    )
    constructed = {}

    class FakeFusedRunner:
        def __init__(self, run, data, **kwargs):
            constructed.update({"run": run, "data": data, "kwargs": kwargs})

    monkeypatch.setattr(mps_kernel, runner_name, FakeFusedRunner)
    values = np.ones((4, 2, 4), dtype=np.float64)
    timestamps = np.arange(4, dtype=np.int64) * interval_minutes * 60_000

    caplog.set_level("INFO")
    proxy = SharedAccountReplay(
        config=config,
        hlcvs=values,
        mss={"BTC": {}, "ETH": {}},
        btc=np.ones(4, dtype=np.float64),
        timestamps=timestamps,
        exchange="bybit",
        batch_size=8,
        needed_metrics=needed_metrics,
    )

    setup_log = next(record.getMessage() for record in caplog.records
                     if record.getMessage().startswith("GPU temporal replay |"))
    assert "candidate_batch_cap=8" in setup_log
    assert "history_bars=4 coins=2 sides=2" in setup_log
    assert "chunk_bars" not in setup_log  # Actual chunks belong to replay-start logs.
    assert isinstance(proxy.fused_runner, FakeFusedRunner)
    from config.metrics import EXPOSURE_RMS_METRICS
    assert constructed["kwargs"]["exposure_rms_enabled"] == bool(
        needed_metrics & EXPOSURE_RMS_METRICS
    )
    assert built_data_kwargs["include_hourly_ranges"] is True
    assert constructed["run"].interval_ms == interval_minutes * 60_000
    assert proxy.runners == {}
    assert proxy.coin_override_contract["proxy_mode"] == proxy_mode
    assert proxy.coin_override_contract["hsl_proxy_mode"] == proxy_mode
    assert constructed["kwargs"]["long_coin_overrides"].shape == (
        2,
        override_cols,
    )
    assert constructed["kwargs"]["short_coin_overrides"].shape == (
        2,
        override_cols,
    )
    wallet_exposure_column = 11 if strategy_kind == "ema_anchor" else 24
    long_overrides = constructed["kwargs"]["long_coin_overrides"]
    short_overrides = constructed["kwargs"]["short_coin_overrides"]
    assert np.isnan(long_overrides[0, wallet_exposure_column])
    assert long_overrides[1, wallet_exposure_column] == 0.0
    assert short_overrides[0, wallet_exposure_column] == 0.0
    assert np.isnan(short_overrides[1, wallet_exposure_column])
    assert constructed["kwargs"].get("hsl_ema_tail_enabled", False) is tail_enabled
    assert constructed["kwargs"]["collect_coin_fill_counts"] is bool(
        needed_metrics & {"fills_top_symbol_fraction", "fills_active_symbols_count"}
    )
    assert constructed["kwargs"].get("hsl_raw_drawdown_enabled", False) is raw_drawdown_enabled
    assert constructed["kwargs"].get("hsl_raw_tail_enabled", False) is raw_tail_enabled
    assert (
        constructed["kwargs"].get("recovery_distribution_enabled", False)
        is recovery_distribution_enabled
    )
    assert "high_exposure_enabled" not in constructed["kwargs"]
    assert constructed["kwargs"]["hedge_mode"] is False
    assert constructed["kwargs"]["filter_by_min_effective_cost"] == {"long": True, "short": True}
    assert (
        constructed["kwargs"]["dynamic_wel_by_tradability"]
        is dynamic_wel_by_tradability
    )
    assert constructed["kwargs"].get("entry_interval_enabled", False) is (
        strategy_kind == "trailing_martingale"
        and "entry_interval_p95_hours" in needed_metrics
    )


def test_gpu_multicoin_proxy_accepts_staggered_valid_gaps_and_ended_tails():
    hlcvs = np.ones((100, 2, 4), dtype=np.float64)
    _require_supported_multicoin_valid_tails(hlcvs, [0, 0], [99, 98])
    _require_supported_multicoin_valid_tails(hlcvs, [0, 50], [49, 99])
    _require_supported_multicoin_valid_tails(hlcvs, [100, 0], [99, 99])
    _require_supported_multicoin_valid_tails(hlcvs, [0, 0], [98, 97])
    _require_supported_multicoin_valid_tails(hlcvs, [0, 60], [39, 99])
    _require_supported_multicoin_valid_tails(
        np.ones((1401, 2, 4), dtype=np.float64),
        [0, 0],
        [1400, 0],
    )
    with pytest.raises(ValueError, match="at least one prepared coin"):
        _require_supported_multicoin_valid_tails(
            np.ones((100, 0, 4), dtype=np.float64), [], []
        )
    with pytest.raises(ValueError, match="matching first/last"):
        _require_supported_multicoin_valid_tails(hlcvs, [0], [99, 98])
    with pytest.raises(ValueError, match="non-empty prepared valid range"):
        _require_supported_multicoin_valid_tails(hlcvs, [100, 100], [99, 99])
    with pytest.raises(ValueError, match="first_valid_idx within"):
        _require_supported_multicoin_valid_tails(hlcvs, [99, 0], [98, 99])


def test_gpu_multicoin_proxy_rejects_all_nan_candle_in_windows():
    hlcvs = np.ones((100, 2, 4), dtype=np.float64)
    hlcvs[40, :, :3] = np.nan

    with pytest.raises(ValueError, match="contiguous.*candle_index=40"):
        _require_supported_multicoin_valid_tails(hlcvs, [0, 0], [59, 99])


def test_gpu_multicoin_proxy_rejects_all_nan_first_valid_candle():
    hlcvs = np.ones((100, 2, 4), dtype=np.float64)
    hlcvs[10, 1, :3] = np.nan

    with pytest.raises(ValueError, match="first-valid candle"):
        _require_supported_multicoin_valid_tails(hlcvs, [0, 10], [99, 99])


@pytest.mark.parametrize(
    "unsupported_value",
    [
        0.0,
        -1.0,
        np.inf,
        float(np.nextafter(0.0, 1.0)),
        float(np.finfo(np.float32).max) * 2.0,
    ],
)
def test_gpu_multicoin_proxy_rejects_finite_unmodeled_all_invalid_candle(
    unsupported_value,
):
    hlcvs = np.ones((100, 2, 4), dtype=np.float64)
    hlcvs[40, :, :3] = unsupported_value

    with pytest.raises(ValueError, match=r"finite but.*candle_index=40"):
        _require_supported_multicoin_valid_tails(hlcvs, [0, 0], [59, 99])


def test_gpu_multicoin_valid_tail_gate_rejects_out_of_range_last_index():
    with pytest.raises(ValueError, match="prepared valid range"):
        _require_supported_multicoin_valid_tails(
            np.ones((100, 2, 4), dtype=np.float64),
            [0, 0],
            [100, 99],
        )


@pytest.mark.parametrize(
    "unrepresentable_close",
    [np.nextafter(0.0, 1.0), np.finfo(np.float64).max],
)
@pytest.mark.parametrize("interval_minutes", [1, 5])
@pytest.mark.parametrize("extra_bars", [0, 1])
def test_gpu_multicoin_forced_delist_requires_representable_final_candle(
    unrepresentable_close, interval_minutes, extra_bars,
):
    tail_bars = 1440 // interval_minutes + extra_bars
    hlcvs = np.ones((tail_bars + 1, 2, 4), dtype=np.float64)
    hlcvs[0, 0, 2] = unrepresentable_close

    # At exactly 24 hours, ordinary packed-candle validation rejects the value.
    # One bar later the final candle has the explicit forced-close requirement.
    match = "forced-delist final candle" if extra_bars else "packed float32"
    with pytest.raises(ValueError, match=match):
        _require_supported_multicoin_valid_tails(
            hlcvs,
            [0, 0],
            [0, tail_bars],
            candle_interval_minutes=interval_minutes,
        )


def test_gpu_preflight_rejects_unclosed_short_trailing_tails_and_allows_safe_cases():
    from optimization.gpu.service import require_no_unclosed_short_trailing_tails

    # Exact 1440m (24h) missing tail on a tradable coin fails fast.
    with pytest.raises(
        ValueError,
        match=r"ONDO\(last_valid_index=59, candle_count=1500, missing_bars=1440, missing_minutes=1440\)",
    ):
        require_no_unclosed_short_trailing_tails(
            coins=["BTC", "ONDO"], candle_count=1500, first_valid_indices=[0, 0],
            last_valid_indices=[1499, 59], trade_start_indices=[1, 1],
            exposure_eligible_coins=[True, True], candle_interval_minutes=1,
            scenario="base", exchange="combined",
        )

    # 2 missing bars (last_valid = n - 3) is inside simulated loop (n - 2) -> rejected.
    with pytest.raises(ValueError, match=r"ONDO\(last_valid_index=97, candle_count=100"):
        require_no_unclosed_short_trailing_tails(
            coins=["BTC", "ONDO"], candle_count=100, first_valid_indices=[0, 0],
            last_valid_indices=[99, 97], trade_start_indices=[1, 1],
            exposure_eligible_coins=[True, True], candle_interval_minutes=1,
        )

    # 5m interval: 288 missing bars (24h) rejected; 289 (>24h delist) allowed.
    with pytest.raises(ValueError, match=r"ONDO\(last_valid_index=11, candle_count=300, missing_bars=288, missing_minutes=1440\)"):
        require_no_unclosed_short_trailing_tails(
            coins=["BTC", "ONDO"], candle_count=300, first_valid_indices=[0, 0],
            last_valid_indices=[299, 11], trade_start_indices=[1, 1],
            exposure_eligible_coins=[True, True], candle_interval_minutes=5,
        )
    require_no_unclosed_short_trailing_tails(
        coins=["BTC", "ONDO"], candle_count=301, first_valid_indices=[0, 0],
        last_valid_indices=[300, 11], trade_start_indices=[1, 1],
        exposure_eligible_coins=[True, True], candle_interval_minutes=5,
    )

    # Safe cases: full, n-2, >24h delisted, empty, trade_start > last_valid, ineligible.
    require_no_unclosed_short_trailing_tails(
        coins=["FULL", "N_MINUS_2", "DELISTED", "EMPTY", "POST_START", "INELIGIBLE"],
        candle_count=1501,
        first_valid_indices=[0, 0, 0, 1501, 0, 0],
        last_valid_indices=[1500, 1499, 59, 1500, 50, 500],
        trade_start_indices=[1, 1, 1, 1501, 60, 1],
        exposure_eligible_coins=[True, True, True, True, True, False],
        candle_interval_minutes=1,
    )


def test_gpu_hsl_requires_contiguous_valid_candles():
    high = np.array([100.0, np.nan, 100.0])
    low = np.array([99.0, np.nan, 99.0])
    close = np.array([99.5, np.nan, 99.5])

    with pytest.raises(ValueError, match="invalid candle at 1"):
        _require_no_internal_invalid_hsl_candles(
            high, low, close, first_valid_idx=0, last_valid_idx=2
        )
    _require_no_internal_invalid_hsl_candles(
        high, low, close, first_valid_idx=2, last_valid_idx=2
    )


def test_gpu_multicoin_hsl_requires_each_coin_to_have_contiguous_valid_candles():
    hlcvs = np.ones((3, 2, 4), dtype=np.float64)
    hlcvs[1, 1, :3] = np.nan

    with pytest.raises(ValueError, match="invalid candle at 1"):
        _require_no_internal_invalid_multicoin_hsl_candles(
            hlcvs,
            hsl_enabled_coins=[True, True],
            first_valid_indices=[0, 0],
            last_valid_indices=[2, 2],
        )
    _require_no_internal_invalid_multicoin_hsl_candles(
        hlcvs,
        hsl_enabled_coins=[True, False],
        first_valid_indices=[0, 0],
        last_valid_indices=[2, 2],
    )


def test_gpu_proxy_rejects_all_internal_gaps():
    hlcvs = np.ones((4, 2, 4), dtype=np.float64)
    hlcvs[2, 1, :3] = np.nan

    with pytest.raises(ValueError, match="all-NaN.*invalid candle at 2"):
        _require_exact_safe_proxy_candles(
            hlcvs,
            exposure_eligible_coins=[True, True],
            first_valid_indices=[0, 0],
            last_valid_indices=[3, 3],
            require_positive_high_low=True,
        )

    hlcvs[2, 1, :3] = 0.0
    with pytest.raises(ValueError, match="coin index 1, invalid candle at 2"):
        _require_exact_safe_proxy_candles(
            hlcvs,
            exposure_eligible_coins=[True, True],
            first_valid_indices=[0, 0],
            last_valid_indices=[3, 3],
            require_positive_high_low=True,
        )

    hlcvs[2, 1, :3] = [np.nan, np.nan, 1.0]
    with pytest.raises(ValueError, match="partially invalid"):
        _require_exact_safe_proxy_candles(
            hlcvs,
            exposure_eligible_coins=[True, True],
            first_valid_indices=[0, 0],
            last_valid_indices=[3, 3],
            require_positive_high_low=True,
        )

    hlcvs[2, 1, :3] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        _require_exact_safe_proxy_candles(
            hlcvs,
            exposure_eligible_coins=[True, True],
            first_valid_indices=[0, 0],
            last_valid_indices=[3, 3],
            require_positive_high_low=True,
        )








@pytest.mark.parametrize(
    ("mode", "scale_budget"), [("unscaled", 0.0), ("scaled", 1.0)]
)
def test_single_coin_exposure_policy_packs_rust_inputs(mode, scale_budget):
    packed = _single_coin_exposure_params({"we_excess_allowance_fraction": 0.25, "total_exposure_entry_gate_enabled": False, "total_exposure_enforcer": {'threshold_ratio': 0.8}}, side="long", scale_hsl_budget=bool(scale_budget))
    assert packed == {"we_excess_allowance_fraction": 0.25, "hsl_scale_budget_with_excess_allowance": scale_budget, "twel_entry_gate_enabled": 1.0, "twel_enforcer_threshold_ratio": 0.8}



def test_single_coin_hsl_budget_scaling_defaults_off():
    assert _single_coin_exposure_params({}, side="short")["hsl_scale_budget_with_excess_allowance"] == 0.0



def test_tm_position_exposure_repair_packs_exact_rust_inputs():
    assert _position_exposure_enforcer_params(
        {
            "position_exposure_enforcer": {"enabled": True, 'threshold_ratio': 0.8},
        },
        side="short",
    ) == {
        "wel_enforcer_enabled": 1.0,
        "wel_enforcer_threshold_ratio": 0.8,
    }

    with pytest.raises(ValueError, match="finite positive"):
        _position_exposure_enforcer_params(
            {
                "position_exposure_enforcer": {"enabled": True, 'threshold_ratio': 0.0},
            },
            side="long",
        )


@pytest.mark.parametrize(
    ("policy", "reduce_portfolio"),
    [("reduce_overweight", 0.0), ("reduce_portfolio", 1.0)],
)
def test_tm_total_exposure_repair_packs_exact_rust_inputs(policy, reduce_portfolio):
    assert _total_exposure_enforcer_params(
        {
            "total_exposure_enforcer": {"enabled": True, "policy": policy},
        },
        side="long",
    ) == {
        "twel_enforcer_enabled": 1.0,
        "twel_enforcer_reduce_portfolio": reduce_portfolio,
    }

    with pytest.raises(ValueError, match=r"risk\.total_exposure_enforcer\.policy"):
        _total_exposure_enforcer_params(
            {"total_exposure_enforcer": {"policy": "largest_loss"}},
            side="short",
        )


def test_single_coin_unstuck_packs_exact_rust_inputs():
    assert _unstuck_params(
        {
            "unstuck_ema_span_0_minutes": 17.25,
            "unstuck_ema_span_1_minutes": 211.75,
            "unstuck_enabled": True,
            "unstuck_ema_gating_enabled": False,
            "unstuck_ema_distance_fraction": -0.01,
            "unstuck_loss_allowance_fraction": 0.02,
            "unstuck_exposure_trigger_ratio": 0.85,
        }
    ) == {
        "unstuck_ema_span_0_minutes": 17.25,
        "unstuck_ema_span_1_minutes": 211.75,
        "unstuck_enabled": 1.0,
        "unstuck_ema_gating_enabled": 0.0,
        "unstuck_ema_distance_fraction": -0.01,
        "unstuck_loss_allowance_fraction": 0.02,
        "unstuck_exposure_trigger_ratio": 0.85,
    }


def test_single_coin_hsl_packs_state_machine_inputs():
    packed = _hsl_params(
        {
            "hsl_enabled": True,
            "hsl_scale_budget_with_excess_allowance": False,
            "hsl_drawdown_threshold_fraction": 0.2,
            "hsl_drawdown_fraction_ema_span_minutes": 60.0,
            "hsl_cooldown_minutes_after_red": 120.0,
            "hsl_memory_ema_span_minutes": 43200.5,
            "n_positions": 4,
            "hsl_slot_count": 1,
        },
        signal_mode="coin",
    )

    assert packed == {
        "hsl_enabled": 1.0,
        "hsl_scale_budget_with_excess_allowance": 0.0,
        "hsl_drawdown_threshold_fraction": 0.2,
        "hsl_drawdown_fraction_ema_span_minutes": 60.0,
        "hsl_cooldown_ms_lo": 7200000.0,
        "hsl_memory_ema_span_minutes": 43200.5,
        "hsl_signal_mode": 2.0,
        "hsl_cooldown_ms_hi": 0.0,
    }


@pytest.mark.parametrize(
    ("signal_mode", "expected_id"),
    [("portfolio", 0.0), ("pside", 1.0), ("coin", 2.0)],
)
def test_single_coin_hsl_packs_explicit_signal_mode_ids(signal_mode, expected_id):
    packed = _hsl_params(
        {
            "hsl_enabled": False,
            "hsl_scale_budget_with_excess_allowance": False,
            "hsl_memory_ema_span_minutes": 43200.0,
            "hsl_drawdown_threshold_fraction": 0.1,
            "hsl_drawdown_fraction_ema_span_minutes": 1.0,
            "hsl_cooldown_minutes_after_red": 0.0,
            "hsl_slot_count": 1,
        },
        signal_mode=signal_mode,
    )

    assert packed["hsl_signal_mode"] == expected_id


@pytest.mark.parametrize("signal_mode", ["portfolio", "coin", "pside"])
def test_dual_side_single_coin_hsl_accepts_all_signal_modes(signal_mode):
    validate_hsl_signal_topology(signal_mode, coin_count=1, enabled_side_count=2)


def test_one_sided_single_coin_hsl_accepts_portfolio_signal_mode():
    validate_hsl_signal_topology("portfolio", coin_count=1, enabled_side_count=1)


def test_single_coin_hsl_rejects_unknown_signal_mode():
    with pytest.raises(ValueError, match="coin, position_side, or portfolio"):
        validate_hsl_signal_topology("unified", coin_count=1, enabled_side_count=1)


@pytest.mark.parametrize("signal_mode", ["portfolio", "pside", "coin"])
def test_one_sided_multicoin_hsl_accepts_all_signal_modes(signal_mode):
    validate_hsl_signal_topology(signal_mode, coin_count=3, enabled_side_count=1)


def test_dual_side_multicoin_hsl_accepts_decomposable_pside_mode():
    validate_hsl_signal_topology("pside", coin_count=3, enabled_side_count=2)


@pytest.mark.parametrize("signal_mode", ["portfolio", "pside", "coin"])
def test_dual_side_multicoin_hsl_accepts_shared_account_controller(signal_mode):
    validate_hsl_signal_topology(
        signal_mode,
        coin_count=3,
        enabled_side_count=2,
        shared_account_controller=True,
    )


@pytest.mark.parametrize("signal_mode", ["coin", "portfolio"])
def test_dual_side_multicoin_hsl_rejects_joint_account_modes(signal_mode):
    with pytest.raises(ValueError, match="supports only position_side"):
        validate_hsl_signal_topology(signal_mode, coin_count=3, enabled_side_count=2)


def test_directional_parameter_matrix_keeps_side_values_separate():
    proxy = SharedAccountReplay.__new__(SharedAccountReplay)
    proxy.hsl_signal_mode = "coin"
    proxy.base_params = {
        "long": {key: 1.0 for key in EMA_ANCHOR_PARAM_KEYS},
        "short": {key: 2.0 for key in EMA_ANCHOR_PARAM_KEYS},
    }
    proxy.param_keys = EMA_ANCHOR_PARAM_KEYS

    matrix = np.concatenate([proxy._parameter_matrix([{"long_offset_base": 0.125, "short_offset_base": 0.25}], side=side) for side in ("long", "short")], axis=1)

    assert matrix.shape == (1, 2 * len(EMA_ANCHOR_PARAM_KEYS))
    offset_index = EMA_ANCHOR_PARAM_KEYS.index("offset_base")
    assert matrix[0, offset_index] == 0.125
    assert matrix[0, len(EMA_ANCHOR_PARAM_KEYS) + offset_index] == 0.25




@pytest.mark.parametrize(("side", "base"), [("long", 1.0), ("short", 2.0)])
def test_multicoin_parameter_matrix_uses_only_enabled_side(side, base):
    proxy = SharedAccountReplay.__new__(SharedAccountReplay)
    proxy.hsl_signal_mode = "coin"

    proxy.sides = [side]
    proxy.base_params = {side: {key: base for key in EMA_ANCHOR_MULTICOIN_PARAM_KEYS}}

    other_side = "short" if side == "long" else "long"
    matrix = proxy._parameter_matrix(
        [
            {
                f"{side}_offset_base": 0.125,
                f"{side}_we_excess_allowance_fraction": 0.25,
                f"{side}_twel_enforcer_threshold_ratio": 0.8,
                f"{other_side}_offset_base": 9.0,
            }
        ]
    )

    assert matrix.shape == (1, len(EMA_ANCHOR_MULTICOIN_PARAM_KEYS))
    offset_index = EMA_ANCHOR_MULTICOIN_PARAM_KEYS.index("offset_base")
    assert matrix[0, offset_index] == 0.125
    assert matrix[
        0, EMA_ANCHOR_MULTICOIN_PARAM_KEYS.index("we_excess_allowance_fraction")
    ] == pytest.approx(0.25)
    assert matrix[
        0, EMA_ANCHOR_MULTICOIN_PARAM_KEYS.index("twel_enforcer_threshold_ratio")
    ] == pytest.approx(0.8)


def test_multicoin_parameter_matrix_keeps_dual_side_values_separate():
    proxy = SharedAccountReplay.__new__(SharedAccountReplay)
    proxy.hsl_signal_mode = "coin"

    proxy.sides = ["long", "short"]
    proxy.base_params = {
        "long": {key: 1.0 for key in EMA_ANCHOR_MULTICOIN_PARAM_KEYS},
        "short": {key: 2.0 for key in EMA_ANCHOR_MULTICOIN_PARAM_KEYS},
    }
    candidate = {"long_offset_base": 0.125, "short_offset_base": 0.25}

    long_matrix = proxy._parameter_matrix([candidate], "long")
    short_matrix = proxy._parameter_matrix([candidate], "short")

    offset_index = EMA_ANCHOR_MULTICOIN_PARAM_KEYS.index("offset_base")
    assert long_matrix[0, offset_index] == 0.125
    assert short_matrix[0, offset_index] == 0.25


@pytest.mark.parametrize("side", ["long", "short"])
def test_multicoin_tm_parameter_matrix_keeps_forager_and_strategy_values(side):
    proxy = SharedAccountReplay.__new__(SharedAccountReplay)
    proxy.hsl_signal_mode = "coin"

    proxy.sides = [side]
    proxy.param_keys = TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS
    proxy.base_params = {
        side: {key: 1.0 for key in TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS}
    }

    matrix = proxy._parameter_matrix(
        [
            {
                f"{side}_entry_threshold_base": 0.125,
                f"{side}_forager_score_weights_volume": 0.25,
                f"{side}_we_excess_allowance_fraction": 0.4,
                f"{side}_twel_enforcer_threshold_ratio": 0.75,
            }
        ]
    )

    assert matrix.shape == (1, len(TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS))
    assert (
        matrix[
            0,
            TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS.index("entry_threshold_base"),
        ]
        == 0.125
    )
    assert (
        matrix[
            0,
            TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS.index("forager_score_weights_volume"),
        ]
        == 0.25
    )
    assert matrix[
        0,
        TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS.index("we_excess_allowance_fraction"),
    ] == pytest.approx(0.4)
    assert matrix[
        0,
        TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS.index("twel_enforcer_threshold_ratio"),
    ] == pytest.approx(0.75)


def test_multicoin_tm_parameter_matrix_keeps_dual_side_values_separate():
    proxy = SharedAccountReplay.__new__(SharedAccountReplay)
    proxy.hsl_signal_mode = "coin"

    proxy.sides = ["long", "short"]
    proxy.param_keys = TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS
    proxy.base_params = {
        "long": {key: 1.0 for key in TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS},
        "short": {key: 2.0 for key in TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS},
    }
    candidate = {
        "long_entry_threshold_base": 0.125,
        "short_entry_threshold_base": 0.25,
    }

    long_matrix = proxy._parameter_matrix([candidate], "long")
    short_matrix = proxy._parameter_matrix([candidate], "short")

    index = TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS.index("entry_threshold_base")
    assert long_matrix[0, index] == 0.125
    assert short_matrix[0, index] == 0.25








def test_multicoin_coin_overrides_pack_only_explicit_exact_values():
    strategy_base = {key: 1.0 for key in EMA_ANCHOR_PARAM_KEYS[:-2]}
    strategy_override = dict(strategy_base, offset_base=0.25, ema_span_0_minutes=90.0)
    payload = SimpleNamespace(
        strategy_params_list=[
            {"long": strategy_base},
            {"long": strategy_override},
        ],
        bot_params_list=[
            {
                "long": {
                    "risk_entry_cooldown_minutes": 0.0,
                    "wallet_exposure_limit_ratio": -1.0,
                }
            },
            {
                "long": {
                    "risk_entry_cooldown_minutes": 15.0,
                    "wallet_exposure_limit_ratio": 0.4,
                    "risk_we_excess_allowance_fraction": 0.25,
                    "unstuck_ema_span_0_minutes": 17.25,
                    "unstuck_ema_span_1_minutes": 211.75,
                    "unstuck_enabled": True,
                    "unstuck_ema_gating_enabled": False,
                            "unstuck_ema_distance_fraction": -0.01,
                    "unstuck_loss_allowance_fraction": 0.02,
                    "unstuck_exposure_trigger_ratio": 0.85,
                }
            },
        ],
    )
    _complete_hsl_payload(payload)
    config = {
        "coin_overrides": {
            "ETH": {
                "bot": {
                    "long": {
                        "strategy": {
                            "ema_anchor": {"offset_base": 0.25, "ema_span_0_minutes": 90.0}
                        },
                        "entry_cooldown": {"base_duration_minutes": 15.0},
                        "risk": {
                            "unstuck": {
                                "ema_span_0_minutes": 17.25,
                                "ema_span_1_minutes": 211.75,
                                "enabled": True,
                                "ema_gating_enabled": False,
                                "ema_distance_fraction": -0.01,
                                "loss_allowance_fraction": 0.02,
                                "exposure_trigger_ratio": 0.85,
                            },
                            "we_excess_allowance_fraction": 0.25,
                        },
                        "wallet_exposure_limit_ratio": 0.4,

                    }
                }
            }
        }
    }

    matrix, contract = build_ema_coin_parameters(
        config=config,
        mss={"BTC": {}, "ETH": {}},
        exchange="bybit",
        coins=["BTC", "ETH"],
        payload=payload,
        side="long",
        resolve_override=lambda config, _mss, _exchange, coin: config[
            "coin_overrides"
        ].get(coin, {}),
    )

    assert matrix.shape == (2, EMA_ANCHOR_COIN_OVERRIDE_COLS)
    assert np.isnan(matrix[0]).all()
    assert matrix[1, EMA_ANCHOR_PARAM_KEYS.index("offset_base")] == pytest.approx(0.25)
    assert matrix[1, EMA_ANCHOR_PARAM_KEYS.index("ema_span_0_minutes")] == pytest.approx(90.0)
    assert matrix[1, 10] == pytest.approx(15.0)
    assert matrix[1, 11] == pytest.approx(0.4)
    assert matrix[1, 12] == pytest.approx(0.25)
    assert matrix[1, 13:19].tolist() == pytest.approx(
        [1.0, 0.0, np.nan, -0.01, 0.02, 0.85], nan_ok=True
    )
    start = EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN
    assert np.isnan(matrix[1, 19:start]).all()
    assert matrix[1, start : start + 2].tolist() == pytest.approx([17.25, 211.75])
    assert np.isnan(matrix[1, start + 2 :]).all()
    assert contract["coins"] == ["BTC", "ETH"]
    assert contract["values"][0] == [None] * EMA_ANCHOR_COIN_OVERRIDE_COLS
    assert contract["exact_overrides"] == [
        {},
        config["coin_overrides"]["ETH"],
    ]


def test_coin_override_contract_keeps_exact_values_beyond_float32_precision():
    first = 0.4
    second = float(np.nextafter(first, 1.0))

    def build(value):
        config = {
            "coin_overrides": {
                "ETH": {
                    "bot": {"long": {"strategy": {"ema_anchor": {"offset_base": value}}}}
                }
            }
        }
        payload = SimpleNamespace(
            strategy_params_list=[{"long": {"offset_base": value}}],
            bot_params_list=[
                {
                    "long": {
                        "entry_eligible": True,
                        "wallet_exposure_limit_ratio": -1.0,
                    }
                }
            ],
        )
        _complete_hsl_payload(payload)
        return build_ema_coin_parameters(
            config=config,
            mss={"ETH": {}},
            exchange="bybit",
            coins=["ETH"],
            payload=payload,
            side="long",
            resolve_override=lambda config, _mss, _exchange, coin: config[
                "coin_overrides"
            ].get(coin, {}),
        )

    first_matrix, first_contract = build(first)
    second_matrix, second_contract = build(second)

    assert first_matrix.dtype == second_matrix.dtype == np.float64
    assert not np.array_equal(first_matrix, second_matrix, equal_nan=True)
    assert np.array_equal(first_matrix.astype(np.float32), second_matrix.astype(np.float32), equal_nan=True)
    assert first_contract["values"] != second_contract["values"]
    assert first_contract["exact_overrides"] != second_contract["exact_overrides"]
    first_exact = first_contract["exact_overrides"][0]["bot"]["long"]
    second_exact = second_contract["exact_overrides"][0]["bot"]["long"]
    assert first_exact["strategy"]["ema_anchor"]["offset_base"] == first
    assert second_exact["strategy"]["ema_anchor"]["offset_base"] == second


def test_coin_override_contract_keeps_backtest_inert_live_values():
    exact_patch = {
        "live": {
            "modes": {"long": "graceful_stop", "short": "panic"},
            "account": {"leverage": 3},
        }
    }
    config = {"coin_overrides": {"ETH": exact_patch}}
    payload = SimpleNamespace(
        strategy_params_list=[{"long": {}}],
        bot_params_list=[
            {
                "long": {
                    "entry_eligible": True,
                    "is_forced_active": False,
                    "wallet_exposure_limit_ratio": -1.0,
                }
            }
        ],
    )
    _complete_hsl_payload(payload)

    matrix, contract = build_ema_coin_parameters(
        config=config,
        mss={"ETH": {}},
        exchange="bybit",
        coins=["ETH"],
        payload=payload,
        side="long",
        resolve_override=lambda config, _mss, _exchange, coin: config[
            "coin_overrides"
        ].get(coin, {}),
    )

    assert np.isnan(matrix).all()
    assert contract["values"] == [[None] * EMA_ANCHOR_COIN_OVERRIDE_COLS]
    assert contract["exact_overrides"] == [exact_patch]


@pytest.mark.parametrize(
    ("builder", "strategy", "forced_column"),
    [
        (
            build_ema_coin_parameters,
            {},
            EMA_ANCHOR_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN,
        ),
        (
            build_tm_coin_parameters,
            {"entry": {}, "close": {}},
            TRAILING_MARTINGALE_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN,
        ),
    ],
)
def test_multicoin_coin_overrides_pack_forced_normal_active_slot(
    builder, strategy, forced_column
):
    payload = SimpleNamespace(
        strategy_params_list=[{"long": strategy}, {"long": strategy}],
        bot_params_list=[
            {
                "long": {
                    "entry_eligible": True,
                    "is_forced_active": False,
                    "total_wallet_exposure_limit_ratio": 1.0,
                    "wallet_exposure_limit_ratio": -1.0,
                }
            },
            {
                "long": {
                    "entry_eligible": True,
                    "is_forced_active": True,
                    "total_wallet_exposure_limit_ratio": 1.0,
                    "wallet_exposure_limit_ratio": -1.0,
                }
            },
        ],
    )
    _complete_hsl_payload(payload)
    config = {"coin_overrides": {"ETH": {"live": {"modes": {"long": "normal"}}}}}

    matrix, contract = builder(
        config=config,
        mss={"BTC": {}, "ETH": {}},
        exchange="bybit",
        coins=["BTC", "ETH"],
        payload=payload,
        side="long",
        resolve_override=lambda config, _mss, _exchange, coin: config[
            "coin_overrides"
        ].get(coin, {}),
    )

    assert np.isnan(matrix[0, forced_column])
    assert matrix[1, forced_column] == 1.0
    assert contract["values"][0][forced_column] is None
    assert contract["values"][1][forced_column] == 1.0


def test_multicoin_coin_overrides_pack_dual_sides_independently():
    strategy_base = {key: 1.0 for key in EMA_ANCHOR_PARAM_KEYS[:-2]}
    payload = SimpleNamespace(
        strategy_params_list=[
            {"long": strategy_base, "short": strategy_base},
            {
                "long": dict(strategy_base, offset_base=0.25),
                "short": dict(strategy_base, offset_base=0.5),
            },
        ],
        bot_params_list=[
            {
                "long": {
                    "risk_entry_cooldown_minutes": 0.0,
                    "wallet_exposure_limit_ratio": -1.0,
                },
                "short": {
                    "risk_entry_cooldown_minutes": 0.0,
                    "wallet_exposure_limit_ratio": -1.0,
                },
            },
            {
                "long": {
                    "risk_entry_cooldown_minutes": 0.0,
                    "wallet_exposure_limit_ratio": 0.4,
                },
                "short": {
                    "risk_entry_cooldown_minutes": 30.0,
                    "wallet_exposure_limit_ratio": -1.0,
                },
            },
        ],
    )
    _complete_hsl_payload(payload)
    config = {
        "coin_overrides": {
            "ETH": {
                "bot": {
                    "long": {
                        "strategy": {"ema_anchor": {"offset_base": 0.25}},
                        "wallet_exposure_limit_ratio": 0.4,
                    },
                    "short": {
                        "strategy": {"ema_anchor": {"offset_base": 0.5}},
                        "entry_cooldown": {"base_duration_minutes": 30.0},
                    },
                }
            }
        }
    }

    def resolver(config, _mss, _exchange, coin):
        return config["coin_overrides"].get(coin, {})

    long_matrix, _ = build_ema_coin_parameters(
        config=config,
        mss={"BTC": {}, "ETH": {}},
        exchange="bybit",
        coins=["BTC", "ETH"],
        payload=payload,
        side="long",
        resolve_override=resolver,
    )
    short_matrix, _ = build_ema_coin_parameters(
        config=config,
        mss={"BTC": {}, "ETH": {}},
        exchange="bybit",
        coins=["BTC", "ETH"],
        payload=payload,
        side="short",
        resolve_override=resolver,
    )

    offset_index = EMA_ANCHOR_PARAM_KEYS.index("offset_base")
    assert long_matrix[1, offset_index] == pytest.approx(0.25)
    assert long_matrix[1, 11] == pytest.approx(0.4)
    assert np.isnan(long_matrix[1, 10])
    assert short_matrix[1, offset_index] == pytest.approx(0.5)
    assert short_matrix[1, 10] == pytest.approx(30.0)
    assert np.isnan(short_matrix[1, 11])


@pytest.mark.parametrize(
    ("builder", "wallet_exposure_column"),
    [
        (build_ema_coin_parameters, 11),
        (build_tm_coin_parameters, 24),
    ],
)
def test_multicoin_coin_overrides_preserve_side_entry_eligibility(
    builder, wallet_exposure_column
):
    strategy = {
        "entry": {},
        "close": {},
    }
    payload = SimpleNamespace(
        strategy_params_list=[
            {"long": strategy},
            {"long": strategy},
        ],
        bot_params_list=[
            {
                "long": {
                    "entry_eligible": False,
                    "total_wallet_exposure_limit_ratio": 1.0,
                    "wallet_exposure_limit_ratio": 0.0,
                }
            },
            {
                "long": {
                    "entry_eligible": True,
                    "total_wallet_exposure_limit_ratio": 1.0,
                    "wallet_exposure_limit_ratio": -1.0,
                }
            },
        ],
    )
    _complete_hsl_payload(payload)

    matrix, contract = builder(
        config={"coin_overrides": {}},
        mss={"BTC": {}, "ETH": {}},
        exchange="bybit",
        coins=["BTC", "ETH"],
        payload=payload,
        side="long",
        resolve_override=lambda *_args: {},
    )

    assert matrix[0, wallet_exposure_column] == 0.0
    assert np.isnan(matrix[1, wallet_exposure_column])
    assert contract["values"][0][wallet_exposure_column] == 0.0
    assert contract["values"][1][wallet_exposure_column] is None


def test_multicoin_coin_overrides_pack_complete_hsl_group():
    strategy = {key: 1.0 for key in EMA_ANCHOR_PARAM_KEYS[:-2]}
    effective_hsl = {
        "hsl_enabled": False,
        "hsl_drawdown_threshold_fraction": 0.2,
        "hsl_drawdown_fraction_ema_span_minutes": 5.5,
        "hsl_memory_ema_span_minutes": 7.5,
        "hsl_scale_budget_with_excess_allowance": True,
        "hsl_cooldown_minutes_after_red": 12.5,
        "hsl_panic_close_order_type": "market",
    }
    payload = SimpleNamespace(
        strategy_params_list=[{"long": strategy}, {"long": strategy}],
        bot_params_list=[
            {"long": {}},
            {"long": effective_hsl},
        ],
    )
    _complete_hsl_payload(payload)
    hsl_patch = {
        "enabled": False,
        "drawdown_threshold_fraction": 0.2,
        "drawdown_fraction_ema_span_minutes": 5.5,
        "memory_ema_span_minutes": 7.5,
        "scale_budget_with_excess_allowance": True,
        "cooldown_after_red_minutes": 12.5,
        "panic_close_order_type": "market",
    }
    config = {"coin_overrides": {"ETH": {"bot": {"long": {"risk": {"hsl": hsl_patch}}}}}}

    matrix, contract = build_ema_coin_parameters(
        config=config,
        mss={"BTC": {}, "ETH": {}},
        exchange="bybit",
        coins=["BTC", "ETH"],
        payload=payload,
        side="long",
        resolve_override=lambda config, _mss, _exchange, coin: config[
            "coin_overrides"
        ].get(coin, {}),
    )

    assert matrix.shape == (2, EMA_ANCHOR_COIN_OVERRIDE_COLS)
    assert np.isnan(matrix[0]).all()
    assert matrix[
        1, 19:EMA_ANCHOR_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN
    ].tolist() == pytest.approx([0.0, 0.2, 5.5, 750000.0, 0.0, 1.0, 7.5, 1.0])
    assert contract["values"][1][
        19:EMA_ANCHOR_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN
    ] == pytest.approx(
        matrix[1, 19:EMA_ANCHOR_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN].tolist()
    )
    assert np.isnan(matrix[1, EMA_ANCHOR_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN])


def test_multicoin_coin_overrides_reject_invalid_hsl_panic_order_type():
    strategy = {key: 1.0 for key in EMA_ANCHOR_PARAM_KEYS[:-2]}
    payload = SimpleNamespace(
        strategy_params_list=[{"long": strategy}, {"long": strategy}],
        bot_params_list=[
            {"long": {}},
            {
                "long": {
                    "hsl_enabled": True,
                    "hsl_scale_budget_with_excess_allowance": False,
                    "hsl_panic_close_order_type": "makret",
                }
            },
        ],
    )
    _complete_hsl_payload(payload)
    config = {
        "coin_overrides": {
            "ETH": {"bot": {"long": {"risk": {"hsl": {"panic_close_order_type": "makret"}}}}}
        }
    }

    with pytest.raises(ValueError, match="to be limit or market"):
        build_ema_coin_parameters(
            config=config,
            mss={"BTC": {}, "ETH": {}},
            exchange="bybit",
            coins=["BTC", "ETH"],
            payload=payload,
            side="long",
            resolve_override=lambda config, _mss, _exchange, coin: config[
                "coin_overrides"
            ].get(coin, {}),
        )


def test_multicoin_tm_coin_overrides_pack_only_explicit_exact_values():
    assert (
        tuple(key for key, _path in TRAILING_MARTINGALE_COIN_OVERRIDE_PATHS)
        == TRAILING_MARTINGALE_PARAM_KEYS[:23]
    )
    strategy_base = {
        "log_range_ema_span_1h_candles": 30.0,
        "log_range_ema_span_minutes": 40.0,
        "entry": {
            "ema_span_0_minutes": 10.0,
            "ema_span_1_minutes": 20.0,
            "ema_gate_mode": "all",
            "reentry_qty_multiplier": 1.1,
            "initial_ema_distance_fraction": 0.01,
            "initial_qty_fraction": 0.02,
            "threshold_base": 0.03,
            "threshold_exposure_ratio_slope": 0.04,
            "threshold_log_range_1h_slope": 0.05,
            "threshold_log_range_1m_slope": 0.06,
            "retracement_base": 0.007,
            "retracement_exposure_ratio_slope": 0.08,
            "retracement_log_range_1h_slope": 0.09,
            "retracement_log_range_1m_slope": 0.1,
        },
        "close": {
            "qty_fraction": 0.2,
            "threshold_base": 0.03,
            "threshold_exposure_ratio_slope": 0.04,
            "threshold_log_range_1h_slope": 0.05,
            "threshold_log_range_1m_slope": 0.06,
            "retracement_base": 0.007,
            "retracement_log_range_1h_slope": 0.09,
            "retracement_log_range_1m_slope": 0.1,
        },
    }
    strategy_override = {
        **strategy_base,
        "entry": {
            **strategy_base["entry"],
            "ema_gate_mode": "reentry",
            "threshold_base": 0.25,
            "retracement_base": 1.0e-50,
        },
        "close": {
            **strategy_base["close"],
            "qty_fraction": 0.5,
            "retracement_base": 1.0e-50,
        },
    }
    payload = SimpleNamespace(
        strategy_params_list=[
            {"long": strategy_base},
            {"long": strategy_override},
        ],
        bot_params_list=[
            {
                "long": {
                    "risk_entry_cooldown_minutes": 0.0,
                    "total_wallet_exposure_limit_ratio": 1.0,
                    "wallet_exposure_limit_ratio": -1.0,
                }
            },
            {
                "long": {
                    "risk_entry_cooldown_minutes": 15.0,
                    "total_wallet_exposure_limit_ratio": 1.0,
                    "wallet_exposure_limit_ratio": 0.4,
                    "risk_we_excess_allowance_fraction": 0.25,
                    "risk_wel_enforcer_enabled": True,
                    "risk_wel_enforcer_threshold_ratio": 0.8,
                    "unstuck_enabled": True,
                    "unstuck_ema_gating_enabled": False,
                            "unstuck_ema_distance_fraction": -0.01,
                    "unstuck_loss_allowance_fraction": 0.02,
                    "unstuck_exposure_trigger_ratio": 0.85,
                }
            },
        ],
    )
    _complete_hsl_payload(payload)
    config = {
        "coin_overrides": {
            "ETH": {
                "bot": {
                    "long": {
                        "strategy": {
                            "trailing_martingale": {
                                "entry": {
                                    "ema_gate_mode": "reentry",
                                    "threshold_base": 0.25,
                                    "retracement_base": 1.0e-50,
                                },
                                "close": {
                                    "qty_fraction": 0.5,
                                    "retracement_base": 1.0e-50,
                                },
                            }
                        },
                        "entry_cooldown": {"base_duration_minutes": 15.0},
                        "risk": {
                            "unstuck": {
                                "enabled": True,
                                "ema_gating_enabled": False,
                                "ema_distance_fraction": -0.01,
                                "loss_allowance_fraction": 0.02,
                                "exposure_trigger_ratio": 0.85,
                            },
                            "we_excess_allowance_fraction": 0.25,
                            "position_exposure_enforcer": {
                                "enabled": True,
                                'threshold_ratio': 0.8,
                            },
                        },
                        "wallet_exposure_limit_ratio": 0.4,

                    }
                }
            }
        }
    }

    matrix, contract = build_tm_coin_parameters(
        config=config,
        mss={"BTC": {}, "ETH": {}},
        exchange="bybit",
        coins=["BTC", "ETH"],
        payload=payload,
        side="long",
        resolve_override=lambda config, _mss, _exchange, coin: config[
            "coin_overrides"
        ].get(coin, {}),
    )

    assert matrix.shape == (2, TRAILING_MARTINGALE_COIN_OVERRIDE_COLS)
    assert np.isnan(matrix[0]).all()
    assert matrix[1, 7] == pytest.approx(0.25)
    assert matrix[1, 11] == 1.0e-50  # Preserve authored precision until shader packing.
    assert matrix[1, 15] == pytest.approx(0.5)
    assert matrix[1, 20] == 1.0e-50
    assert matrix[1, TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_INITIAL_COLUMN] == 0.0
    assert matrix[1, TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_REENTRY_COLUMN] == 1.0
    assert matrix[1, 23] == pytest.approx(15.0)
    assert matrix[1, 24] == pytest.approx(0.4)
    assert matrix[1, 25] == pytest.approx(0.25)
    assert matrix[1, 26] == pytest.approx(1.0)
    assert matrix[1, 27] == pytest.approx(0.8)
    assert matrix[1, 28:34].tolist() == pytest.approx(
        [1.0, 0.0, np.nan, -0.01, 0.02, 0.85], nan_ok=True
    )
    assert np.isnan(
        matrix[
            1,
            34:TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_INITIAL_COLUMN,
        ]
    ).all()
    assert contract["values"][0] == [None] * TRAILING_MARTINGALE_COIN_OVERRIDE_COLS


def test_trailing_parameter_matrix_keeps_nested_flattened_sides_separate():
    proxy = SharedAccountReplay.__new__(SharedAccountReplay)
    proxy.hsl_signal_mode = "coin"
    proxy.param_keys = TRAILING_MARTINGALE_PARAM_KEYS
    proxy.base_params = {
        "long": {key: 1.0 for key in TRAILING_MARTINGALE_PARAM_KEYS},
        "short": {key: 2.0 for key in TRAILING_MARTINGALE_PARAM_KEYS},
    }

    candidate = {"long_entry_threshold_base": 0.125, "short_close_qty_fraction": 0.25}
    matrix = np.concatenate([proxy._parameter_matrix([candidate], side=side)
                             for side in ("long", "short")], axis=1)

    assert matrix.shape == (1, 2 * len(TRAILING_MARTINGALE_PARAM_KEYS))
    entry_index = TRAILING_MARTINGALE_PARAM_KEYS.index("entry_threshold_base")
    close_index = TRAILING_MARTINGALE_PARAM_KEYS.index("close_qty_fraction")
    assert matrix[0, entry_index] == 0.125
    assert matrix[0, len(TRAILING_MARTINGALE_PARAM_KEYS) + close_index] == 0.25


def test_gpu_side_enablement_uses_config_risk_not_per_coin_sentinel():
    config = {
        "bot": {
            "long": {
                "enabled": True,
                "risk": {"total_wallet_exposure_limit_ratio": 1.0, "max_positions": 1},
                "universe": {"approved_coins": ["BTC"]},
            },
            "short": {
                "enabled": True,
                "risk": {"total_wallet_exposure_limit_ratio": 0.0, "max_positions": 0},
                "universe": {"approved_coins": ["BTC"]},
            },
        },
        "live": {},
    }

    assert gpu_side_enabled(config, "long")
    assert not gpu_side_enabled(config, "short")


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("disabled", (0.0, 0.0)),
        ("all", (1.0, 1.0)),
        ("initial", (1.0, 0.0)),
        ("reentry", (0.0, 1.0)),
    ],
)
def test_trailing_martingale_flattening_preserves_nested_params_and_gates(
    mode, expected
):
    strategy = {
        "log_range_ema_span_1h_candles": 30.0,
        "log_range_ema_span_minutes": 40.0,
        "entry": {
            "ema_span_0_minutes": 10.0,
            "ema_span_1_minutes": 20.0,
            "ema_gate_mode": mode,
            "reentry_qty_multiplier": 1.1,
            "initial_ema_distance_fraction": 0.01,
            "initial_qty_fraction": 0.02,
            "threshold_base": 0.03,
            "threshold_exposure_ratio_slope": 0.04,
            "threshold_log_range_1h_slope": 0.05,
            "threshold_log_range_1m_slope": 0.06,
            "retracement_base": 0.007,
            "retracement_exposure_ratio_slope": 0.08,
            "retracement_log_range_1h_slope": 0.09,
            "retracement_log_range_1m_slope": 0.1,
        },
        "close": {
            "qty_fraction": 0.2,
            "threshold_base": 0.03,
            "threshold_exposure_ratio_slope": 0.04,
            "threshold_log_range_1h_slope": 0.05,
            "threshold_log_range_1m_slope": 0.06,
            "retracement_base": 0.007,
            "retracement_log_range_1h_slope": 0.09,
            "retracement_log_range_1m_slope": 0.1,
        },
    }
    flattened = flatten_trailing_martingale_params(
        strategy,
        {"entry_cooldown_minutes": 7.0, "total_wallet_exposure_limit_ratio": 1.5},
    )

    assert tuple(flattened) == TRAILING_MARTINGALE_PARAM_KEYS
    assert flattened["entry_reentry_qty_multiplier"] == 1.1
    assert flattened["close_qty_fraction"] == 0.2
    assert (flattened["gate_initial"], flattened["gate_reentry"]) == expected


def test_trailing_martingale_flattening_rejects_unknown_gate_mode():
    with pytest.raises(ValueError, match="ema_gate_mode"):
        flatten_trailing_martingale_params(
            {
                "entry": {"ema_gate_mode": "mystery"},
                "close": {},
            },
            {"total_wallet_exposure_limit_ratio": 1.0},
        )


def test_trailing_martingale_flattening_reads_canonical_payload_cooldown():
    strategy = {
        "log_range_ema_span_1h_candles": 30.0,
        "log_range_ema_span_minutes": 40.0,
        "entry": {"ema_span_0_minutes": 10.0, "ema_span_1_minutes": 20.0, "ema_gate_mode": "all"},
        "close": {},
    }
    for key in TRAILING_MARTINGALE_COIN_OVERRIDE_PATHS:
        _name, path = key
        target = strategy
        for part in path[:-1]:
            target = target.setdefault(part, {})
        target.setdefault(path[-1], 0.1)

    flattened = flatten_trailing_martingale_params(
        strategy,
        {
            "risk_entry_cooldown_minutes": 37.0,
            "total_wallet_exposure_limit_ratio": 1.5,
        },
    )

    assert flattened["entry_cooldown_minutes"] == 37.0






def test_parameter_columns_keep_candidate_fallback_and_missing_key_failure():
    proxy = SharedAccountReplay.__new__(SharedAccountReplay)
    proxy.hsl_signal_mode = "coin"

    proxy.param_keys = ("offset_base",)
    proxy.sides = ["short"]
    proxy.base_params = {"short": {}}
    np.testing.assert_array_equal(
        proxy._parameter_matrix([{"short_offset_base": 0.125}]), [[0.125]]
    )
    with pytest.raises(KeyError, match="offset_base"):
        proxy._parameter_matrix([{}])
    with pytest.raises((TypeError, ValueError)):
        proxy._parameter_matrix([{"short_offset_base": None}])


def _suite_batch_proxy():
    proxy = object.__new__(SharedAccountReplay)
    proxy.hsl_signal_mode = "coin"

    proxy._torch = object()
    proxy.strategy_kind = "trailing_martingale"
    proxy.sides = ["long"]
    proxy.data = object()
    proxy.run = ProxyRun(1000, 5, 10, 600000, 600000, 0, 60000, 0.05, 0, 999)
    proxy._runner_specs = {
        "long": (
            SimpleNamespace,
            dict(
                side="long",
                coin_overrides=np.array([[np.nan, 1.0]]),
                btc_prices=np.array([1.0, 2.0]),
            ),
        )
    }
    proxy.checkpoint_contract = dict(
        base_params={"long": {"n_positions": 4}},
        backtest={"loss_gate_enabled": False, "loss_gate_max_drawdown_fraction": None}
    )
    proxy.coin_override_contract = {"coins": ["A", "B"]}
    proxy.needed_metrics = {"cagr_fraction_strategy_equity"}
    proxy.weighted_equity_metrics = ()
    proxy.couple_unstuck_emas = False
    proxy.batch_size = 1024
    proxy.max_dispatch_candidate_bars = 500000000
    return proxy


@pytest.mark.parametrize(
    "changed",
    [
        "data",
        "run",
        "runtime",
        "overrides",
        "btc",
        "metrics",
        "coupling",
        "batch",
        "work_limit",
        "interrupt",
    ],
)
@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_suite_batch_key_rejects_changed_execution_inputs(monkeypatch, changed, device):
    import copy
    from dataclasses import replace
    from optimization.gpu import service

    monkeypatch.setattr(service, "gpu_device", lambda _: device)
    first = _suite_batch_proxy()
    second = copy.copy(first)
    original = first.suite_batch_key()
    assert original is not None
    second.checkpoint_contract = copy.deepcopy(first.checkpoint_contract)
    second.checkpoint_contract["base_params"]["long"]["n_positions"] = 20
    assert second.suite_batch_key() == original
    if changed == "data":
        second.data = object()
    elif changed == "run":
        second.run = replace(first.run, starting_balance=2000)
    elif changed == "runtime":
        second.checkpoint_contract["backtest"]["loss_gate_max_drawdown_fraction"] = 0.5
    elif changed in ("overrides", "btc"):
        second._runner_specs = copy.deepcopy(first._runner_specs)
        second._runner_specs["long"][1][
            "coin_overrides" if changed == "overrides" else "btc_prices"
        ].flat[-1] = 9
    elif changed == "metrics":
        second.needed_metrics = {"sortino_ratio_strategy_equity"}
    elif changed == "coupling":
        second.couple_unstuck_emas = True
    elif changed == "batch":
        second.batch_size = 512
    elif changed == "interrupt":
        second._runner_specs = copy.deepcopy(first._runner_specs)
        second._runner_specs["long"][1]["interrupt_check"] = lambda: None
    else:
        second.max_dispatch_candidate_bars = 1000
    assert second.suite_batch_key() != original


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_suite_batching_rejects_unsupported_topologies(monkeypatch, device):
    from optimization.gpu import service

    proxy = _suite_batch_proxy()
    monkeypatch.setattr(service, "gpu_device", lambda _: device)
    proxy.sides = ["long", "short"]
    assert proxy.suite_batch_key() is None
    proxy.sides = ["long"]
    proxy.strategy_kind = "ema_anchor"
    assert proxy.suite_batch_key() is None


def test_suite_materialization_preserves_parameter_and_metric_defaults():
    proxy = _suite_batch_proxy()
    proxy.param_keys = ["n_positions", "total_wallet_exposure_limit_ratio", "ema_span_0_minutes"]
    proxy.base_params = {"long": dict(zip(proxy.param_keys, [4, 1.5, 32]))}
    proxy.base_total_wallet_exposure_limit_ratios = {"long": 1.5, "short": 0}
    proxy.base_n_positions = {"long": 4, "short": 0}
    original = [{"long_ema_span_0_minutes": 64}]
    result = proxy.materialize_suite_candidates(original)
    assert result == [
        dict(
            long_n_positions=4.0,
            long_total_wallet_exposure_limit_ratio=1.5,
            long_ema_span_0_minutes=64.0,
            short_n_positions=0,
            short_total_wallet_exposure_limit_ratio=0,
        )
    ]
    np.testing.assert_array_equal(
        proxy._parameter_matrix(result), proxy._parameter_matrix(original)
    )
    assert original == [{"long_ema_span_0_minutes": 64}]


@pytest.mark.parametrize(
    "policy, feature",
    [("gate", "realized-loss close sizing"), ("coin_unstuck", "unstuck exposure sizing")],
)
def test_gpu_replay_qualifies_active_close_sizing_on_rocm(monkeypatch, policy, feature):
    from config.gpu import validate_gpu_realized_close_policies
    from optimization.gpu import service
    from tools.gpu_parity import build_parser, fixture_inputs

    config, *_ = fixture_inputs(build_parser().parse_args([
        "--fixture", "trailing_martingale", "--sides", "long", "--coins", "2", "--bars", "128",
    ]))
    gate = config["bot"]["portfolio"]["risk"]["loss_realization"]["loss_gate"]
    gate.update(enabled=policy == "gate", max_realized_drawdown_fraction=0.0)
    if policy == "coin_unstuck":
        config["coin_overrides"] = {
            "COIN00": {"bot": {"long": {"risk": {"unstuck": {"enabled": True}}}}}
        }
    validate_gpu_realized_close_policies(config, target_vendor="amd")
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.setattr(service, "gpu_device", lambda _: "cuda")
    monkeypatch.setattr(service, "gpu_vendor", lambda _: "amd")
    with pytest.raises(ValueError, match="three dimensions"):
        SharedAccountReplay(
            config=config, hlcvs=None, mss={}, btc=None, timestamps=None,
            exchange="binance", batch_size=1, needed_metrics=["cagr_fraction_strategy_equity"],
        )
    with pytest.raises(ValueError, match=rf"does not support v9 {feature}.*CPU"):
        validate_gpu_realized_close_policies(config, target_vendor="intel")
@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("device,factual,expected", [
    ("cuda", True, (True, 64, 128)),
    ("mps", True, (True, 64, 8192)),
])
def test_native_plan_has_interrupt_boundaries_on_both_devices(strategy, device, factual, expected):
    assert _mps_multicoin_dispatch_plan(
        strategy, 64, n_bars=11520, n_coins=25, n_sides=2,
        max_candidate_bars=1_000_000_000, device=device, factual_hsl=factual,
    ) == expected


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("bars", [128, 512, 8192])
def test_native_short_replays_have_interrupt_boundaries(strategy, bars):
    assert _mps_multicoin_dispatch_plan(
        strategy, 64, n_bars=bars, n_coins=25, n_sides=2,
        max_candidate_bars=1_000_000_000, device="cuda", factual_hsl=True,
    ) == (True, 64, 128)


@pytest.mark.parametrize("strategy", ["ema_anchor", "trailing_martingale"])
@pytest.mark.parametrize("vendor,max_width", [("nvidia", 3125), ("amd", 2048)])
def test_cuda_max_keeps_more_parallel_candidates_inside_temporal_work_budget(
    monkeypatch, strategy, vendor, max_width,
):
    from optimization.gpu import runtime

    monkeypatch.setattr(runtime, "gpu_vendor", lambda: vendor)
    kwargs = dict(n_bars=8192, n_coins=32, n_sides=2, max_candidate_bars=200_000, device="cuda")
    assert _mps_multicoin_dispatch_plan(strategy, 4096, **kwargs) == (True, 24, 128)
    assert _mps_multicoin_dispatch_plan(strategy, 4096, max_throughput=True, **kwargs) == (True, max_width, 1)


@pytest.mark.parametrize("failure", [None, "device", "still_too_large", "metal_moving"])
def test_max_scratch_rejection_bounds_retries_and_preserves_atomic_results(monkeypatch, failure):
    from threading import Event

    from optimization.gpu import service
    from optimization.gpu.autotune import CudaReplayScratchLimit, ReplayScratchLimit
    from optimization.gpu.executor import BacktestRequest, GpuBacktestService

    attempts, reduced = [], []
    preparing, release = Event(), Event()
    device_error = MemoryError("device allocation failed")
    metal = failure == "metal_moving"

    def run(parameters, *, profile, decode_outputs):
        assert not profile and not decode_outputs
        rows = tuple(row[0] for row in parameters)
        attempts.append(rows)
        if metal and len(rows) > 1:
            raise ReplayScratchLimit(len(rows), 3 if len(rows) > 3 else 2, device="Metal")
        if len(rows) > 3:
            raise CudaReplayScratchLimit(len(rows), 3)
        if failure == "still_too_large":
            raise CudaReplayScratchLimit(len(rows), 2)
        if rows[0] == 3 and not metal:
            preparing.set()
            assert release.wait(3)
            if failure == "device":
                raise device_error
        return {"core_observations": rows}

    def finalize(packet, metric_names, **_kwargs):
        assert metric_names == ["value"]
        reduced.append(packet)
        return [{"value": row, "liquidated": False} for row in packet]

    replay = object.__new__(SharedAccountReplay)
    replay._torch = None
    replay._max_throughput = True
    replay._cuda_max_throughput = not metal
    replay.batch_size = 7
    replay.profile_enabled = False
    replay.sides = ["long"]
    replay.fused_runner = None
    replay.runners = {"long": SimpleNamespace(run=run, _refresh_max_mode_scratch_budget=lambda _width: None)}
    replay.metrics_data = {"ts0": 0, "n": 2, "median_window_days": 30}
    replay.run = SimpleNamespace(interval_ms=60_000)
    replay.core_ew_half_life_days = 180.0
    replay.needed_metrics = {"value"}
    replay._parameter_matrix = lambda chunk, _side: np.asarray([[row["value"]] for row in chunk])
    replay._core_hsl_configured_enablement = lambda chunk: [False] * len(chunk)
    monkeypatch.setattr(service, "finalize_observations", finalize)

    executor = GpuBacktestService(batch_size=7, max_pending=7, max_batch_delay=3)
    executor.register_dataset("market", SimpleNamespace(evaluate=replay.evaluate_results))
    try:
        futures = [executor.submit(BacktestRequest(str(row), "market", {"value": row})) for row in range(7)]
        if not metal and failure != "still_too_large":
            assert preparing.wait(3)
            assert not any(future.done() for future in futures)
            assert reduced == [(0, 1, 2)]
        release.set()
        if failure == "device":
            assert all(future.exception(timeout=3) is device_error for future in futures)
            assert attempts == [tuple(range(7)), (0, 1, 2), (3, 4, 5)]
        elif failure == "still_too_large":
            assert all(isinstance(future.exception(timeout=3), CudaReplayScratchLimit) for future in futures)
            assert attempts == [tuple(range(7)), (0, 1, 2)]
            assert not reduced
        else:
            rows = [future.result(timeout=3) for future in futures]
            assert [(row.request_id, row.metrics["value"]) for row in rows] == [(str(i), i) for i in range(7)]
            if metal:
                assert attempts == [tuple(range(7)), (0, 1, 2), *((i,) for i in range(7))]
                assert reduced == attempts[2:]
            else:
                assert attempts == [tuple(range(7)), (0, 1, 2), (3, 4, 5), (6,)]
                assert reduced == attempts[1:]
            assert replay.last_evaluation_split
    finally:
        release.set()
        executor.close(cancel_pending=True)


@pytest.mark.parametrize("pressure", ["precheck", "compiled", "streamed_fails", "cold_stack_fails"])
def test_cuda_max_streaming_pressure_resumes_at_first_unlaunched_slice(monkeypatch, pressure):
    from optimization.gpu import service
    from optimization.gpu.residency import CudaReplayMemoryPressure

    attempts, reduced = [], []
    streamed = False
    switches = 0

    def refresh(_width):
        if pressure == "precheck" and not streamed:
            raise CudaReplayMemoryPressure("dense reserve")

    def run(parameters, *, profile, decode_outputs):
        assert not profile and not decode_outputs
        rows = tuple(row[0] for row in parameters)
        attempts.append((streamed, rows))
        if pressure == "cold_stack_fails":
            transport = "streamed" if streamed else "dense"
            raise CudaReplayMemoryPressure(f"{transport} additional driver stack")
        if rows[0] == 2 and (not streamed or pressure == "streamed_fails"):
            raise CudaReplayMemoryPressure("streamed reserve" if streamed else "dense reserve")
        return {"core_observations": rows}

    def finalize(packet, metric_names, **_kwargs):
        assert metric_names == ["value"]
        reduced.extend(packet)
        return [{"value": row, "liquidated": False} for row in packet]

    def switch(owner):
        nonlocal streamed, switches
        assert not streamed
        streamed = True
        switches += 1
        owner.fused_runner = SimpleNamespace(run=run, _refresh_max_mode_scratch_budget=refresh,
                                             _history_batch_limit=lambda: 3)

    replay = object.__new__(SharedAccountReplay)
    replay._cuda_residency = SimpleNamespace(activate=lambda _owner: None,
                                             can_stream_on_pressure=lambda _owner: not streamed,
                                             stream_on_pressure=switch)
    replay._max_throughput = True
    replay.batch_size = 7
    replay.profile_enabled = False
    replay.sides = ["long", "short"]
    replay.fused_runner = SimpleNamespace(run=run, _refresh_max_mode_scratch_budget=refresh,
                                         _history_batch_limit=lambda: 2)
    replay.metrics_data = {"ts0": 0, "n": 2, "median_window_days": 30}
    replay.run = SimpleNamespace(interval_ms=60_000)
    replay.core_ew_half_life_days = 180.0
    replay.needed_metrics = {"value"}
    replay._parameter_matrix = lambda chunk, _side: np.asarray([[row["value"]] for row in chunk])
    replay._core_hsl_configured_enablement = lambda chunk: [False] * len(chunk)
    monkeypatch.setattr(service, "finalize_observations", finalize)

    candidates = [{"value": number} for number in range(7)]
    if pressure == "cold_stack_fails":
        with pytest.raises(CudaReplayMemoryPressure, match="streamed additional driver stack"):
            replay.evaluate_results(candidates)
        assert attempts == [(False, (0, 1)), (True, (0, 1, 2))]
        assert reduced == []
    elif pressure == "streamed_fails":
        with pytest.raises(CudaReplayMemoryPressure, match="streamed reserve"):
            replay.evaluate_results(candidates)
        assert attempts == [(False, (0, 1)), (False, (2, 3)), (True, (2, 3, 4))]
        assert reduced == [0, 1]
    else:
        assert [row.metrics["value"] for row in replay.evaluate_results(candidates)] == list(range(7))
        assert reduced == list(range(7))
        if pressure == "precheck":
            assert attempts == [(True, (0, 1, 2)), (True, (3, 4, 5)), (True, (6,))]
        else:
            assert attempts == [(False, (0, 1)), (False, (2, 3)), (True, (2, 3, 4)), (True, (5, 6))]
    assert replay.last_evaluation_split and switches == 1


@pytest.mark.parametrize("strategy", ["trailing_martingale", "ema_anchor"])
def test_metal_max_preserves_width_up_to_one_bar_budget(strategy):
    from optimization.gpu.model import MPS_MAX_BATCH_CANDIDATES, MPS_TM_MULTICOIN_CHUNK_CANDIDATES

    kwargs = dict(n_bars=30_000, n_coins=40, n_sides=2, device="mps")
    assert _mps_multicoin_dispatch_plan(
        strategy, 8192, max_candidate_bars=500_000_000, **kwargs,
    )[:2] == (True, MPS_TM_MULTICOIN_CHUNK_CANDIDATES)
    assert _mps_multicoin_dispatch_plan(
        strategy, 8192, max_candidate_bars=500_000_000, max_throughput=True, **kwargs,
    )[:2] == (True, MPS_MAX_BATCH_CANDIDATES)
    assert _mps_multicoin_dispatch_plan(
        strategy, 8192, max_candidate_bars=240_000, max_throughput=True, **kwargs,
    ) == (True, 3000, 1)
