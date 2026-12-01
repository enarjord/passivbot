"""CPU-vs-GPU parity suite for additive volatility scaling across TM and EA.

Runs on whichever GPU backend is available (Apple Metal MPS or NVIDIA CUDA) and
verifies exact fill-count parity, bar-checkpoint fill-sequence parity on
boundary/deferral fixtures, and tight-tolerance balance, per-side position-size,
and core-metric parity against the authoritative Rust CPU backtester across all
plan parity fixtures:
- both strategies (trailing_martingale, ema_anchor) and sides (long, short, fused)
- near-equality distance thresholds (-1, 0, +1 tick around exact additive distance)
- zero retracement (intentional grid and dynamic mixed-slope base=0)
- exposure ratio above 1.0 (we_excess_allowance_fraction > 0)
- base=0 with positive slopes, flat-series deferral, recovery, and protective unstuck
  reducers executing inside a verified ordinary-close deferral window
- young bias-corrected (num, den) EMA continuing past bounded bootstrap
- public additive-volatility templates (default_trailing_martingale_long.json, ema_anchor_long.json)
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (torch.backends.mps.is_available() or torch.cuda.is_available()),
    reason="GPU unavailable",
)

ROOT = Path(__file__).resolve().parents[2]
START_TS_MS = 1_735_689_600_000  # 2025-01-01T00:00:00Z (strictly before 2026-05-26)
CORE_METRICS = (
    "backtest_completion_fraction",
    "gross_turnover_ratio_per_day",
    "drawdown_max_fraction_strategy_equity",
    "loss_profit_ratio",
)


def _make_base_config(
    strategy_kind: str,
    sides: tuple[str, ...],
    coins: list[str],
    *,
    warmup_minutes: int = 65,
    starting_balance: float = 10_000.0,
    hedge_mode: bool | None = None,
    we_excess_allowance: float = 0.0,
) -> dict:
    from config.schema import get_expanded_config_prototype
    from config.universe import set_side_universe_sources

    config = get_expanded_config_prototype()
    config["bot"]["portfolio"]["strategy_kind"] = strategy_kind
    config["bot"]["portfolio"]["warmup"]["max_minutes"] = warmup_minutes
    config["bot"]["portfolio"]["execution"]["market_orders_allowed"] = False
    config["bot"]["portfolio"]["hedge_mode"] = (
        len(sides) == 2 if hedge_mode is None else hedge_mode
    )
    set_side_universe_sources(
        config,
        "approved_coins",
        {side: coins if side in sides else [] for side in ("long", "short")},
    )
    config["backtest"].update(
        coins={"binance": coins},
        exchanges=["binance"],
        starting_balance=starting_balance,
        maker_fee_override_fraction=0.0,
        taker_fee_override_fraction=0.0,
        limit_order_fill_buffer_fraction=0.0,
        market_order_slippage_fraction=0.0,
    )
    for side in ("long", "short"):
        enabled = side in sides
        bot = config["bot"][side]
        bot["enabled"] = enabled
        bot["universe"]["minimum_coin_age_days"] = 0.0
        bot["universe"]["filter_by_min_effective_cost"] = False
        bot["forager"]["score_weights"]["rms_directionality"] = 0.0
        bot["entry_cooldown"].update(
            base_duration_minutes=0.0,
            min_duration_minutes=0.0,
            max_duration_minutes=None,
            weights_minutes={"adverse_directionality": 0.0, "exposure_ratio": 0.0},
        )
        bot["risk"].update(
            {
                "max_positions": len(coins) if enabled else 0,
                "total_wallet_exposure_limit_ratio": float(len(coins)) if enabled else 0.0,
                "we_excess_allowance_fraction": we_excess_allowance,
                "position_exposure_enforcer": {
                    **bot["risk"]["position_exposure_enforcer"],
                    "enabled": False,
                },
                "total_exposure_enforcer": {
                    **bot["risk"]["total_exposure_enforcer"],
                    "enabled": False,
                },
            }
        )
        bot["risk"]["hsl"]["enabled"] = False
        bot["risk"]["unstuck"]["enabled"] = False
        tm = bot["strategy"]["trailing_martingale"]
        tm["log_range_ema_span_1h_candles"] = 24.0
        tm["log_range_ema_span_minutes"] = 60.0
        tm["entry"].update(
            ema_span_0_minutes=5.0,
            ema_span_1_minutes=15.0,
            ema_gate_mode="disabled",
            initial_qty_fraction=0.15,
            initial_ema_distance_fraction=0.0,
            reentry_qty_multiplier=0.5,
            threshold_base=0.015,
            threshold_exposure_ratio_slope=0.01,
            threshold_log_range_1h_slope=0.0,
            threshold_log_range_1m_slope=0.0,
            retracement_base=0.002,
            retracement_exposure_ratio_slope=0.0,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=0.0,
        )
        tm["close"].update(
            qty_fraction=0.25,
            threshold_base=0.012,
            threshold_exposure_ratio_slope=-0.005,
            threshold_log_range_1h_slope=0.0,
            threshold_log_range_1m_slope=0.0,
            retracement_base=0.002,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=0.0,
        )
        ea = bot["strategy"]["ema_anchor"]
        ea.update(
            base_qty_fraction=0.15,
            ema_span_0_minutes=5.0,
            ema_span_1_minutes=15.0,
            entry_qty_exposure_coefficient=0.5,
            offset_base=0.012,
            offset_log_range_ema_span_1h_candles=24.0,
            offset_log_range_ema_span_minutes=60.0,
            offset_log_range_1h_slope=0.0,
            offset_log_range_1m_slope=0.0,
            inventory_offset_exposure_coefficient=0.01,
        )
    return config


def _make_markets(
    coins: list[str], count: int, timestamps: np.ndarray, *, warmup_minutes: int = 65
) -> dict:
    mss = {
        coin: dict(
            qty_step=0.001,
            price_step=0.01,
            min_qty=0.001,
            min_cost=1.0,
            c_mult=1.0,
            maker=0.0,
            taker=0.0,
            exchange="binance",
            first_valid_index=0,
            last_valid_index=count - 1,
            warmup_minutes=warmup_minutes,
        )
        for coin in coins
    }
    mss["__meta__"] = {
        "requested_start_ts": int(timestamps[0]),
        "warmup_minutes_requested": warmup_minutes,
    }
    return mss


def _oscillating_candles(
    count: int,
    coin_count: int,
    *,
    amplitude: float = 0.08,
    spread: float = 0.006,
    base_price: float = 100.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(count, dtype=np.float64)
    candles = np.empty((count, coin_count, 4), dtype=np.float64)
    for c in range(coin_count):
        wave = (
            amplitude * np.sin(2.0 * np.pi * t / (42.0 + 7.0 * c) + 0.5 * c)
            + 0.35 * amplitude * np.sin(2.0 * np.pi * t / (13.0 + 3.0 * c))
        )
        close = np.round((base_price + 25.0 * c) * (1.0 + wave), 2)
        half = spread * (1.0 + 0.4 * np.sin(2.0 * np.pi * t / 31.0 + c))
        candles[:, c, 0] = np.round(close * (1.0 + half), 2)
        candles[:, c, 1] = np.round(close * (1.0 - half), 2)
        candles[:, c, 2] = close
        candles[:, c, 3] = 50.0 + 10.0 * c
    timestamps = START_TS_MS + np.arange(count, dtype=np.int64) * 60_000
    btc = np.full(count, 90_000.0, dtype=np.float64)
    return candles, timestamps, btc


def _run_cpu_and_gpu(
    config: dict,
    candles: np.ndarray,
    mss: dict,
    btc: np.ndarray,
    timestamps: np.ndarray,
    *,
    checkpoint_bars: tuple[int, ...] = (),
) -> tuple[np.ndarray, dict, dict, dict, dict[int, int]]:
    from backtest import run_backtest
    from optimization.gpu.service import SharedAccountReplay

    fills, _, analysis = run_backtest(
        candles, mss, deepcopy(config), "binance", btc, timestamps
    )
    replay = SharedAccountReplay(
        config=deepcopy(config),
        hlcvs=candles,
        mss=mss,
        btc=btc,
        timestamps=timestamps,
        exchange="binance",
        batch_size=1,
        needed_metrics=set(CORE_METRICS),
    )
    decoded = []
    captured_params = []
    if replay.shared_account_fused:
        runner = replay.fused_runner
    else:
        side = "long" if config["bot"]["long"]["enabled"] else "short"
        runner = replay.runners[side]
    original_run = runner.run

    def capture(params, *args, **kwargs):
        captured_params.append(params)
        out = original_run(params, *args, **{**kwargs, "decode_outputs": True})
        decoded.append(
            {k: (v.clone() if hasattr(v, "clone") else v) for k, v in out.items()}
        )
        return out

    runner.run = capture
    gpu_result = replay.evaluate([{}])[0]
    checkpoints: dict[int, int] = {}
    for end_bar in checkpoint_bars:
        # In the replay loop, orders planned at step k execute on candle k + 1,
        # so end_steps=end_bar + 1 matches CPU fills with fill_bar <= end_bar.
        prefix_out = original_run(
            captured_params[0],
            end_steps=np.asarray([end_bar + 1], dtype=np.int32),
            decode_outputs=True,
        )
        checkpoints[end_bar] = int(prefix_out["fill_count"].item())
    return fills, analysis, gpu_result, decoded[0], checkpoints


def _assert_parity(
    fills: np.ndarray,
    analysis: dict,
    gpu_result: dict,
    gpu_out: dict,
    *,
    sides: tuple[str, ...],
    min_fills: int = 1,
    balance_rel: float = 2e-4,
    turnover_rel: float = 2e-3,
    drawdown_abs: float = 5e-4,
    loss_profit_rel: float = 5e-3,
):
    from metrics_schema import MetricAggregationError, decode_metric_value

    assert len(fills) >= min_fills, f"expected >= {min_fills} fills, got {len(fills)}"
    assert gpu_result["metric_metadata"]["fill_count"] == len(fills)
    assert int(gpu_out["fill_count"].item()) == len(fills)

    if len(fills) > 0:
        cpu_final_balance = float(fills[-1][5])
        assert gpu_out["balance"].item() == pytest.approx(
            cpu_final_balance, rel=balance_rel, abs=0.05
        )

    for side in sides:
        side_fills = [fill for fill in fills if str(fill[13]).endswith(f"_{side}")]
        expected_psize = abs(sum(float(fill[9]) for fill in side_fills))
        key = "short_psize" if side == "short" else "psize"
        assert gpu_out[key].item() == pytest.approx(expected_psize, rel=5e-4, abs=1e-4)

    for metric in CORE_METRICS:
        assert metric in gpu_result or metric in gpu_result.get("metric_status", {}), (
            f"missing GPU metric {metric}"
        )
        try:
            cpu_val = float(decode_metric_value(analysis, metric))
        except MetricAggregationError:
            with pytest.raises(MetricAggregationError):
                decode_metric_value(gpu_result, metric)
            assert analysis["metric_status"][metric]["status"] == gpu_result["metric_status"][metric]["status"]
            continue
        gpu_val = float(decode_metric_value(gpu_result, metric))
        if np.isinf(cpu_val):
            assert np.isinf(gpu_val) and np.sign(gpu_val) == np.sign(cpu_val)
        elif metric == "backtest_completion_fraction":
            assert gpu_val == pytest.approx(cpu_val, rel=1e-6, abs=1e-6)
        elif metric == "gross_turnover_ratio_per_day":
            assert gpu_val == pytest.approx(cpu_val, rel=turnover_rel, abs=1e-4)
        elif metric == "drawdown_max_fraction_strategy_equity":
            assert gpu_val == pytest.approx(cpu_val, rel=5e-3, abs=drawdown_abs)
        elif metric == "loss_profit_ratio":
            assert gpu_val == pytest.approx(cpu_val, rel=loss_profit_rel, abs=1e-4)


@pytest.mark.parametrize("strategy_kind", ["trailing_martingale", "ema_anchor"])
@pytest.mark.parametrize(
    "sides", [("long",), ("short",), ("long", "short")], ids=["long", "short", "fused"]
)
def test_additive_volatility_both_strategies_and_sides_match_cpu(strategy_kind, sides):
    coins = ["BTC", "ETH"]
    count = 300
    candles, timestamps, btc = _oscillating_candles(
        count, len(coins), amplitude=0.09, spread=0.008
    )
    mss = _make_markets(coins, count, timestamps, warmup_minutes=65)
    config = _make_base_config(strategy_kind, sides, coins, warmup_minutes=65)

    for side in sides:
        if strategy_kind == "trailing_martingale":
            tm = config["bot"][side]["strategy"]["trailing_martingale"]
            tm["entry"].update(
                threshold_base=0.006,
                threshold_exposure_ratio_slope=0.008,
                threshold_log_range_1h_slope=0.08,
                threshold_log_range_1m_slope=0.35,
                retracement_base=0.001,
                retracement_exposure_ratio_slope=0.002,
                retracement_log_range_1h_slope=0.015,
                retracement_log_range_1m_slope=0.08,
            )
            tm["close"].update(
                threshold_base=0.005,
                threshold_exposure_ratio_slope=-0.003,
                threshold_log_range_1h_slope=0.06,
                threshold_log_range_1m_slope=0.25,
                retracement_base=0.001,
                retracement_log_range_1h_slope=0.012,
                retracement_log_range_1m_slope=0.06,
            )
        else:
            ea = config["bot"][side]["strategy"]["ema_anchor"]
            ea.update(
                offset_base=0.005,
                offset_log_range_1h_slope=0.08,
                offset_log_range_1m_slope=0.35,
                inventory_offset_exposure_coefficient=0.01,
            )

    fills, analysis, gpu_result, gpu_out, checkpoints = _run_cpu_and_gpu(
        config, candles, mss, btc, timestamps, checkpoint_bars=(120, 210)
    )
    for bar, gpu_prefix_fills in checkpoints.items():
        cpu_prefix_fills = sum(1 for fill in fills if int(fill[0]) <= bar)
        assert gpu_prefix_fills == cpu_prefix_fills
    _assert_parity(fills, analysis, gpu_result, gpu_out, sides=sides, min_fills=6)


@pytest.mark.parametrize("strategy_kind", ["trailing_martingale", "ema_anchor"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("tick_delta", [-1, 0, 1], ids=["miss_1_tick", "exact_boundary", "hit_1_tick"])
def test_additive_near_equality_thresholds_match_cpu(strategy_kind, side, tick_delta):
    """Crafted bar sits -1, 0, or +1 tick around an exact additive 1h+1m threshold."""
    coins = ["BTC"]
    count = 80
    timestamps = START_TS_MS + np.arange(count, dtype=np.int64) * 60_000
    btc = np.full(count, 90_000.0, dtype=np.float64)
    # Constant log range ln(101/99) across warmup so both 1h and 1m bias-corrected EMAs equal vol.
    candles = np.zeros((count, 1, 4), dtype=np.float64)
    candles[:, 0, 0] = 101.0
    candles[:, 0, 1] = 99.0
    candles[:, 0, 2] = 100.0
    candles[:, 0, 3] = 100.0

    vol = float(np.log(101.0 / 99.0))
    base = 0.01
    s1h = 0.5
    s1m = 0.5
    eff_dist = base + vol * s1h + vol * s1m  # ~0.03000067
    short = side == "short"
    # Long rounds DOWN (floor), short rounds UP (ceil).
    raw_target = 100.0 * (1.0 + eff_dist) if short else 100.0 * (1.0 - eff_dist)
    rounded_target = (
        float(np.ceil(raw_target * 100.0) / 100.0)
        if short
        else float(np.floor(raw_target * 100.0) / 100.0)
    )
    probe_price = round(
        rounded_target + (0.01 * tick_delta if short else -0.01 * tick_delta), 2
    )
    # Bar 70 probes exact -1 / 0 / +1 tick around rounded_target (with identical prior 1h/1m EMAs).
    candles[70, 0, 0 if short else 1] = probe_price

    mss = _make_markets(coins, count, timestamps, warmup_minutes=65)
    config = _make_base_config(strategy_kind, (side,), coins, warmup_minutes=65)
    if strategy_kind == "trailing_martingale":
        tm = config["bot"][side]["strategy"]["trailing_martingale"]
        tm["entry"].update(
            initial_ema_distance_fraction=0.0,
            threshold_base=base,
            threshold_exposure_ratio_slope=0.0,
            threshold_log_range_1h_slope=s1h,
            threshold_log_range_1m_slope=s1m,
            retracement_base=0.0,
            retracement_exposure_ratio_slope=0.0,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=0.0,
        )
        tm["close"].update(
            threshold_base=0.5,
            threshold_exposure_ratio_slope=0.0,
            threshold_log_range_1h_slope=0.0,
            threshold_log_range_1m_slope=0.0,
            retracement_base=0.0,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=0.0,
        )
        # Strict inequality (< / >) for passive limit touch requires crossing past rounded_target.
        expected_fills = 2 if tick_delta > 0 else 1
        expected_bar70_type = f"entry_grid_normal_{side}"
    else:
        ea = config["bot"][side]["strategy"]["ema_anchor"]
        ea.update(
            offset_base=base,
            offset_log_range_1h_slope=s1h,
            offset_log_range_1m_slope=s1m,
            inventory_offset_exposure_coefficient=0.0,
        )
        expected_fills = 1 if tick_delta > 0 else 0
        expected_bar70_type = f"entry_ema_anchor_{side}"

    fills, analysis, gpu_result, gpu_out, checkpoints = _run_cpu_and_gpu(
        config, candles, mss, btc, timestamps, checkpoint_bars=(69, 70)
    )
    assert len(fills) == expected_fills, fills
    for bar, gpu_prefix_fills in checkpoints.items():
        cpu_prefix_fills = sum(1 for fill in fills if int(fill[0]) <= bar)
        assert gpu_prefix_fills == cpu_prefix_fills
    if tick_delta > 0:
        last_fill = fills[-1]
        assert int(last_fill[0]) == 70
        assert last_fill[2] == "BTC"
        assert str(last_fill[13]) == expected_bar70_type
        assert float(last_fill[10]) == pytest.approx(rounded_target, abs=1e-9)
        assert abs(float(last_fill[9])) > 0.0
    _assert_parity(fills, analysis, gpu_result, gpu_out, sides=(side,), min_fills=expected_fills)


@pytest.mark.parametrize("mode", ["intentional_grid", "dynamic_mixed_slopes"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_tm_zero_retracement_grid_and_dynamic_mode_match_cpu(mode, side):
    coins = ["BTC"]
    count = 240
    candles, timestamps, btc = _oscillating_candles(
        count, len(coins), amplitude=0.09, spread=0.007
    )
    mss = _make_markets(coins, count, timestamps, warmup_minutes=65)
    config = _make_base_config("trailing_martingale", (side,), coins, warmup_minutes=65)
    tm = config["bot"][side]["strategy"]["trailing_martingale"]

    if mode == "intentional_grid":
        tm["entry"].update(
            threshold_base=0.008,
            threshold_exposure_ratio_slope=0.008,
            threshold_log_range_1h_slope=0.08,
            threshold_log_range_1m_slope=0.25,
            retracement_base=0.0,
            retracement_exposure_ratio_slope=0.0,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=0.0,
        )
        tm["close"].update(
            threshold_base=0.006,
            threshold_exposure_ratio_slope=-0.004,
            threshold_log_range_1h_slope=0.06,
            threshold_log_range_1m_slope=0.2,
            retracement_base=0.0,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=0.0,
        )
    else:
        # base=0 with positive exposure slope and negative 1m slope dynamically crosses 0
        # between grid (effective_retracement == 0) and trailing (effective_retracement > 0).
        tm["entry"].update(
            threshold_base=0.008,
            threshold_exposure_ratio_slope=0.008,
            threshold_log_range_1h_slope=0.08,
            threshold_log_range_1m_slope=0.25,
            retracement_base=0.0,
            retracement_exposure_ratio_slope=0.015,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=-0.35,
        )
        tm["close"].update(
            threshold_base=0.006,
            threshold_exposure_ratio_slope=-0.004,
            threshold_log_range_1h_slope=0.06,
            threshold_log_range_1m_slope=0.2,
            retracement_base=0.0,
            retracement_log_range_1h_slope=0.05,
            retracement_log_range_1m_slope=-0.25,
        )

    fills, analysis, gpu_result, gpu_out, checkpoints = _run_cpu_and_gpu(
        config, candles, mss, btc, timestamps, checkpoint_bars=(120, 180)
    )
    for bar, gpu_prefix_fills in checkpoints.items():
        cpu_prefix_fills = sum(1 for fill in fills if int(fill[0]) <= bar)
        assert gpu_prefix_fills == cpu_prefix_fills
    _assert_parity(fills, analysis, gpu_result, gpu_out, sides=(side,), min_fills=4)


@pytest.mark.parametrize("strategy_kind", ["trailing_martingale", "ema_anchor"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_additive_exposure_above_one_matches_cpu(strategy_kind, side):
    coins = ["BTC"]
    count = 240
    candles, timestamps, btc = _oscillating_candles(
        count, len(coins), amplitude=0.14, spread=0.008
    )
    mss = _make_markets(coins, count, timestamps, warmup_minutes=65)
    config = _make_base_config(
        strategy_kind, (side,), coins, warmup_minutes=65, we_excess_allowance=0.6
    )
    # Two position slots with TWEL=0.4 gives per-position WEL=0.2 and allowed_wel=0.32,
    # letting a single coin's wallet_exposure_ratio climb strictly above 1.0 without hitting TWEL.
    config["bot"][side]["risk"]["max_positions"] = 2
    config["bot"][side]["risk"]["total_wallet_exposure_limit_ratio"] = 0.4

    if strategy_kind == "trailing_martingale":
        tm = config["bot"][side]["strategy"]["trailing_martingale"]
        tm["entry"].update(
            initial_qty_fraction=0.85,
            reentry_qty_multiplier=0.8,
            threshold_base=0.005,
            threshold_exposure_ratio_slope=0.012,
            threshold_log_range_1h_slope=0.06,
            threshold_log_range_1m_slope=0.2,
            retracement_base=0.001,
            retracement_exposure_ratio_slope=0.003,
            retracement_log_range_1h_slope=0.01,
            retracement_log_range_1m_slope=0.05,
        )
        tm["close"].update(
            qty_fraction=0.2,
            threshold_base=0.008,
            threshold_exposure_ratio_slope=-0.005,
            threshold_log_range_1h_slope=0.05,
            threshold_log_range_1m_slope=0.15,
            retracement_base=0.001,
            retracement_log_range_1h_slope=0.01,
            retracement_log_range_1m_slope=0.05,
        )
    else:
        ea = config["bot"][side]["strategy"]["ema_anchor"]
        ea.update(
            base_qty_fraction=0.85,
            entry_qty_exposure_coefficient=0.8,
            offset_base=0.005,
            offset_log_range_1h_slope=0.06,
            offset_log_range_1m_slope=0.2,
            inventory_offset_exposure_coefficient=0.015,
        )

    fills, analysis, gpu_result, gpu_out, _ = _run_cpu_and_gpu(
        config, candles, mss, btc, timestamps
    )
    max_abs_we = max(abs(float(fill[15])) for fill in fills)
    assert max_abs_we > 0.2, f"fixture did not exceed per-position WEL=0.2 (max_abs_we={max_abs_we})"
    _assert_parity(fills, analysis, gpu_result, gpu_out, sides=(side,), min_fills=4)


@pytest.mark.parametrize("strategy_kind", ["trailing_martingale", "ema_anchor"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_base_zero_flat_deferral_and_recovery_matches_cpu(strategy_kind, side):
    """With base=0 and positive volatility slopes, flat bars defer ordinary orders and volatile bars resume."""
    coins = ["BTC"]
    count = 200
    timestamps = START_TS_MS + np.arange(count, dtype=np.int64) * 60_000
    btc = np.full(count, 90_000.0, dtype=np.float64)
    candles = np.zeros((count, 1, 4), dtype=np.float64)
    # Bars 0..109: completely flat (log_range == 0) so base=0 yields effective distance 0 -> deferred.
    candles[:110, 0, :3] = 100.0
    candles[:110, 0, 3] = 100.0
    # Bars 110..199: oscillating volatile bars -> orders resume cleanly and fill!
    t = np.arange(count - 110, dtype=np.float64)
    close = np.round(100.0 * (1.0 + 0.08 * np.sin(2.0 * np.pi * t / 24.0)), 2)
    candles[110:, 0, 0] = np.round(close * 1.01, 2)
    candles[110:, 0, 1] = np.round(close * 0.99, 2)
    candles[110:, 0, 2] = close
    candles[110:, 0, 3] = 100.0

    mss = _make_markets(coins, count, timestamps, warmup_minutes=65)
    config = _make_base_config(strategy_kind, (side,), coins, warmup_minutes=65)

    if strategy_kind == "trailing_martingale":
        tm = config["bot"][side]["strategy"]["trailing_martingale"]
        tm["log_range_ema_span_1h_candles"] = 12.0
        tm["log_range_ema_span_minutes"] = 20.0
        tm["entry"].update(
            threshold_base=0.0,
            threshold_exposure_ratio_slope=0.0,
            threshold_log_range_1h_slope=0.0,
            threshold_log_range_1m_slope=1.5,
            retracement_base=0.0,
            retracement_exposure_ratio_slope=0.0,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=0.25,
        )
        tm["close"].update(
            threshold_base=0.008,
            threshold_exposure_ratio_slope=0.0,
            threshold_log_range_1h_slope=0.0,
            threshold_log_range_1m_slope=0.8,
            retracement_base=0.0,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=0.2,
        )
    else:
        ea = config["bot"][side]["strategy"]["ema_anchor"]
        ea.update(
            offset_base=0.0,
            offset_log_range_ema_span_1h_candles=12.0,
            offset_log_range_ema_span_minutes=20.0,
            offset_log_range_1h_slope=0.0,
            offset_log_range_1m_slope=1.5,
            inventory_offset_exposure_coefficient=0.01,
        )

    fills, analysis, gpu_result, gpu_out, checkpoints = _run_cpu_and_gpu(
        config, candles, mss, btc, timestamps, checkpoint_bars=(109,)
    )
    assert all(
        int(fill[0]) >= 110 for fill in fills
    ), f"unexpected fill during flat window: {fills[:3]}"
    assert checkpoints[109] == 0, f"GPU filled during flat window: {checkpoints[109]}"
    _assert_parity(fills, analysis, gpu_result, gpu_out, sides=(side,), min_fills=3)


@pytest.mark.parametrize("strategy_kind", ["trailing_martingale", "ema_anchor"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_young_bias_corrected_ema_matches_cpu(strategy_kind, side):
    """Long 1h/1m spans with minimal 65m warmup keep bias-corrected denominator << 1."""
    coins = ["BTC", "ETH"]
    count = 360
    candles, timestamps, btc = _oscillating_candles(
        count, len(coins), amplitude=0.09, spread=0.009
    )
    # Increase volatility sharply after hour 2 so bias-corrected vs scalar continuation diverges visibly.
    candles[150:, :, 0] = np.round(candles[150:, :, 2] * 1.022, 2)
    candles[150:, :, 1] = np.round(candles[150:, :, 2] * 0.978, 2)
    mss = _make_markets(coins, count, timestamps, warmup_minutes=65)
    config = _make_base_config(strategy_kind, (side,), coins, warmup_minutes=65)

    if strategy_kind == "trailing_martingale":
        tm = config["bot"][side]["strategy"]["trailing_martingale"]
        tm["log_range_ema_span_1h_candles"] = 180.0
        tm["log_range_ema_span_minutes"] = 900.0
        tm["entry"].update(
            threshold_base=0.0,
            threshold_exposure_ratio_slope=0.008,
            threshold_log_range_1h_slope=0.1,
            threshold_log_range_1m_slope=0.4,
            retracement_base=0.0,
            retracement_exposure_ratio_slope=0.0,
            retracement_log_range_1h_slope=0.02,
            retracement_log_range_1m_slope=0.08,
        )
        tm["close"].update(
            threshold_base=0.004,
            threshold_exposure_ratio_slope=-0.002,
            threshold_log_range_1h_slope=0.08,
            threshold_log_range_1m_slope=0.25,
            retracement_base=0.0,
            retracement_log_range_1h_slope=0.015,
            retracement_log_range_1m_slope=0.06,
        )
    else:
        ea = config["bot"][side]["strategy"]["ema_anchor"]
        ea.update(
            offset_base=0.0,
            offset_log_range_ema_span_1h_candles=180.0,
            offset_log_range_ema_span_minutes=900.0,
            offset_log_range_1h_slope=0.1,
            offset_log_range_1m_slope=0.4,
            inventory_offset_exposure_coefficient=0.01,
        )

    fills, analysis, gpu_result, gpu_out, checkpoints = _run_cpu_and_gpu(
        config, candles, mss, btc, timestamps, checkpoint_bars=(180, 270)
    )
    for bar, gpu_prefix_fills in checkpoints.items():
        cpu_prefix_fills = sum(1 for fill in fills if int(fill[0]) <= bar)
        assert gpu_prefix_fills == cpu_prefix_fills
    _assert_parity(fills, analysis, gpu_result, gpu_out, sides=(side,), min_fills=6)


@pytest.mark.parametrize("strategy_kind", ["trailing_martingale", "ema_anchor"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_base_zero_flat_deferral_preserves_protective_unstuck_reducer_matches_cpu(
    strategy_kind, side
):
    """During verified flat ordinary-close deferral (volatility_1m == 0), protective unstuck still fires identically."""
    coins = ["BTC"]
    count = 160
    timestamps = START_TS_MS + np.arange(count, dtype=np.int64) * 60_000
    btc = np.full(count, 90_000.0, dtype=np.float64)
    candles = np.zeros((count, 1, 4), dtype=np.float64)
    short = side == "short"
    # Bars 0..74: volatile bars around 100 so initial entry fills at bar 67..74.
    candles[:75, 0, 0] = 102.0
    candles[:75, 0, 1] = 98.0
    candles[:75, 0, 2] = 100.0
    candles[:75, 0, 3] = 100.0
    # Bar 75: flat at 100.0 so bar 74's passive close order does not fill on bar 75,
    # and with span_1m=1.0 (alpha=1.0), volatility_1m drops to exact 0.0 on bar 75.
    candles[75, 0, :3] = 100.0
    candles[75, 0, 3] = 100.0
    # Bars 76..95: completely flat (high==low==close) at profitable 103 (long) / 97 (short).
    # Ordinary closes MUST defer despite price sitting past the 1% profit target, while unstuck EMA gate stays closed.
    profitable = 97.0 if short else 103.0
    candles[76:96, 0, :3] = profitable
    candles[76:96, 0, 3] = 100.0
    # Bars 96..115: completely flat at an adverse price (125 short / 75 long) so fast unstuck EMA
    # moves into the loss zone while volatility_1m remains exact 0.0.
    adverse = 125.0 if short else 75.0
    candles[96:116, 0, :3] = adverse
    candles[96:116, 0, 3] = 100.0
    # Bars 116..159: completely flat partial rebound (114 short / 86 long) — still at an ~14% loss,
    # volatility_1m STILL exact 0.0, yet price crosses the 5% unstuck EMA gate so protective
    # close_unstuck_* must execute inside bars 116..159 via market/near-touch execution.
    rebound = 114.0 if short else 86.0
    candles[116:, 0, :3] = rebound
    candles[116:, 0, 3] = 100.0

    mss = _make_markets(coins, count, timestamps, warmup_minutes=65)
    config = _make_base_config(strategy_kind, (side,), coins, warmup_minutes=65)
    config["bot"]["portfolio"]["execution"]["market_orders_allowed"] = True
    config["bot"]["portfolio"]["execution"]["market_order_near_touch_fraction"] = 0.01
    config["bot"][side]["risk"]["total_wallet_exposure_limit_ratio"] = 0.5
    config["bot"][side]["risk"]["unstuck"].update(
        enabled=True,
        ema_gating_enabled=True,
        ema_span_0_minutes=4.0,
        ema_span_1_minutes=6.0,
        ema_distance_fraction=0.05,
        exposure_trigger_ratio=0.2,
        loss_allowance_fraction=0.25,
    )
    if strategy_kind == "trailing_martingale":
        tm = config["bot"][side]["strategy"]["trailing_martingale"]
        tm["log_range_ema_span_1h_candles"] = 4.0
        tm["log_range_ema_span_minutes"] = 1.0  # alpha=1.0 -> exact 0.0 on flat bars
        tm["entry"].update(
            initial_qty_fraction=0.6,
            threshold_base=0.5,
            threshold_exposure_ratio_slope=0.0,
            threshold_log_range_1h_slope=0.0,
            threshold_log_range_1m_slope=0.0,
            retracement_base=0.0,
            retracement_exposure_ratio_slope=0.0,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=0.0,
        )
        tm["close"].update(
            threshold_base=0.01,
            threshold_exposure_ratio_slope=0.0,
            threshold_log_range_1h_slope=0.0,
            threshold_log_range_1m_slope=0.0,
            retracement_base=0.0,
            retracement_log_range_1h_slope=0.0,
            retracement_log_range_1m_slope=0.5,
        )
    else:
        ea = config["bot"][side]["strategy"]["ema_anchor"]
        ea.update(
            base_qty_fraction=0.6,
            offset_base=0.0,
            offset_log_range_ema_span_1h_candles=4.0,
            offset_log_range_ema_span_minutes=1.0,  # alpha=1.0 -> exact 0.0 on flat bars
            offset_log_range_1h_slope=0.0,
            offset_log_range_1m_slope=0.25,
            inventory_offset_exposure_coefficient=0.0,
        )

    fills, analysis, gpu_result, gpu_out, checkpoints = _run_cpu_and_gpu(
        config, candles, mss, btc, timestamps, checkpoint_bars=(74, 95, 115)
    )
    # Verify ordinary close remained deferred throughout profitable flat bars 76..95.
    ordinary_flat_closes = [
        fill for fill in fills
        if 76 <= int(fill[0]) <= 95
        and str(fill[13]).startswith("close_")
        and not str(fill[13]).startswith("close_unstuck_")
    ]
    assert ordinary_flat_closes == [], f"ordinary close fired during flat deferral: {ordinary_flat_closes}"
    # Verify protective unstuck fills occurred strictly inside the flat deferral window (>= 116).
    unstuck_in_flat = [
        fill for fill in fills
        if int(fill[0]) >= 116 and str(fill[13]).startswith("close_unstuck_")
    ]
    assert len(unstuck_in_flat) >= 1, f"expected protective unstuck inside flat window >= 116, got {fills}"
    # Verify GPU checkpoints match CPU before and after the flat-window unstuck fills.
    for bar, gpu_prefix_fills in checkpoints.items():
        cpu_prefix_fills = sum(1 for fill in fills if int(fill[0]) <= bar)
        assert gpu_prefix_fills == cpu_prefix_fills
    assert int(gpu_out["fill_count"].item()) > checkpoints[115]
    _assert_parity(fills, analysis, gpu_result, gpu_out, sides=(side,), min_fills=2)


@pytest.mark.parametrize(
    "template_name", ["default_trailing_martingale_long.json", "ema_anchor_long.json"]
)
def test_public_templates_match_cpu_on_gpu(template_name):
    from config import prepare_config
    from config.universe import set_side_universe_sources

    raw = json.loads((ROOT / "configs" / "examples" / template_name).read_text())
    coins = ["BTC", "ETH"]
    count = 720
    # Multi-hour cycle (period 360m, amplitude 15%, realistic 0.3% 1m spread) so both
    # public templates exercise 1h + 1m additive slopes and execute entries + closes.
    t = np.arange(count, dtype=np.float64)
    candles = np.empty((count, len(coins), 4), dtype=np.float64)
    for c in range(len(coins)):
        close = np.round(
            (100.0 + 25.0 * c) * (1.0 + 0.15 * np.sin(2.0 * np.pi * t / 360.0 + 0.6 * c)),
            2,
        )
        candles[:, c, 0] = np.round(close * 1.003, 2)
        candles[:, c, 1] = np.round(close * 0.997, 2)
        candles[:, c, 2] = close
        candles[:, c, 3] = 500.0 + 100.0 * c
    timestamps = START_TS_MS + np.arange(count, dtype=np.int64) * 60_000
    btc = np.full(count, 90_000.0, dtype=np.float64)

    config = prepare_config(raw, verbose=False, target="canonical", runtime=None)
    config["backtest"].update(
        exchanges=["binance"],
        starting_balance=10_000.0,
        limit_order_fill_buffer_fraction=0.0,
    )
    config["bot"]["portfolio"]["warmup"]["max_minutes"] = 125
    set_side_universe_sources(config, "approved_coins", {"long": coins, "short": coins})
    for side in ("long", "short"):
        config["bot"][side]["universe"]["minimum_coin_age_days"] = 0.0
        config["bot"][side]["universe"]["filter_by_min_effective_cost"] = False
        config["bot"][side]["forager"]["score_weights"]["rms_directionality"] = 0.0
        config["bot"][side]["entry_cooldown"]["weights_minutes"]["adverse_directionality"] = 0.0
        config["bot"][side]["risk"]["hsl"]["enabled"] = False
        config["bot"][side]["risk"]["unstuck"]["enabled"] = False
    config["backtest"]["coins"] = {"binance": coins}
    mss = _make_markets(coins, count, timestamps, warmup_minutes=125)

    sides = tuple(side for side in ("long", "short") if config["bot"][side]["enabled"])
    fills, analysis, gpu_result, gpu_out, checkpoints = _run_cpu_and_gpu(
        config, candles, mss, btc, timestamps, checkpoint_bars=(360, 540)
    )
    for bar, gpu_prefix_fills in checkpoints.items():
        cpu_prefix_fills = sum(1 for fill in fills if int(fill[0]) <= bar)
        assert gpu_prefix_fills == cpu_prefix_fills
    _assert_parity(fills, analysis, gpu_result, gpu_out, sides=sides, min_fills=4)
