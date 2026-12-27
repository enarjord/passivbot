from __future__ import annotations

from config.policy import validate_minimum_cost_filters
from config.metrics import CORE_METRIC_DEFINITION_VERSION

import copy
from dataclasses import replace
import hashlib
import json
import logging
import math
import os
import time
from optimization.progress import duration, log_tokens, publish_progress
from optimization.gpu.replay_progress import replay_scope

import numpy as np

from passivbot_rust import RMS_WARMUP_SPAN_MULTIPLIER

from config.shared_bot import flatten_shared_bot_side
from optimization.gpu.parameters import (
    _single_coin_exposure_params, _position_exposure_enforcer_params,
    _total_exposure_enforcer_params, _unstuck_params, _hsl_params,
    prepare_candidate_parameters,
)
from optimization.gpu.coin_parameters import build_coin_override_parameters
from config.validate import validate_limit_order_fill_buffer_fraction
from optimizer_overrides import unstuck_ema_spans_coupled
from optimization.gpu.runtime import checkpoint_runtime, gpu_device, gpu_vendor, synchronize
from optimization.gpu.autotune import ReplayScratchLimit, history_dispatch_ceiling
from optimization.gpu.residency import CudaReplayMemoryPressure
from optimization.gpu.metric_registry import UTILIZATION_METRICS, requested_metric_features
from optimization.gpu.core_metrics import metric_mask, finalize_observations

from optimization.gpu.model import (
    MARKET_EXECUTION_TICKS_ABI,
    EMA_ANCHOR_PRICE_EMA,
    FORAGER_HYSTERESIS_ABI,
    validate_market_order_slippage_fraction,
    adaptive_params,
    ADAPTIVE_OVERRIDE_KEYS,
    EMA_ANCHOR_COIN_OVERRIDE_ADAPTIVE_START,
    TRAILING_MARTINGALE_COIN_OVERRIDE_ADAPTIVE_START,
    UNSTUCK_EMA_PARAM_KEYS,
    COUPLED_UNSTUCK_EMA_SOURCE_KEYS,
    EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_ALLOWANCE_FRACTION_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_COOLDOWN_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_HSL_START_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_STRATEGY_KEYS,
    EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_START_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN,
    EMA_ANCHOR_MULTICOIN_PARAM_KEYS,
    GLOBAL_RISK_PARAM_KEYS,
    RESERVED_RISK_PARAM_KEYS,
    HSL_COIN_OVERRIDE_PATHS,
    MPS_MULTICOIN_MAX_COINS,
    MPS_TM_MULTICOIN_CHUNK_BARS,
    MPS_TM_MULTICOIN_CHUNK_CANDIDATE_STEPS,
    MPS_TM_MULTICOIN_CHUNK_CANDIDATES,
    MPS_MAX_BATCH_CANDIDATES,
    CUDA_TM_MULTICOIN_CHUNK_CANDIDATES,
    CUDA_MAX_BATCH_CANDIDATES,
    CUDA_FACTUAL_HSL_REPLAY_CHUNK_BARS,
    ProxyMarket,
    ProxyRun,
    TRAILING_MARTINGALE_COIN_OVERRIDE_ALLOWANCE_FRACTION_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_COOLDOWN_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_INITIAL_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_REENTRY_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_HSL_START_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_PATHS,
    TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_START_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_WEL_ENFORCER_ENABLED_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_WEL_ENFORCER_THRESHOLD_RATIO_COLUMN,
    TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS,
    UNSTUCK_PARAM_KEYS,
    build_mps_multicoin_data,
    flatten_trailing_martingale_params,
    gpu_side_enabled,
    validate_hsl_signal_topology,
)

from config.access import get_optional_config_value

def _noop_interrupt_check():
    return None


_GPU_PROFILE_TIMING_KEYS = (
    "candidate_materialization",
    "candidate_packing",
    "upload_and_buffer_clear",
    "cold_compilation",
    "warm_library_lookup",
    "pipeline_preparation",
    "kernel_execution",
    "device_to_host",
    "metric_reduction",
    "result_materialization",
    "host_overhead",
)

_GPU_PROFILE_RUNNER_TIMING_KEYS = (
    "candidate_packing",
    "upload_and_buffer_clear",
    "cold_compilation",
    "warm_library_lookup",
    "pipeline_preparation",
    "kernel_execution",
    "metric_reduction",
)

_GPU_DISPATCH_PROGRESS_INTERVAL_SECONDS = 60.0


def _new_gpu_dispatch_progress(
    candidate_count: int, dispatch_batch_size: int, *, adaptive=False
):
    if candidate_count <= dispatch_batch_size and not adaptive:
        return None
    started = time.monotonic()
    return {
        "candidate_count": int(candidate_count),
        "adaptive": adaptive,
        "completed_chunks": 0,
        "dispatch_batch_size": int(dispatch_batch_size),
        "started": started,
        "last_log": started,
        "total_chunks": (int(candidate_count) + int(dispatch_batch_size) - 1)
        // int(dispatch_batch_size),
    }


def _update_gpu_dispatch_progress(
    progress,
    *,
    completed_candidates: int,
    strategy: str,
) -> None:
    if progress is None:
        return
    progress["completed_chunks"] += 1
    now = time.monotonic()
    elapsed = now - float(progress["started"])
    completed_candidates = min(
        int(completed_candidates), int(progress["candidate_count"])
    )
    completed_chunks = min(
        (completed_candidates + int(progress["dispatch_batch_size"]) - 1)
        // int(progress["dispatch_batch_size"]),
        int(progress["total_chunks"]),
    )
    complete = completed_candidates >= int(progress["candidate_count"])
    if elapsed < _GPU_DISPATCH_PROGRESS_INTERVAL_SECONDS or (
        not complete
        and now - float(progress["last_log"]) < _GPU_DISPATCH_PROGRESS_INTERVAL_SECONDS
    ):
        return
    rate = completed_candidates / max(elapsed, 1.0e-12)
    remaining = int(progress["candidate_count"]) - completed_candidates
    chunk_label = (
        str(progress["completed_chunks"])
        if progress["adaptive"]
        else f"{completed_chunks}/{progress['total_chunks']}"
    )
    delivered = log_tokens(f"GPU scenario-group progress | {replay_scope()} |", [
        f"strategy={strategy}", f"batches_done={chunk_label}",
        f"scenario_evals={completed_candidates}/{int(progress['candidate_count'])}",
        f"elapsed={duration(elapsed)}", f"eta_group={duration(remaining / max(rate, 1.0e-12))}",
    ])
    publish_progress()
    if delivered:
        progress["last_log"] = now


def _gpu_profile_features(proxy, runners) -> dict[str, bool]:
    runners = tuple(runners)
    requested = requested_metric_features(getattr(proxy, "needed_metrics", ()))
    features = {name: True for name in sorted(requested)}
    features["native_core_observations"] = any(bool(getattr(runner, "core_metric_mask", 0))
                                                for runner in runners)
    features["coin_fill_counts"] = any(bool(getattr(runner, "collect_coin_fill_counts", False))
                                         for runner in runners)
    return features


def _new_gpu_proxy_profile(
    proxy,
    candidates,
    runners,
    *,
    coin_count,
    side_count,
    candle_count=None,
    dispatch_batch_size=None,
):
    if candle_count is None:
        candle_count = max(
            (int(getattr(runner, "n", 0)) for runner in runners), default=0
        )
    candle_count = int(candle_count)
    if dispatch_batch_size is None:
        dispatch_batch_size = int(
            getattr(proxy, "dispatch_batch_size", getattr(proxy, "batch_size", 0))
        )
    dispatch_batch_size = int(dispatch_batch_size)
    return {
        "schema_version": 1,
        "scope": "proxy_evaluation",
        "timing_measurement": {
            "clock": "time.perf_counter",
            "scope": "host_wall",
            "kernel_execution": "synchronized_replay_dispatch_including_host_loop_work",
            "device_timestamps_measured": False,
            "kernel_subtimings_are_children": True,
        },
        "strategy": str(getattr(proxy, "strategy_kind", "unknown")),
        "candidate_count": len(candidates),
        "configured_batch_size": int(getattr(proxy, "batch_size", 0)),
        "max_dispatch_candidate_bars": int(
            getattr(
                proxy,
                "max_dispatch_candidate_bars",
                MPS_MAX_DISPATCH_CANDIDATE_BARS,
            )
        ),
        "dispatch_batch_size": dispatch_batch_size,
        "dispatch_chunk_count": (
            (len(candidates) + dispatch_batch_size - 1) // dispatch_batch_size
            if dispatch_batch_size > 0
            else 0
        ),
        "actual_dispatch_batch_sizes": [],
        "dispatch_specializations": [],
        "dispatch_launches": [],
        # Children of kernel_execution stay outside the additive phase ledger.
        "kernel_execution_host_subtimings_seconds": {
            "temporal_submission": 0.0,
            "temporal_synchronization_wait": 0.0,
            "other_replay_host_wall": 0.0,
        },
        "dispatch_chunk_wall_seconds": [],
        "dispatch_count": 0,
        "dispatch_count_scope": "kernel_dispatches",
        "actual_dispatch_batch_sizes_scope": "physical_candidate_batches",
        "cold_dispatch_count": 0,
        "warm_dispatch_count": 0,
        "candidate_bars": (
            len(candidates) * candle_count * int(coin_count) * int(side_count)
        ),
        "kernel_candidate_bars": 0,
        "terminal_candidate_count": 0,
        "terminal_without_equity_count": 0,
        "estimated_post_terminal_candidate_bars": 0,
        "_terminal_step_fractions": [],
        "candle_count": candle_count,
        "coin_count": int(coin_count),
        "side_count": int(side_count),
        "requested_metric_features": _gpu_profile_features(proxy, runners),
        "timings_seconds": {key: 0.0 for key in _GPU_PROFILE_TIMING_KEYS},
    }


def _gpu_profile_runner_seconds(timings: dict) -> float:
    return sum(float(timings.get(key, 0.0)) for key in _GPU_PROFILE_RUNNER_TIMING_KEYS)


def _gpu_profile_unattributed_seconds(
    timings: dict,
    elapsed_seconds: float,
    *,
    device_to_host_before: float,
    runner_seconds_before: float,
) -> float:
    extra_device_to_host = float(timings["device_to_host"]) - float(
        device_to_host_before
    )
    extra_runner_seconds = _gpu_profile_runner_seconds(timings) - float(
        runner_seconds_before
    )
    return max(
        0.0,
        float(elapsed_seconds) - extra_device_to_host - extra_runner_seconds,
    )


def _add_gpu_runner_profile(
    profile: dict,
    runner,
    *,
    side_count: int = 1,
    effective_candidate_steps=None,
) -> None:
    runner_profile = getattr(runner, "last_profile", {}) or {}
    if not runner_profile:
        return
    batch_size = int(runner_profile.get("batch_size", 0))
    dispatch_count = int(runner_profile.get("dispatch_count", 1))
    cold = bool(runner_profile.get("cold", False))
    profile["actual_dispatch_batch_sizes"].extend(
        runner_profile.get("candidate_batch_sizes", [batch_size])
    )
    dispatch_specialization = runner_profile.get("dispatch_specialization")
    if dispatch_specialization is not None:
        profile["dispatch_specializations"].append(dict(dispatch_specialization))
    profile["dispatch_launches"].extend(runner_profile.get("dispatch_launches", ()))
    profile["dispatch_count"] += dispatch_count
    cold_dispatches = int(
        runner_profile.get(
            "cold_dispatch_count",
            (
                int(cold)
                if "temporal_chunk_bars" in runner_profile
                else dispatch_count if cold else 0
            ),
        )
    )
    profile["cold_dispatch_count"] += cold_dispatches
    profile["warm_dispatch_count"] += dispatch_count - cold_dispatches
    runner_steps = int(getattr(runner, "n", 0))
    if effective_candidate_steps is None:
        candidate_steps = batch_size * runner_steps
    else:
        candidate_steps_array = np.asarray(
            effective_candidate_steps, dtype=np.int64
        ).reshape(-1)
        if len(candidate_steps_array) != batch_size:
            raise RuntimeError(
                "profiled effective candidate steps do not match the dispatch batch"
            )
        candidate_steps = int(np.clip(candidate_steps_array, 0, runner_steps).sum())
    # Temporal dispatches partition one replay; they do not repeat its history.
    candidate_steps = int(
        runner_profile.get("kernel_candidate_steps", candidate_steps * dispatch_count)
    )
    profile["kernel_candidate_bars"] += (
        candidate_steps * int(getattr(runner, "n_coins", 1)) * int(side_count)
    )
    temporal_profiles = runner_profile.get("temporal_dispatches")
    if temporal_profiles is None:
        temporal_profiles = [runner_profile] if "temporal_chunk_bars" in runner_profile else []
    submission_seconds = synchronization_wait_seconds = 0.0
    for temporal_profile in temporal_profiles:
        profile.setdefault("temporal_dispatches", []).append(
            {
                key: temporal_profile[key]
                for key in (
                    "dispatch_count",
                    "temporal_chunk_bars",
                    "max_dispatch_seconds",
                    "replay_state_bytes_per_candidate",
                    "threads_per_threadgroup",
                    "adaptive_temporal_chunks",
                    "adaptive_chunk_adjustments",
                    "dispatch_duration_target_seconds",
                    "temporal_chunk_bars_min",
                    "temporal_chunk_bars_max",
                    "dispatch_host_timings_seconds",
                )
                if key in temporal_profile
            }
        )
        host_timings = temporal_profile.get("dispatch_host_timings_seconds", {})
        submission_seconds += float(host_timings.get("submission", 0.0))
        synchronization_wait_seconds += float(host_timings.get("synchronization_wait", 0.0))
    timings = profile["timings_seconds"]
    timings["candidate_packing"] += float(runner_profile.get("cpu_pack_seconds", 0.0))
    timings["upload_and_buffer_clear"] += float(
        runner_profile.get("upload_and_zero_seconds", 0.0)
    ) + float(runner_profile.get("pre_dispatch_sync_seconds", 0.0))
    compile_seconds = float(runner_profile.get("compile_seconds", 0.0))
    timings["cold_compilation" if cold else "warm_library_lookup"] += compile_seconds
    timings["pipeline_preparation"] += float(runner_profile.get("pipeline_seconds", 0.0))
    kernel_seconds = float(runner_profile.get("kernel_seconds", 0.0))
    timings["kernel_execution"] += kernel_seconds
    children = profile["kernel_execution_host_subtimings_seconds"]
    children["temporal_submission"] += submission_seconds
    children["temporal_synchronization_wait"] += synchronization_wait_seconds
    children["other_replay_host_wall"] += max(
        0.0, kernel_seconds - submission_seconds - synchronization_wait_seconds,
    )
    timings["metric_reduction"] += float(
        runner_profile.get("metric_decode_seconds", 0.0)
    )


def _add_gpu_terminal_profile(
    profile: dict,
    output: dict,
    rows: list[dict],
    *,
    interval_ms: int,
    origin_timestamp_ms: int,
    effective_start_step: int = 0,
    effective_end_step: int,
) -> None:
    """Estimate work after irreversible single-coin candidate termination."""

    alive = output.get("alive")
    if alive is None:
        return
    alive_values = alive.detach().cpu().numpy().astype(bool, copy=False)
    terminal = ~alive_values
    terminal_count = int(terminal.sum())
    if terminal_count == 0:
        return
    if len(rows) != len(alive_values):
        raise RuntimeError("GPU terminal profile changed candidate count")
    # Core finalization has already checked exact integer steps and reconstructed
    # Unix clocks. Never scale a float32 timestamp from the diagnostic scalars.
    last_steps = []
    for row, is_terminal in zip(rows, terminal):
        if not is_terminal:
            continue
        timestamp = row["metric_metadata"]["actual_end_timestamp_ms"]
        offset = timestamp - int(origin_timestamp_ms)
        if offset < 0 or offset % int(interval_ms):
            raise RuntimeError("GPU terminal profile received an invalid core clock")
        last_steps.append(offset // int(interval_ms))
    terminal_last_eq = np.asarray(last_steps, dtype=np.int64)
    estimated_steps = np.ones(terminal_count, dtype=np.int64)
    estimated_steps[:] = terminal_last_eq - int(effective_start_step)
    effective_step_count = max(1, int(effective_end_step) - int(effective_start_step))
    estimated_steps = np.clip(estimated_steps, 1, max(1, effective_step_count - 2))
    profile["terminal_candidate_count"] += terminal_count
    profile["estimated_post_terminal_candidate_bars"] += int(
        np.maximum(effective_step_count - 2 - estimated_steps, 0).sum()
    ) * int(profile.get("side_count", 1))
    profile["_terminal_step_fractions"].extend(
        (estimated_steps / max(1, effective_step_count - 2)).tolist()
    )


def _finish_gpu_proxy_profile(profile: dict, started: float) -> dict:
    profile["dispatch_chunk_count"] = len(profile["dispatch_chunk_wall_seconds"])
    profile["actual_dispatch_batch_sizes"] = list(
        profile["actual_dispatch_batch_sizes"]
    )
    profile["wall_seconds"] = time.perf_counter() - started
    accounted = sum(profile["timings_seconds"].values())
    profile["timings_seconds"]["host_overhead"] = max(
        0.0,
        profile["wall_seconds"] - accounted,
    )
    terminal_fractions = np.asarray(
        profile.pop("_terminal_step_fractions", ()), dtype=np.float64
    )
    avoidable = int(profile["estimated_post_terminal_candidate_bars"])
    profile["estimated_post_terminal_candidate_bar_fraction"] = avoidable / max(
        1, int(profile["candidate_bars"])
    )
    profile["terminal_step_fraction_p50"] = (
        float(np.quantile(terminal_fractions, 0.50))
        if len(terminal_fractions)
        else None
    )
    profile["terminal_step_fraction_p90"] = (
        float(np.quantile(terminal_fractions, 0.90))
        if len(terminal_fractions)
        else None
    )
    return profile


# One MPS thread simulates one candidate across every candle stream. Long-running
# command buffers can starve WindowServer because Apple silicon shares the GPU
# with the desktop. Keep one dispatch below a configurable work envelope; callers
# may still use larger evolutionary populations and configured batches, which are
# split transparently. The default admits roughly 512 candidates per dispatch over
# two million bars, while 500 million remains the documented conservative value
# for a Mac that must stay responsive during optimization.
MPS_MAX_DISPATCH_CANDIDATE_BARS = 1_000_000_000


def _gpu_proxy_execution_checkpoint_contract(
    *,
    strategy_kind: str,
    exchange: str,
    enabled_sides,
    hlcvs,
    timestamps,
    backtest_params: dict,
    exchange_params,
    base_params,
    btc_prices=None,
) -> dict:
    """Return the prepared execution inputs which make proxy state reusable."""

    hlcv_values = np.ascontiguousarray(np.asarray(hlcvs))
    timestamp_values = np.ascontiguousarray(
        np.asarray(timestamps, dtype=np.int64).reshape(-1)
    )
    if len(timestamp_values) != int(hlcv_values.shape[0]):
        raise ValueError(
            "GPU proxy checkpoint timestamp identity disagrees with prepared "
            f"candles: timestamps={len(timestamp_values)}, candles={hlcv_values.shape[0]}"
        )
    runtime_keys = (
        "starting_balance",
        "candle_interval_minutes",
        "requested_start_timestamp_ms",
        "first_timestamp_ms",
        "first_valid_indices",
        "last_valid_indices",
        "trade_start_indices",
        "global_warmup_bars",
        "equity_floor_fraction",
        "limit_order_fill_buffer_fraction",
        "filter_by_min_effective_cost",
        "side_activation",
        "minimum_coin_age_days",
        "inception_timestamps_ms",
        "dynamic_wel_by_tradability",
        "hedge_mode",
        "loss_gate_enabled",
        "loss_gate_max_drawdown_fraction",
        "realized_loss_memory_ema_span_minutes",
        "market_order_slippage_fraction",
        "market_orders_allowed",
        "market_order_near_touch_fraction",
        "forager_score_hysteresis",
    )
    market_keys = (
        "qty_step",
        "price_step",
        "min_qty",
        "min_cost",
        "c_mult",
        "maker_fee_fraction",
        "taker_fee_fraction",
    )
    contract = {
        "version": 15,
        "core_metric_definition_version": CORE_METRIC_DEFINITION_VERSION,
        "forager_hysteresis_abi": FORAGER_HYSTERESIS_ABI,
        "age_admission_abi": 1,
        "side_activation_abi": 1,
        "minimum_cost_filter_abi": 2,
        "market_execution_ticks_abi": MARKET_EXECUTION_TICKS_ABI,
        "market_ema_bootstrap_count_abi": 1,
        "hourly_ema_admission": "observed_before_first_planning",
        "strategy_kind": str(strategy_kind),
        "exchange": str(exchange),
        "coins": [str(coin) for coin in backtest_params.get("coins", [])],
        "enabled_sides": sorted(str(side) for side in enabled_sides),
        "hlcvs": {
            "shape": [int(value) for value in hlcv_values.shape],
            "dtype": str(hlcv_values.dtype.str),
            "sha256": hashlib.sha256(memoryview(hlcv_values).cast("B")).hexdigest(),
        },
        "timestamps": {
            "count": int(len(timestamp_values)),
            "first": int(timestamp_values[0]) if len(timestamp_values) else None,
            "last": int(timestamp_values[-1]) if len(timestamp_values) else None,
            "sha256": hashlib.sha256(timestamp_values.tobytes()).hexdigest(),
        },
        "backtest": {
            key: copy.deepcopy(backtest_params.get(key)) for key in runtime_keys
        },
        "markets": [
            {key: copy.deepcopy(item.get(key)) for key in market_keys}
            for item in exchange_params
        ],
        "base_params": {
            str(side): {
                str(key): float(value) for key, value in sorted((params or {}).items())
            }
            for side, params in sorted((base_params or {}).items())
        },
    }
    from config.entry_cooldown import ADVERSE_RMS_WARMUP_FLOOR_KEY

    if strategy_kind == "ema_anchor":
        contract["price_ema"] = EMA_ANCHOR_PRICE_EMA
    contract["backtest"][ADVERSE_RMS_WARMUP_FLOOR_KEY] = _adverse_rms_floor_active(
        backtest_params
    )
    if backtest_params.get("equity_hard_stop_loss", {}).get("engine") == "hsl":
        contract["backtest"]["equity_hard_stop_loss"] = copy.deepcopy(
            backtest_params["equity_hard_stop_loss"]
        )
    from config.ew import median_window_days
    contract["backtest"]["median_window_days"] = median_window_days(backtest_params)
    if backtest_params.get("ew_half_life_days") is not None:
        from config.ew import EW_DEFINITION_VERSION
        contract["exponential_weighting"] = {
            "half_life_days": backtest_params["ew_half_life_days"],
            "definition_version": EW_DEFINITION_VERSION,
        }
    if btc_prices is not None:
        btc_values = np.ascontiguousarray(
            np.asarray(btc_prices, dtype=np.float64).reshape(-1)
        )
        if len(btc_values) != int(hlcv_values.shape[0]):
            raise ValueError(
                "GPU proxy checkpoint BTC identity disagrees with prepared "
                f"candles: btc={len(btc_values)}, candles={hlcv_values.shape[0]}"
            )
        contract["btc_analysis"] = {
            "count": int(len(btc_values)),
            "dtype": str(btc_values.dtype.str),
            "sha256": hashlib.sha256(btc_values.tobytes()).hexdigest(),
        }
    return contract


def _mps_dispatch_batch_size(
    requested_batch_size: int,
    *,
    n_bars: int,
    n_coins: int = 1,
    n_sides: int = 1,
    max_candidate_bars: int = MPS_MAX_DISPATCH_CANDIDATE_BARS,
) -> int:
    requested_batch_size = max(1, int(requested_batch_size))
    n_bars = max(1, int(n_bars))
    n_coins = max(1, int(n_coins))
    n_sides = max(1, int(n_sides))
    max_candidate_bars = int(max_candidate_bars)
    if max_candidate_bars <= 0:
        raise ValueError("max_candidate_bars must be greater than zero")
    per_candidate_work = n_bars * n_coins * n_sides
    if per_candidate_work > max_candidate_bars:
        raise ValueError(
            "one GPU candidate exceeds the Apple MPS dispatch safety envelope "
            f"(bars={n_bars}, coins={n_coins}, sides={n_sides}, "
            f"candidate_bars={per_candidate_work}, "
            f"max_candidate_bars={max_candidate_bars}); "
            "use a shorter date range or fewer coins"
        )
    safe_batch_size = max(1, max_candidate_bars // per_candidate_work)
    return min(requested_batch_size, safe_batch_size)


def _candle_interval_minutes(backtest_params: dict) -> int:
    raw_interval = backtest_params.get("candle_interval_minutes", 1)
    try:
        interval = float(raw_interval)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "GPU shared-account replay requires candle_interval_minutes to be an "
            "integer >= 1"
        ) from exc
    if not np.isfinite(interval) or interval < 1.0 or not interval.is_integer():
        raise ValueError(
            "GPU shared-account replay requires candle_interval_minutes to be an "
            "integer >= 1"
        )
    return int(interval)


# Rust strategy fields read by its automatic warmup, keyed by GPU candidate name.
_AUTOMATIC_WARMUP_STRATEGY_KEYS = {
    "trailing_martingale": (
        "entry_ema_span_0_minutes",
        "entry_ema_span_1_minutes",
        "log_range_ema_span_1h_candles",
    ),
    "ema_anchor": (
        "ema_span_0_minutes",
        "ema_span_1_minutes",
        "offset_log_range_ema_span_1h_candles",
    ),
}
_AUTOMATIC_WARMUP_BOT_SPAN_KEYS = (
    "forager_volume_ema_span_minutes",
    "forager_log_range_ema_span_minutes",
)
_AUTOMATIC_WARMUP_UNSTUCK_GATE_KEYS = (
    "unstuck_enabled",
    "unstuck_ema_gating_enabled",
    "unstuck_loss_allowance_fraction",
    "unstuck_exposure_trigger_ratio",
    "total_wallet_exposure_limit_ratio",
    "n_positions",
)


def _rust_n_positions_positive(value) -> bool:
    """Match `f64::round() as usize > 0`: half rounds away from zero; NaN and negatives saturate to 0."""
    return float(value) >= 0.5


_USIZE_MAX = (1 << 64) - 1


def _saturating_usize_ceil(max_span_minutes: float) -> int:
    """Match Rust `f64::ceil() as usize` for a finite span aggregate.

    Non-positive values saturate to 0. Values above `usize::MAX` saturate to it.
    """
    if not math.isfinite(max_span_minutes) or max_span_minutes <= 0.0:
        return 0
    return min(math.ceil(max_span_minutes), _USIZE_MAX)


def _price_ema_spans_minutes(strategy: dict, strategy_kind: str) -> tuple[float, float]:
    if strategy_kind == "trailing_martingale":
        entry = strategy.get("entry", {})
        return (
            float(entry.get("ema_span_0_minutes", 0.0)),
            float(entry.get("ema_span_1_minutes", 0.0)),
        )
    return (
        float(strategy.get("ema_span_0_minutes", 0.0)),
        float(strategy.get("ema_span_1_minutes", 0.0)),
    )


def _unstuck_spans_match_price_spans(bot_params_list, strategy_params_list, strategy_kind: str) -> bool:
    """True when every coin and side already stores unstuck spans equal to its price spans."""
    try:
        for bot_pair, strategy_pair in zip(bot_params_list, strategy_params_list, strict=True):
            for side in ("long", "short"):
                price = _price_ema_spans_minutes(strategy_pair[side], strategy_kind)
                bot = bot_pair[side]
                unstuck = (
                    float(bot["unstuck_ema_span_0_minutes"]),
                    float(bot["unstuck_ema_span_1_minutes"]),
                )
                if unstuck != price:
                    return False
    except KeyError:
        return False
    return True


def _rust_automatic_warmup_bars(
    bot_params_list, strategy_params_list, *, strategy_kind: str, unstuck: str = "gated",
) -> int:
    """Mirror Rust's `calc_warmup_bars` for the `global_warmup_bars == 0` sentinel.

    Spans are minutes and Rust uses them as bars without candle-interval scaling.
    `unstuck` selects Rust's gating ("gated") or bounds it ("always"/"never").
    """
    if unstuck not in {"gated", "always", "never"}:
        raise ValueError(f"unknown automatic warmup unstuck mode: {unstuck!r}")
    if strategy_kind not in _AUTOMATIC_WARMUP_STRATEGY_KEYS:
        raise ValueError(f"unsupported automatic warmup strategy: {strategy_kind!r}")
    max_span_minutes = 0.0
    for bot_pair, strategy_pair in zip(bot_params_list, strategy_params_list, strict=True):
        for side in ("long", "short"):
            bot = bot_pair[side]
            strategy = strategy_pair[side]
            if strategy_kind == "trailing_martingale":
                entry = strategy.get("entry", {})
                spans = [
                    float(entry.get("ema_span_0_minutes", 0.0)),
                    float(entry.get("ema_span_1_minutes", 0.0)),
                    float(strategy.get("log_range_ema_span_1h_candles", 0.0)) * 60.0,
                ]
            else:
                spans = [
                    float(strategy.get("ema_span_0_minutes", 0.0)),
                    float(strategy.get("ema_span_1_minutes", 0.0)),
                    float(strategy.get("offset_log_range_ema_span_1h_candles", 0.0)) * 60.0,
                ]
            spans.extend(float(bot[key]) for key in _AUTOMATIC_WARMUP_BOT_SPAN_KEYS)
            unstuck_gated = (
                bool(bot.get("unstuck_enabled", True))
                and bool(bot.get("unstuck_ema_gating_enabled", True))
                and float(bot["unstuck_loss_allowance_fraction"]) > 0.0
                and float(bot["unstuck_exposure_trigger_ratio"]) > 0.0
                and float(bot["total_wallet_exposure_limit_ratio"]) > 0.0
                and _rust_n_positions_positive(bot["n_positions"])
            )
            if unstuck == "always" or (unstuck == "gated" and unstuck_gated):
                spans.extend(float(bot[key]) for key in UNSTUCK_EMA_PARAM_KEYS)
            for span in spans:
                if np.isfinite(span):
                    max_span_minutes = max(max_span_minutes, span)
    return _saturating_usize_ceil(max_span_minutes)


def _resolve_proxy_warmup_bars(
    backtest_params: dict,
    *,
    bot_params_list,
    strategy_params_list,
    strategy_kind: str,
    base_parameters: dict,
    couple_unstuck_emas: bool,
) -> tuple[int, dict[str, float]]:
    """Return the dataset warmup bars and the candidate values it depends on.

    A positive `global_warmup_bars` is used as given. Zero is Rust's automatic
    sentinel, whose value depends on candidate spans; GPU replay shares one value
    per dataset, so every candidate must keep the base value of each input.
    """
    if "global_warmup_bars" not in backtest_params:
        raise ValueError("GPU shared-account replay requires backtest global_warmup_bars")
    raw = backtest_params["global_warmup_bars"]
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)) or raw < 0:
        raise ValueError(
            "GPU shared-account replay requires global_warmup_bars to be an integer >= 0; "
            f"got {raw!r}"
        )
    if raw > 0:
        return int(raw), {}
    try:
        return _resolve_automatic_proxy_warmup_bars(
            bot_params_list=bot_params_list, strategy_params_list=strategy_params_list,
            strategy_kind=strategy_kind, base_parameters=base_parameters,
            couple_unstuck_emas=couple_unstuck_emas,
        )
    except KeyError as exc:
        raise ValueError(
            f"GPU automatic warmup (global_warmup_bars=0) is missing input {exc}"
        ) from exc


def _resolve_automatic_proxy_warmup_bars(
    *, bot_params_list, strategy_params_list, strategy_kind, base_parameters, couple_unstuck_emas,
):
    inputs = dict(bot_params_list=bot_params_list, strategy_params_list=strategy_params_list,
                  strategy_kind=strategy_kind)
    keys = list(_AUTOMATIC_WARMUP_STRATEGY_KEYS[strategy_kind] + _AUTOMATIC_WARMUP_BOT_SPAN_KEYS)
    # The optimizer flag is not proof that this payload's unstuck spans were rewritten.
    # Skip them only when every coin and side already stores the price spans.
    if couple_unstuck_emas and _unstuck_spans_match_price_spans(
        bot_params_list, strategy_params_list, strategy_kind,
    ):
        warmup_bars = _rust_automatic_warmup_bars(**inputs, unstuck="never")
    else:
        warmup_bars = _rust_automatic_warmup_bars(**inputs, unstuck="gated")
        keys.extend(UNSTUCK_EMA_PARAM_KEYS)
        if (_rust_automatic_warmup_bars(**inputs, unstuck="always")
                != _rust_automatic_warmup_bars(**inputs, unstuck="never")):
            keys.extend(_AUTOMATIC_WARMUP_UNSTUCK_GATE_KEYS)
    pinned = {}
    for side in ("long", "short"):
        for key in keys:
            name = f"{side}_{key}"
            if name not in base_parameters:
                raise ValueError(
                    f"GPU automatic warmup cannot verify candidate input {name}; "
                    "set a positive backtest global_warmup_bars or use a CPU backend"
                )
            pinned[name] = float(base_parameters[name])
    return max(1, warmup_bars), pinned


def _require_candidate_warmup_inputs(candidates, pinned: dict[str, float]) -> None:
    """Fail closed if a candidate would change Rust's automatic warmup."""
    for candidate in candidates:
        for name, expected in pinned.items():
            if name not in candidate:
                continue
            try:
                actual = float(candidate[name])
            except (TypeError, ValueError):
                actual = float("nan")
            if actual != expected:
                raise ValueError(
                    "GPU replay uses one automatic warmup (global_warmup_bars=0) per dataset, "
                    f"but candidate {name}={candidate[name]!r} differs from {expected!r}; "
                    "fix the warmup inputs, set a positive global_warmup_bars or use a CPU backend"
                )


def _candidate_warmup_float(candidate: dict, name: str) -> float:
    try:
        return float(candidate[name])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"GPU automatic warmup cannot read candidate {name}={candidate[name]!r}"
        ) from exc


def _cooldown_override_pins(patch, side: str) -> dict[str, bool]:
    cooldown = {}
    if isinstance(patch, dict):
        cooldown = ((patch.get("bot") or {}).get(side) or {}).get("entry_cooldown") or {}
    if not isinstance(cooldown, dict):
        cooldown = {}
    weights = cooldown.get("weights_minutes") or {}
    if not isinstance(weights, dict):
        weights = {}
    return {
        "adverse": "adverse_directionality" in weights,
        "min": "min_duration_minutes" in cooldown,
        "max": "max_duration_minutes" in cooldown,
        "base": "base_duration_minutes" in cooldown,
    }


def _adverse_rms_floor_active(backtest_params) -> bool:
    """True when this dataset's 1-bar warmup is the zero-budget adverse-RMS floor.

    A positive activation budget that resolves to one bar, and an explicit
    `global_warmup_bars=1` without the builder's provenance key, stay fixed
    warmups. Rust ignores the key; only its boolean True value counts.
    """
    from config.entry_cooldown import ADVERSE_RMS_WARMUP_FLOOR_KEY

    if backtest_params.get(ADVERSE_RMS_WARMUP_FLOOR_KEY) is not True:
        return False
    raw = backtest_params.get("global_warmup_bars")
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        return False
    return int(raw) == 1


def _adverse_rms_warmup_facts(bot_params_list, override_contracts) -> tuple[dict, ...]:
    """Per-coin side inputs for the Python adverse-RMS warmup sentinel flip."""
    facts = []
    for coin, pair in enumerate(bot_params_list):
        for side in ("long", "short"):
            bot = pair[side]
            overrides = (override_contracts.get(side) or {}).get("exact_overrides") or []
            patch = overrides[coin] if coin < len(overrides) else {}
            weights = bot.get("entry_cooldown_weights_minutes") or {}
            if not isinstance(weights, dict):
                weights = {}
            facts.append({
                "side": side,
                "entry_eligible": bot["entry_eligible"],
                "n_positions": bot["n_positions"],
                "total_wallet_exposure_limit_ratio": bot["total_wallet_exposure_limit_ratio"],
                "base_duration": bot.get("risk_entry_cooldown_minutes", 0.0),
                "min_duration": bot.get("entry_cooldown_min_duration_minutes", 0.0),
                "max_duration": bot.get("entry_cooldown_max_duration_minutes"),
                "adverse_weight": weights.get("adverse_directionality", 0.0),
                "pins": _cooldown_override_pins(patch, side),
            })
    return tuple(facts)


_ADVERSE_WARMUP_CANDIDATE_FIELDS = (
    ("entry_cooldown_adverse_weight", "adverse_weight", "adverse"),
    ("entry_cooldown_min_duration_minutes", "min_duration", "min"),
    ("entry_cooldown_max_duration_minutes", "max_duration", "max"),
    ("entry_cooldown_minutes", "base_duration", "base"),
    ("n_positions", "n_positions", ""),
    ("total_wallet_exposure_limit_ratio", "total_wallet_exposure_limit_ratio", ""),
)


def _effective_adverse_rms_params(fact, candidate) -> dict:
    """Apply one candidate to a coin/side, leaving coin-pinned cooldown fields."""
    side = fact["side"]
    values = {
        "adverse_weight": fact["adverse_weight"],
        "min_duration": fact["min_duration"],
        "max_duration": fact["max_duration"],
        "base_duration": fact["base_duration"],
        "n_positions": fact["n_positions"],
        "total_wallet_exposure_limit_ratio": fact["total_wallet_exposure_limit_ratio"],
    }
    for key, field, pin in _ADVERSE_WARMUP_CANDIDATE_FIELDS:
        name = f"{side}_{key}"
        if name not in candidate or fact["pins"].get(pin, False):
            continue
        number = _candidate_warmup_float(candidate, name)
        values[field] = None if field == "max_duration" and number < 0.0 else number
    return {
        "entry_eligible": fact["entry_eligible"],
        "n_positions": values["n_positions"],
        "total_wallet_exposure_limit_ratio": values["total_wallet_exposure_limit_ratio"],
        "risk_entry_cooldown_minutes": values["base_duration"],
        "entry_cooldown_min_duration_minutes": values["min_duration"],
        "entry_cooldown_max_duration_minutes": values["max_duration"],
        "entry_cooldown_weights_minutes": {
            "adverse_directionality": values["adverse_weight"],
        },
    }


def _adverse_rms_consumer_active(params) -> bool:
    """Match `src/backtest.py`'s zero-budget floor predicate, including `n_positions > 0`."""
    from config.entry_cooldown import uses_adverse_rms

    return (
        params["entry_eligible"]
        and params["n_positions"] > 0
        and params["total_wallet_exposure_limit_ratio"] > 0
        and uses_adverse_rms(params)
    )


def _reject_adverse_rms_sentinel_flip(candidates, facts, *, floor_to_sentinel=False) -> None:
    """Reject a candidate that flips Python's adverse-RMS warmup sentinel.

    With the dataset still on `global_warmup_bars == 0`, activating any consumer
    would make Python send 1 while GPU keeps the automatic warmup. With the
    dataset's 1-bar warmup coming from that zero-budget floor, deactivating the
    last consumer would make Python send the 0 sentinel. Rust then resolves
    `calc_warmup_bars`, which GPU does not share. The mode flip is rejected even
    when that automatic count is also one bar, matching the forward guard.
    """
    if not facts:
        return
    for candidate in candidates:
        active = any(
            _adverse_rms_consumer_active(_effective_adverse_rms_params(fact, candidate))
            for fact in facts
        )
        if floor_to_sentinel:
            if active:
                continue
            raise ValueError(
                "GPU replay uses one warmup per dataset, but candidate deactivates the last "
                "adverse-RMS entry cooldown consumer; Python would send global_warmup_bars=0 "
                "while GPU keeps the 1-bar adverse-RMS floor. "
                "Fix the cooldown inputs, set a positive global_warmup_bars or use a CPU backend"
            )
        if active:
            side = next(
                fact["side"]
                for fact in facts
                if _adverse_rms_consumer_active(_effective_adverse_rms_params(fact, candidate))
            )
            raise ValueError(
                "GPU replay uses one automatic warmup (global_warmup_bars=0) per dataset, "
                f"but candidate activates adverse-RMS entry cooldown on {side}; "
                "Python would send global_warmup_bars=1 while GPU keeps the dataset warmup. "
                "Fix the cooldown inputs, set a positive global_warmup_bars or use a CPU backend"
            )


def _mps_multicoin_dispatch_plan(
    strategy_kind: str,
    requested_batch_size: int,
    *,
    n_bars: int,
    n_coins: int,
    n_sides: int,
    max_candidate_bars: int,
    device: str = "mps",
    factual_hsl: bool = True,
    max_throughput: bool = False,
) -> tuple[bool, int, int]:
    if factual_hsl is not True:
        raise ValueError("Retired GPU replay layout; current dispatch requires factual_hsl=True")
    if strategy_kind not in {"ema_anchor", "trailing_martingale"} or device not in {"cuda", "mps"}:
        raise ValueError("Unsupported current GPU replay strategy or device")
    temporal_chunking = True
    chunk_candidates = MPS_MAX_BATCH_CANDIDATES if max_throughput else MPS_TM_MULTICOIN_CHUNK_CANDIDATES
    if device == "cuda":
        if max_throughput:
            from optimization.gpu.native import max_candidate_limits

            chunk_candidates = max_candidate_limits(device)[1]
        else:
            chunk_candidates = CUDA_TM_MULTICOIN_CHUNK_CANDIDATES
    dispatch_candidates = (
        min(requested_batch_size, chunk_candidates)
        if temporal_chunking
        else requested_batch_size
    )
    if device == "mps" or max_throughput:
        # Preserve parallel candidates by shortening each temporal dispatch.
        # Only a one-bar launch can force a smaller physical candidate batch;
        # the runner separately clamps this ceiling to its resident scratch.
        dispatch_batch_size = _mps_dispatch_batch_size(
            dispatch_candidates,
            n_bars=1,
            n_coins=n_coins,
            n_sides=n_sides,
            max_candidate_bars=max_candidate_bars,
        )
        dispatch_history = min(
            n_bars,
            MPS_TM_MULTICOIN_CHUNK_BARS,
            max_candidate_bars // (dispatch_batch_size * n_coins * n_sides),
        )
        if device != "mps" or not max_throughput:
            dispatch_history = min(
                dispatch_history, MPS_TM_MULTICOIN_CHUNK_CANDIDATE_STEPS // dispatch_batch_size,
            )
        return temporal_chunking, dispatch_batch_size, dispatch_history

    dispatch_history = (
        min(
            n_bars,
            CUDA_FACTUAL_HSL_REPLAY_CHUNK_BARS,
            MPS_TM_MULTICOIN_CHUNK_CANDIDATE_STEPS // dispatch_candidates,
            max(1, max_candidate_bars // (n_coins * n_sides)),
        )
        if temporal_chunking
        else n_bars
    )
    dispatch_batch_size = _mps_dispatch_batch_size(
        dispatch_candidates,
        n_bars=dispatch_history,
        n_coins=n_coins,
        n_sides=n_sides,
        max_candidate_bars=max_candidate_bars,
    )
    return temporal_chunking, dispatch_batch_size, dispatch_history


def _log_mps_dispatch_cap(
    *,
    requested_batch_size: int,
    dispatch_batch_size: int,
    n_bars: int,
    n_coins: int,
    n_sides: int,
    max_candidate_bars: int,
) -> None:
    if dispatch_batch_size >= requested_batch_size:
        return
    logging.warning(
        "GPU dispatch safety cap active | requested_batch=%d dispatch_batch=%d "
        "bars=%d coins=%d sides=%d max_candidate_bars=%d",
        requested_batch_size,
        dispatch_batch_size,
        n_bars,
        n_coins,
        n_sides,
        max_candidate_bars,
    )


def _hsl_lookback_bars(backtest_params, *, hsl_enabled):
    if not hsl_enabled:
        # Inactive hsl policies consume no history. Keep 0/all inert.
        return 0
    # A constant-sized inert binding preserves the existing kernel argument
    # shape. V9 HSL owns no historical window or factual replay capacity.
    return 1


def _multicoin_exposure_eligible_coins(
    per_side_coin_overrides: dict[str, np.ndarray],
    sides,
    wallet_exposure_column: int,
) -> np.ndarray:
    coin_count = next(iter(per_side_coin_overrides.values())).shape[0]
    eligible = np.zeros(coin_count, dtype=bool)
    for side in sides:
        fixed_coin_wels = per_side_coin_overrides[side][:, wallet_exposure_column]
        eligible |= ~np.isfinite(fixed_coin_wels) | (fixed_coin_wels != 0.0)
    return eligible


def _require_supported_multicoin_valid_tails(
    hlcvs, first_valid_indices, last_valid_indices, *, candle_interval_minutes: int = 1
) -> None:
    """Validate declared multi-coin coverage and packed candle integrity."""

    values = np.asarray(hlcvs)
    if values.ndim != 3 or values.shape[2] < 3:
        raise ValueError(
            "GPU multicoin proxy requires HLCVs shaped [time, coin, fields]"
        )
    candle_count = int(values.shape[0])
    starts = [int(value) for value in first_valid_indices]
    tails = [int(value) for value in last_valid_indices]
    if not starts or not tails:
        raise ValueError("GPU multicoin proxy requires at least one prepared coin")
    if len(starts) != len(tails):
        raise ValueError(
            "GPU multicoin proxy requires matching first/last valid-index counts; "
            f"first_valid_indices={starts}, last_valid_indices={tails}"
        )
    if len(starts) != int(values.shape[1]):
        raise ValueError(
            "GPU multicoin proxy valid-index counts must match the prepared "
            f"coin count; indices={len(starts)}, coins={values.shape[1]}"
        )
    windows = []
    for coin, (first_valid_idx, last_valid_idx) in enumerate(zip(starts, tails)):
        # The exact payload uses this sentinel for a prepared coin with no
        # valid candles.  It contributes neither coverage nor a forced-delist
        # surface, but it remains present in the coin-indexed tensors.
        if first_valid_idx == candle_count and last_valid_idx == candle_count - 1:
            continue
        if not 0 <= first_valid_idx <= last_valid_idx < candle_count:
            raise ValueError(
                "GPU multicoin proxy requires each first_valid_idx within its "
                "prepared valid range; "
                f"coin={coin}, first_valid_idx={first_valid_idx}, "
                f"last_valid_idx={last_valid_idx}, candle_count={candle_count}"
            )
        windows.append((first_valid_idx, last_valid_idx))
    if not windows:
        raise ValueError(
            "GPU multicoin proxy requires at least one coin with a non-empty "
            "prepared valid range"
        )
    # Validate the representation consumed by Metal. The data packer casts
    # bars to float32 and replaces non-finite packed values with zero, so a
    # finite-positive float64 value is insufficient if it overflows or
    # underflows during that conversion.
    one_day_bars = (24 * 60) // candle_interval_minutes
    for coin, last_valid_idx in enumerate(tails):
        if candle_count - 1 - last_valid_idx > one_day_bars:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                packed_hlc = np.asarray(values[last_valid_idx, coin, :3], dtype=np.float32)
            if not np.all(np.isfinite(packed_hlc) & (packed_hlc > 0.0)):
                raise ValueError(
                    "GPU multicoin proxy requires each forced-delist final "
                    "candle's packed float32 H/L/C values to remain finite and "
                    "positive; "
                    f"coin={coin}, last_valid_idx={last_valid_idx}, "
                    f"packed_hlc={packed_hlc.tolist()}"
                )
            del packed_hlc
    for coin, first_valid_idx in enumerate(starts):
        if first_valid_idx < candle_count and tails[coin] >= first_valid_idx:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                packed_hlc = np.asarray(values[first_valid_idx, coin, :3], dtype=np.float32)
            if not np.all(np.isfinite(packed_hlc) & (packed_hlc > 0.0)):
                raise ValueError(
                    "GPU multicoin proxy requires each first-valid candle's packed "
                    "float32 H/L/C values to remain finite and positive; "
                    f"coin={coin}, first_valid_idx={first_valid_idx}, "
                    f"packed_hlc={packed_hlc.tolist()}"
                )
            del packed_hlc
    from optimization.gpu.residency import PREPARATION_CHUNK_BYTES

    coin_count = int(values.shape[1])
    # Bound float32 conversion, finite/positive masks and int64 row indices.
    row_bytes = coin_count * (3 * 4 + 3 * 3 + 1) + 8
    chunk_rows = max(1, PREPARATION_CHUNK_BYTES // row_bytes)
    starts_array = np.asarray(starts, dtype=np.int64)[None, :]
    tails_array = np.asarray(tails, dtype=np.int64)[None, :]
    normal_close_floor = np.finfo(np.float32).tiny
    for start in range(0, candle_count, chunk_rows):
        stop = min(candle_count, start + chunk_rows)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            packed_hlc = np.asarray(values[start:stop, :, :3], dtype=np.float32)
        invalid = np.all(np.isfinite(packed_hlc) & (packed_hlc > 0.0), axis=2)
        np.logical_not(invalid, out=invalid)
        # Metal can flush a positive subnormal close to zero while taking its
        # logarithm. Reject it before dispatch so RMS sees positive prices.
        invalid |= packed_hlc[:, :, 2] < normal_close_floor
        candle_indices = np.arange(start, stop, dtype=np.int64)[:, None]
        invalid &= candle_indices >= starts_array
        invalid &= candle_indices <= tails_array
        if invalid.any():
            relative_candle, coin = divmod(int(invalid.argmax()), coin_count)
            candle_index = start + relative_candle
            packed_close = packed_hlc[relative_candle, coin, 2]
            if 0.0 < packed_close < normal_close_floor:
                raise ValueError(
                    "GPU multicoin proxy received a subnormal packed float32 close; "
                    f"coin index {coin}, candle_index={candle_index}"
                )
            raise ValueError(
                "GPU multicoin proxy requires contiguous finite positive float32 H/L/C "
                "inside every declared coin window; non-finite, finite but non-positive "
                "or float32-unrepresentable values remain fail-closed; "
                f"coin index {coin}, candle_index={candle_index}, valid_windows={windows}"
            )
        del packed_hlc, invalid, candle_indices


def require_no_unclosed_short_trailing_tails(
    *,
    coins,
    candle_count: int,
    first_valid_indices,
    last_valid_indices,
    trade_start_indices,
    exposure_eligible_coins=None,
    candle_interval_minutes: int = 1,
    global_warmup_bars: int = 0,
    requested_start_idx: int = 0,
    scenario: str | None = None,
    exchange: str | None = None,
) -> None:
    """Fail fast before GPU optimization when a tradable coin has a <=24h trailing gap."""
    n_bars = int(candle_count)
    interval = max(1, int(candle_interval_minutes))
    one_day_bars = (24 * 60) // interval
    min_order_bar = max(max(int(global_warmup_bars), 1) + 1, int(requested_start_idx))
    coin_list = list(coins)
    starts = [int(value) for value in first_valid_indices]
    tails = [int(value) for value in last_valid_indices]
    trade_starts = [int(value) for value in trade_start_indices]
    if not (len(coin_list) == len(starts) == len(tails) == len(trade_starts)):
        raise ValueError(
            "GPU trailing-tail preflight requires matching coin and valid-index lengths"
        )
    if exposure_eligible_coins is not None and len(exposure_eligible_coins) != len(coin_list):
        raise ValueError(
            "GPU trailing-tail preflight requires matching exposure_eligible_coins length"
        )
    offenders = []
    for idx, (coin, first_valid, last_valid, trade_start) in enumerate(
        zip(coin_list, starts, tails, trade_starts)
    ):
        if exposure_eligible_coins is not None and not bool(exposure_eligible_coins[idx]):
            continue
        if first_valid < 0 or last_valid < 0 or first_valid >= n_bars:
            continue
        first_order_bar = max(trade_start, min_order_bar)
        if not (first_valid <= first_order_bar < last_valid):
            continue
        if last_valid >= n_bars - 2:
            continue
        missing_tail_bars = (n_bars - 1) - last_valid
        if missing_tail_bars > one_day_bars:
            continue
        offenders.append(
            f"{coin}(last_valid_index={last_valid}, candle_count={n_bars}, "
            f"missing_bars={missing_tail_bars}, missing_minutes={missing_tail_bars * interval})"
        )
    if offenders:
        context_parts = []
        if scenario:
            context_parts.append(f"scenario={scenario!r}")
        if exchange:
            context_parts.append(f"exchange={exchange!r}")
        context_parts.append(f"candle_interval_minutes={interval}")
        raise ValueError(
            "GPU optimization preflight rejected tradable coin(s) with an unclosed "
            f"<=24h trailing candle gap ({', '.join(context_parts)}): {', '.join(offenders)}. "
            "Positions held across a <=24h missing tail are not force-closed as "
            "delisted and fail valuation on bar last_valid_index + 1. Refresh raw "
            "caches (--force-refetch-gaps), shorten backtest.end_date, or exclude "
            "the affected coin(s) via ignored_coins."
        )


def _require_no_internal_invalid_hsl_candles(
    high, low, close, *, first_valid_idx: int, last_valid_idx: int
) -> None:
    first = max(0, int(first_valid_idx))
    last = min(int(last_valid_idx), len(close) - 1)
    valid = (
        np.isfinite(high[first : last + 1])
        & np.isfinite(low[first : last + 1])
        & np.isfinite(close[first : last + 1])
        & (np.asarray(close[first : last + 1]) > 0.0)
    )
    if not bool(np.all(valid)):
        first_invalid = first + int(np.flatnonzero(~valid)[0])
        raise ValueError(
            "MPS HSL currently requires contiguous valid candles "
            f"between first and last valid indices; invalid candle at {first_invalid}"
        )


def _require_no_internal_invalid_multicoin_hsl_candles(
    hlcvs, *, hsl_enabled_coins, first_valid_indices, last_valid_indices
) -> None:
    values = np.asarray(hlcvs)
    if values.ndim != 3 or values.shape[2] < 3:
        raise ValueError(
            "MPS multi-coin HSL requires HLCVs shaped [time, coin, fields]"
        )
    coin_count = values.shape[1]
    if not (
        len(hsl_enabled_coins)
        == len(first_valid_indices)
        == len(last_valid_indices)
        == coin_count
    ):
        raise ValueError(
            "MPS multi-coin HSL valid-index counts must match the coin count"
        )
    for coin in range(coin_count):
        if not bool(hsl_enabled_coins[coin]):
            continue
        _require_no_internal_invalid_hsl_candles(
            values[:, coin, 0],
            values[:, coin, 1],
            values[:, coin, 2],
            first_valid_idx=int(first_valid_indices[coin]),
            last_valid_idx=int(last_valid_indices[coin]),
        )


def _require_exact_safe_proxy_candles(
    hlcvs,
    *,
    exposure_eligible_coins,
    first_valid_indices,
    last_valid_indices,
    require_positive_high_low: bool,
) -> None:
    """Reject missing valuation inputs in each exposure-eligible coin window."""

    values = np.asarray(hlcvs)
    if values.ndim != 3 or values.shape[2] < 3:
        raise ValueError("MPS proxy requires HLCVs shaped [time, coin, fields]")
    # Validate only exposed slices with bounded conversion/mask scratch. Casting
    # the whole history first can allocate more than the packed GPU inputs.
    from optimization.gpu.residency import PREPARATION_CHUNK_BYTES
    chunk_rows = max(1, PREPARATION_CHUNK_BYTES // (3 * 4 + 8))
    for coin in range(values.shape[1]):
        if not bool(exposure_eligible_coins[coin]):
            continue
        first = max(0, int(first_valid_indices[coin]))
        last = min(int(last_valid_indices[coin]), values.shape[0] - 1)
        for start in range(first, last + 1, chunk_rows):
            stop = min(last + 1, start + chunk_rows)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                packed_hlc = np.asarray(values[start:stop, coin, :3], dtype=np.float32)
            packed_valid = np.all(np.isfinite(packed_hlc), axis=1) & (packed_hlc[:, 2] > 0.0)
            if require_positive_high_low:
                packed_valid &= (packed_hlc[:, 0] > 0.0) & (packed_hlc[:, 1] > 0.0)
            unsafe = np.flatnonzero(~packed_valid)
            if unsafe.size:
                candle_index = start + int(unsafe[0])
                raise ValueError(
                    "MPS proxy requires contiguous valid internal candles; all-NaN, "
                    "infinite, finite but non-positive, partially invalid, or float32-"
                    "unrepresentable prices remain fail-closed; "
                    f"coin index {coin}, invalid candle at {candle_index}"
                )


def _candidate_parameter_matrix(
    candidates: list[dict],
    param_keys,
    base_params: dict,
    *,
    static_overrides: dict | None = None,
    couple_unstuck_emas: bool = False,
    loss_gate_enabled: bool = False,
) -> np.ndarray:
    """Pack columns directly, preserving base < candidate < fixed override precedence."""
    if not candidates:
        return np.asarray([], dtype=np.float64)
    matrix = np.empty(
        (len(candidates), len(base_params) * len(param_keys)), dtype=np.float64
    )
    coupled_sources = (
        COUPLED_UNSTUCK_EMA_SOURCE_KEYS[
            "trailing_martingale" if "entry_ema_span_0_minutes" in param_keys else "ema_anchor"
        ]
        if couple_unstuck_emas else {}
    )
    for side_index, (side, base) in enumerate(base_params.items()):
        overrides = (static_overrides or {}).get(side, {})
        for column, key in enumerate(param_keys):
            if key == "rms_directionality_window":
                continue
            source_key = coupled_sources.get(key, key)
            target = side_index * len(param_keys) + column
            if source_key in RESERVED_RISK_PARAM_KEYS or (
                source_key == "loss_gate_max_drawdown_fraction" and not loss_gate_enabled
            ):
                matrix[:, target] = 0.0
            elif source_key in overrides:
                matrix[:, target] = float(overrides[source_key])
            else:
                candidate_key = (source_key if source_key in GLOBAL_RISK_PARAM_KEYS else f"{side}_{source_key}")
                matrix[:, target] = [
                    float(
                        candidate[candidate_key]
                        if candidate_key in candidate
                        else base[source_key]
                    )
                    for candidate in candidates
                ]
        if "rms_directionality_window" in param_keys:
            offset = side_index * len(param_keys)
            matrix[:, offset + param_keys.index("rms_directionality_window")] = np.ceil(
                RMS_WARMUP_SPAN_MULTIPLIER
                * matrix[:, offset + param_keys.index("rms_directionality_ema_span_minutes")]
            )
    return matrix


# Compatibility name retained for downstream imports from the EMA foundation PR.


def _prepared_multicoin_data(
    values,
    timestamps,
    *,
    runs,
    markets,
    checkpoint_contract,
    cache=None,
    stream_tick_inputs=False,
    compact_hourly_ranges=False,
    limit_order_fill_buffer_fraction=0.0,
    market_order_slippage_fraction=0.0,
):
    """Share immutable suite tensors only for identical validated packing inputs."""
    limit_order_fill_buffer_fraction = validate_limit_order_fill_buffer_fraction(
        limit_order_fill_buffer_fraction
    )
    market_order_slippage_fraction = validate_market_order_slippage_fraction(market_order_slippage_fraction)
    candles = checkpoint_contract["hlcvs"]
    timeline = checkpoint_contract["timestamps"]
    key = (
        tuple(checkpoint_contract["coins"]),
        tuple(candles["shape"]),
        candles["dtype"],
        candles["sha256"],
        timeline["count"],
        timeline["first"],
        timeline["last"],
        timeline["sha256"],
        tuple(runs),
        tuple(markets),
        limit_order_fill_buffer_fraction,
        MARKET_EXECUTION_TICKS_ABI,
        market_order_slippage_fraction,
        bool(stream_tick_inputs),
        bool(compact_hourly_ranges),
    )
    if cache is not None and key in cache:
        data = cache[key]
        logging.info(
            "GPU suite reusing prepared MPS market tensors | coins=%d bars=%d saved=%.2f GiB",
            data["n_coins"],
            data["n"],
            data["invariant_bytes"] / 2**30,
        )
        return data
    from optimization.gpu.residency import current_gpu_residency
    residency = current_gpu_residency()
    def build(spill_dir=None):
        kwargs = {"spill_dir": spill_dir} if spill_dir is not None else {}
        if stream_tick_inputs and spill_dir is not None:
            kwargs["stream_tick_inputs"] = True
            kwargs["compact_hourly_ranges"] = bool(compact_hourly_ranges)
        return build_mps_multicoin_data(
            values, timestamps, runs=runs, markets=markets, include_hourly_ranges=True,
            limit_order_fill_buffer_fraction=limit_order_fill_buffer_fraction, **kwargs,
            market_order_slippage_fraction=market_order_slippage_fraction,
        )
    data = (
        residency.prepare(key, build)
        if residency is not None and cache is not None
        else build()
    )
    if cache is not None:
        cache[key] = data
    return data


class SharedAccountReplay:
    """Batched multi-coin MPS proxy for the supported strategy topology."""

    def __init__(
        self,
        *,
        config: dict,
        hlcvs: np.ndarray,
        mss: dict,
        btc: np.ndarray,
        timestamps: np.ndarray,
        exchange: str,
        batch_size: int,
        needed_metrics,
        interrupt_check=None,
        max_dispatch_candidate_bars: int = MPS_MAX_DISPATCH_CANDIDATE_BARS,
        prepared_data_cache: dict | None = None,
        factual_hsl: bool = True,
        factual_capacity_hints: dict | None = None,
        automatic_scratch_budget: bool = False,
        max_throughput: bool = False,
        input_memory_budget=None,
        selection=None,
        tuning_mode: str = "conservative",
    ):
        if factual_hsl is not True:
            raise ValueError("Retired GPU replay layout; current shared-account replay requires factual_hsl=True")
        from config.gpu import (
            resolve_gpu_tuning_mode, validate_gpu_backtest_config, validate_gpu_realized_close_policies,
        )
        self._tuning_mode = "max" if max_throughput else resolve_gpu_tuning_mode(tuning_mode)
        max_throughput = self._tuning_mode == "max"
        validate_gpu_backtest_config(config)
        try:
            import torch
        except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
            raise ModuleNotFoundError(
                "GPU optimization requires the optional GPU dependencies; "
                "install Passivbot with `pip install -e '.[full,gpu-mps]'` (Apple) "
                "or `pip install -e '.[full,gpu-cuda]'` (NVIDIA)"
            ) from exc
        device = gpu_device(torch)
        self._device = device
        validate_gpu_realized_close_policies(config, target_vendor=gpu_vendor(torch))
        from optimization.gpu.metrics import validate_gpu_metric_names

        self.needed_metrics = set(validate_gpu_metric_names(
            needed_metrics, native_replay=factual_hsl, device=device,
        ))
        from config.ew import median_window_days, validate_ew_half_life_days
        half_life = validate_ew_half_life_days(config["backtest"].get("ew_half_life_days"))

        from backtest import build_backtest_payload
        from optimization.gpu.mps_kernel import (
            MpsEmaAnchorMulticoinFusedRunner,
            MpsEmaAnchorMulticoinRunner,
            MpsTrailingMartingaleMulticoinFusedRunner,
            MpsTrailingMartingaleMulticoinRunner,
        )

        self._torch = torch
        self.core_metric_mask = metric_mask(self.needed_metrics | {"backtest_completion_fraction"})
        self.core_ew_half_life_days = half_life
        btc_values = np.ascontiguousarray(np.asarray(btc, dtype=np.float64).reshape(-1))
        self.batch_size = max(1, int(batch_size))
        self.max_dispatch_candidate_bars = int(max_dispatch_candidate_bars)
        self.interrupt_check = interrupt_check or _noop_interrupt_check
        self.profile_enabled = os.environ.get(
            "PASSIVBOT_GPU_PROFILE", ""
        ).strip().lower() in {"1", "true", "yes", "y"}
        self.last_profile: dict = {}

        values = np.asarray(hlcvs)
        if values.ndim != 3:
            raise ValueError(
                "expected multicoin HLCVs with three dimensions, " f"got {values.shape}"
            )
        coin_count = int(values.shape[1])
        if not (1 <= coin_count <= MPS_MULTICOIN_MAX_COINS):
            raise ValueError(
                f"MPS multicoin proxy supports 1..{MPS_MULTICOIN_MAX_COINS} coins; "
                f"got {coin_count}"
            )
        self.strategy_kind = (
            str(get_optional_config_value(config, 'bot.portfolio.strategy_kind', "")).strip().lower()
        )
        if self.strategy_kind not in {"ema_anchor", "trailing_martingale"}:
            raise ValueError(
                "MPS multicoin proxy supports ema_anchor or "
                f"trailing_martingale, got {self.strategy_kind!r}"
            )
        self.native_factual_hsl = bool(factual_hsl)
        self.param_keys = (
            TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS
            if self.strategy_kind == "trailing_martingale"
            else EMA_ANCHOR_MULTICOIN_PARAM_KEYS
        )
        enabled_sides = [
            side for side in ("long", "short") if gpu_side_enabled(config, side)
        ]
        if len(enabled_sides) not in (1, 2):
            raise ValueError("MPS multicoin proxy requires one or two enabled sides")
        self.sides = enabled_sides
        self.temporal_chunking, self.dispatch_batch_size, _dispatch_history = (
            _mps_multicoin_dispatch_plan(
                self.strategy_kind,
                self.batch_size,
                n_bars=len(values),
                n_coins=coin_count,
                n_sides=len(enabled_sides),
                max_candidate_bars=self.max_dispatch_candidate_bars,
                max_throughput=max_throughput,
                device=device,
                factual_hsl=factual_hsl,
            )
        )
        if self.temporal_chunking:
            # A partial batch may use a larger history chunk than the plan at
            # this capacity. Replay-start logs report the actual chunk size.
            logging.info(
                "GPU temporal replay | device=%s candidate_batch_cap=%d "
                "history_bars=%d coins=%d sides=%d max_candidate_bars=%d",
                gpu_device(torch),
                self.dispatch_batch_size,
                len(values),
                coin_count,
                len(enabled_sides),
                self.max_dispatch_candidate_bars,
            )
        else:
            _log_mps_dispatch_cap(
                requested_batch_size=self.batch_size,
                dispatch_batch_size=self.dispatch_batch_size,
                n_bars=len(values),
                n_coins=coin_count,
                n_sides=len(enabled_sides),
                max_candidate_bars=self.max_dispatch_candidate_bars,
            )
        self.shared_account_fused = len(self.sides) == 2
        self.shared_account_proxy_mode = (
            "shared-account-fused-tm-v1"
            if self.strategy_kind == "trailing_martingale"
            else "shared-account-fused-ema-v1"
        )
        payload = build_backtest_payload(
            np.ascontiguousarray(values),
            mss,
            copy.deepcopy(config),
            exchange,
            btc_values,
            timestamps,
            selection=selection,
            metrics_only=True,
            metric_requests=sorted(self.needed_metrics),
        )
        if not (
            len(payload.bot_params_list)
            == len(payload.strategy_params_list)
            == len(payload.exchange_params)
            == coin_count
        ):
            raise ValueError(
                "MPS multicoin payload length disagrees with prepared coin count: "
                f"coins={coin_count}, bots={len(payload.bot_params_list)}, "
                f"strategies={len(payload.strategy_params_list)}, "
                f"markets={len(payload.exchange_params)}"
            )
        backtest_params = payload.backtest_params
        limit_order_fill_buffer_fraction = validate_limit_order_fill_buffer_fraction(
            backtest_params.get("limit_order_fill_buffer_fraction", 0.0)
        )
        from optimization.gpu.hsl import project_bot

        hsl_config = backtest_params.get("equity_hard_stop_loss", {})
        self.hsl_signal_mode = hsl_config["mode"]
        projected = [
            {side: project_bot(payload, c, side, config) for side in ("long", "short")}
            for c in range(coin_count)
        ]

        candle_interval_minutes = _candle_interval_minutes(backtest_params)
        self.dynamic_wel_by_tradability = bool(
            backtest_params.get("dynamic_wel_by_tradability", True)
        )
        from config.forager_hysteresis import validate_forager_score_hysteresis

        self.forager_score_hysteresis = validate_forager_score_hysteresis(
            backtest_params["forager_score_hysteresis"]
        )
        _require_supported_multicoin_valid_tails(
            values,
            backtest_params["first_valid_indices"],
            backtest_params["last_valid_indices"],
            candle_interval_minutes=candle_interval_minutes,
        )

        comparable_bot_keys = (
            "total_wallet_exposure_limit_ratio",
            "forager_volume_ema_span_minutes",
            "forager_log_range_ema_span_minutes",
            "forager_score_weights",
            "n_positions",
            "risk_twel_entry_gate_enabled",
            "risk_twel_enforcer_enabled",
            "risk_twel_enforcer_policy",
            "risk_twel_enforcer_threshold_ratio",
        )
        signal_mode = self.hsl_signal_mode
        hsl_enabled_sides = [
            side
            for side in self.sides
            if any(bool(item[side].get("hsl_enabled")) for item in projected)
        ]
        if hsl_enabled_sides:
            validate_hsl_signal_topology(
                signal_mode,
                coin_count=coin_count,
                enabled_side_count=len(self.sides),
                shared_account_controller=self.shared_account_fused,
            )
            _require_no_internal_invalid_multicoin_hsl_candles(
                values,
                hsl_enabled_coins=[
                    any(
                        bool(item[side].get("hsl_enabled"))
                        for side in hsl_enabled_sides
                    )
                    for item in projected
                ],
                first_valid_indices=backtest_params["first_valid_indices"],
                last_valid_indices=backtest_params["last_valid_indices"],
            )
        self.base_total_wallet_exposure_limit_ratios = {
            side: float(payload.bot_params_list[0][side]["total_wallet_exposure_limit_ratio"])
            for side in ("long", "short")
        }
        self.base_n_positions = {
            side: float(payload.bot_params_list[0][side]["n_positions"])
            for side in ("long", "short")
        }
        self.couple_unstuck_emas = (
            unstuck_ema_spans_coupled(config)
            and _unstuck_spans_match_price_spans(
                payload.bot_params_list, payload.strategy_params_list, self.strategy_kind,
            )
        )
        self.loss_gate_enabled = backtest_params["loss_gate_enabled"]
        base_parameters = prepare_candidate_parameters(config, mss, exchange)
        self.core_hsl_policy_enabled = {
            side: bool(base_parameters[f"_core_hsl_policy_enabled_{side}"])
            for side in self.sides
        }
        self.base_params = {
            side: {key: base_parameters[key if key in GLOBAL_RISK_PARAM_KEYS else f"{side}_{key}"]
                   for key in self.param_keys}
            for side in self.sides
        }
        for side in self.sides:
            first_bot = projected[0][side]
            for coin in range(1, coin_count):
                bot = payload.bot_params_list[coin][side]
                if any(
                    bot.get(key) != first_bot.get(key) for key in comparable_bot_keys
                ):
                    raise ValueError(
                        "MPS multicoin proxy requires identical global "
                        f"{side} forager/risk settings across coins"
                    )

        self.checkpoint_contract = _gpu_proxy_execution_checkpoint_contract(
            strategy_kind=self.strategy_kind,
            exchange=exchange,
            enabled_sides=self.sides,
            hlcvs=values,
            timestamps=timestamps,
            backtest_params=backtest_params,
            exchange_params=payload.exchange_params,
            base_params=self.base_params,
        )

        self.checkpoint_contract.update(checkpoint_runtime(torch))
        warmup_bars, self.automatic_warmup_inputs = _resolve_proxy_warmup_bars(
            backtest_params,
            bot_params_list=payload.bot_params_list,
            strategy_params_list=payload.strategy_params_list,
            strategy_kind=self.strategy_kind,
            base_parameters=base_parameters,
            couple_unstuck_emas=self.couple_unstuck_emas,
        )
        self.checkpoint_contract["resolved_warmup_bars"] = warmup_bars

        coins = list(backtest_params.get("coins") or [])
        if len(coins) != coin_count:
            raise ValueError(
                "MPS multicoin payload coin identity disagrees with prepared data: "
                f"coins={coins}, prepared={coin_count}"
            )
        per_side_coin_overrides = {}
        per_side_override_contracts = {}
        for side in self.sides:
            overrides, contract = build_coin_override_parameters(
                strategy_kind=self.strategy_kind, config=config, mss=mss,
                exchange=exchange, coins=coins, payload=payload, side=side,
            )
            per_side_coin_overrides[side] = overrides
            per_side_override_contracts[side] = contract
        self.core_hsl_policy_pins = {
            side: [patch.get("bot", {}).get(side, {}).get("risk", {}).get("hsl", {}).get("enabled")
                   for patch in per_side_override_contracts[side]["exact_overrides"]]
            for side in self.sides
        }
        if len(self.sides) == 1:
            self.coin_override_contract = per_side_override_contracts[self.sides[0]]
        else:
            self.coin_override_contract = {
                "exchange": exchange,
                "coins": coins,
                "sides": list(self.sides),
                "values_by_side": {
                    side: per_side_override_contracts[side]["values"]
                    for side in self.sides
                },
                "exact_overrides_by_side": {
                    side: per_side_override_contracts[side]["exact_overrides"]
                    for side in self.sides
                },
                "proxy_mode": (
                    self.shared_account_proxy_mode
                    if self.shared_account_fused
                    else "independent-side-hedge-v1"
                ),
            }
            if hsl_enabled_sides:
                self.coin_override_contract["hsl_proxy_mode"] = (
                    self.shared_account_proxy_mode
                    if self.shared_account_fused
                    else "independent-pside-v1"
                )
                self.coin_override_contract["hsl_signal_mode"] = (
                    str(signal_mode).strip().lower()
                )
        self.adverse_rms_warmup_floor = _adverse_rms_floor_active(backtest_params)
        self.adverse_rms_warmup_facts = (
            _adverse_rms_warmup_facts(payload.bot_params_list, per_side_override_contracts)
            if int(backtest_params["global_warmup_bars"]) == 0 or self.adverse_rms_warmup_floor
            else ()
        )
        self.coin_override_contract["forager_score_hysteresis"] = (
            self.forager_score_hysteresis
        )

        markets = [
            ProxyMarket(
                qty_step=float(item["qty_step"]),
                price_step=float(item["price_step"]),
                min_qty=float(item["min_qty"]),
                min_cost=float(item["min_cost"]),
                c_mult=float(item["c_mult"]),
                maker_fee_fraction=float(item["maker_fee_fraction"]),
                taker_fee_fraction=float(item["taker_fee_fraction"]),
            )
            for item in payload.exchange_params
        ]
        interval_ms = candle_interval_minutes * 60_000
        from optimization.gpu.model import native_age_admission_indices
        age_indices = native_age_admission_indices(timestamps, backtest_params, coin_count)
        runs = [
            ProxyRun(
                starting_balance=float(backtest_params["starting_balance"]),
                warmup_bars=warmup_bars,
                trade_start_idx=int(backtest_params["trade_start_indices"][coin]),
                requested_start_ts_ms=int(
                    backtest_params["requested_start_timestamp_ms"]
                ),
                guard_ts_ms=int(
                    max(
                        backtest_params["requested_start_timestamp_ms"],
                        backtest_params["first_timestamp_ms"],
                    )
                ),
                first_ts_ms=int(backtest_params["first_timestamp_ms"]),
                interval_ms=interval_ms,
                equity_floor_fraction=float(
                    backtest_params.get("equity_floor_fraction", 0.05)
                ),
                first_valid_idx=int(backtest_params["first_valid_indices"][coin]),
                last_valid_idx=int(backtest_params["last_valid_indices"][coin]),
                age_eligible_indices=age_indices[coin],
            )
            for coin in range(coin_count)
        ]
        self.run = replace(
            runs[0],
            first_valid_idx=min(run.first_valid_idx for run in runs),
            last_valid_idx=max(run.last_valid_idx for run in runs),
            trade_start_idx=min(run.trade_start_idx for run in runs),
        )
        if factual_hsl:
            from utils import date_to_ts, format_end_date
            self.run = replace(self.run, requested_end_ts_ms=int(
                date_to_ts(format_end_date(config["backtest"]["end_date"]))
            ))
        wallet_exposure_column = (
            EMA_ANCHOR_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN
            if self.strategy_kind == "ema_anchor"
            else len(TRAILING_MARTINGALE_COIN_OVERRIDE_PATHS) + 1
        )
        exposure_eligible_coins = _multicoin_exposure_eligible_coins(
            per_side_coin_overrides,
            self.sides,
            wallet_exposure_column,
        )
        _require_exact_safe_proxy_candles(
            values,
            exposure_eligible_coins=exposure_eligible_coins,
            first_valid_indices=backtest_params["first_valid_indices"],
            last_valid_indices=backtest_params["last_valid_indices"],
            require_positive_high_low=True,
        )
        from optimization.gpu.residency import (
            MpsInputMemoryBudget, MetalSuiteResidency, capture_cuda_input_memory_budget,
            capture_mps_input_memory_budget, check_mps_invariant_memory, current_gpu_residency,
            discard_readonly_file_pages, multicoin_invariant_bytes, prefer_streamed_ticks,
            supports_streamed_ticks,
        )
        residency = current_gpu_residency()
        if device == "mps" and max_throughput:
            if residency is not None and prepared_data_cache is not None:
                if not isinstance(residency, MetalSuiteResidency):
                    raise ValueError("Metal max replay requires a Metal residency owner")
                input_memory_budget = residency.resolve_max_input_memory_budget(torch, input_memory_budget)
            else:
                if input_memory_budget is None:
                    input_memory_budget = capture_mps_input_memory_budget(torch, max_throughput=True)
                if (not isinstance(input_memory_budget, MpsInputMemoryBudget)
                        or not input_memory_budget.max_throughput):
                    raise ValueError("Metal input memory budget does not match the GPU tuning mode")
                check_mps_invariant_memory(
                    torch, multicoin_invariant_bytes(len(values), coin_count, device=device),
                    input_memory_budget=input_memory_budget,
                )
        elif input_memory_budget is None and residency is not None:
            if device == "mps":
                input_memory_budget = capture_mps_input_memory_budget(torch)
            elif max_throughput:
                input_memory_budget = capture_cuda_input_memory_budget(torch, max_throughput=True)
            else:
                input_memory_budget = capture_cuda_input_memory_budget(torch)
        stream_tick_inputs = bool(
            supports_streamed_ticks(self.strategy_kind, device) and self.temporal_chunking
            and residency is not None and prepared_data_cache is not None
            and prefer_streamed_ticks(len(values), coin_count, input_memory_budget,
                                      interval_ms=runs[0].interval_ms, device=device)
        )
        self.data = _prepared_multicoin_data(
            values,
            timestamps,
            runs=runs,
            markets=markets,
            checkpoint_contract=self.checkpoint_contract,
            cache=prepared_data_cache,
            stream_tick_inputs=stream_tick_inputs,
            compact_hourly_ranges=stream_tick_inputs and runs[0].interval_ms == 60_000,
            limit_order_fill_buffer_fraction=limit_order_fill_buffer_fraction,
            market_order_slippage_fraction=backtest_params.get("market_order_slippage_fraction", 0.0),
        )
        if stream_tick_inputs:
            discard_readonly_file_pages(values)
        self._cuda_residency = residency if residency is not None and residency.owns(self.data) else None
        self.metrics_data = {
            "ts0": self.data["ts0"],
            "n": self.data["n"],
            "strategy_kind": self.strategy_kind,
            "ew_half_life_days": config["backtest"].get("ew_half_life_days"),
            "median_window_days": median_window_days(config["backtest"]),
        }
        self.runners = {}
        self.fused_runner = None
        self._runner_specs = {}
        # Small service-owned estimates outlive residency eviction. This mapping
        # contains integers only, never runners, tensors or checkpoint state.
        self._factual_capacity_hints = factual_capacity_hints
        self._automatic_scratch_budget = automatic_scratch_budget or max_throughput
        self._max_throughput = max_throughput
        self._cuda_max_throughput = max_throughput and device == "cuda"
        if selection is None and config["backtest"].get("organillo_csv") is not None:
            from organillo import prepare_selection
            selection = prepare_selection(config, backtest_params["coins"], timestamps)
        from config.activation import validate_side_activation

        common_runner_kwargs = {
            "side_activation": validate_side_activation(backtest_params["side_activation"]),
            "forager_score_hysteresis": self.forager_score_hysteresis,
            "loss_gate_enabled": backtest_params["loss_gate_enabled"],
            "loss_gate_max_drawdown_fraction": backtest_params["loss_gate_max_drawdown_fraction"],
            "collect_coin_fill_counts": False,
            "filter_by_min_effective_cost": validate_minimum_cost_filters(
                backtest_params["filter_by_min_effective_cost"]
            ),
            "market_order_slippage_fraction": float(
                backtest_params.get("market_order_slippage_fraction", 0.0)
            ),
            "market_orders_allowed": bool(
                backtest_params.get("market_orders_allowed", False)
            ),
            "market_order_near_touch_fraction": float(
                backtest_params.get("market_order_near_touch_fraction", 0.001)
            ),
            "dynamic_wel_by_tradability": self.dynamic_wel_by_tradability,
        }
        if selection is not None:
            self.checkpoint_contract["organillo"] = selection.identity
            common_runner_kwargs["selection"] = selection
        common_runner_kwargs["interrupt_check"] = self.interrupt_check
        common_runner_kwargs["factual_hsl"] = factual_hsl
        common_runner_kwargs["exposure_rms_enabled"] = bool(self.needed_metrics & UTILIZATION_METRICS)
        common_runner_kwargs["core_metric_mask"] = self.core_metric_mask
        common_runner_kwargs["core_ew_half_life_days"] = self.core_ew_half_life_days
        common_runner_kwargs.update(
            pnl_lookback_bars=_hsl_lookback_bars(
                backtest_params, hsl_enabled=bool(hsl_enabled_sides)
            )
        )
        if self.shared_account_fused:
            fused_runner_cls = (
                MpsTrailingMartingaleMulticoinFusedRunner
                if self.strategy_kind == "trailing_martingale"
                else MpsEmaAnchorMulticoinFusedRunner
            )
            fused_kwargs = dict(
                long_coin_overrides=per_side_coin_overrides["long"],
                short_coin_overrides=per_side_coin_overrides["short"],
                hsl_panic_market_long=str(
                    (project_bot(payload, 0, "long", config, base=True)).get(
                        "hsl_panic_close_order_type", "limit"
                    )
                )
                .strip()
                .lower()
                == "market",
                hsl_panic_market_short=str(
                    (project_bot(payload, 0, "short", config, base=True)).get(
                        "hsl_panic_close_order_type", "limit"
                    )
                )
                .strip()
                .lower()
                == "market",
                hedge_mode=bool(backtest_params["hedge_mode"]),
                **common_runner_kwargs,
            )
            if self.temporal_chunking:
                fused_kwargs["max_dispatch_candidate_bars"] = self.max_dispatch_candidate_bars
                fused_kwargs["interrupt_check"] = self.interrupt_check
            self._runner_specs["fused"] = (fused_runner_cls, fused_kwargs)
            if self._cuda_residency is None:
                self.fused_runner = self._construct_runner("fused", fused_runner_cls, fused_kwargs)
        else:
            runner_cls = (
                MpsTrailingMartingaleMulticoinRunner
                if self.strategy_kind == "trailing_martingale"
                else MpsEmaAnchorMulticoinRunner
            )
            for side in self.sides:
                runner_kwargs = {
                    "side": side,
                    "hsl_panic_market": str(
                        (project_bot(payload, 0, side, config, base=True)).get(
                            "hsl_panic_close_order_type", "limit"
                        )
                    )
                    .strip()
                    .lower()
                    == "market",
                    **common_runner_kwargs,
                }
                runner_kwargs["coin_overrides"] = per_side_coin_overrides[side]
                if self.temporal_chunking:
                    runner_kwargs["max_dispatch_candidate_bars"] = (
                        self.max_dispatch_candidate_bars
                    )
                    runner_kwargs["interrupt_check"] = self.interrupt_check
                self._runner_specs[side] = (runner_cls, runner_kwargs)
                if self._cuda_residency is None:
                    self.runners[side] = self._construct_runner(side, runner_cls, runner_kwargs)
        if self._cuda_residency is not None:
            self._cuda_residency.register(self)

    def _create_runners(self):
        for side, (runner_cls, kwargs) in self._runner_specs.items():
            runner = self._construct_runner(side, runner_cls, kwargs)
            if side == "fused":
                self.fused_runner = runner
            else:
                self.runners[side] = runner

    def _construct_runner(self, key, runner_cls, kwargs):
        runner = runner_cls(self.run, self.data, **kwargs)
        device = getattr(self, "_device", None) or runner.bars.device.type
        max_throughput = getattr(self, "_max_throughput", False)
        runner.replay_tuning_mode = getattr(self, "_tuning_mode", "max" if max_throughput else "off")
        # Vendor detection is based on the loaded runtime; synthetic service
        # fixtures may provide only memory telemetry rather than a full torch.
        rocm = gpu_vendor() == "amd" if device == "cuda" else False
        packed_cuda = (
            device == "cuda" and runner.replay_tuning_mode != "off"
            and not rocm
            and getattr(self, "strategy_kind", None) in {"trailing_martingale", "ema_anchor"}
            and getattr(runner, "max_dispatch_candidate_bars", None) is not None
        )
        if packed_cuda:
            runner.cuda_global_replay_side_state = True
        if device == "cuda" and (self._automatic_scratch_budget or packed_cuda):
            from optimization.gpu.autotune import cuda_history_budget

            runner.automatic_scratch_budget = True
            if max_throughput:
                # HIP and CUDA both retain max-mode scratch accounting/narrowing.
                runner.cuda_max_scratch_policy = True
                # This is service allocation capacity, including automatic sizing.
                if (rocm and self.batch_size >= 1024
                        and runner.n_coins <= 16 and runner.replay_sides == 1
                        and self.strategy_kind == "trailing_martingale"
                        and runner.max_dispatch_candidate_bars is not None
                        and (getattr(self._torch.cuda.get_device_properties(runner.bars.device),
                                     "gcnArchName", None) or "").split(":")[0] == "gfx1030"):
                    runner.hip_replay_lanes = 4
                # `_pack_params` can expand the input shape. The runner updates
                # this floor with the exact packed columns before allocating.
                runner._max_mode_parameter_cols = len(runner.parameter_keys) * runner.replay_sides
            free, total = map(int, self._torch.cuda.mem_get_info())
            budget = cuda_history_budget(
                runner, free, total,
                owners=1 if self.shared_account_fused else len(self.sides),
                max_throughput=max_throughput,
            )
            runner.hsl_scratch_budget_bytes = (
                budget if self._automatic_scratch_budget else min(budget, runner.hsl_scratch_budget_bytes)
            )
            if max_throughput:
                runner._max_mode_scratch_ceiling_bytes = runner.hsl_scratch_budget_bytes
        elif max_throughput and device == "mps":
            runner.mps_max_scratch_policy = True
            runner._max_mode_parameter_cols = len(runner.parameter_keys) * runner.replay_sides
        return runner

    def _remember_factual_capacities(self):
        # V9 forward risk has no historical capacity to learn.
        return

    def _parameter_matrix(
        self, candidates: list[dict], side: str | None = None
    ) -> np.ndarray:
        if side is None:
            if len(self.sides) != 1:
                raise ValueError("side is required for dual-side multicoin parameters")
            side = self.sides[0]
        if self.hsl_signal_mode == "portfolio":
            candidates = [dict(c) for c in candidates]
            for candidate in candidates:
                for key in (
                    "hsl_drawdown_threshold_fraction",
                    "hsl_drawdown_fraction_ema_span_minutes",
                    "hsl_cooldown_ms_lo", "hsl_cooldown_ms_hi",
                ):
                    if key in candidate:
                        candidate[f"{side}_{key}"] = candidate[key]
        param_keys = getattr(self, "param_keys", EMA_ANCHOR_MULTICOIN_PARAM_KEYS)
        return _candidate_parameter_matrix(
            candidates,
            param_keys,
            {side: self.base_params[side]},
            couple_unstuck_emas=getattr(self, "couple_unstuck_emas", False),
            loss_gate_enabled=getattr(self, "loss_gate_enabled", False),
        )

    def suite_batch_key(self):
        """Identify GPU scenarios differing only in materializable parameters.

        The receiving proxy still splits the combined candidates at its device's
        dispatch cap; grouping scenarios never expands the work envelope.
        """
        if (
            gpu_device(self._torch) not in {"cuda", "mps"}
            or self.strategy_kind != "trailing_martingale"
            or len(self.sides) != 1
        ):
            return None
        runner_cls, kwargs = self._runner_specs[self.sides[0]]
        runner_settings = {}
        for key, value in kwargs.items():
            if key == "selection":
                runner_settings[key] = value.identity
            elif isinstance(value, np.ndarray):
                array = np.ascontiguousarray(value)
                runner_settings[key] = (
                    array.shape,
                    array.dtype.str,
                    hashlib.sha256(memoryview(array).cast("B")).hexdigest(),
                )
            elif key == "interrupt_check":
                runner_settings[key] = id(value)
            else:
                runner_settings[key] = value
        contract = {
            "execution": {
                key: value
                for key, value in self.checkpoint_contract.items()
                if key != "base_params"
            },
            "runner": (runner_cls.__module__, runner_cls.__qualname__),
            "runner_settings": runner_settings,
            "coin_overrides": self.coin_override_contract,
            "needed_metrics": sorted(self.needed_metrics),
            "couple_unstuck_emas": self.couple_unstuck_emas,
            "batch_size": self.batch_size,
            "max_dispatch_candidate_bars": self.max_dispatch_candidate_bars,
        }
        return (
            id(self.data),
            self.run,
            json.dumps(contract, sort_keys=True),
        )

    def materialize_suite_candidates(self, candidates: list[dict]) -> list[dict]:
        """Resolve scenario defaults before executing on a compatible runner."""
        side = self.sides[0]
        matrix = self._parameter_matrix(candidates, side)
        result = []
        for candidate, row in zip(candidates, matrix):
            expanded = dict(candidate)
            expanded.update(
                (key if key in GLOBAL_RISK_PARAM_KEYS else f"{side}_{key}", float(value))
                for key, value in zip(self.param_keys, row)
            )
            # Metric normalization also reads defaults for the disabled side.
            for pside in ("long", "short"):
                expanded.setdefault(
                    f"{pside}_total_wallet_exposure_limit_ratio",
                    self.base_total_wallet_exposure_limit_ratios[pside],
                )
                expanded.setdefault(
                    f"{pside}_n_positions", self.base_n_positions[pside]
                )
            result.append(expanded)
        return result

    def evaluate(self, candidates: list[dict]) -> list[dict]:
        return self._evaluate(candidates, include_status=False)

    def _core_hsl_configured_enablement(self, candidates):
        result = []
        for candidate in candidates:
            enabled = False
            for side in self.sides:
                raw = candidate.get(f"_core_hsl_policy_enabled_{side}",
                                    candidate.get(f"{side}_hsl_enabled",
                                                  self.core_hsl_policy_enabled[side]))
                if self.hsl_signal_mode == "coin":
                    enabled |= any(bool(raw if pin is None else pin)
                                   for pin in self.core_hsl_policy_pins[side])
                else:
                    enabled |= bool(raw)
            result.append(enabled)
        return result

    def evaluate_results(self, candidates: list[dict]):
        """Preserve actual simulator terminal status for authoritative consumers."""
        return self._evaluate(candidates, include_status=True)

    def _refresh_dispatch_memory(self, requested_width, residency):
        try:
            runner = self.fused_runner or self.runners[self.sides[0]]
            runner._refresh_max_mode_scratch_budget(requested_width)
        except CudaReplayMemoryPressure:
            if residency is None or not residency.can_stream_on_pressure(self):
                raise
        else:
            return
        # Keep no old runner references or traceback across the release.
        del runner
        residency.stream_on_pressure(self)
        self.last_evaluation_split = True

    def _evaluate(self, candidates: list[dict], *, include_status: bool):
        _require_candidate_warmup_inputs(candidates, getattr(self, "automatic_warmup_inputs", {}))
        _reject_adverse_rms_sentinel_flip(
            candidates, getattr(self, "adverse_rms_warmup_facts", ()),
            floor_to_sentinel=getattr(self, "adverse_rms_warmup_floor", False),
        )
        results = []
        self.last_evaluation_split = False
        residency = getattr(self, "_cuda_residency", None)
        if residency is not None:
            if not candidates:
                self.last_profile = {}
                return results
            residency.activate(self)
        max_throughput = getattr(self, "_max_throughput", False)
        dispatch_batch_size = getattr(self, "dispatch_batch_size", self.batch_size)
        cuda_max = getattr(self, "_cuda_max_throughput", max_throughput)
        if cuda_max and candidates:
            self._refresh_dispatch_memory(min(dispatch_batch_size, len(candidates)), residency)
        fused_runner = getattr(self, "fused_runner", None)
        profile_runners = (
            (fused_runner,)
            if fused_runner is not None
            else tuple(self.runners[side] for side in self.sides)
        )
        profile_started = time.perf_counter() if self.profile_enabled else 0.0
        profile = (
            _new_gpu_proxy_profile(
                self,
                candidates,
                profile_runners,
                coin_count=max(
                    (int(getattr(runner, "n_coins", 1)) for runner in profile_runners),
                    default=1,
                ),
                side_count=len(self.sides),
            )
            if self.profile_enabled
            else None
        )
        del fused_runner, profile_runners
        self.last_profile = {}
        width = history_dispatch_ceiling(self, dispatch_batch_size)
        interrupt_check = getattr(self, "interrupt_check", lambda: None)
        progress = _new_gpu_dispatch_progress(
            len(candidates),
            dispatch_batch_size,
            adaptive=max_throughput,
        )
        metric_names = sorted(self.needed_metrics)
        start = 0
        narrowing_attempts = 0
        while start < len(candidates):
            chunk = candidates[start:start + width]
            chunk_profile_started = (
                time.perf_counter() if profile is not None else 0.0
            )
            interrupt_check()
            stage_started = (
                time.perf_counter() if self.profile_enabled else 0.0
            )
            parameter_matrices = {
                side: self._parameter_matrix(chunk, side) for side in self.sides
            }
            if profile is not None:
                profile["timings_seconds"]["candidate_materialization"] += (
                    time.perf_counter() - stage_started
                )
            runner = getattr(self, "fused_runner", None)
            if runner is not None:
                parameters = np.concatenate((parameter_matrices["long"], parameter_matrices["short"]), axis=1)
            else:
                if len(self.sides) != 1:
                    raise RuntimeError("Core GPU metrics require shared-account fused replay for both sides")
                runner = self.runners[self.sides[0]]
                parameters = parameter_matrices[self.sides[0]]
            pressure = False
            try:
                raw_output = runner.run(
                    parameters, profile=self.profile_enabled, decode_outputs=self.profile_enabled,
                )
            except ReplayScratchLimit as error:
                if (not max_throughput or narrowing_attempts >= (1 if cuda_max else 2)
                        or not 1 <= error.limit < len(chunk)):
                    raise
                width = error.limit
                if narrowing_attempts:
                    # A second drop indicates moving unified-memory headroom.
                    # Leave margin on the final attempt.
                    width = min(width, len(chunk) // 2)
                logging.info(
                    "GPU max replay width reduced before allocation | attempted=%d admitted=%d",
                    len(chunk), width,
                )
                narrowing_attempts += 1
                continue
            except CudaReplayMemoryPressure:
                if not max_throughput or residency is None or not residency.can_stream_on_pressure(self):
                    raise
                pressure = True
            if pressure:
                # No candidate in this slice reached the device. Earlier
                # slices were already reduced and keep their result offsets.
                del runner
                residency.stream_on_pressure(self)
                self.last_evaluation_split = True
                width = history_dispatch_ceiling(self, dispatch_batch_size)
                narrowing_attempts = 0
                continue
            if profile is not None:
                _add_gpu_runner_profile(profile, runner, side_count=len(self.sides))
            interrupt_check()
            stage_started = time.perf_counter() if profile is not None else 0.0
            try:
                packet = raw_output["core_observations"]
            except KeyError as error:
                raise RuntimeError("GPU replay omitted requested versioned core observations") from error
            rows = finalize_observations(
                packet, metric_names, origin_timestamp_ms=int(self.metrics_data["ts0"]),
                observation_interval_ms=int(self.run.interval_ms),
                intended_end_timestamp_ms=int(self.metrics_data["ts0"]) + (int(self.metrics_data["n"]) - 1) * int(self.run.interval_ms),
                ew_half_life_days=self.core_ew_half_life_days,
                median_window_days=self.metrics_data["median_window_days"],
                hsl_effective_policy_enabled=self._core_hsl_configured_enablement(chunk),
            )
            if profile is not None:
                _add_gpu_terminal_profile(
                    profile, raw_output, rows,
                    interval_ms=int(self.run.interval_ms),
                    origin_timestamp_ms=int(self.metrics_data["ts0"]),
                    effective_start_step=int(runner.requested_start_idx),
                    effective_end_step=int(self.metrics_data["n"]) - 1,
                )
                profile["timings_seconds"]["metric_reduction"] += time.perf_counter() - stage_started
                stage_started = time.perf_counter()
            if include_status:
                from optimization.gpu.executor import ReplayResult
                for row in rows:
                    row = dict(row)
                    flag = row.pop("liquidated")
                    metadata = {key: row.pop(key) for key in ("metric_status", "metric_metadata") if key in row}
                    results.append(ReplayResult(row, flag, metadata))
            else:
                results.extend(rows)
            if max_throughput:
                del raw_output, packet
            start += len(chunk)
            self.last_evaluation_split = start < len(candidates) or self.last_evaluation_split
            narrowing_attempts = 0
            if profile is not None:
                profile["timings_seconds"]["result_materialization"] += (
                    time.perf_counter() - stage_started
                )
                profile["dispatch_chunk_wall_seconds"].append(
                    time.perf_counter() - chunk_profile_started
                )
            _update_gpu_dispatch_progress(
                progress,
                completed_candidates=start,
                strategy=str(getattr(self, "strategy_kind", "unknown")),
            )
        if profile is not None:
            if max_throughput:
                profile["dispatch_chunk_count"] = len(profile["dispatch_chunk_wall_seconds"])
            self.last_profile = _finish_gpu_proxy_profile(profile, profile_started)
        return results


# Compatibility alias retained for callers and tests from the EMA-only slices.


def mps_requested_metric_features(needed_metrics, *, strategy_kind):
    return requested_metric_features(needed_metrics)
