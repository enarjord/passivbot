from __future__ import annotations

from config.policy import validate_minimum_cost_filters
from config.activation import validate_side_activation
from config.forager_hysteresis import validate_forager_score_hysteresis
from functools import lru_cache
from contextlib import contextmanager
from pathlib import Path
import re
import time
import logging

import numpy as np
import torch

from passivbot_rust import RMS_WARMUP_SPAN_MULTIPLIER

from optimization.gpu.ema_bootstrap import (
    BOOTSTRAP_COUNT_COLS, effective_end_steps, pack_bootstrap_counts, validate_hourly_bootstrap_inputs,
)

from optimization.gpu.specialization import unstuck_ema_required, unstuck_required
from optimization.gpu.parameters import validate_global_risk_params
from optimization.gpu.decimal import (
    _TM_DECIMAL_KEYS,
    _TM_DECIMAL_WORDS,
    _preserve_ea_branch_signs,
    _preserve_tm_branch_signs,
    _pack_tm_parameter_matrix,
    _tm_decimal_metadata,
    _tm_modifier_masks,
)
from optimization.gpu.replay_progress import TemporalReplayProgress
from optimization.gpu.autotune import (
    DESKTOP_INITIAL_REPLAY_BARS, DESKTOP_REPLAY_TARGET_SECONDS, MAX_REPLAY_TARGET_SECONDS,
    CudaReplayScratchLimit, ReplayDurationController, ReplayScratchLimit, initial_replay_chunk_bars,
    record_compilation, record_replay_chunk,
)
from optimization.gpu.runtime import (
    gpu_close_sizing_vendor,
    gpu_vendor,
    gpu_device,
    compile_shader,
    synchronize,
    wait_for_cuda_stream,
)

from optimization.gpu.model import (
    MARKET_EXECUTION_TICKS_ABI,
    validate_market_order_slippage_fraction,
    ADAPTIVE_PARAM_KEYS,
    EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_START_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_START_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_COLS,
    EMA_ANCHOR_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_COOLDOWN_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_HSL_START_COLUMN,
    EMA_ANCHOR_COIN_OVERRIDE_STRATEGY_KEYS,
    EMA_ANCHOR_MULTICOIN_PARAM_KEYS,
    MPS_MULTICOIN_MAX_COINS,
    MPS_TM_MULTICOIN_CHUNK_BARS,
    MPS_TM_MULTICOIN_CHUNK_CANDIDATE_STEPS,
    CUDA_FACTUAL_HSL_REPLAY_CHUNK_BARS,
    CUDA_MAX_PACKED_REPLAY_THREADS,
    cuda_packed_replay_min_blocks,
    MAX_INITIAL_REPLAY_BARS,
    CUDA_MAX_INITIAL_BATCH_CANDIDATES,
    ROCM_MAX_INITIAL_BATCH_CANDIDATES,
    ROCM_MAX_INITIAL_CHUNK_BARS,
    ROCM_TM_MULTICOIN_CHUNK_CANDIDATE_STEPS,
    ProxyMarket,
    ProxyRun,
    TRAILING_MARTINGALE_COIN_OVERRIDE_COOLDOWN_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_COLS,
    TRAILING_MARTINGALE_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_HSL_START_COLUMN,
    TRAILING_MARTINGALE_COIN_OVERRIDE_PATHS,
    TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS,
)

MPS_MULTICOIN_DAILY_COLS = 9
MPS_MULTICOIN_SCALAR_COLS = 62
MPS_MULTICOIN_FUSED_SCALAR_COLS = 67
_MULTICOIN_CAPACITY_BUCKETS = (1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64)
_HSL_DISABLED_DEFINE = "#define PASSIVBOT_HSL_DISABLED 1\n"
_FIXED_WEL_DENOMINATOR_DEFINE = "#define PASSIVBOT_DYNAMIC_WEL_BY_TRADABILITY 0\n"
_TM_LOSS_GATE_DISABLED_DEFINE = "#define PASSIVBOT_TM_LOSS_GATE_DISABLED 1\n"


def _hsl_layout(capacity: int, fact_capacity: int = 0, *, factual_only: bool = False) -> tuple[int, int]:
    blocks = (capacity + 63) // 64
    tree_size = 1 << (blocks - 1).bit_length()
    if type(fact_capacity) is not int or fact_capacity < 0:
        raise ValueError("Invalid GPU HSL factual capacity")
    if factual_only:
        nodes = 2 + fact_capacity + (fact_capacity + 1) // 2 if fact_capacity else 0
        return tree_size, nodes
    storage_nodes = 2 * tree_size + (capacity + 3) // 4
    if fact_capacity:
        storage_nodes += 2 + fact_capacity + (fact_capacity + 1) // 2
    return tree_size, storage_nodes


def _hsl_native_cache_bytes(capacity: int, pair_capacity: int, fact_capacity: int) -> int:
    """Exact one-owner scratch layout, independently of the number of controllers."""
    if any(type(value) is not int or value < 0 for value in (capacity, pair_capacity, fact_capacity)):
        raise ValueError("Invalid native HSL cache dimensions")
    if not capacity or not pair_capacity or not fact_capacity:
        return 0
    if capacity % 64:
        raise ValueError("Native HSL cache capacity must contain complete blocks")
    align = lambda size: (size + 15) // 16 * 16
    return sum(align(size) for size in (
        96, pair_capacity * 128, capacity * 16, capacity * 8, capacity * 4,
        capacity * 28, (capacity // 64) * 32, fact_capacity * 16,
    ))


def _with_hsl(source: str, capacity: int, fact_capacity: int = 0) -> str:
    if fact_capacity and not capacity:
        raise ValueError("GPU HSL facts require an HSL window")
    if not capacity:
        return source
    if not 1 <= capacity <= 90 * 1440 + 2:
        raise ValueError("Invalid GPU HSL window capacity")
    tree_size, _ = _hsl_layout(capacity, fact_capacity)
    return (
        "#define PASSIVBOT_HSL_FACTS_ENABLED 0\n"
        f"#define PASSIVBOT_HSL 1\n"
        f"#define PASSIVBOT_HSL_CAPACITY {capacity}\n"
        f"#define PASSIVBOT_HSL_TREE_SIZE {tree_size}\n" + source
    )








def _with_hsl_disabled(source: str, disabled: bool) -> str:
    """Compile away per-coin HSL state for a proven disabled dispatch."""

    if not disabled:
        return source
    if "#if PASSIVBOT_HSL_DISABLED" not in source:
        raise RuntimeError("MPS source is missing the disabled-HSL feature guard")
    return _HSL_DISABLED_DEFINE + source




def _with_hsl_layout(source: str, *, disabled: bool, coin_scopes: bool) -> str:
    if disabled:
        return _with_hsl_disabled(source, True)
    if not coin_scopes:
        return "#define PASSIVBOT_HSL_COIN_SCOPES 0\n" + source
    return source


def _with_dynamic_wel_by_tradability(source: str, enabled: bool) -> str:
    if enabled:
        return source
    if "#ifndef PASSIVBOT_DYNAMIC_WEL_BY_TRADABILITY" not in source:
        raise RuntimeError(
            "MPS multicoin source is missing the dynamic-WEL feature guard"
        )
    return _FIXED_WEL_DENOMINATOR_DEFINE + source








def _with_tm_loss_gate_disabled(source: str, disabled: bool) -> str:
    if not disabled:
        return source
    if "#ifndef PASSIVBOT_TM_LOSS_GATE_DISABLED" not in source:
        raise RuntimeError("GPU source is missing the TM loss-gate specialization contract")
    return _TM_LOSS_GATE_DISABLED_DEFINE + source


def _encode_loss_gate_policy(enabled: bool, cap: float | None) -> float:
    from config.gpu import gpu_loss_gate_transport_cap

    return gpu_loss_gate_transport_cap(enabled, cap)


def _validate_unstuck_ema_spans(
    values: np.ndarray, *, allow_unset: bool = False
) -> None:
    if allow_unset:
        values = values[~np.isnan(values)]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        packed = values.astype(np.float32)
    if np.any(~np.isfinite(packed)) or np.any(packed <= 0.0):
        raise ValueError(
            "MPS unstuck EMA spans must remain positive and finite in float32 candle periods"
        )


def _scale_directional_minute_parameters(
    params: np.ndarray,
    keys: tuple[str, ...],
    *,
    sides: int,
    interval_minutes: float,
    ranking_coin_counts: tuple[int, ...] | None = None,
    cooldown_coin_overrides: tuple[np.ndarray, ...] | None = None,
    dynamic_wel_by_tradability: bool = True,
    side_activation: tuple[bool, ...] | None = None,
) -> np.ndarray:
    """Convert minute-denominated directional inputs to candle periods.

    Exact Rust divides strategy EMA spans by the configured candle interval
    before calculating their alphas. It separately compounds HSL's one-minute
    EMA decay over the elapsed minutes, so HSL spans are converted to the
    equivalent per-candle alpha. Entry and HSL cooldowns remain expressed in
    elapsed minutes and are converted to candle counts. Hour-candle
    log-range spans remain unchanged.
    """

    interval_minutes = float(interval_minutes)
    if not np.isfinite(interval_minutes) or interval_minutes < 1.0:
        raise ValueError("MPS candle interval must be finite and at least one minute")
    scaled = np.array(params, dtype=np.float64, copy=True)
    minute_keys = {
        "unstuck_ema_span_0_minutes",
        "unstuck_ema_span_1_minutes",
        "entry_cooldown_minutes",
    }
    minute_keys.update(
        ("entry_ema_span_0_minutes", "entry_ema_span_1_minutes")
        if "entry_ema_span_0_minutes" in keys
        else ("ema_span_0_minutes", "ema_span_1_minutes")
    )
    minute_keys.update(ADAPTIVE_PARAM_KEYS[:4])
    if "offset_log_range_ema_span_minutes" in keys:
        minute_keys.add("offset_log_range_ema_span_minutes")
    if "log_range_ema_span_minutes" in keys:
        minute_keys.add("log_range_ema_span_minutes")
    if "forager_volume_ema_span_minutes" in keys:
        minute_keys.add("forager_volume_ema_span_minutes")
    if "forager_log_range_ema_span_minutes" in keys:
        minute_keys.add("forager_log_range_ema_span_minutes")
    side_width = len(keys)
    if side_activation is not None and (len(side_activation) != sides
            or any(type(flag) is not bool for flag in side_activation)):
        raise TypeError("GPU scaling requires one activation boolean per side")
    for side_index in range(sides):
        offset = side_index * side_width
        span_col = offset + keys.index("rms_directionality_ema_span_minutes")
        adverse = scaled[:, offset + keys.index("entry_cooldown_adverse_weight")]
        score = scaled[:, offset + keys.index("forager_score_weights_rms_directionality")]
        ceiling = scaled[:, offset + keys.index("entry_cooldown_max_duration_minutes")]
        floor = scaled[:, offset + keys.index("entry_cooldown_min_duration_minutes")]
        base = scaled[:, offset + keys.index("entry_cooldown_minutes")]
        exposure = scaled[:, offset + keys.index("entry_cooldown_exposure_weight")]
        policy = np.column_stack((floor, ceiling, exposure, adverse))
        with np.errstate(over="ignore"):
            finite_policy = np.isfinite(policy.astype(np.float32)).all()
        if (
            not finite_policy
            or np.any(floor < 0)
            or np.any(exposure < 0)
            or np.any(adverse < 0)
            or np.any((ceiling < 0) & (ceiling != -1))
            or np.any((ceiling >= 0) & (ceiling < floor))
            or np.any(((exposure > 0) | (adverse > 0)) & (ceiling < 0))
        ):
            raise ValueError(
                "GPU adaptive cooldown requires finite nonnegative weights/floor and a valid bounded ceiling"
            )
        constant = (ceiling >= 0.0) & (np.maximum(base, floor) >= ceiling)
        ranking = np.zeros(len(scaled), dtype=bool)
        if "n_positions" in keys:
            ranking = score > 0.0
            if ranking_coin_counts is not None:
                count = ranking_coin_counts[side_index]
                slots = np.rint(scaled[:, offset + keys.index("n_positions")])
                ranking &= (count > 1) & (dynamic_wel_by_tradability | (count > slots))
                # Match Rust's dormant scoring policy. Aggregated candles must
                # never update a one-minute indicator that cannot be consumed.
                scaled[~ranking, offset + keys.index("forager_score_weights_rms_directionality")] = 0.0
        adverse_demand = (adverse > 0.0) & ~constant
        if cooldown_coin_overrides is not None:
            # Override rows are unscaled base/floor/ceiling/adverse/WEL pins.
            # Resolve against each candidate before deciding whether RMS is used.
            adverse_demand = np.zeros(len(scaled), dtype=bool)
            overrides = cooldown_coin_overrides[side_index]
            # Avoid per-coin work when all adverse weights are disabled.
            if np.any(adverse > 0.0) or np.any(overrides[:, 3] > 0.0):
                for pins in overrides:
                    effective_adverse = pins[3] if np.isfinite(pins[3]) else adverse
                    if pins[4] == 0.0 or not np.any(effective_adverse > 0.0):
                        continue
                    effective_base = pins[0] if np.isfinite(pins[0]) else base
                    effective_floor = pins[1] if np.isfinite(pins[1]) else floor
                    effective_ceiling = pins[2] if np.isfinite(pins[2]) else ceiling
                    effective_constant = (effective_ceiling >= 0.0) & (
                        np.maximum(effective_base, effective_floor) >= effective_ceiling
                    )
                    adverse_demand |= (effective_adverse > 0.0) & ~effective_constant
        rms = adverse_demand | ranking
        if side_activation is not None:
            rms &= side_activation[side_index]
        rms &= scaled[:, offset + keys.index("total_wallet_exposure_limit_ratio")] > 0.0
        if np.any(rms) and interval_minutes != 1.0:
            raise ValueError("GPU RMS directionality requires one-minute candles")
        spans = scaled[:, span_col]
        if np.any(rms & (~np.isfinite(spans) | (spans < 1.0) | (spans > 100000.0))):
            raise ValueError(
                "GPU RMS directionality spans must be finite and between 1 and 100000"
            )
        scaled[:, offset + keys.index("rms_directionality_window")] = np.ceil(
            RMS_WARMUP_SPAN_MULTIPLIER * spans
        )
        for key in minute_keys:
            column = offset + keys.index(key)
            if key == "entry_cooldown_max_duration_minutes":
                finite_ceiling = scaled[:, column] >= 0.0
                scaled[finite_ceiling, column] /= interval_minutes
            else:
                scaled[:, column] /= interval_minutes
        for key in ("unstuck_ema_span_0_minutes", "unstuck_ema_span_1_minutes"):
            _validate_unstuck_ema_spans(scaled[:, offset + keys.index(key)])
        if interval_minutes != 1.0:
            hsl_span_column = offset + keys.index("hsl_drawdown_fraction_ema_span_minutes")
            hsl_spans = scaled[:, hsl_span_column]
            if np.any(~np.isfinite(hsl_spans)) or np.any(hsl_spans < 1.0):
                raise ValueError(
                    "MPS HSL EMA span must be finite and at least one minute"
                )
            alpha_1m = 2.0 / (hsl_spans + 1.0)
            decay_1m = 1.0 - alpha_1m
            alpha_per_candle = np.ones_like(decay_1m)
            positive_decay = decay_1m > 0.0
            alpha_per_candle[positive_decay] = -np.expm1(
                interval_minutes * np.log(decay_1m[positive_decay])
            )
            scaled[:, hsl_span_column] = 2.0 / alpha_per_candle - 1.0
    return scaled




def _scale_multicoin_coin_overrides(
    coin_overrides: np.ndarray,
    interval_minutes: float,
    *,
    expected_cols: int,
    label: str,
    minute_columns: set[int],
    hsl_start_column: int,
) -> np.ndarray:
    """Convert finite exact-last minute overrides to candle periods."""

    scaled = np.array(coin_overrides, dtype=np.float64, copy=True)
    if scaled.ndim != 2 or scaled.shape[1] != expected_cols:
        raise ValueError(
            f"expected multicoin {label} override matrix with "
            f"{expected_cols} columns, got {scaled.shape}"
        )
    interval_minutes = float(interval_minutes)
    if not np.isfinite(interval_minutes) or interval_minutes < 1.0:
        raise ValueError(
            "MPS candle interval must be finite and at least one minute"
        )
    adaptive_start = expected_cols - 4
    # RMS demand depends on the effective candidate plus these pins. Validate it
    # when packing the candidate batch, not from incomplete overrides alone.
    for column in minute_columns | {
        adaptive_start,
        adaptive_start + 1,
        adaptive_start + 2,
        adaptive_start + 3,
    }:
        finite = np.isfinite(scaled[:, column])
        if column == adaptive_start + 1:
            finite &= scaled[:, column] >= 0.0
        scaled[finite, column] /= interval_minutes
    if interval_minutes != 1.0:
        hsl_span_column = hsl_start_column + 2
        finite = np.isfinite(scaled[:, hsl_span_column])
        hsl_spans = scaled[finite, hsl_span_column]
        if np.any(hsl_spans < 1.0):
            raise ValueError("MPS HSL EMA span override must be at least one minute")
        alpha_1m = 2.0 / (hsl_spans + 1.0)
        decay_1m = 1.0 - alpha_1m
        alpha_per_candle = np.ones_like(decay_1m)
        positive_decay = decay_1m > 0.0
        alpha_per_candle[positive_decay] = -np.expm1(
            interval_minutes * np.log(decay_1m[positive_decay])
        )
        scaled[finite, hsl_span_column] = 2.0 / alpha_per_candle - 1.0
    _validate_unstuck_ema_spans(scaled[:, -6:-4], allow_unset=True)
    return np.ascontiguousarray(scaled, dtype=np.float32)


def _scale_ema_multicoin_coin_overrides(
    coin_overrides: np.ndarray, interval_minutes: float
) -> np.ndarray:
    """Convert finite exact-last EMA coin overrides to candle periods."""

    scaled = _scale_multicoin_coin_overrides(
        coin_overrides,
        interval_minutes,
        expected_cols=EMA_ANCHOR_COIN_OVERRIDE_COLS,
        label="EMA",
        minute_columns={
            EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN,
            EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN + 1,
            EMA_ANCHOR_COIN_OVERRIDE_STRATEGY_KEYS.index("ema_span_0_minutes"),
            EMA_ANCHOR_COIN_OVERRIDE_STRATEGY_KEYS.index("ema_span_1_minutes"),
            EMA_ANCHOR_COIN_OVERRIDE_STRATEGY_KEYS.index(
                "offset_log_range_ema_span_minutes"
            ),
            EMA_ANCHOR_COIN_OVERRIDE_COOLDOWN_COLUMN,
        },
        hsl_start_column=EMA_ANCHOR_COIN_OVERRIDE_HSL_START_COLUMN,
    )
    _preserve_ea_branch_signs(
        scaled, np.asarray(coin_overrides, dtype=np.float64), EMA_ANCHOR_COIN_OVERRIDE_STRATEGY_KEYS
    )
    return scaled


def _scale_tm_multicoin_coin_overrides(
    coin_overrides: np.ndarray, interval_minutes: float
) -> np.ndarray:
    """Convert finite exact-last TM coin overrides to candle periods."""

    override_keys = tuple(key for key, _path in TRAILING_MARTINGALE_COIN_OVERRIDE_PATHS)
    return _scale_multicoin_coin_overrides(
        coin_overrides,
        interval_minutes,
        expected_cols=TRAILING_MARTINGALE_COIN_OVERRIDE_COLS,
        label="Trailing Martingale",
        minute_columns={
            TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN,
            TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN + 1,
            override_keys.index("entry_ema_span_0_minutes"),
            override_keys.index("entry_ema_span_1_minutes"),
            override_keys.index("log_range_ema_span_minutes"),
            TRAILING_MARTINGALE_COIN_OVERRIDE_COOLDOWN_COLUMN,
        },
        hsl_start_column=TRAILING_MARTINGALE_COIN_OVERRIDE_HSL_START_COLUMN,
    )










def _lookup_replay_kernel(library, name, *, profile):
    """Metal creates its compute pipeline lazily during kernel lookup."""
    started = time.perf_counter() if profile else 0.0
    kernel = getattr(library, name)
    finished = time.perf_counter() if profile else 0.0
    return kernel, finished - started, finished


def _cached_library_with_miss(loader, *args):
    misses_before = loader.cache_info().misses
    library = loader(*args)
    cold = loader.cache_info().misses > misses_before
    record_compilation(cold)
    return library, cold


















def _with_unstuck(source: str, enabled: bool) -> str:
    if enabled:
        return source
    if "#if PASSIVBOT_UNSTUCK_ENABLED" not in source:
        raise RuntimeError("GPU source is missing the unstuck ablation contract")
    return "#define PASSIVBOT_UNSTUCK_ENABLED 0\n" + source


def _with_unstuck_ema(source: str, enabled: bool) -> str:
    if enabled:
        return source
    if "#if PASSIVBOT_UNSTUCK_EMA_ENABLED" not in source:
        raise RuntimeError("GPU source is missing the unstuck EMA ablation contract")
    return "#define PASSIVBOT_UNSTUCK_EMA_ENABLED 0\n" + source


def _with_multicoin_side(source, side):
    if side is None:
        return source
    if side not in {"long", "short"}:
        raise ValueError("multicoin compile side must be long, short or None")
    if "#ifdef PASSIVBOT_MULTICOIN_SHORT_SIDE" not in source:
        raise RuntimeError("GPU source is missing the multicoin side contract")
    return f"#define PASSIVBOT_MULTICOIN_SHORT_SIDE {int(side == 'short')}\n" + source


_METAL_WINDOWED_TICKS = (
    ("fill_ticks", 2),
    ("touch_ticks", 2),
    ("touch_nearest_ticks", 1),
    ("touch_min_qty_bits", 1),
    ("touch_min_qty_relation", 1),
)


def _with_metal_tick_windows(source, *, strategy="trailing_martingale"):
    """Bind bounded tick buffers without changing absolute replay indices.

    Bars and clamped market-execution ticks remain resident. Assert the native
    declaration surface so source drift fails before replay.
    """
    if strategy == "ema_anchor":
        declarations = dict(fill_ticks=6, touch_ticks=11)
    else:
        declarations = dict(fill_ticks=9, touch_ticks=7, touch_nearest_ticks=7,
                            touch_min_qty_bits=7, touch_min_qty_relation=7)
    for name, expected in declarations.items():
        pattern = rf"\bconstant int\* {name}\b"
        if len(re.findall(pattern, source)) != expected:
            raise RuntimeError(f"Metal tick-window declaration contract changed: {name}")
        source = re.sub(pattern, f"PassivbotTickWindow {name}", source)
    for suffix in ("", "_fused", "_long"):
        kernel_name = f"passivbot_{strategy}_multicoin{suffix}"
        pattern = rf"(kernel void {kernel_name}\()(.*?)(\) \{{)"
        matches = list(re.finditer(pattern, source, flags=re.DOTALL))
        if len(matches) != 1:
            raise RuntimeError("Metal tick-window kernel wrapper contract changed")
        match = matches[0]
        signature = match.group(2)
        bindings = []
        for name, width in _METAL_WINDOWED_TICKS:
            if name not in declarations:
                continue
            declaration = f"PassivbotTickWindow {name}"
            if signature.count(declaration) != 1:
                raise RuntimeError("Metal tick-window kernel argument contract changed")
            signature = signature.replace(declaration, f"constant int* window_{name}")
            bindings.append(
                f"    const PassivbotTickWindow {name} = {{window_{name}, "
                f"replay_range[2] * sizes[2] * {width}}};"
            )
        replacement = match.group(1) + signature + match.group(3) + "\n" + "\n".join(bindings)
        source = source[:match.start()] + replacement + source[match.end():]
    view = """
struct PassivbotTickWindow {
    constant int* values;
    int first_element;
    inline int operator[](int absolute_index) const {
        return values[absolute_index - first_element];
    }
};
"""
    return view + source


def _with_compact_metal_hourly_ranges(source, *, strategy="trailing_martingale"):
    """Decode exact sparse 1m hour observations at their original absolute indices."""
    pattern = r"\bconstant float\* hour_log_ranges\b"
    if len(re.findall(pattern, source)) != 8:
        raise RuntimeError("Metal compact-hourly declaration contract changed")
    source = re.sub(pattern, "PassivbotHourlyRangeView hour_log_ranges", source)
    for suffix in ("", "_fused", "_long"):
        kernel_name = f"passivbot_{strategy}_multicoin{suffix}"
        wrapper = rf"(kernel void {kernel_name}\()(.*?)(\) \{{)"
        matches = list(re.finditer(wrapper, source, flags=re.DOTALL))
        if len(matches) != 1:
            raise RuntimeError("Metal compact-hourly kernel wrapper contract changed")
        match = matches[0]
        signature = match.group(2)
        declaration = "PassivbotHourlyRangeView hour_log_ranges"
        if signature.count(declaration) != 1:
            raise RuntimeError("Metal compact-hourly kernel argument contract changed")
        signature = signature.replace(declaration, "constant float* compact_hour_log_ranges")
        replacement = (match.group(1) + signature + match.group(3)
                       + "\n    const PassivbotHourlyRangeView hour_log_ranges = "
                       + "{compact_hour_log_ranges, sizes[2], sizes[7]};")
        source = source[:match.start()] + replacement + source[match.end():]
    view = """
struct PassivbotHourlyRangeView {
    constant float* values;
    int coin_count;
    int start_minute_of_hour;
    inline float operator[](int absolute_index) const {
        const int k = absolute_index / coin_count;
        if (k <= 0 || (start_minute_of_hour + k) % 60 != 0) return -1.0f;
        const int hour = (start_minute_of_hour + k) / 60 - 1;
        return values[hour * coin_count + absolute_index % coin_count];
    }
};
"""
    return view + source


def _metal_tick_window_paths(data, *, device, supported, temporal):
    paths = {name: data[name] for name, _ in _METAL_WINDOWED_TICKS
             if isinstance(data[name], Path)}
    if not data.get("stream_tick_inputs", False):
        if paths:
            raise ValueError("GPU tick paths require the streamed-input contract")
        return {}
    if device not in {"mps", "cuda"} or not supported or not temporal:
        raise ValueError("Streamed GPU ticks require a supported temporal Metal/CUDA replay")
    if len(paths) != len(_METAL_WINDOWED_TICKS):
        raise ValueError("Streamed GPU ticks require every tick input to be disk-backed")
    for name, width in _METAL_WINDOWED_TICKS:
        array = np.load(paths[name], mmap_mode="r", allow_pickle=False)
        try:
            shape = (int(data["n"]), int(data["n_coins"])) + ((2,) if width == 2 else ())
            dtype = np.int8 if device == "cuda" and name == "touch_min_qty_relation" else np.int32
            if array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous:
                raise ValueError(f"Invalid streamed GPU tick array: {name}")
        finally:
            array._mmap.close()
    return paths


def _metal_tick_window_bounds(begin, stop, available):
    if not 1 <= begin <= stop <= available - 1 or (begin == stop and begin != 1):
        raise ValueError("Invalid temporal GPU input window")
    return max(0, begin - 1), min(available, stop + 1)


@contextmanager
def _metal_tick_window_arguments(kernel_args, paths, *, begin, stop, available, device="mps"):
    """Keep mapped upload sources and device windows alive through the caller's sync."""
    if not paths:
        yield kernel_args, 0
        return
    if device == "cuda":
        with _cuda_tick_window_arguments(
            kernel_args, paths, begin=begin, stop=stop, available=available,
        ) as result:
            yield result
        return
    if device != "mps":
        raise ValueError("Unsupported streamed GPU input device")
    from optimization.gpu.residency import (
        _MpsUploadSource, _close_mps_upload_sources, _discard_completed_upload_pages,
        _mps_upload_quarantine_snapshot, _quarantine_mps_upload_sources,
        _release_mps_upload_sources_after_sync, _synchronize_mps_uploads,
    )
    import mmap
    start, end = _metal_tick_window_bounds(begin, stop, available)
    pending = _mps_upload_quarantine_snapshot()
    sources = []
    arguments = list(kernel_args)
    failed = quarantined = False
    try:
        for slot, (name, _width) in enumerate(_METAL_WINDOWED_TICKS, start=2):
            if name not in paths:
                continue
            # Copy-on-write mappings are writable to NumPy/PyTorch but never
            # modified here. Retain them until the owning queue completes.
            array = np.load(paths[name], mmap_mode="c", allow_pickle=False)
            source = _MpsUploadSource(array)
            sources.append(source)
            source.destination = torch.as_tensor(array[start:end], device="mps").contiguous()
            arguments[slot] = source.destination
        yield tuple(arguments), start
    except BaseException:
        # An interrupted upload/dispatch can still own queued copies. Drain the
        # same device queue before closing their host mappings, preserving the
        # original failure if device synchronization also fails.
        failed = True
        try:
            _synchronize_mps_uploads(torch)
        except BaseException:
            _quarantine_mps_upload_sources(sources)
            quarantined = True
            logging.exception("Metal input-window cleanup synchronization failed")
        raise
    finally:
        if not quarantined:
            try:
                if not failed:
                    # The caller's existing successful replay synchronization
                    # completed these immutable uploads. Advise only consumed
                    # pages of this window, including already-consumed overlap.
                    _release_mps_upload_sources_after_sync(pending)
                    for source in sources:
                        array = source.mapped
                        row_bytes = int(np.prod(array.shape[1:])) * array.dtype.itemsize
                        offset = int(array.offset) % mmap.ALLOCATIONGRANULARITY
                        first_page = (offset + start * row_bytes) // mmap.PAGESIZE * mmap.PAGESIZE
                        _discard_completed_upload_pages(array, end * row_bytes, first_page)
            except BaseException:
                failed = True
                raise
            finally:
                _close_mps_upload_sources(sources, preserve_error=failed)


@contextmanager
def _cuda_tick_window_arguments(kernel_args, paths, *, begin, stop, available):
    """Own a bounded CUDA input window until the existing replay wait completes."""
    from optimization.gpu.residency import (
        _MpsUploadSource, _close_mps_upload_sources, _discard_completed_upload_pages,
        _cuda_upload_quarantine_snapshot, _quarantine_cuda_upload_sources,
        _release_cuda_upload_sources_after_sync, _synchronize_cuda_uploads,
    )
    import mmap

    start, end = _metal_tick_window_bounds(begin, stop, available)
    pending = _cuda_upload_quarantine_snapshot()
    sources = []
    arguments = list(kernel_args)
    failed = quarantined = False
    try:
        for slot, (name, _width) in enumerate(_METAL_WINDOWED_TICKS, start=2):
            if name not in paths:
                continue
            # Default blocking copies preserve integer bytes; mappings stay owned
            # through replay so interruption cannot release an in-flight source.
            array = np.load(paths[name], mmap_mode="c", allow_pickle=False)
            source = _MpsUploadSource(array)
            sources.append(source)
            source.destination = torch.as_tensor(array[start:end], device="cuda").contiguous()
            arguments[slot] = source.destination
        yield tuple(arguments), start
    except BaseException:
        failed = True
        try:
            _synchronize_cuda_uploads(torch)
        except BaseException:
            _quarantine_cuda_upload_sources(sources)
            quarantined = True
            logging.exception("CUDA input-window cleanup synchronization failed")
        raise
    finally:
        if not quarantined:
            try:
                if not failed:
                    _release_cuda_upload_sources_after_sync(pending)
                    for source in sources:
                        array = source.mapped
                        row_bytes = int(np.prod(array.shape[1:])) * array.dtype.itemsize
                        offset = int(array.offset) % mmap.ALLOCATIONGRANULARITY
                        first_page = (offset + start * row_bytes) // mmap.PAGESIZE * mmap.PAGESIZE
                        _discard_completed_upload_pages(array, end * row_bytes, first_page)
            except BaseException:
                failed = True
                raise
            finally:
                _close_mps_upload_sources(sources, preserve_error=failed)


@lru_cache(maxsize=32)
def _ema_anchor_multicoin_shader_library(
    dynamic_wel_by_tradability: bool = True,
    hsl_disabled: bool = False,
    cuda_coin_capacity: int | None = None,
    hsl_capacity: int = 0,
    hsl_lookback: int = 0,
    mps_coin_capacity: int | None = None,
    unstuck_ema_enabled: bool = True,
    hsl_fact_capacity: int = 0,
    hsl_factual_only: bool = False,
    unstuck_enabled: bool = True,
    side: str | None = None,
    temporal_chunking: bool = False,
    hsl_native_cache_capacity: int = 0,
    exposure_rms_enabled: bool = False,
    organillo_enabled: bool = False,
    core_metric_mask: int = 0,
    core_ew_half_life_days: float = 180.0,
    metal_tick_windows: bool = False,
    compact_hourly_ranges: bool = False,
    cuda_global_replay_side_state: bool = False,
    hip_replay_lanes: int = 1,
    coin_overrides_absent: bool = False,
    hsl_coin_scopes: bool = True,
):
    device = gpu_device(torch)
    if metal_tick_windows and (device not in {"mps", "cuda"} or not temporal_chunking):
        raise ValueError("Tick-window shaders require temporal GPU replay")
    if compact_hourly_ranges and not metal_tick_windows:
        raise ValueError("Compact hourly shaders require streamed tick windows")
    if cuda_global_replay_side_state and (
        device != "cuda" or not temporal_chunking or not hsl_factual_only
        or hsl_fact_capacity or hsl_native_cache_capacity
    ):
        raise ValueError("Global side state requires temporal CUDA forward-risk replay")
    import passivbot_rust

    source = passivbot_rust.mps_ema_anchor_multicoin_source_py()
    source = (
        f"#define PASSIVBOT_COIN_OVERRIDES_ABSENT {int(coin_overrides_absent)}\n"
        f"#define PASSIVBOT_HSL_NATIVE_CACHE_ENABLED {int(bool(hsl_native_cache_capacity))}\n"
        f"#define PASSIVBOT_HSL_NATIVE_CACHE_CAPACITY {hsl_native_cache_capacity}\n"
        f"#define PASSIVBOT_EXPOSURE_RMS_ENABLED {int(exposure_rms_enabled)}\n"
        "#define PASSIVBOT_HSL_FACTUAL_ONLY 1\n" + source
    )
    source = _with_unstuck_ema(source, unstuck_ema_enabled)
    source = _with_unstuck(source, unstuck_enabled)
    source = _with_multicoin_side(source, side)
    if temporal_chunking:
        if "#if PASSIVBOT_EMA_MULTICOIN_CHUNKED" not in source:
            raise RuntimeError("GPU source is missing the EMA replay-state contract")
        source = "#define PASSIVBOT_EMA_MULTICOIN_CHUNKED 1\n" + source
    if hip_replay_lanes != 1:
        if hip_replay_lanes != 4:
            raise ValueError("HIP replay supports one or four candidates per block")
        source = f"#define PASSIVBOT_HIP_REPLAY_LANES {hip_replay_lanes}\n" + source
    if cuda_global_replay_side_state:
        source = _with_cuda_global_replay_side_state(source)
    source = _with_hsl_layout(source, disabled=hsl_disabled, coin_scopes=hsl_coin_scopes)
    if organillo_enabled:
        source = "#define PASSIVBOT_ORGANILLO 1\n" + source
    source = _with_dynamic_wel_by_tradability(source, dynamic_wel_by_tradability)
    if hsl_capacity:
        source = f"#define PASSIVBOT_HSL_LOOKBACK {hsl_lookback}\n" + _with_hsl(
            source, hsl_capacity, hsl_fact_capacity
        )
    if metal_tick_windows:
        source = _with_metal_tick_windows(source, strategy="ema_anchor")
    if compact_hourly_ranges:
        source = _with_compact_metal_hourly_ranges(source, strategy="ema_anchor")
    from optimization.gpu.core_metrics import with_core_metrics
    source = with_core_metrics(source, core_metric_mask, core_ew_half_life_days)
    if mps_coin_capacity is not None:
        return compile_shader(
            source,
            cuda_coin_capacity=cuda_coin_capacity,
            mps_coin_capacity=mps_coin_capacity,
        )
    return compile_shader(source, cuda_coin_capacity=cuda_coin_capacity)


def _with_cuda_global_replay_side_state(source):
    from optimization.gpu.cuda_kernel import CUDA_GLOBAL_REPLAY_SIDE_STATE

    if f"#if {CUDA_GLOBAL_REPLAY_SIDE_STATE}\n" not in source:
        raise RuntimeError("GPU source is missing the global replay side-state contract")
    return f"#define {CUDA_GLOBAL_REPLAY_SIDE_STATE} 1\n" + source


@lru_cache(maxsize=32)
def _trailing_martingale_multicoin_shader_library(
    dynamic_wel_by_tradability: bool = True,
    temporal_chunking: bool = False,
    cuda_coin_capacity: int | None = None,
    hsl_capacity: int = 0,
    hsl_lookback: int = 0,
    mps_coin_capacity: int | None = None,
    loss_gate_disabled: bool = False,
    unstuck_ema_enabled: bool = True,
    hsl_fact_capacity: int = 0,
    hsl_factual_only: bool = False,
    unstuck_enabled: bool = True,
    side: str | None = None,
    hsl_native_cache_capacity: int = 0,
    exposure_rms_enabled: bool = False,
    coin_overrides_absent: bool = False,
    hsl_native_coin_cache: bool = False,
    organillo_enabled: bool = False,
    metal_tick_windows: bool = False,
    compact_hourly_ranges: bool = False,
    core_metric_mask: int = 0,
    core_ew_half_life_days: float = 180.0,
    cuda_global_replay_side_state: bool = False,
    hip_replay_lanes: int = 1,
    hsl_disabled: bool = False,
    hsl_coin_scopes: bool = True,
    precise_twel: bool = False,
):
    device = gpu_device(torch)
    if metal_tick_windows and (device not in {"mps", "cuda"} or not temporal_chunking):
        raise ValueError("Tick-window shaders require temporal GPU replay")
    if compact_hourly_ranges and not metal_tick_windows:
        raise ValueError("Compact hourly shaders require streamed tick windows")
    if cuda_global_replay_side_state and (
        device != "cuda" or not temporal_chunking or not hsl_factual_only
        or hsl_fact_capacity or hsl_native_cache_capacity or hsl_native_coin_cache
    ):
        raise ValueError("Global side state requires temporal CUDA forward-risk replay")
    import passivbot_rust

    source = _with_tm_loss_gate_disabled(
        passivbot_rust.mps_trailing_martingale_multicoin_source_py(), loss_gate_disabled
    )
    source = (
        f"#define PASSIVBOT_TM_PRECISE_TWEL {int(precise_twel)}\n"
        f"#define PASSIVBOT_COIN_OVERRIDES_ABSENT {int(coin_overrides_absent)}\n"
        f"#define PASSIVBOT_HSL_NATIVE_COIN_CACHE_ENABLED {int(hsl_native_coin_cache)}\n"
        f"#define PASSIVBOT_HSL_NATIVE_CACHE_ENABLED {int(bool(hsl_native_cache_capacity))}\n"
        f"#define PASSIVBOT_HSL_NATIVE_CACHE_CAPACITY {hsl_native_cache_capacity}\n"
        f"#define PASSIVBOT_EXPOSURE_RMS_ENABLED {int(exposure_rms_enabled)}\n"
        "#define PASSIVBOT_HSL_FACTUAL_ONLY 1\n" + source
    )
    source = _with_unstuck_ema(source, unstuck_ema_enabled)
    source = _with_unstuck(source, unstuck_enabled)
    source = _with_multicoin_side(source, side)
    source = _with_hsl_layout(source, disabled=hsl_disabled, coin_scopes=hsl_coin_scopes)
    if organillo_enabled:
        source = "#define PASSIVBOT_ORGANILLO 1\n" + source
    source = _with_dynamic_wel_by_tradability(source, dynamic_wel_by_tradability)
    if temporal_chunking:
        if "#if PASSIVBOT_TM_MULTICOIN_CHUNKED" not in source:
            raise RuntimeError(
                "MPS source is missing the multicoin replay-state contract"
            )
        source = "#define PASSIVBOT_TM_MULTICOIN_CHUNKED 1\n" + source
    if hip_replay_lanes != 1:
        if hip_replay_lanes != 4:
            raise ValueError("HIP replay supports one or four candidates per block")
        source = f"#define PASSIVBOT_HIP_REPLAY_LANES {hip_replay_lanes}\n" + source
    if cuda_global_replay_side_state:
        source = _with_cuda_global_replay_side_state(source)
    if hsl_capacity:
        source = f"#define PASSIVBOT_HSL_LOOKBACK {hsl_lookback}\n" + _with_hsl(
            source, hsl_capacity, hsl_fact_capacity
        )
    if metal_tick_windows:
        source = _with_metal_tick_windows(source)
    if compact_hourly_ranges:
        source = _with_compact_metal_hourly_ranges(source)
    from optimization.gpu.core_metrics import with_core_metrics
    source = with_core_metrics(source, core_metric_mask, core_ew_half_life_days)
    if mps_coin_capacity is not None:
        return compile_shader(
            source,
            cuda_coin_capacity=cuda_coin_capacity,
            mps_coin_capacity=mps_coin_capacity,
        )
    return compile_shader(source, cuda_coin_capacity=cuda_coin_capacity)
















class HslFactHistoryOverflow(RuntimeError):
    """A rejected GPU attempt may be repeated with larger worker-owned storage."""


@lru_cache(maxsize=32)
def _metal_replay_pipeline_limits(kernel):
    maximum = int(kernel.max_threads_per_threadgroup)
    width = int(kernel.thread_execution_width)
    if maximum < 1 or width < 1:
        raise RuntimeError("Metal replay has invalid dispatch limits")
    return maximum, width


def _metal_replay_group_options(kernel, batch_size, *, profile_capabilities=None, temporal=False):
    if gpu_device(torch) != "mps":
        return {}
    maximum, width = _metal_replay_pipeline_limits(kernel)
    if profile_capabilities is not None:
        profile_capabilities.update(
            max_threads_per_threadgroup=maximum, thread_execution_width=width,
        )
    if batch_size < 1:
        raise RuntimeError("Metal replay has invalid dispatch limits")
    # Two execution widths gave the best overall warm temporal replay time
    # on M3 at 1,024 candidates across EMA Anchor and Trailing Martingale.
    waves = 2 if temporal else 1
    aligned_maximum = maximum // width * width or maximum
    return {"group_size": (min(batch_size, aligned_maximum, waves * width), 1, 1)}


def _replay_launch_profile(kernel, name, threads, group_size, *, capabilities=None):
    """Describe the requested launch and compiled limits, never occupancy."""
    if isinstance(group_size, int):
        group_size = (group_size, 1, 1)
    capabilities = dict(capabilities or {})
    for attribute in (
        "max_threads_per_threadgroup", "thread_execution_width",
        "static_thread_group_memory_length",
    ):
        if attribute not in capabilities:
            value = getattr(kernel, attribute, None)
            capabilities[attribute] = int(value) if value is not None else None
    return {
        "kernel": name,
        "threads": list(threads),
        "group_size": list(group_size) if group_size is not None else None,
        "threadgroup_count": (
            [(count + group - 1) // group for count, group in zip(threads, group_size)]
            if group_size is not None else None
        ),
        "pipeline_capabilities": capabilities,
        "dispatch_count": 1,
    }


def _require_available_held_valuation(scalars):
    _validate_replay_status(scalars[:, 9].detach().cpu())


def _validate_replay_status(status):
    # Scalar 9 normally holds -1 (not liquidated) or a liquidation day >= 0.
    # Metal writes -2 and returns immediately if a held coin has no price.
    # The checks below are ordered across the entire candidate batch.
    status = status.numpy()
    if bool((status == -9.0).any()):
        raise RuntimeError("GPU forager received a non-finite RMS score after warmup")
    if bool((status == -8.0).any()):
        raise ValueError("GPU v9 realized-loss memory or allowance received invalid risk inputs")
    if bool((status == -3.0).any()):
        raise RuntimeError("GPU fill-PnL history overflow")
    if bool((status == -5.0).any()):
        raise RuntimeError("GPU close-admission invariant failed")
    if bool((status == -7.0).any()):
        raise RuntimeError("GPU HSL malformed factual history")
    invalid_hsl = status == -4.0
    if bool(invalid_hsl.any()):
        indices = np.flatnonzero(invalid_hsl)
        rows = indices[:8].tolist()
        suffix = f" (+{indices.size - 8} more)" if indices.size > 8 else ""
        raise ValueError(
            f"GPU proxy unavailable HSL controller inputs; candidate rows {rows}{suffix}"
        )
    invalid = status == -2.0
    if bool(invalid.any()):
        indices = np.flatnonzero(invalid)
        rows = indices[:8].tolist()
        suffix = f" (+{indices.size - 8} more)" if indices.size > 8 else ""
        raise ValueError(
            "GPU proxy unavailable held-position valuation: candle outside its declared "
            "valid range or missing finite positive H/L/C; "
            f"candidate rows {rows}{suffix}"
        )

    # Capacity is recoverable only when every other candidate is valid. Never
    # retry a mixed batch containing an unavailable input or malformed fact.
    if bool((status == -6.0).any()):
        raise HslFactHistoryOverflow("GPU HSL factual history overflow")


def _decode_outputs(
    daily, scalars, *, native_factual_hsl=True,
    interval_ms=60_000, status_validated=False,
) -> dict:
    """Decode raw replay facts; versioned quantities live in core_observations."""
    if native_factual_hsl is not True:
        raise ValueError("Retired GPU timestamp layout; current replay requires integer candle indices")
    scalar_width = scalars.shape[1] if scalars.ndim == 2 else -1
    if scalar_width not in {MPS_MULTICOIN_SCALAR_COLS, MPS_MULTICOIN_FUSED_SCALAR_COLS}:
        raise ValueError(f"Unsupported current GPU scalar layout: {tuple(scalars.shape)}")
    if not status_validated:
        _require_available_held_valuation(scalars)

    def timestamp_column(index):
        values = scalars[:, index]
        return torch.where(values >= 0.0, values, torch.full_like(values, float("nan")))

    output = {
        "first_fill_ts": timestamp_column(3),
        "last_fill_ts": timestamp_column(4),
        "liq_step": scalars[:, 9].to(torch.int64),
        "balance": scalars[:, 10],
        "psize": scalars[:, 11],
        "pprice": scalars[:, 12],
        "alive": scalars[:, 13] > 0.0,
        "open_positions": scalars[:, 14],
        "short_psize": scalars[:, 15],
        "short_pprice": scalars[:, 16],
        "fill_count": scalars[:, 24],
        "fill_count_entry": scalars[:, 25],
        "fill_count_long": scalars[:, 26],
        "hsl_long_enabled": scalars[:, 32] > 0.0,
        "hsl_short_enabled": scalars[:, 33] > 0.0,
        "hsl_triggers_long": scalars[:, 34],
        "hsl_triggers_short": scalars[:, 35],
        "hsl_restarts_long": scalars[:, 36],
        "hsl_restarts_short": scalars[:, 37],
        "hsl_tier_samples_total": scalars[:, 38],
        "hsl_tier_samples_red": scalars[:, 39],
        "hsl_panic_close_loss_sum": scalars[:, 49],
    }
    for name, column in (("first_eq", 7), ("last_eq", 8)):
        output[f"{name}_step"] = scalars[:, column].to(torch.int64)
    return output


def _decode_multicoin_fused_outputs(
    daily, scalars, *, native_factual_hsl=True,
    interval_ms=60_000, status_validated=False,
) -> dict:
    width = scalars.shape[1] if scalars.ndim == 2 else -1
    if width != MPS_MULTICOIN_FUSED_SCALAR_COLS:
        raise ValueError(f"Unsupported current fused GPU scalar layout: {tuple(scalars.shape)}")
    output = _decode_outputs(daily, scalars,
        native_factual_hsl=native_factual_hsl,
        interval_ms=interval_ms, status_validated=status_validated)
    return output


def _validate_hsl_params(runner, params, keys, *, effective_enabled=None):
    width = params.shape[1] // 2
    for side, active in enumerate((runner.long_enabled, runner.short_enabled)):
        if not active:
            continue
        cols = {
            key: params[:, side * width + keys.index(key)]
            for key in (
                "hsl_enabled",
                "hsl_drawdown_threshold_fraction",
                "hsl_drawdown_fraction_ema_span_minutes",
                "hsl_cooldown_ms_lo",
                "hsl_memory_ema_span_minutes",
                "hsl_signal_mode",
                "hsl_cooldown_ms_hi",
            )
        }
        enabled = cols["hsl_enabled"] > 0.5
        if not np.isfinite(cols["hsl_enabled"]).all():
            raise ValueError("GPU HSL enablement must be finite")
        # HSL clocks belong to the selected scope, independently of realized memory.
        for key in ("hsl_memory_ema_span_minutes", "hsl_drawdown_fraction_ema_span_minutes"):
            spans = cols[key].astype(np.float32)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                alpha = np.float32(2) / (spans + np.float32(1))
                beta = np.float32(1) - alpha
            if np.any(~np.isfinite(spans) | (spans < 1) | ~np.isfinite(alpha)
                      | (alpha <= 0) | (beta < 0) | (beta >= 1)):
                raise ValueError(f"GPU {key} cannot encode the shared f32 decay")
        if not np.any(enabled):
            continue
        needs_history = (enabled if effective_enabled is None
                         else enabled & effective_enabled[:, side])
        if np.any(needs_history) and runner.interval_minutes != 1:
            raise ValueError("Enabled v9 GPU HSL requires 1m candles")
        if any(not np.isfinite(v[enabled]).all() for v in cols.values()):
            raise ValueError("GPU HSL parameters must be finite")

        def selected(key):
            return cols[key][enabled]

        if (
            np.any(selected("hsl_drawdown_threshold_fraction") <= 0)
            or np.any(selected("hsl_drawdown_threshold_fraction") > 1)
            or np.any(selected("hsl_drawdown_fraction_ema_span_minutes") < 1)
            or np.any(selected("hsl_memory_ema_span_minutes") < 1)
            or not np.isin(selected("hsl_signal_mode"), [0, 1, 2]).all()
            or any(np.any(selected(key) < 0) or np.any(selected(key) >= 2**24)
                   or np.any(selected(key) != np.floor(selected(key)))
                   for key in ("hsl_cooldown_ms_lo", "hsl_cooldown_ms_hi"))
        ):
            raise ValueError("Invalid GPU HSL policy")
    # Both directional views must identify the same topology. Unified has
    # one explicitly packed policy; never choose between conflicting views.
    mode = keys.index("hsl_signal_mode")
    if np.any(params[:, mode] != params[:, width + mode]):
        raise ValueError("GPU HSL views disagree on signal mode")
    unified = params[:, mode] == 0
    for key in (
        "hsl_enabled",
        "hsl_drawdown_threshold_fraction",
        "hsl_drawdown_fraction_ema_span_minutes",
        "hsl_cooldown_ms_lo",
        "hsl_cooldown_ms_hi",
        "hsl_memory_ema_span_minutes",
    ):
        i = keys.index(key)
        if np.any(params[unified, i] != params[unified, width + i]):
            raise ValueError("Unified GPU HSL requires one shared policy")




def _validate_market_execution_data(data, market_order_slippage_fraction):
    """Reject stale preparation before any runner allocation or dispatch."""
    slippage = validate_market_order_slippage_fraction(market_order_slippage_fraction)
    required = {"market_execution_ticks", "market_execution_ticks_abi", "market_order_slippage_fraction"}
    if not required <= data.keys():
        raise ValueError("Prepared GPU data lacks native market execution ticks")
    if (data["market_execution_ticks_abi"] != MARKET_EXECUTION_TICKS_ABI
            or data["market_order_slippage_fraction"] != slippage):
        raise ValueError("Prepared GPU market execution ABI/slippage disagrees with runner")
    ticks = data["market_execution_ticks"]
    if (not isinstance(ticks, torch.Tensor)
            or tuple(ticks.shape) != (int(data["n"]), int(data["n_coins"]), 2)
            or ticks.dtype != torch.int32
            or ticks.device != data["bars"].device
            or not ticks.is_contiguous()):
        raise ValueError("Prepared GPU market execution ticks have invalid shape/dtype/device/layout")
    return ticks


def _pack_replay_control(sizes, end_steps):
    """Snapshot this attempt's sizes and stops in one O(batch) readonly input."""
    prefix_words = 8
    if (sizes.dtype != torch.int32 or end_steps.dtype != torch.int32
            or sizes.ndim != 1 or sizes.numel() != prefix_words
            or end_steps.ndim != 1 or sizes.device != end_steps.device):
        raise ValueError("Invalid GPU replay control sizes/end_steps layout")
    # Always repack: identical batch sizes can have different candidate stops,
    # including another factual attempt or a following partial replay.
    return torch.cat((sizes, end_steps)).contiguous()


def reject_warmup_without_evaluated_interval(warmup_bars, *, n_bars, requested_start_idx) -> None:
    """Match Rust's evaluated-interval gate before int32 shader arguments are packed.

    `usize::MAX` overflows Rust's warmup clock and stays a `ValueError`. A warmup
    that leaves no positive interval is `NoEvaluatedIntervalError`. A warmup that
    still has an interval but does not fit int32 fails closed instead of wrapping.
    """
    import passivbot_rust as pbr

    warmup = int(warmup_bars)
    if isinstance(warmup_bars, bool) or warmup < 0:
        raise ValueError(
            f"GPU replay warmup_bars must be an integer >= 0 before shader packing; got {warmup_bars!r}"
        )
    usize_max = (1 << 64) - 1
    if warmup > usize_max:
        warmup = usize_max
    effective = max(warmup, 1)
    if effective >= usize_max:
        raise ValueError("core metric warmup clock overflow")
    requested = int(requested_start_idx)
    first_index = max(effective + 1, requested)
    bars = int(n_bars)
    if bars <= 0:
        raise ValueError("empty replay has no evaluated interval")
    if first_index >= bars - 1:
        raise pbr.NoEvaluatedIntervalError(
            "replay has no positive evaluated interval after declared warmup"
        )
    int32_max = int(np.iinfo(np.int32).max)
    if effective > int32_max or requested > int32_max:
        raise ValueError(
            "GPU replay warmup exceeds int32 shader arguments; "
            f"warmup_bars={effective} requested_start_idx={requested}"
        )


class _MulticoinReplayRunner:
    """Worker-owned multicoin allocation, retry and dispatch lifecycle."""

    scalar_cols = MPS_MULTICOIN_SCALAR_COLS
    replay_sides = 1
    organillo_enabled = False
    organillo_buffers = ()
    side_specialization = True
    cuda_whole_group_size = None
    cuda_global_replay_side_state = False
    hip_replay_lanes = 1
    cuda_global_replay_block_size = None
    cuda_dense_replay_block_size = None
    temporal_chunk_bar_limit = MPS_TM_MULTICOIN_CHUNK_BARS
    decimal_coin_overrides = False
    specialize_metal_coin_capacity = False
    supports_metal_tick_windows = False
    supports_cuda_tick_windows = False
    windowed_tick_fields = _METAL_WINDOWED_TICKS
    replay_tuning_mode = "off"
    cuda_max_scratch_policy = False
    mps_max_scratch_policy = False
    _validate_hsl_params = _validate_hsl_params

    hsl_disabled_specialization = True
    hsl_coin_scope_specialization = True

    def _has_only_aggregate_hsl_scopes(self, matrix):
        width = len(self.parameter_keys)
        mode = self.parameter_keys.index("hsl_signal_mode")
        return np.isin(matrix[:, mode::width], [0, 1]).all()

    def _use_hsl_coin_scopes(self, matrix):
        return (
            not self.hsl_coin_scope_specialization
            or bool(getattr(self, "hsl_fact_capacity", 0))
            or not self._has_only_aggregate_hsl_scopes(matrix)
        )

    def _use_disabled_hsl_specialization(self, matrix):
        # Keep coin topology even for disabled controllers. Coin overrides can
        # enable a scope and its forced-delist reporting remains coin-scoped.
        width = len(self.parameter_keys)
        enabled = self.parameter_keys.index("hsl_enabled")
        return bool(
            self.hsl_disabled_specialization
            and not self.coin_hsl_may_enable
            and not getattr(self, "hsl_fact_capacity", 0)
            and np.all(matrix[:, enabled::width] <= 0.5)
            and self._has_only_aggregate_hsl_scopes(matrix)
        )

    def _compiled_side(self):
        if (
            self.replay_sides == 1
            and self.side_specialization
            and self.bars.device.type in {"mps", "cuda"}
        ):
            return self.side
        return None

    def __init__(
        self,
        run: ProxyRun,
        data: dict,
        *,
        side: str,
        coin_overrides: np.ndarray | None = None,
        forager_score_hysteresis: dict[str, float],
        loss_gate_enabled: bool,
        loss_gate_max_drawdown_fraction: float | None,
        collect_coin_fill_counts: bool = False,
        filter_by_min_effective_cost: dict[str, bool],
        side_activation: dict[str, bool],
        market_order_slippage_fraction: float = 0.0,
        market_orders_allowed: bool = False,
        market_order_near_touch_fraction: float = 0.001,
        hsl_panic_market: bool = False,
        dynamic_wel_by_tradability: bool = True,
        pnl_lookback_bars: int = 0,
        max_dispatch_candidate_bars: int | None = None,
        factual_hsl: bool = True,
        exposure_rms_enabled: bool = False,
        core_metric_mask: int = 0,
        core_ew_half_life_days: float = 180.0,
        interrupt_check=None,
        selection=None,
    ):
        encoded_loss_gate_max_drawdown_fraction = _encode_loss_gate_policy(
            loss_gate_enabled, loss_gate_max_drawdown_fraction
        )
        self.loss_gate_enabled = loss_gate_enabled
        self.market_execution_ticks = _validate_market_execution_data(data, market_order_slippage_fraction)
        if max_dispatch_candidate_bars is not None and max_dispatch_candidate_bars <= 0:
            raise ValueError("max_dispatch_candidate_bars must be positive")
        self.max_dispatch_candidate_bars = max_dispatch_candidate_bars
        self._replay_state_bytes = None
        self._replay_state_sizes = {}
        self._replay_states = {}
        self._last_temporal_dispatch = None
        if side not in {"long", "short"}:
            raise ValueError(
                f"MPS multicoin runner side must be long or short, got {side!r}"
            )
        self.side = side
        self.side_activation = validate_side_activation(side_activation)
        if factual_hsl is not True:
            raise ValueError("Retired GPU replay layout; current shared-account replay requires factual_hsl=True")
        self.native_factual_hsl = True
        self.core_metric_mask = core_metric_mask
        self.core_ew_half_life_days = core_ew_half_life_days
        self._core_buffers = {}
        from optimization.gpu.core_metrics import packet_columns
        self.core_packet_cols = packet_columns(core_metric_mask, int(data["n"])) if core_metric_mask else 0
        if self.native_factual_hsl and int(data["n"]) > 2**24:
            raise ValueError("Native GPU replay exceeds exact candle-index capacity")
        self.exposure_rms_enabled = bool(exposure_rms_enabled)
        if self.exposure_rms_enabled and not self.native_factual_hsl:
            raise ValueError("Exposure RMS GPU metrics require native CUDA replay")
        self.interrupt_check = interrupt_check or (lambda: None)
        self.collect_coin_fill_counts = bool(collect_coin_fill_counts)
        self.dynamic_wel_by_tradability = bool(dynamic_wel_by_tradability)
        fused = self.replay_sides == 2
        self.long_enabled = fused or side == "long"
        self.short_enabled = fused or side == "short"
        self.scalar_cols = (
            MPS_MULTICOIN_FUSED_SCALAR_COLS if fused else MPS_MULTICOIN_SCALAR_COLS
        )
        self.run_config = run
        interval_minutes = float(run.interval_ms) / 60_000.0
        if (
            not np.isfinite(interval_minutes)
            or interval_minutes < 1.0
            or not interval_minutes.is_integer()
        ):
            raise ValueError(
                "MPS multicoin runner requires a positive whole-minute candle interval"
            )
        self.interval_minutes = int(interval_minutes)
        self.n = int(data["n"])
        self.n_coins = int(data["n_coins"])
        # Versioned core observations need no daily report history.
        self.n_days = 1  # Reserved private launch-ABI word; no daily report history.
        if self.core_metric_mask and self.interval_minutes != 1:
            raise ValueError("Core GPU metrics currently require 1m replay")
        self.pnl_lookback_bars = int(pnl_lookback_bars)
        self.hsl_capacity = 0
        self._hsl_scratch_buffers = {}
        self.hsl_scratch_budget_bytes = 512 * 1024 * 1024
        self.hsl_replay_sides = self.replay_sides
        self.hsl_scopes = self.hsl_replay_sides * (self.n_coins + 1)
        # Conservative resident seed; completed overflow learns upward. Keep
        # that estimate across dispatches where the effective HSL policy is off.
        self.hsl_fact_capacity_learned = 0
        self.hsl_fact_capacity = 0
        self.hsl_factual_replay = False
        if pnl_lookback_bars != 0 and (
            self.interval_minutes != 1
        ):
            raise ValueError("v9 GPU HSL requires 1m candles")
        self.hsl_capacity = 2

        self.daily_cols = MPS_MULTICOIN_DAILY_COLS
        self.bars = data["bars"]
        self.cuda_coin_capacity = None
        self.mps_coin_capacity = None
        device_type = self.bars.device.type
        if device_type in {"mps", "cuda"}:
            if not 1 <= self.n_coins <= MPS_MULTICOIN_MAX_COINS:
                backend = "Metal" if device_type == "mps" else "CUDA"
                raise ValueError(f"{backend} coin count exceeds the multicoin shader limit")
            capacity = next(bucket for bucket in _MULTICOIN_CAPACITY_BUCKETS if bucket >= self.n_coins)
            if device_type == "cuda":
                self.cuda_coin_capacity = capacity
            elif self.specialize_metal_coin_capacity or self.native_factual_hsl:
                self.mps_coin_capacity = capacity
        self.fill_ticks = data["fill_ticks"]
        self.touch_ticks = data["touch_ticks"]
        self.touch_nearest_ticks = data["touch_nearest_ticks"]
        self.touch_min_qty_bits = data["touch_min_qty_bits"]
        self.touch_min_qty_relation = data["touch_min_qty_relation"]
        self._streamed_tick_paths = _metal_tick_window_paths(
            data, device=self.bars.device.type,
            supported=(self.supports_cuda_tick_windows if self.bars.device.type == "cuda"
                       else self.supports_metal_tick_windows),
            temporal=self._temporal_replay_enabled(),
        )
        self._streamed_tick_paths = {
            name: self._streamed_tick_paths[name]
            for name, _ in self.windowed_tick_fields if name in self._streamed_tick_paths
        }
        self.hour_log_ranges = data["hour_log_ranges"]
        self.compact_hourly_ranges = bool(data.get("compact_hourly_ranges", False))
        if self.compact_hourly_ranges:
            from optimization.gpu.residency import compact_hourly_rows
            expected_rows = compact_hourly_rows(
                self.n, start_minute_of_hour=int(data["start_minute_of_hour"]),
            )
            if (not self._streamed_tick_paths or self.interval_minutes != 1.0
                    or data.get("hourly_range_rows") != expected_rows
                    or tuple(self.hour_log_ranges.shape) != (expected_rows, self.n_coins)
                    or self.hour_log_ranges.dtype != torch.float32):
                raise ValueError("Invalid compact hourly GPU input layout")
        self.coin_settings = data["coin_settings"]
        self._hourly_first_observed = data.get("hourly_first_observed")
        self._hourly_coin_ranges = data.get("hourly_coin_ranges")
        self.organillo_enabled = selection is not None
        self.organillo_buffers = ()
        if selection is not None:
            from organillo import validate_buffers
            validate_buffers(selection.values, selection.rows, self.n, self.n_coins)
            # Immutable data is shared by directional/fused runners and reused on residency.
            key = tuple((key, str(value)) for key, value in selection.identity.items())
            cache = data.setdefault("organillo_buffers", {})
            if key not in cache:
                cache.clear()
                cache[key] = (torch.tensor(selection.values, dtype=torch.uint8, device=gpu_device()),
                              torch.tensor(selection.rows, dtype=torch.int32, device=gpu_device()))
            self.organillo_buffers = cache[key]
        if coin_overrides is None:
            coin_overrides = np.full(
                (self.n_coins, self.coin_override_cols), np.nan, dtype=np.float32
            )
        coin_overrides = np.asarray(coin_overrides, dtype=np.float64)
        if coin_overrides.shape != (self.n_coins, self.coin_override_cols):
            raise ValueError(
                f"expected multicoin {self.coin_override_label} override matrix shaped "
                f"({self.n_coins}, {self.coin_override_cols}), "
                f"got {coin_overrides.shape}"
            )
        self._bootstrap_coin_overrides = (np.array(coin_overrides, dtype=np.float64, copy=True),)
        wel_column = self.coin_override_wel_column
        self.rms_ranking_coin_counts = (int(np.count_nonzero(coin_overrides[:, wel_column] != 0.0)),)
        cooldown_column = self.coin_override_cooldown_column
        self.rms_cooldown_coin_overrides = (coin_overrides[:, [
            cooldown_column, self.coin_override_cols - 4, self.coin_override_cols - 3,
            self.coin_override_cols - 1, wel_column,
        ]].copy(),)
        hsl_start = self.coin_override_hsl_start
        hsl_overrides = coin_overrides[:, hsl_start]
        self._coin_hsl_enabled_overrides = (hsl_overrides.copy(),)
        self.coin_hsl_may_enable = bool(
            np.any(np.isfinite(hsl_overrides) & (hsl_overrides > 0.5))
        )
        unstuck_start = self.coin_override_unstuck_start
        self._unstuck_ema_overrides = (coin_overrides[:, [unstuck_start, unstuck_start + 1]].copy(),)
        prepared_overrides = self._prepare_coin_overrides(coin_overrides)
        # Only immutable dataset values specialize lookup; candidate fallbacks
        # stay in the Rust-owned shader and may differ on every dispatch.
        self.coin_overrides_absent = not bool(np.isfinite(coin_overrides).any())
        self.coin_overrides = torch.as_tensor(prepared_overrides, device=gpu_device())
        self.forager_score_hysteresis = validate_forager_score_hysteresis(forager_score_hysteresis)
        market_order_slippage_fraction = float(market_order_slippage_fraction)
        if (
            not np.isfinite(market_order_slippage_fraction)
            or market_order_slippage_fraction < 0.0
        ):
            raise ValueError(
                "market_order_slippage_fraction must be finite and non-negative"
            )
        market_order_near_touch_fraction = float(market_order_near_touch_fraction)
        if (
            not np.isfinite(market_order_near_touch_fraction)
            or market_order_near_touch_fraction < 0.0
        ):
            raise ValueError(
                "market_order_near_touch_fraction must be finite and non-negative"
            )
        liq_floor = max(0.0, run.starting_balance) * max(0.0, run.equity_floor_fraction)
        minimum_cost_filters = validate_minimum_cost_filters(filter_by_min_effective_cost)
        self.settings = torch.tensor(
            [
                run.starting_balance,
                liq_floor,
                run.interval_ms,
                float(side == "short"),
                self.forager_score_hysteresis[side],
                encoded_loss_gate_max_drawdown_fraction,
                float(self.collect_coin_fill_counts),
                market_order_slippage_fraction,
                float(bool(hsl_panic_market)),
                float(bool(market_orders_allowed)),
                market_order_near_touch_fraction,
                float(minimum_cost_filters[side]),
                0.0,  # Runtime factual-ring capacity; absent from compile identity.
                0.0,  # Internal factual evaluation control, independently of capture.
                float(self.loss_gate_enabled),  # Explicit gate activation.
                float(self.side_activation[side]),  # Directional activation ABI 1.
            ],
            dtype=torch.float32,
            device=gpu_device(),
        )
        self._buffers: dict[int, tuple[torch.Tensor, ...]] = {}
        self._sizes: dict[tuple[int, int], torch.Tensor] = {}
        self._full_end_steps: dict[int, torch.Tensor] = {}
        self.last_profile: dict = {}
        self.start_minute_of_day = int(data["start_minute_of_day"])
        self.start_minute_of_hour = int(data["start_minute_of_hour"])
        self.requested_start_idx = max(
            0,
            int(
                (run.guard_ts_ms - int(data["ts0"]) + run.interval_ms - 1)
                // run.interval_ms
            ),
        )

    def _output_buffers(self, batch_size: int):
        if batch_size not in self._buffers:
            self._buffers = {
                batch_size: (
                    # Reserved private launch argument. No shader reads or
                    # writes it; selected daily returns use core moments.
                    torch.zeros((1,), dtype=torch.float32, device=gpu_device()),
                    torch.zeros(
                        (batch_size, self.scalar_cols),
                        dtype=torch.float32,
                        device=gpu_device(),
                    ),
                    torch.zeros(
                        (
                            (batch_size, self.n_coins)
                            if self.collect_coin_fill_counts
                            else (1,)
                        ),
                        dtype=torch.float32,
                        device=gpu_device(),
                    ),
                )
            }
        else:
            for buffer in self._buffers[batch_size]:
                buffer.zero_()
        return self._buffers[batch_size]

    def _end_steps(self, end_steps: np.ndarray | None, batch_size: int):
        if end_steps is None:
            if batch_size not in self._full_end_steps:
                self._full_end_steps[batch_size] = torch.full(
                    (batch_size,), self.n - 1, dtype=torch.int32, device=gpu_device()
                )
            stop = self.n - 1
            return self._full_end_steps[batch_size], (stop, max(0, stop - 1) * batch_size)
        values = effective_end_steps(end_steps, candidates=batch_size, available=self.n)
        return (
            torch.as_tensor(values, dtype=torch.int32, device=gpu_device()),
            (int(values.max()), int(values.sum()) - batch_size),
        )

    def _library(self):
        loader, args = self._library_cache_call()
        return loader(*args)

    # Disposable unified factual arithmetic. Strategy subclasses enable only
    # supported device shapes; this internal flag retains scalar ablation.
    hsl_native_cache_enabled = False
    hsl_native_coin_cache_enabled = False
    hsl_native_cache_budget_bytes = 64 * 1024 * 1024

    def _hsl_native_coin_cache_selected(self):
        return bool(
            getattr(self, "hsl_native_coin_cache_enabled", False)
            and getattr(self, "dispatch_native_hsl_coin_cache_eligible", False)
            and self.bars.device.type in {"cuda", "mps"}
        )

    def _hsl_native_cache_layout_bytes(self, capacity):
        if self._hsl_native_coin_cache_selected():
            # Coin controllers own independent reconstructed pairs and events.
            return (_hsl_native_cache_bytes(capacity, 1, self.hsl_fact_capacity)
                    * self.hsl_replay_sides * self.n_coins)
        return _hsl_native_cache_bytes(
            capacity, self.hsl_replay_sides * self.n_coins, self.hsl_fact_capacity
        )

    def _hsl_native_cache_capacity(self):
        return 0

    def _disable_native_cache_over_budget(self):
        # Optional arithmetic must not prevent the authoritative histories from
        # fitting. Latch off for this request/attempt before selecting its ABI;
        # changing compiled state size must not oscillate cache admission.
        if (self._hsl_native_cache_capacity()
                and self._history_batch_bytes(1) > self.hsl_scratch_budget_bytes):
            self.dispatch_native_hsl_cache_budget_disabled = True
            return True
        return False

    def _hsl_native_cache_bytes_per_candidate(self):
        capacity = self._hsl_native_cache_capacity()
        return self._hsl_native_cache_layout_bytes(capacity) if capacity else 0

    def _hsl_history_bytes_per_candidate(self):
        if not self.hsl_capacity:
            return 0
        factual_only = getattr(self, "native_factual_hsl", True)
        _, nodes = _hsl_layout(self.hsl_capacity, getattr(self, "hsl_fact_capacity", 0),
                               factual_only=factual_only)
        return (self.hsl_scopes * (nodes * 32 + (0 if factual_only else self.hsl_capacity * 8))
                + self._hsl_native_cache_bytes_per_candidate())




    def _history_bytes_per_candidate(self):
        max_mode_io_bytes = 0
        if (getattr(self, "cuda_max_scratch_policy", False)
                or getattr(self, "mps_max_scratch_policy", False)):
            # Besides the state and reduction packet, include the scalar/fill
            # outputs, parameter upload and the end word in the replay control.
            max_mode_io_bytes = 4 * (self.scalar_cols + self._max_mode_parameter_cols + 1)
            if self.collect_coin_fill_counts:
                max_mode_io_bytes += 4 * self.n_coins
        return (
            4  # Fresh packed per-candidate end_steps word.
            + 4 * getattr(self, "core_packet_cols", 0)
            + self._hsl_history_bytes_per_candidate()
            + 4 * BOOTSTRAP_COUNT_COLS * self.replay_sides * self.n_coins
            + (int(self._replay_state_bytes or 0) if self._temporal_replay_enabled() else 0)
            + max_mode_io_bytes
        )

    def _history_workspace_bytes(self):
        if getattr(self, "cuda_max_scratch_policy", False):
            # The resident input allowance includes this full window, but the
            # live scratch budget sees free VRAM before it has been uploaded.
            window_bytes = min(self.n, self.temporal_chunk_bar_limit + 2) * self.n_coins * sum(
                (1 if name == "touch_min_qty_relation" else 4) * columns
                for name, columns in _METAL_WINDOWED_TICKS if name in self._streamed_tick_paths
            )
            # Include control headers, the per-command launch range and stubs.
            return 64 + window_bytes
        if getattr(self, "mps_max_scratch_policy", False):
            return 64 + self._mps_window_bytes()
        return 4 * 8

    def _mps_window_bytes(self):
        tick_paths = getattr(self, "_streamed_tick_paths", {})
        if not tick_paths:
            return 0
        return min(self.n, self.temporal_chunk_bar_limit + 2) * self.n_coins * sum(
            4 * columns for name, columns in _METAL_WINDOWED_TICKS if name in tick_paths
        )

    def _history_batch_bytes(self, batch_size):
        return batch_size * self._history_bytes_per_candidate() + self._history_workspace_bytes()

    def _prepare_scratch_shape(self, batch_size):
        """Drop completed automatic CUDA scratch before allocating a new shape."""
        if not getattr(self, "automatic_scratch_budget", False):
            return
        shape = (batch_size, self.hsl_fact_capacity,
                 self._hsl_native_cache_bytes_per_candidate(), self._replay_state_bytes)
        if shape == getattr(self, "_scratch_shape", None):
            return
        # Clearing one buffer at its allocator still overlaps the new tensor
        # with every other old history. Release the complete prior dispatch
        # before params, outputs or any replacement histories are allocated.
        self._clear_scratch()
        self._scratch_shape = shape

    def _clear_scratch(self):
        for name in (
            "_buffers", "_hsl_scratch_buffers",
            "_replay_states", "_sizes", "_full_end_steps",
        ):
            getattr(self, name).clear()
        if self.cuda_max_scratch_policy or self.mps_max_scratch_policy:
            self._core_buffers.clear()
            self._core_output = None
        self._scratch_shape = None

    def _admit_mps_max_scratch(self, requested_width):
        from optimization.gpu.residency import MetalReplayMemoryPressure, mps_max_available_bytes

        shape = (requested_width, self._max_mode_parameter_cols, self._replay_state_bytes)
        if shape == getattr(self, "_scratch_shape", None):
            retained_bytes = sum(
                tensor.nbytes
                for outputs in (*self._buffers.values(), *self._hsl_scratch_buffers.values())
                for tensor in outputs
            ) + sum(
                tensor.nbytes
                for buffers in (self._replay_states, self._sizes, self._full_end_steps, self._core_buffers)
                for tensor in buffers.values()
            )
        else:
            # Shape changes release the old workspace before testing the new
            # one. The returned buffers have already been consumed by the owner.
            self._clear_scratch()
            retained_bytes = 0
        requested_bytes = self._history_batch_bytes(requested_width)
        # The mapped input window and its uploaded tensors can overlap until
        # the command completes. Only the extra source pages are host-only.
        pending_host_bytes = self._mps_window_bytes()
        available = mps_max_available_bytes(torch, pending_host_bytes=pending_host_bytes)
        if available + retained_bytes < requested_bytes:
            # Previous shapes can leave unused allocator reservations. One
            # reclaim makes the subsequent sample authoritative for this retry.
            torch.mps.empty_cache()
            available = mps_max_available_bytes(torch, pending_host_bytes=pending_host_bytes)
        self.hsl_scratch_budget_bytes = available + retained_bytes
        limit = self._history_batch_limit()
        if limit < requested_width:
            if retained_bytes:
                # A narrower shape cannot reuse these tensors. Release them
                # and calculate the actual capacity before returning a limit.
                self._clear_scratch()
                torch.mps.empty_cache()
                self.hsl_scratch_budget_bytes = mps_max_available_bytes(
                    torch, pending_host_bytes=pending_host_bytes,
                )
                limit = self._history_batch_limit()
            if limit < 1:
                raise MetalReplayMemoryPressure("Metal replay scratch cannot admit one candidate")
            if limit < requested_width:
                raise ReplayScratchLimit(requested_width, limit, device="Metal")
        self._scratch_shape = shape

    def _refresh_max_mode_scratch_budget(self, requested_width, *, pending_stack_bytes=0):
        from optimization.gpu.residency import CudaReplayMemoryPressure, cuda_max_vram_reserve_bytes

        device = self.bars.device
        free, total = map(int, torch.cuda.mem_get_info(device))
        reserve = cuda_max_vram_reserve_bytes(total)
        free_after_stack = free - pending_stack_bytes
        # Allow reuse of this owner's existing tensors and keep the original
        # allowance as a ceiling. A pressure change can shrink a batch before
        # any of its replacement tensors are allocated.
        replaceable = sum(
            tensor.nbytes
            for outputs in (*self._buffers.values(), *self._hsl_scratch_buffers.values())
            for tensor in outputs
        ) + sum(
            tensor.nbytes
            for buffers in (self._replay_states, self._sizes, self._full_end_steps, self._core_buffers)
            for tensor in buffers.values()
        )
        minimum_bytes = self._history_batch_bytes(1)
        requested_bytes = min(self._max_mode_scratch_ceiling_bytes, self._history_batch_bytes(requested_width))
        release_scratch = False
        reusable_scratch = 0 if pending_stack_bytes else replaceable
        if free_after_stack < reserve or free_after_stack - reserve + reusable_scratch < requested_bytes:
            unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            release_scratch = ((pending_stack_bytes or free_after_stack < reserve) and replaceable > 0
                               and free_after_stack + unused + replaceable
                               >= reserve + minimum_bytes)
            if release_scratch:
                # The preceding results have already been reduced to host
                # values. During stack growth, measure what the allocator can
                # actually return before crediting prior Torch workspaces.
                self._clear_scratch()
                reusable_scratch = 0
            if unused > 0 or release_scratch:
                # A previous shape can leave unused allocator reservations.
                # Release them once before clamping or refusing this replay.
                torch.cuda.empty_cache()
                free, total = map(int, torch.cuda.mem_get_info(device))
                reserve = cuda_max_vram_reserve_bytes(total)
                free_after_stack = free - pending_stack_bytes
        physical_allowance = free_after_stack - reserve + reusable_scratch
        if pending_stack_bytes and (free_after_stack < reserve or minimum_bytes > physical_allowance):
            raise CudaReplayMemoryPressure(
                f"CUDA replay needs an estimated {pending_stack_bytes / 2**20:.1f} MiB of additional "
                f"driver stack and {minimum_bytes / 2**20:.1f} MiB of scratch for one candidate. "
                f"Free VRAM is {free / 2**20:.1f} MiB with a required "
                f"{reserve / 2**20:.1f} MiB max-mode reserve."
            )
        if free_after_stack < reserve:
            raise CudaReplayMemoryPressure("CUDA free VRAM fell below the max-mode replay reserve")
        allowance = min(self._max_mode_scratch_ceiling_bytes, physical_allowance)
        if minimum_bytes > allowance:
            raise CudaReplayMemoryPressure(
                "CUDA replay state and workspace exceed free VRAM above the max-mode reserve"
            )
        if release_scratch or requested_bytes > allowance < self.hsl_scratch_budget_bytes:
            logging.info(
                "GPU max scratch pressure | requested_candidates=%d prior_scratch_released=%s "
                "free_mib=%.1f pending_stack_mib=%.1f allowance_mib=%.1f",
                requested_width, release_scratch, free / 2**20, pending_stack_bytes / 2**20, allowance / 2**20,
            )
        self.hsl_scratch_budget_bytes = allowance

    def _history_batch_limit(self):
        resident = self._history_bytes_per_candidate()
        available = self.hsl_scratch_budget_bytes - self._history_workspace_bytes()
        return available // max(1, resident)

    def _hsl_buffers(self, batch_size):
        factual_only = getattr(self, "native_factual_hsl", True)
        _, nodes = _hsl_layout(self.hsl_capacity, getattr(self, "hsl_fact_capacity", 0),
                               factual_only=factual_only)
        if (
            self._history_batch_bytes(batch_size)
            > self.hsl_scratch_budget_bytes
        ):
            raise ValueError("GPU history batch exceeds its scratch budget")
        cache_bytes = self._hsl_native_cache_bytes_per_candidate()
        row_shape = ((batch_size, cache_bytes // 4) if cache_bytes else
                     (batch_size, self.hsl_scopes, 0 if factual_only else self.hsl_capacity * 2))
        key = (batch_size, getattr(self, "hsl_fact_capacity", 0), cache_bytes)
        if key not in self._hsl_scratch_buffers:
            self._hsl_scratch_buffers = {
                key: (
                    torch.empty(
                        (batch_size, self.hsl_scopes, nodes, 32),
                        dtype=torch.uint8,
                        device=gpu_device(),
                    ),
                    torch.empty(
                        row_shape,
                        dtype=torch.int32,
                        device=gpu_device(),
                    ),
                )
            }
        return self._hsl_scratch_buffers[key]

    def _run_history_batches(self, params, *, profile, end_steps, decode_outputs=True):
        limit = self._history_batch_limit()
        if limit < 1:
            raise ValueError("GPU history exceeds the scratch budget")
        if len(params) <= limit:
            return None
        outputs, profiles = [], []
        for start in range(0, len(params), limit):
            result = self.run(
                params[start : start + limit],
                profile=profile,
                decode_outputs=decode_outputs,
                end_steps=(
                    None if end_steps is None else end_steps[start : start + limit]
                ),
            )
            outputs.append(
                {
                    k: v.clone() if isinstance(v, torch.Tensor) else v
                    for k, v in result.items()
                }
            )
            profiles.append(dict(self.last_profile))
            del result
        combined = {}
        for key, value in outputs[0].items():
            if isinstance(value, torch.Tensor):
                combined[key] = torch.cat([o[key] for o in outputs], dim=0)
            else:
                if any(o[key] != value for o in outputs):
                    raise ValueError(f"GPU sub-batches disagree on {key}")
                combined[key] = value
        self.last_profile = {}
        if profile:
            self.last_profile = {
                key: sum(p.get(key, 0) for p in profiles)
                for key in profiles[0]
                if key.endswith("_seconds") and key not in {
                    "max_dispatch_seconds", "dispatch_host_timings_seconds",
                }
            }
            self.last_profile.update(
                batch_size=len(params),
                candidate_batch_count=len(outputs),
                dispatch_count=sum(p.get("dispatch_count", 1) for p in profiles),
                kernel_candidate_steps=sum(
                    p["kernel_candidate_steps"] for p in profiles
                ),
                candidate_batch_sizes=[p["batch_size"] for p in profiles],
                cold_dispatch_count=sum(int(p.get("cold", False)) for p in profiles),
                cold=any(p.get("cold", False) for p in profiles),
                timing_scope="host_wall",
                temporal_dispatches=[
                    entry for p in profiles for entry in p.get("temporal_dispatches", ())
                ],
                dispatch_launches=[
                    entry for p in profiles for entry in p.get("dispatch_launches", ())
                ],
            )
            if any("max_dispatch_seconds" in p for p in profiles):
                self.last_profile["max_dispatch_seconds"] = max(
                    p.get("max_dispatch_seconds", 0.0) for p in profiles
                )
        return combined

    def _decode(self, daily, scalars, *, status_validated=False) -> dict:
        return _decode_outputs(daily, scalars,
                             native_factual_hsl=getattr(self, "native_factual_hsl", True),
                             interval_ms=self.run_config.interval_ms,
                             status_validated=status_validated)








    def _native_hsl_effective_enablement(self, matrix, keys):
        modes = keys.index("hsl_signal_mode")
        enables = keys.index("hsl_enabled")
        effective = []
        for side, overrides in enumerate(self._coin_hsl_enabled_overrides):
            offset = side * len(keys)
            enabled = matrix[:, enables + offset] > 0.5
            coin_mode = matrix[:, modes + offset] == 2
            explicit = np.isfinite(overrides)
            override_on = bool(np.any(explicit & (overrides > 0.5)))
            inherited = bool(np.any(~explicit))
            effective.append(np.where(coin_mode, override_on | (inherited & enabled), enabled))
        return np.stack(effective, axis=1)

    def _prepare_native_factual_hsl(self, params):
        self.dispatch_native_hsl_cache_eligible = False
        self.dispatch_native_hsl_coin_cache_eligible = False
        self.dispatch_native_hsl_cache_budget_disabled = False
        self.hsl_fact_capacity = 0
        self.hsl_factual_replay = False

    def _seed_initial_factual_capacity(self, batch_size):
        return  # V9 has no factual history allocation.

    def _prepare_replay_state_layout(self, library, library_args):
        if not self._temporal_replay_enabled():
            self._replay_state_bytes = None
            self._replay_states.clear()
            return
        if library_args not in self._replay_state_sizes:
            size = torch.empty(1, dtype=torch.int32, device=gpu_device())
            getattr(library, self.replay_state_size_kernel_name)(size, threads=1)
            self._replay_state_sizes[library_args] = int(size.item())
        state_bytes = self._replay_state_sizes[library_args]
        if self._replay_state_bytes != state_bytes:
            self._replay_states.clear()
        self._replay_state_bytes = state_bytes
        if self._replay_state_bytes < 1:
            raise RuntimeError("GPU replay state has an invalid compiled size")
        self._replay_library_args = library_args

    def _cuda_temporal_block_size(self, batch_size):
        if getattr(getattr(torch, "version", None), "hip", None) and self.hip_replay_lanes != 1:
            return self.hip_replay_lanes
        if not self.cuda_global_replay_side_state:
            return 1
        if self.cuda_global_replay_block_size is not None:
            return self.cuda_global_replay_block_size
        if batch_size < 512:
            return 1
        # Packed blocks improve lane use. Keep enough blocks to cover the
        # device with two waves before choosing a wider block.
        sm_count = torch.cuda.get_device_properties(self.bars.device).multi_processor_count
        min_blocks = cuda_packed_replay_min_blocks(sm_count)
        dense_block_size = self.cuda_dense_replay_block_size
        if dense_block_size is not None and self.replay_sides == 1:
            # Denser directional blocks are useful once enough can run in
            # parallel, with narrower packs for larger or smaller grids.
            dense_blocks = batch_size // dense_block_size
            if 2 * min_blocks <= dense_blocks < 4 * min_blocks:
                return dense_block_size
        max_block_size = batch_size // min_blocks
        if max_block_size >= CUDA_MAX_PACKED_REPLAY_THREADS:
            return CUDA_MAX_PACKED_REPLAY_THREADS
        return 4 if max_block_size >= 4 else 1

    def _dispatch_replay(self, library, kernel_args, end_step_summary, *, batch_size, scalars) -> bool:
        """Dispatch replay and report whether terminal status has already been validated."""
        self._last_temporal_dispatch = None
        tick_paths = getattr(self, "_streamed_tick_paths", {})
        if tick_paths and not self._temporal_replay_enabled():
            raise ValueError("Streamed Metal inputs require temporal replay")
        # Metal creates the compute pipeline lazily at kernel lookup. Keep its
        # first-use cost separate from device execution, including unchunked replay.
        profile_pipeline = getattr(self, "_profile_pipeline", False)
        cached_metal_kernel = getattr(self, "_metal_replay_kernel", None)
        if cached_metal_kernel is not None and cached_metal_kernel[0] is library:
            kernel, pipeline_seconds = cached_metal_kernel[1], 0.0
        else:
            kernel, pipeline_seconds, _prepared = _lookup_replay_kernel(
                library, self.replay_kernel_name, profile=profile_pipeline,
            )
            # PyTorch can return a fresh wrapper for the same Metal kernel.
            if gpu_device(torch) == "mps":
                self._metal_replay_kernel = (library, kernel)
        if profile_pipeline:
            self._pipeline_seconds += pipeline_seconds
        if not self._temporal_replay_enabled():
            capabilities = {} if profile_pipeline else None
            dispatch_options = {"threads": (batch_size, 1, 1)}
            dispatch_options.update(_metal_replay_group_options(
                kernel, batch_size, profile_capabilities=capabilities,
            ))
            if gpu_device(torch) == "cuda" and self.replay_sides == 1 and self.cuda_whole_group_size is not None:
                # Spread independent, state-heavy candidates across more SMs.
                dispatch_options["group_size"] = self.cuda_whole_group_size
            if profile_pipeline:
                self._profile_dispatch_launches = [_replay_launch_profile(
                    kernel, self.replay_kernel_name, dispatch_options["threads"],
                    dispatch_options.get("group_size"), capabilities=capabilities,
                )]
            kernel(
                *kernel_args, **dispatch_options
            )
            return False
        return self._dispatch_temporal_replay(
            kernel, kernel_args, end_step_summary, batch_size=batch_size, scalars=scalars,
            tick_paths=tick_paths, profile_pipeline=profile_pipeline,
        )

    def _dispatch_temporal_replay(
        self, kernel, kernel_args, end_step_summary, *, batch_size, scalars,
        tick_paths, profile_pipeline,
    ) -> bool:
        device = self.bars.device.type
        mode = self.replay_tuning_mode
        adaptive = mode != "off"
        metal_max = device == "mps" and mode == "max"
        history_limit = (
            CUDA_FACTUAL_HSL_REPLAY_CHUNK_BARS
            if device == "cuda" and self.native_factual_hsl and getattr(self, "hsl_fact_capacity", 0)
            else self.temporal_chunk_bar_limit
        )
        if tick_paths:
            # Match the maximum resident window admitted before preparation.
            history_limit = min(history_limit, MPS_TM_MULTICOIN_CHUNK_BARS)
        rocm_max = (device == "cuda" and mode == "max"
                    and self.cuda_max_scratch_policy and gpu_vendor(torch) == "amd")
        chunk_bars = min(
            history_limit,
            self.max_dispatch_candidate_bars // (batch_size * self.n_coins * self.replay_sides),
        )
        if rocm_max:
            chunk_bars = min(chunk_bars, ROCM_TM_MULTICOIN_CHUNK_CANDIDATE_STEPS // batch_size)
        elif not metal_max:
            chunk_bars = min(chunk_bars, MPS_TM_MULTICOIN_CHUNK_CANDIDATE_STEPS // batch_size)
        if chunk_bars < 1:
            raise ValueError("MPS replay batch exceeds the per-dispatch work envelope")
        if self._history_batch_bytes(batch_size) > self.hsl_scratch_budget_bytes:
            raise ValueError("GPU replay state batch exceeds its scratch budget")
        state_key = (batch_size, self._replay_state_bytes)
        if state_key not in self._replay_states:
            self._replay_states.clear()
            # Each kernel initializes replay state on the first chunk. Only
            # continuation chunks consume retained rows, so reuse needs no clear.
            self._replay_states = {
                state_key: torch.empty(
                    (batch_size, self._replay_state_bytes),
                    dtype=torch.uint8,
                    device=gpu_device(),
                )
            }
        replay_states = self._replay_states[state_key]
        stop_k, candidate_steps = end_step_summary
        dispatch_count = 0
        max_dispatch_seconds = 0.0
        submission_seconds = synchronization_wait_seconds = 0.0
        controller = None
        trading_start = None
        if adaptive:
            trading_start = max(self.requested_start_idx, max(self.run_config.warmup_bars, 1) + 1)
            desktop_responsive = mode != "max"
            target_seconds = (
                DESKTOP_REPLAY_TARGET_SECONDS if desktop_responsive else MAX_REPLAY_TARGET_SECONDS
            )
            cold_bars = initial_replay_chunk_bars(
                chunk_bars,
                (DESKTOP_INITIAL_REPLAY_BARS if desktop_responsive else
                 ROCM_MAX_INITIAL_CHUNK_BARS if rocm_max else MAX_INITIAL_REPLAY_BARS),
                batch_size,
                reference_width=(ROCM_MAX_INITIAL_BATCH_CANDIDATES if rocm_max
                                 else CUDA_MAX_INITIAL_BATCH_CANDIDATES),
            )
            rates = getattr(self, "_replay_duration_rates", {})
            phase_controllers = {}
            # Censored candidates can stop contributing work midway through a
            # chunk. Their lighter rate would overestimate a full next batch.
            calibrate = candidate_steps == batch_size * (stop_k - 1)

            def start_phase(warming_up, cold_seed):
                key = (
                    self._replay_library_args, self.replay_kernel_name, mode,
                    bool(tick_paths), warming_up,
                )
                calibration = rates.get(key) if calibrate else None
                initial = cold_seed
                if calibration is not None:
                    bars_per_second, calibrated_batch_size = calibration
                    # Wider batches may cost more per bar. Narrower ones may
                    # cost just as much, so never scale their rate upwards.
                    width_scale = min(1.0, calibrated_batch_size / batch_size)
                    initial = max(1, int(min(chunk_bars, bars_per_second * target_seconds * width_scale)))
                phase_controllers[key] = ReplayDurationController(
                    chunk_bars, initial_bars=initial, target_seconds=target_seconds,
                    desktop_responsive=desktop_responsive,
                )
                return phase_controllers[key]

            controller = start_phase(trading_start > 1, cold_bars)
        initial_bars = controller.bars if controller is not None else chunk_bars
        adaptive_adjustments = 0
        min_processed_bars, max_processed_bars = chunk_bars, 0
        replay_progress = TemporalReplayProgress(batch_size, stop_k - 1, history_chunk_bars=initial_bars)
        replay_started = time.perf_counter()
        next_progress = replay_started + 30.0
        # Shared replay state has one candidate owner per CUDA block. The
        # global replay specialization can group independent candidates.
        capabilities = {} if profile_pipeline else None
        if device == "cuda":
            threads_per_threadgroup = self._cuda_temporal_block_size(batch_size)
        elif adaptive:
            threads_per_threadgroup = _metal_replay_group_options(
                kernel, batch_size, profile_capabilities=capabilities, temporal=True,
            )["group_size"][0]
        else:
            threads_per_threadgroup = min(batch_size, 32)
        if profile_pipeline:
            launch_profile = _replay_launch_profile(
                kernel, self.replay_kernel_name, (batch_size, 1, 1),
                (threads_per_threadgroup, 1, 1), capabilities=capabilities,
            )
            self._profile_dispatch_launches = [launch_profile]
        begin_k = 1
        while True:
            self.interrupt_check()
            dispatch_bars = controller.bars if controller is not None else chunk_bars
            warming_up = trading_start is not None and begin_k < trading_start
            phase_end = min(trading_start, stop_k) if warming_up else stop_k
            completed_k = min(begin_k + dispatch_bars, phase_end)
            started = time.perf_counter()
            with _metal_tick_window_arguments(
                kernel_args, tick_paths, begin=begin_k, stop=completed_k, available=self.n,
                device=self.bars.device.type,
            ) as (dispatch_args, input_start):
                replay_range = torch.tensor(
                    [begin_k, completed_k, input_start] if tick_paths else [begin_k, completed_k],
                    dtype=torch.int32,
                    device=gpu_device(),
                )
                kernel(
                    *dispatch_args,
                    replay_states,
                    replay_range,
                    threads=(batch_size, 1, 1),
                    group_size=(threads_per_threadgroup, 1, 1),
                )
                submitted = time.perf_counter() if profile_pipeline else 0.0
                # The existing boundary also owns the lifetime of streamed
                # input mappings and tensors; no extra normal-path wait.
                synchronize()
            # Drop this dispatch's window before allocating the next one.
            # Keeping the with-target alive would transiently double residency.
            del dispatch_args
            dispatch_count += 1
            completed = time.perf_counter()
            dispatch_seconds = completed - started
            if profile_pipeline:
                submission_seconds += submitted - started
                synchronization_wait_seconds += completed - submitted
            max_dispatch_seconds = max(max_dispatch_seconds, dispatch_seconds)
            processed_bars = completed_k - begin_k
            min_processed_bars = min(min_processed_bars, processed_bars)
            max_processed_bars = max(max_processed_bars, processed_bars)
            record_replay_chunk(
                batch_size, processed_bars, stop_k - 1, dispatch_seconds,
                eligible=begin_k > 1 and processed_bars == dispatch_bars,
            )
            # Read compact producer statuses only after the completed chunk.
            # Fatal inputs/malformed facts still take precedence over capacity
            # growth across the entire batch; rejected work publishes no output.
            deferred_overflow = None
            try:
                _require_available_held_valuation(scalars)
            except HslFactHistoryOverflow as error:
                if not getattr(self, "_defer_hsl_overflow", False):
                    self._last_temporal_dispatch = {
                        "dispatch_count": dispatch_count,
                        "rejected_at_bar": completed_k - 1,
                        "threads_per_threadgroup": threads_per_threadgroup,
                    }
                    raise
                deferred_overflow = error
            now = time.perf_counter()
            if now >= next_progress and completed_k < stop_k:
                replay_progress.log("progress", completed_k - 1, now - replay_started, kernel_dispatches=dispatch_count)
                next_progress = now + 30.0
            if controller is not None:
                controller.observe(processed_bars, dispatch_seconds)
                adaptive_adjustments += int(completed_k < stop_k and controller.bars != dispatch_bars)
                if warming_up and completed_k == trading_start and completed_k < stop_k:
                    # Warmup may run faster than trading. Start the active
                    # phase within the original cold-launch work allowance.
                    controller = start_phase(False, min(cold_bars, controller.bars))
            if completed_k >= stop_k:
                break
            begin_k = completed_k
        self.interrupt_check()
        replay_progress.log("complete", stop_k - 1, time.perf_counter() - replay_started, kernel_dispatches=dispatch_count)
        self._last_temporal_dispatch = {
            "dispatch_count": dispatch_count,
            "temporal_chunk_bars": chunk_bars,
            "threads_per_threadgroup": threads_per_threadgroup,
            "max_dispatch_seconds": max_dispatch_seconds,
            "kernel_candidate_steps": candidate_steps,
            "replay_state_bytes_per_candidate": self._replay_state_bytes,
        }
        if tick_paths:
            bytes_per_coin = sum(
                width * (1 if self.bars.device.type == "cuda" and name == "touch_min_qty_relation" else 4)
                for name, width in self.windowed_tick_fields
            )
            self._last_temporal_dispatch.update(
                streamed_tick_inputs=True,
                tick_window_bytes=min(self.n, chunk_bars + 2) * self.n_coins * bytes_per_coin,
            )
        if profile_pipeline:
            launch_profile["dispatch_count"] = dispatch_count
            self._last_temporal_dispatch["dispatch_host_timings_seconds"] = {
                "submission": submission_seconds,
                "synchronization_wait": synchronization_wait_seconds,
            }
        if adaptive:
            self._last_temporal_dispatch.update(
                adaptive_temporal_chunks=True,
                adaptive_chunk_adjustments=adaptive_adjustments,
                dispatch_duration_target_seconds=controller.target_seconds,
                temporal_chunk_bars_min=min_processed_bars,
                temporal_chunk_bars_max=max_processed_bars,
            )
        if deferred_overflow is not None:
            raise deferred_overflow
        if adaptive and calibrate:
            for key, phase in phase_controllers.items():
                rate = phase.bars_per_second
                if np.isfinite(rate) and (phase.rate_samples >= 2 or (phase.rate_samples and key in rates)):
                    rates[key] = (rate, batch_size)
            self._replay_duration_rates = rates
        # The final chunk's status has already been copied and validated.
        return True

    def _temporal_replay_enabled(self):
        return self.max_dispatch_candidate_bars is not None

    def run(self, params, *, profile=False, end_steps=None, decode_outputs=True):
        """Run once with constant retained risk state; rejected work is fatal."""
        reject_warmup_without_evaluated_interval(
            self.run_config.warmup_bars, n_bars=self.n, requested_start_idx=self.requested_start_idx,
        )
        self._last_temporal_dispatch = None
        self._prepare_native_factual_hsl(params)
        self.last_hsl_fact_retries = 0
        return self._run_factual_attempt(
            params, profile=profile, end_steps=end_steps, decode_outputs=decode_outputs or profile,
        )

    def _run_factual_attempt(
        self,
        params: np.ndarray,
        *,
        profile: bool = False,
        end_steps: np.ndarray | None = None,
        decode_outputs: bool = True,
    ) -> dict:
        started = time.perf_counter() if profile else 0.0
        matrix = self._pack_params(params)
        bootstrap_counts = pack_bootstrap_counts(
            params, self.parameter_keys, self._bootstrap_coin_overrides,
            interval_minutes=self.interval_minutes, available=self.n)
        validate_global_risk_params(
            params, self.parameter_keys, sides=self.replay_sides,
            loss_gate_enabled=self.loss_gate_enabled,
        )
        validate_hourly_bootstrap_inputs(
            params, self.parameter_keys, self._bootstrap_coin_overrides,
            first_observed=self._hourly_first_observed, coin_ranges=self._hourly_coin_ranges,
            requested_start=self.requested_start_idx, warmup_bars=self.run_config.warmup_bars,
            available=self.n, end_steps=end_steps,
        )
        # Host feature proofs consume public policy columns; the shader matrix
        # additionally carries private decimal operands after each side block.
        policy_matrix = np.asarray(params, dtype=np.float32)
        self.dispatch_hsl_disabled = self._use_disabled_hsl_specialization(policy_matrix)
        self.dispatch_hsl_coin_scopes = (
            not self.dispatch_hsl_disabled and self._use_hsl_coin_scopes(policy_matrix)
        )
        from config.gpu import require_gpu_close_sizing_support

        self.dispatch_unstuck_enabled = unstuck_required(
            policy_matrix, self.parameter_keys, self._unstuck_ema_overrides,
        )
        if self.loss_gate_enabled or self.dispatch_unstuck_enabled:
            require_gpu_close_sizing_support(
                target_vendor=gpu_close_sizing_vendor(),
                loss_gate_enabled=self.loss_gate_enabled, unstuck_enabled=self.dispatch_unstuck_enabled,
            )
        self.dispatch_unstuck_ema_enabled = self.dispatch_unstuck_enabled and unstuck_ema_required(
            policy_matrix, self.parameter_keys, self._unstuck_ema_overrides,
        )
        packed = time.perf_counter() if profile else 0.0
        loader, library_args = self._library_cache_call()
        library, cold = _cached_library_with_miss(loader, *library_args)
        # The compiled ABI owns the state size. Include it in admission before
        # any candidate histories or persistent state buffers are allocated.
        self._prepare_replay_state_layout(library, library_args)
        if self._disable_native_cache_over_budget():
            loader, library_args = self._library_cache_call()
            library, scalar_cold = _cached_library_with_miss(loader, *library_args)
            cold |= scalar_cold
            self._prepare_replay_state_layout(library, library_args)
        if self.cuda_max_scratch_policy:
            self._max_mode_parameter_cols = matrix.shape[1]
            pending_stack = library.pending_stack_bytes(self.replay_kernel_name, self.bars.device.index)
            self._refresh_max_mode_scratch_budget(len(matrix), pending_stack_bytes=pending_stack)
        compiled = time.perf_counter() if profile else 0.0
        if self.cuda_max_scratch_policy:
            limit = self._history_batch_limit()
            if len(matrix) > limit:
                raise CudaReplayScratchLimit(len(matrix), limit)
            if pending_stack:
                logging.info(
                    "GPU max CUDA stack | kernel=%s pending_stack_mib=%.1f admitted_candidates=%d",
                    self.replay_kernel_name, pending_stack / 2**20, len(matrix),
                )
        elif self.mps_max_scratch_policy:
            self._max_mode_parameter_cols = matrix.shape[1]
            self._admit_mps_max_scratch(len(matrix))
        elif self._history_bytes_per_candidate():
            split = self._run_history_batches(
                params, profile=profile, end_steps=end_steps, decode_outputs=decode_outputs,
            )
            if split is not None:
                if profile:
                    self.last_profile["cpu_pack_seconds"] += packed - started
                    self.last_profile["compile_seconds"] += compiled - packed
                    self.last_profile["cold"] |= cold
                    self.last_profile["cold_dispatch_count"] += int(cold)
                return split
        if self.hsl_capacity:
            keys = self.parameter_keys
            policy_matrix = np.asarray(params, dtype=np.float32)
            effective = (self._native_hsl_effective_enablement(policy_matrix, keys)
                         if getattr(self, "native_factual_hsl", True) else None)
            if policy_matrix.ndim == 2 and policy_matrix.shape[1] == len(keys):
                policy_matrix = np.concatenate((policy_matrix, policy_matrix), axis=1)
                if effective is not None:
                    effective = np.repeat(effective, 2, axis=1)
            self._validate_hsl_params(
                policy_matrix, keys, effective_enabled=effective)
        # The baseline split and policy validation precede any new headroom query.
        # Admission preserves that split width and the already-sized compiled ABI.
        self._seed_initial_factual_capacity(int(matrix.shape[0]))
        # Factual slots are fixed; fused side-policy ABI appends the short flag.
        factual_offset = 14 if self.replay_sides == 2 else 12
        self.settings[factual_offset] = getattr(self, "hsl_fact_capacity", 0)
        factual_replay = bool(getattr(self, "hsl_factual_replay", False))
        if factual_replay and not getattr(self, "hsl_fact_capacity", 0):
            raise ValueError("GPU factual HSL evaluation requires retained fill capacity")
        self.settings[factual_offset + 1] = float(factual_replay)
        batch_size = int(matrix.shape[0])
        self._prepare_scratch_shape(batch_size)
        params_mps = torch.as_tensor(matrix, device=gpu_device())
        bootstrap_counts_mps = torch.as_tensor(bootstrap_counts, device=gpu_device())
        end_steps_mps, end_step_summary = self._end_steps(end_steps, batch_size)
        daily, scalars, coin_fill_counts = self._output_buffers(batch_size)
        if self.core_metric_mask:
            if batch_size * self.core_packet_cols > 2**31 - 1:
                raise ValueError("GPU core observations exceed signed shader index capacity")
            if batch_size not in self._core_buffers:
                self._core_buffers = {batch_size: torch.empty(
                    (batch_size, self.core_packet_cols), dtype=torch.float32, device=gpu_device())}
            self._core_output = self._core_buffers[batch_size]
            self._core_output.fill_(float("nan"))
        sizes_key = (batch_size, int(matrix.shape[1]))
        if sizes_key not in self._sizes:
            size_values = [
                batch_size,
                self.n,
                self.n_coins,
                self.n_days,
                self.requested_start_idx,
                self.run_config.warmup_bars,
                self.start_minute_of_day,
                self.start_minute_of_hour,
            ]
            self._sizes[sizes_key] = torch.tensor(
                size_values,
                dtype=torch.int32,
                device=gpu_device(),
            )
        prepared = time.perf_counter() if profile else 0.0
        self._profile_pipeline = profile
        self._pipeline_seconds = 0.0
        if profile:
            self._profile_dispatch_launches = []
            synchronize()
            dispatched = time.perf_counter()
        else:
            dispatched = prepared
        status_validated = self._dispatch(
            library,
            params_mps,
            bootstrap_counts_mps,
            self._sizes[sizes_key],
            end_steps_mps,
            daily,
            scalars,
            coin_fill_counts,
            batch_size=batch_size,
            end_step_summary=end_step_summary,
        )
        if profile:
            synchronize()
            finished = time.perf_counter()
            self.last_profile = {
                "cpu_pack_seconds": packed - started,
                "upload_and_zero_seconds": prepared - compiled,
                "compile_seconds": compiled - packed,
                "pre_dispatch_sync_seconds": dispatched - prepared,
                "pipeline_seconds": self._pipeline_seconds,
                "kernel_seconds": max(0.0, finished - dispatched - self._pipeline_seconds),
                "batch_size": batch_size,
                "dispatch_count": 1,
                "kernel_candidate_steps": end_step_summary[1],
                "cold": cold,
                "timing_scope": "host_wall",
                "dispatch_launches": self._profile_dispatch_launches,
            }
            if self._last_temporal_dispatch is not None:
                self.last_profile.update(self._last_temporal_dispatch)
                self.last_profile["temporal_dispatches"] = [dict(self._last_temporal_dispatch)]
        else:
            self.last_profile = {}
            if not status_validated:
                wait_for_cuda_stream()
        if decode_outputs:
            output = self._decode(daily, scalars, status_validated=status_validated)
        else:
            if not status_validated:
                _require_available_held_valuation(scalars)
            output = {}
        if self.core_metric_mask:
            output["core_observations"] = self._core_output
        if self.collect_coin_fill_counts:
            output["coin_fill_counts"] = coin_fill_counts
        if profile:
            synchronize()
            self.last_profile["metric_decode_seconds"] = time.perf_counter() - finished
        return output


class MpsEmaAnchorMulticoinRunner(_MulticoinReplayRunner):
    """EMA Anchor parameter layout, packing and kernel dispatch."""

    supports_metal_tick_windows = True
    supports_cuda_tick_windows = True
    windowed_tick_fields = _METAL_WINDOWED_TICKS[:2]
    hsl_native_cache_enabled = False

    parameter_keys = EMA_ANCHOR_MULTICOIN_PARAM_KEYS
    coin_override_cols = EMA_ANCHOR_COIN_OVERRIDE_COLS
    coin_override_label = "EMA"
    coin_override_wel_column = EMA_ANCHOR_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN
    coin_override_cooldown_column = EMA_ANCHOR_COIN_OVERRIDE_COOLDOWN_COLUMN
    coin_override_hsl_start = EMA_ANCHOR_COIN_OVERRIDE_HSL_START_COLUMN
    coin_override_unstuck_start = EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_START_COLUMN

    def _prepare_coin_overrides(self, coin_overrides: np.ndarray) -> np.ndarray:
        return _scale_ema_multicoin_coin_overrides(
            coin_overrides, self.interval_minutes
        )

    def _pack_params(self, params: np.ndarray) -> np.ndarray:
        expected = len(EMA_ANCHOR_MULTICOIN_PARAM_KEYS)
        if params.ndim != 2 or params.shape[1] != expected:
            got = params.shape[1] if params.ndim == 2 else params.shape
            raise ValueError(
                f"expected multicoin EMA parameter matrix with {expected} columns, got {got}"
            )
        scaled = _scale_directional_minute_parameters(
            params,
            EMA_ANCHOR_MULTICOIN_PARAM_KEYS,
            sides=1,
            interval_minutes=self.interval_minutes,
            ranking_coin_counts=getattr(self, "rms_ranking_coin_counts", None),
            cooldown_coin_overrides=getattr(self, "rms_cooldown_coin_overrides", None),
            dynamic_wel_by_tradability=self.dynamic_wel_by_tradability,
            side_activation=tuple(self.side_activation[side] for side in
                                  (("long", "short") if self.replay_sides == 2 else (self.side,))),
        )
        packed = np.ascontiguousarray(scaled, dtype=np.float32)
        _preserve_ea_branch_signs(packed, np.asarray(scaled, dtype=np.float64), EMA_ANCHOR_MULTICOIN_PARAM_KEYS)
        return packed

    replay_kernel_name = "passivbot_ema_anchor_multicoin"
    cuda_dense_replay_block_size = 16
    replay_state_size_kernel_name = "passivbot_ema_multicoin_replay_state_bytes"

    def _temporal_replay_enabled(self):
        return (self.max_dispatch_candidate_bars is not None
                and self.native_factual_hsl)

    def _dispatch(
        self,
        library,
        params_mps,
        bootstrap_counts_mps,
        sizes,
        end_steps,
        daily,
        scalars,
        coin_fill_counts,
        *,
        batch_size: int,
        end_step_summary: tuple[int, int] | None = None,
    ) -> bool:
        kernel_args = (
            self.market_execution_ticks,
            self.bars,
            self.fill_ticks,
            self.touch_ticks,
            self.hour_log_ranges,
            self.coin_settings,
            *self.organillo_buffers,
            self.coin_overrides,
            params_mps,
            bootstrap_counts_mps,
            self.settings,
            _pack_replay_control(sizes, end_steps),
        )
        kernel_args += (
            daily,
            scalars,
            coin_fill_counts,
        )
        if self.core_metric_mask:
            kernel_args += (self._core_output,)
        if self.hsl_capacity:
            kernel_args += self._hsl_buffers(batch_size)
        return self._dispatch_replay(
            library, kernel_args, end_step_summary, batch_size=batch_size, scalars=scalars,
        )

    def _library_cache_call(self):
        return _ema_anchor_multicoin_shader_library, (
            self.dynamic_wel_by_tradability,
            getattr(self, "dispatch_hsl_disabled", False),
            self.cuda_coin_capacity,
            self.hsl_capacity,
            self.pnl_lookback_bars,
            self.mps_coin_capacity,
            getattr(self, "dispatch_unstuck_ema_enabled", True),
            int(bool(getattr(self, "hsl_fact_capacity", 0))),
            getattr(self, "native_factual_hsl", True),
            getattr(self, "dispatch_unstuck_enabled", True),
            self._compiled_side(),
            self._temporal_replay_enabled(),
            self._hsl_native_cache_capacity(),
            getattr(self, "exposure_rms_enabled", False),
            self.organillo_enabled,
            self.core_metric_mask, self.core_ew_half_life_days,
            bool(getattr(self, "_streamed_tick_paths", {})),
            bool(getattr(self, "compact_hourly_ranges", False)),
            self.cuda_global_replay_side_state and self._temporal_replay_enabled(),
            self.hip_replay_lanes if self._temporal_replay_enabled() else 1,
            getattr(self, "coin_overrides_absent", False),
            getattr(self, "dispatch_hsl_coin_scopes", True),
        )


class MpsEmaAnchorMulticoinFusedRunner(MpsEmaAnchorMulticoinRunner):
    """Persistent dual-side shared-account EMA Anchor runner on Apple MPS."""

    scalar_cols = MPS_MULTICOIN_FUSED_SCALAR_COLS
    replay_sides = 2
    replay_kernel_name = "passivbot_ema_anchor_multicoin_fused"
    replay_state_size_kernel_name = "passivbot_ema_multicoin_fused_replay_state_bytes"

    def __init__(
        self,
        run: ProxyRun,
        data: dict,
        *,
        long_coin_overrides: np.ndarray | None = None,
        short_coin_overrides: np.ndarray | None = None,
        forager_score_hysteresis: dict[str, float],
        loss_gate_enabled: bool,
        loss_gate_max_drawdown_fraction: float | None,
        collect_coin_fill_counts: bool = False,
        filter_by_min_effective_cost: dict[str, bool],
        side_activation: dict[str, bool],
        market_order_slippage_fraction: float = 0.0,
        market_orders_allowed: bool = False,
        market_order_near_touch_fraction: float = 0.001,
        hsl_panic_market_long: bool = False,
        hsl_panic_market_short: bool = False,
        hedge_mode: bool = True,
        dynamic_wel_by_tradability: bool = True,
        pnl_lookback_bars: int = 0,
        max_dispatch_candidate_bars: int | None = None,
        factual_hsl: bool = True,
        exposure_rms_enabled: bool = False,
        core_metric_mask: int = 0,
        core_ew_half_life_days: float = 180.0,
        interrupt_check=None,
        selection=None,
    ):
        super().__init__(
            run,
            data,
            side="long",
            coin_overrides=long_coin_overrides,
            forager_score_hysteresis=forager_score_hysteresis,
            loss_gate_enabled=loss_gate_enabled,
            loss_gate_max_drawdown_fraction=loss_gate_max_drawdown_fraction,
            collect_coin_fill_counts=collect_coin_fill_counts,
            filter_by_min_effective_cost=filter_by_min_effective_cost,
            side_activation=side_activation,
            market_order_slippage_fraction=market_order_slippage_fraction,
            market_orders_allowed=market_orders_allowed,
            market_order_near_touch_fraction=market_order_near_touch_fraction,
            hsl_panic_market=hsl_panic_market_long,
            dynamic_wel_by_tradability=dynamic_wel_by_tradability,
            pnl_lookback_bars=pnl_lookback_bars,
            max_dispatch_candidate_bars=max_dispatch_candidate_bars,
            factual_hsl=factual_hsl,
            exposure_rms_enabled=exposure_rms_enabled,
            core_metric_mask=core_metric_mask,
            core_ew_half_life_days=core_ew_half_life_days,
            selection=selection,
            interrupt_check=interrupt_check,
        )
        if short_coin_overrides is None:
            short_coin_overrides = np.full(
                (self.n_coins, self.coin_override_cols),
                np.nan,
                dtype=np.float32,
            )
        short_coin_overrides = np.asarray(short_coin_overrides, dtype=np.float64)
        expected_shape = (self.n_coins, self.coin_override_cols)
        if short_coin_overrides.shape != expected_shape:
            raise ValueError(
                "expected fused multicoin EMA short override matrix shaped "
                f"{expected_shape}, got {short_coin_overrides.shape}"
            )
        self._bootstrap_coin_overrides += (np.array(short_coin_overrides, dtype=np.float64, copy=True),)
        short_hsl_overrides = short_coin_overrides[
            :, EMA_ANCHOR_COIN_OVERRIDE_HSL_START_COLUMN
        ]
        self.coin_hsl_may_enable = bool(
            self.coin_hsl_may_enable
            or np.any(np.isfinite(short_hsl_overrides) & (short_hsl_overrides > 0.5))
        )
        self._coin_hsl_enabled_overrides += (short_hsl_overrides.copy(),)
        self.rms_ranking_coin_counts += (int(np.count_nonzero(
            short_coin_overrides[:, EMA_ANCHOR_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN] != 0.0
        )),)
        self.rms_cooldown_coin_overrides += (short_coin_overrides[:, [
            EMA_ANCHOR_COIN_OVERRIDE_COOLDOWN_COLUMN,
            self.coin_override_cols - 4, self.coin_override_cols - 3,
            self.coin_override_cols - 1, EMA_ANCHOR_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN,
        ]].copy(),)
        unstuck_start = EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_START_COLUMN
        self._unstuck_ema_overrides += (short_coin_overrides[:, [unstuck_start, unstuck_start + 1]].copy(),)
        self.coin_overrides_absent = (
            self.coin_overrides_absent and not bool(np.isfinite(short_coin_overrides).any())
        )
        self.short_coin_overrides = torch.as_tensor(
            self._prepare_coin_overrides(short_coin_overrides), device=gpu_device()
        )
        encoded_loss_gate_max_drawdown_fraction = _encode_loss_gate_policy(
            loss_gate_enabled, loss_gate_max_drawdown_fraction
        )
        market_order_slippage_fraction = float(market_order_slippage_fraction)
        market_order_near_touch_fraction = float(market_order_near_touch_fraction)
        liq_floor = max(0.0, run.starting_balance) * max(0.0, run.equity_floor_fraction)
        minimum_cost_filters = validate_minimum_cost_filters(filter_by_min_effective_cost)
        self.settings = torch.tensor(
            [
                run.starting_balance,
                liq_floor,
                run.interval_ms,
                0.0,
                self.forager_score_hysteresis["long"],
                encoded_loss_gate_max_drawdown_fraction,
                float(self.collect_coin_fill_counts),
                market_order_slippage_fraction,
                float(bool(hsl_panic_market_long)),
                float(bool(hsl_panic_market_short)),
                float(bool(hedge_mode)),
                float(bool(market_orders_allowed)),
                market_order_near_touch_fraction,
                float(minimum_cost_filters["long"]),
                0.0,  # Runtime factual-ring capacity; absent from compile identity.
                0.0,  # Internal factual evaluation control, independently of capture.
                float(self.loss_gate_enabled),  # Explicit gate activation.
                float(minimum_cost_filters["short"]),  # Fused side-policy ABI 2.
                float(self.side_activation["long"]),  # Fused activation ABI 1.
                float(self.side_activation["short"]),
                self.forager_score_hysteresis["short"],  # Fused hysteresis ABI 1.
            ],
            dtype=torch.float32,
            device=gpu_device(),
        )

    def _pack_params(self, params: np.ndarray) -> np.ndarray:
        expected = len(EMA_ANCHOR_MULTICOIN_PARAM_KEYS) * 2
        if params.ndim != 2 or params.shape[1] != expected:
            got = params.shape[1] if params.ndim == 2 else params.shape
            raise ValueError(
                "expected fused multicoin EMA parameter matrix with "
                f"{expected} columns, got {got}"
            )
        scaled = _scale_directional_minute_parameters(
            params,
            EMA_ANCHOR_MULTICOIN_PARAM_KEYS,
            sides=2,
            interval_minutes=self.interval_minutes,
            ranking_coin_counts=getattr(self, "rms_ranking_coin_counts", None),
            cooldown_coin_overrides=getattr(self, "rms_cooldown_coin_overrides", None),
            dynamic_wel_by_tradability=self.dynamic_wel_by_tradability,
            side_activation=tuple(self.side_activation[side] for side in
                                  (("long", "short") if self.replay_sides == 2 else (self.side,))),
        )
        packed = np.ascontiguousarray(scaled, dtype=np.float32)
        side_width = len(EMA_ANCHOR_MULTICOIN_PARAM_KEYS)
        _preserve_ea_branch_signs(
            packed.reshape(len(packed), 2, side_width),
            np.asarray(scaled, dtype=np.float64).reshape(len(packed), 2, side_width),
            EMA_ANCHOR_MULTICOIN_PARAM_KEYS,
        )
        return packed

    def _dispatch(
        self,
        library,
        params_mps,
        bootstrap_counts_mps,
        sizes,
        end_steps,
        daily,
        scalars,
        coin_fill_counts,
        *,
        batch_size: int,
        end_step_summary: tuple[int, int] | None = None,
    ) -> bool:
        kernel_args = (
            self.market_execution_ticks,
            self.bars,
            self.fill_ticks,
            self.touch_ticks,
            self.hour_log_ranges,
            self.coin_settings,
            *self.organillo_buffers,
            self.coin_overrides,
            self.short_coin_overrides,
            params_mps,
            bootstrap_counts_mps,
            self.settings,
            _pack_replay_control(sizes, end_steps),
        )
        kernel_args += (
            daily,
            scalars,
            coin_fill_counts,
        )
        if self.core_metric_mask:
            kernel_args += (self._core_output,)
        if self.hsl_capacity:
            kernel_args += self._hsl_buffers(batch_size)
        return self._dispatch_replay(
            library, kernel_args, end_step_summary, batch_size=batch_size, scalars=scalars,
        )

    def _decode(self, daily, scalars, *, status_validated=False) -> dict:
        return _decode_multicoin_fused_outputs(daily, scalars,
                             native_factual_hsl=getattr(self, "native_factual_hsl", True),
                             interval_ms=self.run_config.interval_ms,
                             status_validated=status_validated)






class MpsTrailingMartingaleMulticoinRunner(_MulticoinReplayRunner):
    """Persistent single-side multi-coin Trailing Martingale proxy on MPS."""

    hsl_native_coin_cache_enabled = False
    supports_metal_tick_windows = True
    supports_cuda_tick_windows = True

    replay_kernel_name = "passivbot_trailing_martingale_multicoin"
    replay_state_size_kernel_name = "passivbot_tm_multicoin_replay_state_bytes"
    replay_sides = 1
    cuda_whole_group_size = (32, 1, 1)

    parameter_keys = TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS
    coin_override_cols = TRAILING_MARTINGALE_COIN_OVERRIDE_COLS
    coin_override_label = "Trailing Martingale"
    decimal_coin_overrides = True
    coin_override_wel_column = TRAILING_MARTINGALE_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN
    coin_override_cooldown_column = TRAILING_MARTINGALE_COIN_OVERRIDE_COOLDOWN_COLUMN
    coin_override_hsl_start = TRAILING_MARTINGALE_COIN_OVERRIDE_HSL_START_COLUMN
    coin_override_unstuck_start = TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_START_COLUMN
    specialize_metal_coin_capacity = True

    def _prepare_coin_overrides(self, coin_overrides: np.ndarray) -> np.ndarray:
        scaled = _scale_tm_multicoin_coin_overrides(coin_overrides, self.interval_minutes)
        keys = [key for key, _ in TRAILING_MARTINGALE_COIN_OVERRIDE_PATHS]
        columns = [keys.index(key) for key in _TM_DECIMAL_KEYS]
        metadata = _tm_decimal_metadata(coin_overrides[:, columns]).reshape(len(scaled), -1)
        flags = _tm_modifier_masks(coin_overrides, keys, overrides=True)
        _preserve_tm_branch_signs(scaled, coin_overrides, keys)
        return np.ascontiguousarray(np.concatenate((scaled, metadata, flags), axis=1), dtype=np.float32)

    def __init__(
        self,
        run: ProxyRun,
        data: dict,
        *,
        side: str,
        coin_overrides: np.ndarray | None = None,
        forager_score_hysteresis: dict[str, float],
        loss_gate_enabled: bool,
        loss_gate_max_drawdown_fraction: float | None,
        collect_coin_fill_counts: bool = False,
        filter_by_min_effective_cost: dict[str, bool],
        side_activation: dict[str, bool],
        market_order_slippage_fraction: float = 0.0,
        market_orders_allowed: bool = False,
        market_order_near_touch_fraction: float = 0.001,
        hsl_panic_market: bool = False,
        dynamic_wel_by_tradability: bool = True,
        pnl_lookback_bars: int = 0,
        max_dispatch_candidate_bars: int | None = None,
        factual_hsl: bool = True,
        exposure_rms_enabled: bool = False,
        core_metric_mask: int = 0,
        core_ew_half_life_days: float = 180.0,
        interrupt_check=None,
        selection=None,
    ):
        self.loss_gate_specialization = True
        super().__init__(
            run,
            data,
            side=side,
            coin_overrides=coin_overrides,
            forager_score_hysteresis=forager_score_hysteresis,
            loss_gate_enabled=loss_gate_enabled,
            loss_gate_max_drawdown_fraction=loss_gate_max_drawdown_fraction,
            collect_coin_fill_counts=collect_coin_fill_counts,
            filter_by_min_effective_cost=filter_by_min_effective_cost,
            side_activation=side_activation,
            market_order_slippage_fraction=market_order_slippage_fraction,
            market_orders_allowed=market_orders_allowed,
            market_order_near_touch_fraction=market_order_near_touch_fraction,
            hsl_panic_market=hsl_panic_market,
            dynamic_wel_by_tradability=dynamic_wel_by_tradability,
            pnl_lookback_bars=pnl_lookback_bars,
            max_dispatch_candidate_bars=max_dispatch_candidate_bars,
            factual_hsl=factual_hsl,
            exposure_rms_enabled=exposure_rms_enabled,
            core_metric_mask=core_metric_mask,
            core_ew_half_life_days=core_ew_half_life_days,
            selection=selection,
            interrupt_check=interrupt_check,
        )

        self.precise_twel = (
            self.replay_sides == 1 and not market_orders_allowed and gpu_vendor(torch) == "nvidia"
        )
        if self.precise_twel:
            terms = np.asarray(data["passive_cost_terms"], dtype=np.float64)
            if (terms.shape != (self.n_coins, 2) or not np.isfinite(terms).all()
                    or np.any(terms[:, 0] <= 0.0)):
                raise ValueError("Invalid passive exposure cost metadata")
            # Preserve the shared 15-column view. Only this specialization reads
            # the appended binary64 words, including the original account seed.
            tail = np.append(terms, run.starting_balance).view(np.float32)
            self.coin_settings = torch.cat((
                self.coin_settings.flatten(), torch.as_tensor(tail, device=self.bars.device),
            ))

    def _pack_params(self, params: np.ndarray) -> np.ndarray:
        expected = len(TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS)
        if params.ndim != 2 or params.shape[1] != expected:
            got = params.shape[1] if params.ndim == 2 else params.shape
            raise ValueError(
                "expected multicoin Trailing Martingale parameter matrix with "
                f"{expected} columns, got {got}"
            )
        scaled = _scale_directional_minute_parameters(
            params,
            TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS,
            sides=1,
            interval_minutes=self.interval_minutes,
            ranking_coin_counts=getattr(self, "rms_ranking_coin_counts", None),
            cooldown_coin_overrides=getattr(self, "rms_cooldown_coin_overrides", None),
            dynamic_wel_by_tradability=self.dynamic_wel_by_tradability,
                side_activation=tuple(self.side_activation[side] for side in
                                      (("long", "short") if self.replay_sides == 2 else (self.side,))),
        )
        matrix = _pack_tm_parameter_matrix(
            scaled, TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS, sides=1
        )
        if getattr(self, "precise_twel", False):
            columns = [self.parameter_keys.index(key) for key in
                       ("total_wallet_exposure_limit_ratio", "twel_enforcer_threshold_ratio")]
            limits = np.ascontiguousarray(scaled[:, columns], dtype=np.float64)
            matrix = np.concatenate((matrix, limits.view(np.float32)), axis=1)
        return matrix

    def _library_cache_call(self):
        args = (
            self.dynamic_wel_by_tradability,
            self.max_dispatch_candidate_bars is not None,
            self.cuda_coin_capacity,
            self.hsl_capacity,
            self.pnl_lookback_bars,
            self.mps_coin_capacity,
            self.loss_gate_specialization and not self.loss_gate_enabled,
            getattr(self, "dispatch_unstuck_ema_enabled", True),
            int(bool(getattr(self, "hsl_fact_capacity", 0))),
            getattr(self, "native_factual_hsl", True),
            getattr(self, "dispatch_unstuck_enabled", True),
            self._compiled_side(),
            self._hsl_native_cache_capacity(),
            getattr(self, "exposure_rms_enabled", False),
            getattr(self, "coin_overrides_absent", False),
            bool(self._hsl_native_cache_capacity() and self._hsl_native_coin_cache_selected()),
            self.organillo_enabled,
            bool(getattr(self, "_streamed_tick_paths", {})),
            bool(getattr(self, "compact_hourly_ranges", False)),
            self.core_metric_mask, self.core_ew_half_life_days,
            self.cuda_global_replay_side_state and self._temporal_replay_enabled(),
            self.hip_replay_lanes if self._temporal_replay_enabled() else 1,
            getattr(self, "dispatch_hsl_disabled", False),
            getattr(self, "dispatch_hsl_coin_scopes", True),
            getattr(self, "precise_twel", False),
        )
        return _trailing_martingale_multicoin_shader_library, args

    def _dispatch(
        self,
        library,
        params_mps,
        bootstrap_counts_mps,
        sizes,
        end_steps,
        daily,
        scalars,
        coin_fill_counts,
        *,
        batch_size: int,
        end_step_summary: tuple[int, int] | None = None,
    ) -> bool:
        kernel_args = (
            self.market_execution_ticks,
            self.bars,
            self.fill_ticks,
            self.touch_ticks,
            self.touch_nearest_ticks,
            self.touch_min_qty_bits,
            self.touch_min_qty_relation,
            self.hour_log_ranges,
            self.coin_settings,
            *self.organillo_buffers,
            self.coin_overrides,
            params_mps,
            bootstrap_counts_mps,
            self.settings,
            _pack_replay_control(sizes, end_steps),
        )
        kernel_args += (
            daily,
            scalars,
            coin_fill_counts,
        )
        if self.core_metric_mask:
            kernel_args += (self._core_output,)
        if self.hsl_capacity:
            kernel_args += self._hsl_buffers(batch_size)
        return self._dispatch_replay(
            library, kernel_args, end_step_summary, batch_size=batch_size, scalars=scalars,
        )



class MpsTrailingMartingaleMulticoinFusedRunner(MpsTrailingMartingaleMulticoinRunner):
    """Persistent dual-side shared-account Trailing Martingale runner on MPS."""

    replay_kernel_name = "passivbot_trailing_martingale_multicoin_fused"
    replay_state_size_kernel_name = "passivbot_tm_multicoin_fused_replay_state_bytes"
    replay_sides = 2

    scalar_cols = MPS_MULTICOIN_FUSED_SCALAR_COLS

    def __init__(
        self,
        run: ProxyRun,
        data: dict,
        *,
        long_coin_overrides: np.ndarray | None = None,
        short_coin_overrides: np.ndarray | None = None,
        forager_score_hysteresis: dict[str, float],
        loss_gate_enabled: bool,
        loss_gate_max_drawdown_fraction: float | None,
        collect_coin_fill_counts: bool = False,
        filter_by_min_effective_cost: dict[str, bool],
        side_activation: dict[str, bool],
        market_order_slippage_fraction: float = 0.0,
        market_orders_allowed: bool = False,
        market_order_near_touch_fraction: float = 0.001,
        hsl_panic_market_long: bool = False,
        hsl_panic_market_short: bool = False,
        hedge_mode: bool = True,
        dynamic_wel_by_tradability: bool = True,
        pnl_lookback_bars: int = 0,
        max_dispatch_candidate_bars: int | None = None,
        factual_hsl: bool = True,
        exposure_rms_enabled: bool = False,
        core_metric_mask: int = 0,
        core_ew_half_life_days: float = 180.0,
        interrupt_check=None,
        selection=None,
    ):
        super().__init__(
            run,
            data,
            side="long",
            coin_overrides=long_coin_overrides,
            forager_score_hysteresis=forager_score_hysteresis,
            loss_gate_enabled=loss_gate_enabled,
            loss_gate_max_drawdown_fraction=loss_gate_max_drawdown_fraction,
            collect_coin_fill_counts=collect_coin_fill_counts,
            filter_by_min_effective_cost=filter_by_min_effective_cost,
            side_activation=side_activation,
            market_order_slippage_fraction=market_order_slippage_fraction,
            market_orders_allowed=market_orders_allowed,
            market_order_near_touch_fraction=market_order_near_touch_fraction,
            hsl_panic_market=hsl_panic_market_long,
            dynamic_wel_by_tradability=dynamic_wel_by_tradability,
            pnl_lookback_bars=pnl_lookback_bars,
            max_dispatch_candidate_bars=max_dispatch_candidate_bars,
            factual_hsl=factual_hsl,
            exposure_rms_enabled=exposure_rms_enabled,
            core_metric_mask=core_metric_mask,
            core_ew_half_life_days=core_ew_half_life_days,
            selection=selection,
            interrupt_check=interrupt_check,
        )
        if short_coin_overrides is None:
            short_coin_overrides = np.full(
                (self.n_coins, self.coin_override_cols),
                np.nan,
                dtype=np.float32,
            )
        short_coin_overrides = np.asarray(short_coin_overrides, dtype=np.float64)
        expected_shape = (self.n_coins, self.coin_override_cols)
        if short_coin_overrides.shape != expected_shape:
            raise ValueError(
                "expected fused multicoin Trailing Martingale short override "
                f"matrix shaped {expected_shape}, got {short_coin_overrides.shape}"
            )
        self._bootstrap_coin_overrides += (np.array(short_coin_overrides, dtype=np.float64, copy=True),)
        short_hsl_overrides = short_coin_overrides[:, TRAILING_MARTINGALE_COIN_OVERRIDE_HSL_START_COLUMN]
        self.coin_hsl_may_enable = bool(self.coin_hsl_may_enable or np.any(
            np.isfinite(short_hsl_overrides) & (short_hsl_overrides > 0.5)))
        self._coin_hsl_enabled_overrides += (short_hsl_overrides.copy(),)
        self.rms_ranking_coin_counts += (int(np.count_nonzero(
            short_coin_overrides[:, TRAILING_MARTINGALE_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN] != 0.0
        )),)
        self.rms_cooldown_coin_overrides += (short_coin_overrides[:, [
            TRAILING_MARTINGALE_COIN_OVERRIDE_COOLDOWN_COLUMN,
            self.coin_override_cols - 4, self.coin_override_cols - 3,
            self.coin_override_cols - 1, TRAILING_MARTINGALE_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN,
        ]].copy(),)
        unstuck_start = TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_START_COLUMN
        self._unstuck_ema_overrides += (short_coin_overrides[:, [unstuck_start, unstuck_start + 1]].copy(),)
        prepared_overrides = self._prepare_coin_overrides(short_coin_overrides)
        self.coin_overrides_absent = (
            self.coin_overrides_absent and not bool(np.isfinite(short_coin_overrides).any())
        )
        self.short_coin_overrides = torch.as_tensor(prepared_overrides, device=gpu_device())
        encoded_loss_gate_max_drawdown_fraction = _encode_loss_gate_policy(
            loss_gate_enabled, loss_gate_max_drawdown_fraction
        )
        liq_floor = max(0.0, run.starting_balance) * max(0.0, run.equity_floor_fraction)
        minimum_cost_filters = validate_minimum_cost_filters(filter_by_min_effective_cost)
        self.settings = torch.tensor(
            [
                run.starting_balance,
                liq_floor,
                run.interval_ms,
                0.0,
                self.forager_score_hysteresis["long"],
                encoded_loss_gate_max_drawdown_fraction,
                float(self.collect_coin_fill_counts),
                float(market_order_slippage_fraction),
                float(bool(hsl_panic_market_long)),
                float(bool(hsl_panic_market_short)),
                float(bool(hedge_mode)),
                float(bool(market_orders_allowed)),
                float(market_order_near_touch_fraction),
                float(minimum_cost_filters["long"]),
                0.0,  # Runtime factual-ring capacity; absent from compile identity.
                0.0,  # Internal factual evaluation control, independently of capture.
                float(self.loss_gate_enabled),  # Explicit gate activation.
                float(minimum_cost_filters["short"]),  # Fused side-policy ABI 2.
                float(self.side_activation["long"]),  # Fused activation ABI 1.
                float(self.side_activation["short"]),
                self.forager_score_hysteresis["short"],  # Fused hysteresis ABI 1.
            ],
            dtype=torch.float32,
            device=gpu_device(),
        )

    def _pack_params(self, params: np.ndarray) -> np.ndarray:
        expected = len(TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS) * 2
        if params.ndim != 2 or params.shape[1] != expected:
            got = params.shape[1] if params.ndim == 2 else params.shape
            raise ValueError(
                "expected fused multicoin Trailing Martingale parameter matrix "
                f"with {expected} columns, got {got}"
            )
        scaled = _scale_directional_minute_parameters(
            params,
            TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS,
            sides=2,
            interval_minutes=self.interval_minutes,
            ranking_coin_counts=getattr(self, "rms_ranking_coin_counts", None),
            cooldown_coin_overrides=getattr(self, "rms_cooldown_coin_overrides", None),
            dynamic_wel_by_tradability=self.dynamic_wel_by_tradability,
                side_activation=tuple(self.side_activation[side] for side in
                                      (("long", "short") if self.replay_sides == 2 else (self.side,))),
        )
        return _pack_tm_parameter_matrix(
            scaled, TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS, sides=2
        )

    def _dispatch(
        self,
        library,
        params_mps,
        bootstrap_counts_mps,
        sizes,
        end_steps,
        daily,
        scalars,
        coin_fill_counts,
        *,
        batch_size: int,
        end_step_summary: tuple[int, int] | None = None,
    ) -> bool:
        kernel_args = (
            self.market_execution_ticks,
            self.bars,
            self.fill_ticks,
            self.touch_ticks,
            self.touch_nearest_ticks,
            self.touch_min_qty_bits,
            self.touch_min_qty_relation,
            self.hour_log_ranges,
            self.coin_settings,
            *self.organillo_buffers,
            self.coin_overrides,
            self.short_coin_overrides,
            params_mps,
            bootstrap_counts_mps,
            self.settings,
            _pack_replay_control(sizes, end_steps),
        )
        kernel_args += (
            daily,
            scalars,
            coin_fill_counts,
        )
        if self.core_metric_mask:
            kernel_args += (self._core_output,)
        if self.hsl_capacity:
            kernel_args += self._hsl_buffers(batch_size)
        return self._dispatch_replay(
            library, kernel_args, end_step_summary, batch_size=batch_size, scalars=scalars,
        )

    def _decode(self, daily, scalars, *, status_validated=False) -> dict:
        return _decode_multicoin_fused_outputs(daily, scalars,
                             native_factual_hsl=getattr(self, "native_factual_hsl", True),
                             interval_ms=self.run_config.interval_ms,
                             status_validated=status_validated)
