from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config.validate import validate_limit_order_fill_buffer_fraction

GAP_BINS = 512
GAP_MAX_MINUTES = 4_000_000.0
MPS_MULTICOIN_MAX_COINS = 64
MARKET_EXECUTION_TICKS_ABI = 1
FORAGER_HYSTERESIS_ABI = 1
EMA_ANCHOR_PRICE_EMA = "compensated_f32_v1"
# Bound both temporal launch duration and per-candidate replay-state allocation.
MPS_TM_MULTICOIN_CHUNK_BARS = 8192
MPS_TM_MULTICOIN_CHUNK_CANDIDATES = 1024
MPS_MAX_BATCH_CANDIDATES = 4096
MPS_MAX_INITIAL_BATCH_CANDIDATES = 3072
CUDA_TM_MULTICOIN_CHUNK_CANDIDATES = 1024
CUDA_MAX_BATCH_CANDIDATES = 8192
CUDA_MAX_PACKED_REPLAY_THREADS = 8
CUDA_PACKED_REPLAY_MIN_BLOCKS = 128
CUDA_PACKED_REPLAY_BLOCKS_PER_SM = 2
CUDA_MAX_INITIAL_BATCH_CANDIDATES = 256
MAX_INITIAL_REPLAY_BARS = 128
ROCM_MAX_BATCH_CANDIDATES = 2048
ROCM_MAX_INITIAL_CHUNK_BARS = 8192
ROCM_TM_MULTICOIN_CHUNK_CANDIDATE_STEPS = 8_388_608
ROCM_MAX_INITIAL_BATCH_CANDIDATES = 512
CUDA_FACTUAL_HSL_REPLAY_CHUNK_BARS = 128
MPS_TM_MULTICOIN_CHUNK_CANDIDATE_STEPS = 2_097_152
HSL_SIGNAL_MODES = {"portfolio", "pside", "coin"}


def cuda_packed_replay_min_blocks(sm_count: int) -> int:
    """Minimum packed CUDA blocks needed to cover the device with two waves."""
    if isinstance(sm_count, bool):
        raise ValueError("CUDA MultiProcessorCount must be a positive integer")
    try:
        count = operator.index(sm_count)
    except TypeError as exc:
        raise ValueError("CUDA MultiProcessorCount must be a positive integer") from exc
    if count < 1:
        raise ValueError("CUDA MultiProcessorCount must be a positive integer")
    return max(CUDA_PACKED_REPLAY_MIN_BLOCKS, CUDA_PACKED_REPLAY_BLOCKS_PER_SM * count)


from config.universe import get_side_universe_sources

def validate_hsl_signal_topology(
    signal_mode: str,
    *,
    coin_count: int,
    enabled_side_count: int,
    shared_account_controller: bool = False,
) -> None:
    """Fail closed unless the selected HSL scope has the state it requires."""

    if signal_mode not in HSL_SIGNAL_MODES:
        raise ValueError(
            "GPU HSL requires bot.portfolio.risk.hsl.scope to be coin, position_side, or "
            f"portfolio; got {signal_mode!r}"
        )
    if coin_count > 1:
        if (
            enabled_side_count > 1
            and signal_mode != "pside"
            and not shared_account_controller
        ):
            raise ValueError(
                "GPU dual-side multi-coin HSL currently supports only position_side "
                "signal mode; coin requires a shared-balance denominator and "
                "portfolio requires one cross-side episode controller"
            )
        return






# Appended to the existing ABI so legacy parameter offsets stay stable.
ADAPTIVE_PARAM_KEYS = (
    "entry_cooldown_min_duration_minutes",
    "entry_cooldown_max_duration_minutes",
    "entry_cooldown_exposure_weight",
    "entry_cooldown_adverse_weight",
    "rms_directionality_ema_span_minutes",
    "forager_score_weights_rms_directionality",
    "rms_directionality_window",
)
ADAPTIVE_OVERRIDE_KEYS = ADAPTIVE_PARAM_KEYS[:4]


def adaptive_params(bot: dict) -> dict:
    """Encode canonical Rust payload leaves; -1 represents an absent ceiling."""
    from passivbot_rust import RMS_WARMUP_SPAN_MULTIPLIER

    weights = bot.get("entry_cooldown_weights_minutes", {})
    span = float(bot.get("rms_directionality_ema_span_minutes", 60.0))
    maximum = bot.get("entry_cooldown_max_duration_minutes")
    return dict(
        zip(
            ADAPTIVE_PARAM_KEYS,
            (
                float(bot.get("entry_cooldown_min_duration_minutes", 0.0)),
                -1.0 if maximum is None else float(maximum),
                float(weights.get("exposure_ratio", 0.0)),
                float(weights.get("adverse_directionality", 0.0)),
                span,
                float(bot.get("forager_score_weights", {}).get("rms_directionality", 0.0)),
                float(math.ceil(RMS_WARMUP_SPAN_MULTIPLIER * span)),
            ),
        )
    )


EMA_ANCHOR_PARAM_KEYS = (
    "base_qty_fraction",
    "ema_span_0_minutes",
    "ema_span_1_minutes",
    "entry_qty_exposure_coefficient",
    "offset_base",
    "inventory_offset_exposure_coefficient",
    "offset_log_range_1h_slope",
    "offset_log_range_1m_slope",
    "offset_log_range_ema_span_1h_candles",
    "offset_log_range_ema_span_minutes",
    "entry_cooldown_minutes",
    "total_wallet_exposure_limit_ratio",
)

EXPOSURE_PARAM_KEYS = (
    "we_excess_allowance_fraction",
    "hsl_scale_budget_with_excess_allowance",
    "twel_entry_gate_enabled",
    "twel_enforcer_threshold_ratio",
)

POSITION_EXPOSURE_ENFORCER_PARAM_KEYS = (
    "wel_enforcer_enabled",
    "wel_enforcer_threshold_ratio",
)

TOTAL_EXPOSURE_ENFORCER_PARAM_KEYS = ("twel_enforcer_enabled",)

UNSTUCK_PARAM_KEYS = (
    "unstuck_enabled",
    "unstuck_ema_gating_enabled",
    "reserved_unstuck_sizing_slot",
    "unstuck_ema_distance_fraction",
    "unstuck_loss_allowance_fraction",
    "unstuck_exposure_trigger_ratio",
)

UNSTUCK_EMA_PARAM_KEYS = ("unstuck_ema_span_0_minutes", "unstuck_ema_span_1_minutes")
# Coupling binds each destination to the active strategy's canonical source ID.
COUPLED_UNSTUCK_EMA_SOURCE_KEYS = {
    "trailing_martingale": {
        "unstuck_ema_span_0_minutes": "entry_ema_span_0_minutes",
        "unstuck_ema_span_1_minutes": "entry_ema_span_1_minutes",
    },
    "ema_anchor": {
        "unstuck_ema_span_0_minutes": "ema_span_0_minutes",
        "unstuck_ema_span_1_minutes": "ema_span_1_minutes",
    },
}


GLOBAL_RISK_PARAM_KEYS = (
    "realized_loss_memory_ema_span_minutes",
    "loss_gate_max_drawdown_fraction",
)
RESERVED_RISK_PARAM_KEYS = ("reserved_unstuck_sizing_slot",)

HSL_PARAM_KEYS = (
    "hsl_enabled",
    "hsl_drawdown_threshold_fraction",
    "hsl_drawdown_fraction_ema_span_minutes",
    "hsl_cooldown_ms_lo",
    "hsl_memory_ema_span_minutes",
    "hsl_signal_mode",
    "hsl_cooldown_ms_hi",
)

HSL_COIN_OVERRIDE_PATHS = (
    ("hsl_enabled", ("enabled",)),
    ("hsl_drawdown_threshold_fraction", ("drawdown_threshold_fraction",)),
    ("hsl_drawdown_fraction_ema_span_minutes", ("drawdown_fraction_ema_span_minutes",)),
    ("hsl_cooldown_ms_lo", ("cooldown_after_red_minutes",)),
    ("hsl_cooldown_ms_hi", ("cooldown_after_red_minutes",)),
    ("hsl_panic_market", ("panic_close_order_type",)),
    ("hsl_memory_ema_span_minutes", ("memory_ema_span_minutes",)),
    ("hsl_scale_budget_with_excess_allowance", ("scale_budget_with_excess_allowance",)),
)

EMA_ANCHOR_COIN_OVERRIDE_STRATEGY_KEYS = tuple(EMA_ANCHOR_PARAM_KEYS[:-2])
EMA_ANCHOR_COIN_OVERRIDE_COOLDOWN_COLUMN = len(EMA_ANCHOR_COIN_OVERRIDE_STRATEGY_KEYS)
EMA_ANCHOR_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN = (
    EMA_ANCHOR_COIN_OVERRIDE_COOLDOWN_COLUMN + 1
)
EMA_ANCHOR_COIN_OVERRIDE_ALLOWANCE_FRACTION_COLUMN = (
    EMA_ANCHOR_COIN_OVERRIDE_COOLDOWN_COLUMN + 2
)
EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_START_COLUMN = (
    EMA_ANCHOR_COIN_OVERRIDE_COOLDOWN_COLUMN + 3
)
EMA_ANCHOR_COIN_OVERRIDE_HSL_START_COLUMN = (
    EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_START_COLUMN + 6
)
EMA_ANCHOR_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN = (
    EMA_ANCHOR_COIN_OVERRIDE_HSL_START_COLUMN + len(HSL_COIN_OVERRIDE_PATHS)
)
EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN = (
    EMA_ANCHOR_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN + 1
)
EMA_ANCHOR_COIN_OVERRIDE_ADAPTIVE_START = (
    EMA_ANCHOR_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN + len(UNSTUCK_EMA_PARAM_KEYS)
)
EMA_ANCHOR_COIN_OVERRIDE_COLS = EMA_ANCHOR_COIN_OVERRIDE_ADAPTIVE_START + len(
    ADAPTIVE_OVERRIDE_KEYS
)


def encode_hsl_panic_order_type(value, *, field_name: str) -> float:
    if not isinstance(value, str):
        raise TypeError(f"GPU HSL requires {field_name} to be a string")
    if value not in {"limit", "market"}:
        raise ValueError(
            f"GPU HSL requires {field_name} to be limit or market, got " f"{value!r}"
        )
    return float(value == "market")


MULTICOIN_TOTAL_EXPOSURE_ENFORCER_PARAM_KEYS = (
    *TOTAL_EXPOSURE_ENFORCER_PARAM_KEYS,
    "twel_enforcer_reduce_portfolio",
)



EMA_ANCHOR_MULTICOIN_PARAM_KEYS = (
    *EMA_ANCHOR_PARAM_KEYS,
    "forager_volume_ema_span_minutes",
    "forager_log_range_ema_span_minutes",
    "forager_score_weights_volume",
    "forager_score_weights_ema_readiness",
    "forager_score_weights_log_range",
    "n_positions",
    *EXPOSURE_PARAM_KEYS,
    *MULTICOIN_TOTAL_EXPOSURE_ENFORCER_PARAM_KEYS,
    *UNSTUCK_PARAM_KEYS,
    *HSL_PARAM_KEYS,
    *UNSTUCK_EMA_PARAM_KEYS,
    *ADAPTIVE_PARAM_KEYS,
    *GLOBAL_RISK_PARAM_KEYS,
)

TRAILING_MARTINGALE_PARAM_KEYS = (
    "entry_ema_span_0_minutes",
    "entry_ema_span_1_minutes",
    "log_range_ema_span_1h_candles",
    "log_range_ema_span_minutes",
    "entry_reentry_qty_multiplier",
    "entry_initial_ema_distance_fraction",
    "entry_initial_qty_fraction",
    "entry_threshold_base",
    "entry_threshold_exposure_ratio_slope",
    "entry_threshold_log_range_1h_slope",
    "entry_threshold_log_range_1m_slope",
    "entry_retracement_base",
    "entry_retracement_exposure_ratio_slope",
    "entry_retracement_log_range_1h_slope",
    "entry_retracement_log_range_1m_slope",
    "close_qty_fraction",
    "close_threshold_base",
    "close_threshold_exposure_ratio_slope",
    "close_threshold_log_range_1h_slope",
    "close_threshold_log_range_1m_slope",
    "close_retracement_base",
    "close_retracement_log_range_1h_slope",
    "close_retracement_log_range_1m_slope",
    "entry_cooldown_minutes",
    "total_wallet_exposure_limit_ratio",
    "gate_initial",
    "gate_reentry",
)


TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS = (
    *TRAILING_MARTINGALE_PARAM_KEYS,
    "forager_volume_ema_span_minutes",
    "forager_log_range_ema_span_minutes",
    "forager_score_weights_volume",
    "forager_score_weights_ema_readiness",
    "forager_score_weights_log_range",
    "n_positions",
    *EXPOSURE_PARAM_KEYS,
    *POSITION_EXPOSURE_ENFORCER_PARAM_KEYS,
    *MULTICOIN_TOTAL_EXPOSURE_ENFORCER_PARAM_KEYS,
    *UNSTUCK_PARAM_KEYS,
    *HSL_PARAM_KEYS,
    *UNSTUCK_EMA_PARAM_KEYS,
    *ADAPTIVE_PARAM_KEYS,
    *GLOBAL_RISK_PARAM_KEYS,
)

TRAILING_MARTINGALE_COIN_OVERRIDE_PATHS = (
    ("entry_ema_span_0_minutes", ("entry", "ema_span_0_minutes")),
    ("entry_ema_span_1_minutes", ("entry", "ema_span_1_minutes")),
    ("log_range_ema_span_1h_candles", ("log_range_ema_span_1h_candles",)),
    ("log_range_ema_span_minutes", ("log_range_ema_span_minutes",)),
    ("entry_reentry_qty_multiplier", ("entry", "reentry_qty_multiplier")),
    ("entry_initial_ema_distance_fraction", ("entry", "initial_ema_distance_fraction")),
    ("entry_initial_qty_fraction", ("entry", "initial_qty_fraction")),
    ("entry_threshold_base", ("entry", "threshold_base")),
    ("entry_threshold_exposure_ratio_slope", ("entry", "threshold_exposure_ratio_slope")),
    (
        "entry_threshold_log_range_1h_slope",
        ("entry", "threshold_log_range_1h_slope"),
    ),
    (
        "entry_threshold_log_range_1m_slope",
        ("entry", "threshold_log_range_1m_slope"),
    ),
    ("entry_retracement_base", ("entry", "retracement_base")),
    ("entry_retracement_exposure_ratio_slope", ("entry", "retracement_exposure_ratio_slope")),
    (
        "entry_retracement_log_range_1h_slope",
        ("entry", "retracement_log_range_1h_slope"),
    ),
    (
        "entry_retracement_log_range_1m_slope",
        ("entry", "retracement_log_range_1m_slope"),
    ),
    ("close_qty_fraction", ("close", "qty_fraction")),
    ("close_threshold_base", ("close", "threshold_base")),
    ("close_threshold_exposure_ratio_slope", ("close", "threshold_exposure_ratio_slope")),
    (
        "close_threshold_log_range_1h_slope",
        ("close", "threshold_log_range_1h_slope"),
    ),
    (
        "close_threshold_log_range_1m_slope",
        ("close", "threshold_log_range_1m_slope"),
    ),
    ("close_retracement_base", ("close", "retracement_base")),
    (
        "close_retracement_log_range_1h_slope",
        ("close", "retracement_log_range_1h_slope"),
    ),
    (
        "close_retracement_log_range_1m_slope",
        ("close", "retracement_log_range_1m_slope"),
    ),
)

TRAILING_MARTINGALE_GATE_MODE_OVERRIDE_PATH = ("entry", "ema_gate_mode")
TRAILING_MARTINGALE_COIN_OVERRIDE_COOLDOWN_COLUMN = len(
    TRAILING_MARTINGALE_COIN_OVERRIDE_PATHS
)
TRAILING_MARTINGALE_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_COOLDOWN_COLUMN + 1
)
TRAILING_MARTINGALE_COIN_OVERRIDE_ALLOWANCE_FRACTION_COLUMN = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_WALLET_EXPOSURE_LIMIT_RATIO_COLUMN + 1
)
TRAILING_MARTINGALE_COIN_OVERRIDE_WEL_ENFORCER_ENABLED_COLUMN = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_ALLOWANCE_FRACTION_COLUMN + 1
)
TRAILING_MARTINGALE_COIN_OVERRIDE_WEL_ENFORCER_THRESHOLD_RATIO_COLUMN = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_WEL_ENFORCER_ENABLED_COLUMN + 1
)
TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_START_COLUMN = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_WEL_ENFORCER_THRESHOLD_RATIO_COLUMN + 1
)
TRAILING_MARTINGALE_COIN_OVERRIDE_HSL_START_COLUMN = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_START_COLUMN + 6
)
TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_INITIAL_COLUMN = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_HSL_START_COLUMN + len(HSL_COIN_OVERRIDE_PATHS)
)
TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_REENTRY_COLUMN = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_INITIAL_COLUMN + 1
)
TRAILING_MARTINGALE_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_GATE_REENTRY_COLUMN + 1
)
TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_FORCED_ACTIVE_COLUMN + 1
)
TRAILING_MARTINGALE_COIN_OVERRIDE_ADAPTIVE_START = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_UNSTUCK_EMA_START_COLUMN
    + len(UNSTUCK_EMA_PARAM_KEYS)
)
TRAILING_MARTINGALE_COIN_OVERRIDE_COLS = (
    TRAILING_MARTINGALE_COIN_OVERRIDE_ADAPTIVE_START + len(ADAPTIVE_OVERRIDE_KEYS)
)


def encode_tm_retracement_base(value) -> np.float32:
    """Pack a TM retracement base without losing its recursive/trailing mode."""

    value = float(value)
    if not math.isfinite(value) or abs(value) > float(np.finfo(np.float32).max):
        raise ValueError(
            "Trailing Martingale retracement_base must be finite and "
            "representable as float32"
        )
    encoded = np.float32(value)
    if value > 0.0 and encoded == np.float32(0.0):
        # Rust selects trailing mode from the float64 sign. Preserve that mode
        # in Metal even when an extremely small positive magnitude underflows
        # during float32 packing. The smallest normal is used because GPU
        # arithmetic may flush subnormal values to zero.
        encoded = np.float32(np.finfo(np.float32).tiny)
    return encoded




def flatten_trailing_martingale_params(strategy: dict, risk: dict) -> dict:
    """Flatten Rust's nested TM payload into the Metal row contract."""

    entry = strategy.get("entry", {})
    close = strategy.get("close", {})
    mode = str(entry.get("ema_gate_mode", "all")).strip().lower()
    if mode not in {"disabled", "all", "initial", "reentry"}:
        raise ValueError(
            f"unsupported trailing_martingale entry.ema_gate_mode={mode!r}"
        )
    flattened = {
        "entry_ema_span_0_minutes": entry.get("ema_span_0_minutes"),
        "entry_ema_span_1_minutes": entry.get("ema_span_1_minutes"),
        "log_range_ema_span_1h_candles": strategy.get("log_range_ema_span_1h_candles"),
        "log_range_ema_span_minutes": strategy.get("log_range_ema_span_minutes"),
        "entry_cooldown_minutes": float(
            risk.get(
                "risk_entry_cooldown_minutes",
                risk.get("entry_cooldown_minutes", 0.0),
            )
            or 0.0
        ),
        "total_wallet_exposure_limit_ratio": float(risk["total_wallet_exposure_limit_ratio"]),
        "gate_initial": float(mode in {"all", "initial"}),
        "gate_reentry": float(mode in {"all", "reentry"}),
    }
    for prefix, values, keys in (
        (
            "entry",
            entry,
            (
                "reentry_qty_multiplier",
                "initial_ema_distance_fraction",
                "initial_qty_fraction",
                "threshold_base",
                "threshold_exposure_ratio_slope",
                "threshold_log_range_1h_slope",
                "threshold_log_range_1m_slope",
                "retracement_base",
                "retracement_exposure_ratio_slope",
                "retracement_log_range_1h_slope",
                "retracement_log_range_1m_slope",
            ),
        ),
        (
            "close",
            close,
            (
                "qty_fraction",
                "threshold_base",
                "threshold_exposure_ratio_slope",
                "threshold_log_range_1h_slope",
                "threshold_log_range_1m_slope",
                "retracement_base",
                "retracement_log_range_1h_slope",
                "retracement_log_range_1m_slope",
            ),
        ),
    ):
        for key in keys:
            flattened[f"{prefix}_{key}"] = values.get(key)
    return {key: flattened[key] for key in TRAILING_MARTINGALE_PARAM_KEYS}


def gpu_side_enabled(config: dict, side: str) -> bool:
    """Match Rust/backtest global side eligibility, including approved coins."""

    from config.activation import side_enabled
    if not side_enabled(config, side):
        return False
    risk = config.get("bot", {}).get(side, {}).get("risk", {})
    total_exposure = float(risk.get("total_wallet_exposure_limit_ratio", 0.0) or 0.0)
    n_positions_raw = float(risk.get("max_positions", 0) or 0)
    if (
        not math.isfinite(total_exposure)
        or not math.isfinite(n_positions_raw)
        or total_exposure <= 0.0
        or int(round(n_positions_raw)) <= 0
    ):
        return False
    approved = get_side_universe_sources(config, 'approved_coins', {})
    if isinstance(approved, dict):
        return bool(approved.get(side, []))
    return True


@dataclass(frozen=True)
class ProxyMarket:
    qty_step: float
    price_step: float
    min_qty: float
    min_cost: float
    c_mult: float
    maker_fee_fraction: float
    taker_fee_fraction: float = 0.0


@dataclass(frozen=True)
class ProxyRun:
    starting_balance: float
    warmup_bars: int
    trade_start_idx: int
    requested_start_ts_ms: int
    guard_ts_ms: int
    first_ts_ms: int
    interval_ms: int
    equity_floor_fraction: float
    first_valid_idx: int
    last_valid_idx: int
    requested_end_ts_ms: int | None = None
    age_eligible_indices: tuple[int, int] = (0, 0)


def validate_age_eligible_indices(indices, candle_count):
    """GPU settings carry exact decision-bar indices, including an ineligible end sentinel."""
    if not isinstance(indices, (tuple, list)) or len(indices) != 2:
        raise ValueError("GPU age admission requires long/short indices")
    for index in indices:
        if (isinstance(index, bool) or not isinstance(index, (int, np.integer))
                or not 0 <= index <= min(candle_count, 2**31 - 1)
                or int(np.float32(index)) != index):
            raise ValueError("GPU age admission index must be an exact float32 integer within the replay")


def native_age_admission_indices(timestamps, backtest_params, coin_count):
    """Compile fixed per-side policy with the same Rust predicate as CPU/live."""
    import passivbot_rust as pbr
    from config.age_policy import inception_timestamp_ms

    ages = backtest_params["minimum_coin_age_days"]
    if len(ages) != 2:
        raise ValueError("GPU age policy requires long/short minimum days")
    inceptions = backtest_params.get("inception_timestamps_ms", [None] * coin_count)
    if len(inceptions) != coin_count:
        raise ValueError("GPU inception facts must match the prepared coin count")
    interval_ms = int(backtest_params["candle_interval_minutes"]) * 60_000
    decision_times = int(backtest_params["first_timestamp_ms"]) + np.arange(len(timestamps), dtype=np.int64) * interval_ms
    if not np.array_equal(timestamps, decision_times):
        raise ValueError("GPU candle timestamps must match the native decision clock")
    times = decision_times.tolist()

    def first_eligible_index(inception_ms, age):
        # Rust's monotone scalar predicate decides every probe; this only
        # replaces its partition_point over an already validated clock.
        if not times:
            pbr.coin_age_eligible(0, inception_ms, age)  # validate policy facts
            return 0
        lo, hi = 0, len(times)
        while lo < hi:
            mid = (lo + hi) // 2
            if pbr.coin_age_eligible(times[mid], inception_ms, age):
                hi = mid
            else:
                lo = mid + 1
        return lo

    result = []
    for coin, inception in enumerate(inceptions):
        inception_ms = inception_timestamp_ms(inception)
        pair = []
        for side, age in enumerate(ages):
            if coin == side == 0:
                # One vector call validates the shared clock with Rust's exact
                # rejection order (age, timestamps, inception, monotonicity).
                pair.append(pbr.coin_age_first_eligible_index(times, inception_ms, age))
            else:
                pair.append(first_eligible_index(inception_ms, age))
        result.append(tuple(pair))
    for pair in result:
        validate_age_eligible_indices(pair, len(times))
    return result


def _build_hourly_log_range(high, low, timestamps, run: ProxyRun):
    n = len(timestamps)
    derived_timestamps = (
        int(timestamps[0]) + np.arange(n, dtype=np.int64) * run.interval_ms
    )
    hour_idx = derived_timestamps // 3_600_000
    boundary = np.zeros(n, dtype=bool)
    boundary[1:] = hour_idx[1:] > hour_idx[:-1]
    hour_log_range = np.zeros(n, dtype=np.float32)
    hour_valid = np.zeros(n, dtype=bool)
    last_hour_boundary_ms = (int(timestamps[0]) // 3_600_000) * 3_600_000
    first_valid = max(0, run.first_valid_idx)
    latest = None
    for k in range(1, n):
        if not boundary[k]:
            continue
        current_ts = int(derived_timestamps[k])
        window_start_ms = max(int(timestamps[0]), last_hour_boundary_ms)
        if current_ts > window_start_ms + run.interval_ms:
            start = max(
                int((window_start_ms - int(timestamps[0])) // run.interval_ms),
                first_valid,
            )
            end = min(k - 1, run.last_valid_idx)
            if end >= start:
                h_segment = high[start : end + 1]
                l_segment = low[start : end + 1]
                finite = np.isfinite(h_segment) & np.isfinite(l_segment)
                if finite.any():
                    highest = h_segment[finite].max()
                    lowest = l_segment[finite].min()
                    if highest > 0.0 and lowest > 0.0:
                        latest = math.log(highest / lowest)
        if latest is not None:
            hour_log_range[k] = latest
            hour_valid[k] = True
        last_hour_boundary_ms = (current_ts // 3_600_000) * 3_600_000
    return hour_log_range, hour_valid


def _strict_fill_tick_boundaries(
    high, low, price_step: float, limit_order_fill_buffer_fraction: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Encode Rust's strict candle/order comparisons as integer tick boundaries."""

    if not np.isfinite(price_step) or price_step <= 0.0:
        raise ValueError(
            f"MPS proxy requires a positive finite price_step, got {price_step}"
        )
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    finite = np.isfinite(high) & np.isfinite(low)
    safe_high = np.where(finite, high, 0.0)
    safe_low = np.where(finite, low, 0.0)
    buffer = validate_limit_order_fill_buffer_fraction(limit_order_fill_buffer_fraction)
    sell_factor, buy_factor = 1.0 + buffer, 1.0 - buffer
    # Solve the strict Rust price comparisons once, before uploading immutable
    # ticks. Kernels, raw candles, and market-order touch prices stay unchanged.
    with np.errstate(over="ignore", invalid="ignore"):
        sell_ticks = np.floor((safe_high / sell_factor) / price_step)
        buy_ticks = np.floor((safe_low / buy_factor) / price_step)
    i32 = np.iinfo(np.int32)
    # Thresholds above every representable order tick mean all sells / no
    # buys cross. Cap the float estimate before integer conversion (even when
    # division overflowed), retaining room for the strict-boundary repair.
    # Actual executable prices are still validated by directional touch packing.
    for ticks in (sell_ticks, buy_ticks):
        if not np.all(~np.isnan(ticks) & (ticks >= i32.min - 2)):
            raise ValueError("MPS proxy candle price ticks exceed signed 32-bit range")
    high_fill_max = np.minimum(sell_ticks, i32.max + 2).astype(np.int64)
    low_nonfill_max = np.minimum(buy_ticks, i32.max + 2).astype(np.int64)

    decimal_multiplier = None
    multiplier = 1.0
    for places in range(16):
        scaled_step = abs(price_step) * multiplier
        rounded_step = np.floor(scaled_step + 0.5)
        if (
            rounded_step >= 1.0
            and abs(scaled_step - rounded_step) <= max(abs(scaled_step), 1.0) * 1e-12
        ):
            decimal_multiplier = 10.0 ** max(places, 10)
            break
        multiplier *= 10.0

    def rust_tick_prices(ticks):
        prices = ticks.astype(np.float64) * price_step
        if decimal_multiplier is None:
            return prices
        scaled = prices * decimal_multiplier
        return np.copysign(np.floor(np.abs(scaled) + 0.5), scaled) / decimal_multiplier

    # Division can land one tick to either side near an exact boundary. Repair
    # against Rust's step-decimal-preserving order-price rounding contract.
    for _ in range(2):
        high_fill_max -= (
            rust_tick_prices(high_fill_max) * sell_factor >= safe_high
        ).astype(np.int64)
        high_fill_max += (
            rust_tick_prices(high_fill_max + 1) * sell_factor < safe_high
        ).astype(np.int64)
        low_nonfill_max -= (
            rust_tick_prices(low_nonfill_max) * buy_factor > safe_low
        ).astype(np.int64)
        low_nonfill_max += (
            rust_tick_prices(low_nonfill_max + 1) * buy_factor <= safe_low
        ).astype(np.int64)

    high_fill_max[~finite] = 0
    low_nonfill_max[~finite] = 0
    # Saturation preserves both comparisons over the complete int32 order
    # domain: order <= high_fill_max and order > low_nonfill_max.
    high_fill_max = np.minimum(high_fill_max, i32.max)
    low_nonfill_max = np.minimum(low_nonfill_max, i32.max)
    if (
        high_fill_max.min(initial=0) < i32.min
        or low_nonfill_max.min(initial=0) < i32.min
    ):
        raise ValueError("MPS proxy candle price ticks exceed signed 32-bit range")
    return high_fill_max.astype(np.int32), low_nonfill_max.astype(np.int32)


def _directional_touch_ticks(
    prices, price_step: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode Rust-compatible down/up/nearest ticks for candle touch prices."""

    if not np.isfinite(price_step) or price_step <= 0.0:
        raise ValueError(
            f"MPS proxy requires a positive finite price_step, got {price_step}"
        )
    prices = np.asarray(prices, dtype=np.float64)
    finite = np.isfinite(prices) & (prices > 0.0)
    safe = np.where(finite, prices, 0.0)
    step_counts = safe / price_step
    nearest_ticks = np.floor(step_counts + 0.5).astype(np.int64)

    decimal_multiplier = None
    multiplier = 1.0
    for places in range(16):
        scaled_step = abs(price_step) * multiplier
        rounded_step = np.floor(scaled_step + 0.5)
        if (
            rounded_step >= 1.0
            and abs(scaled_step - rounded_step) <= max(abs(scaled_step), 1.0) * 1e-12
        ):
            decimal_multiplier = 10.0 ** max(places, 10)
            break
        multiplier *= 10.0

    nearest_prices = nearest_ticks.astype(np.float64) * price_step
    if decimal_multiplier is not None:
        scaled = nearest_prices * decimal_multiplier
        nearest_prices = (
            np.copysign(np.floor(np.abs(scaled) + 0.5), scaled) / decimal_multiplier
        )
    tolerance = (
        np.finfo(np.float64).eps
        * np.maximum(np.abs(safe), np.abs(nearest_prices))
        * 4.0
    )
    aligned = finite & (np.abs(safe - nearest_prices) <= tolerance)
    down_ticks = np.where(aligned, nearest_ticks, np.floor(step_counts)).astype(
        np.int64
    )
    up_ticks = np.where(aligned, nearest_ticks, np.ceil(step_counts)).astype(np.int64)
    down_ticks[~finite] = 0
    up_ticks[~finite] = 0
    nearest_ticks[~finite] = 0
    i32 = np.iinfo(np.int32)
    if (
        down_ticks.min(initial=0) < i32.min
        or down_ticks.max(initial=0) > i32.max
        or up_ticks.min(initial=0) < i32.min
        or up_ticks.max(initial=0) > i32.max
        or nearest_ticks.min(initial=0) < i32.min
        or nearest_ticks.max(initial=0) > i32.max
    ):
        raise ValueError("MPS proxy candle touch ticks exceed signed 32-bit range")
    return (
        down_ticks.astype(np.int32),
        up_ticks.astype(np.int32),
        nearest_ticks.astype(np.int32),
    )


def _minimum_entry_qty_values(prices, market: ProxyMarket) -> np.ndarray:
    prices = np.asarray(prices, dtype=np.float64)
    finite = np.isfinite(prices) & (prices > 0.0)
    safe = np.where(finite, prices, 1.0)
    raw_min = np.maximum(
        float(market.min_qty),
        float(market.min_cost) / safe / float(market.c_mult),
    )
    raw_steps = raw_min / float(market.qty_step)
    nearest_steps = np.floor(raw_steps + 0.5)
    nearest_qty = nearest_steps * float(market.qty_step)
    representation_tolerance = (
        np.finfo(np.float64).eps
        * np.maximum(np.abs(raw_min), np.abs(nearest_qty))
        * 4.0
    )
    aligned = (
        (nearest_steps > 0.0)
        & (np.abs(raw_steps - nearest_steps) <= 1e-8)
        & (
            (nearest_qty >= raw_min)
            | (raw_min - nearest_qty <= representation_tolerance)
        )
    )
    minimum_qty = np.where(
        raw_min == 0.0,
        0.0,
        np.where(
            aligned,
            np.maximum(nearest_qty, raw_min),
            np.ceil(raw_steps) * float(market.qty_step),
        ),
    )
    minimum_qty = np.where(finite, minimum_qty, 0.0)
    return minimum_qty


def _float32_threshold_encoding(values) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    rounded = values.astype(np.float32)
    if (
        np.any(~np.isfinite(values))
        or np.any(values < 0.0)
        or np.any(~np.isfinite(rounded))
    ):
        raise ValueError("MPS proxy threshold values exceed float32 range")
    relation = np.sign(values - rounded.astype(np.float64)).astype(np.int32)
    rounded_bits = np.ascontiguousarray(rounded).view(np.int32)
    return rounded_bits, relation


def _minimum_entry_qty_encoding(
    prices, market: ProxyMarket
) -> tuple[np.ndarray, np.ndarray]:
    """Encode Rust-compatible float64 touch minima for float32 Metal comparisons."""

    return _float32_threshold_encoding(_minimum_entry_qty_values(prices, market))


def _maximum_effective_min_cost(prices, market: ProxyMarket) -> float:
    """Return the conservative executable minimum cost over a prepared window."""

    prices = np.asarray(prices, dtype=np.float64)
    minimum_qty = _minimum_entry_qty_values(prices, market)
    finite = np.isfinite(prices) & (prices > 0.0)
    effective_cost = np.where(
        finite,
        minimum_qty * prices * float(market.c_mult),
        0.0,
    )
    maximum = float(np.max(effective_cost, initial=0.0))
    encoded = np.float32(maximum)
    if float(encoded) < maximum:
        encoded = np.nextafter(encoded, np.float32(np.inf))
    if not np.isfinite(encoded):
        raise ValueError("MPS proxy maximum effective minimum cost exceeds float32")
    return float(encoded)


def _require_contiguous_mps_hlc(high, low, close, run: ProxyRun, *, coin: int = 0):
    """Reject missing valuation inputs before any packing or GPU allocation."""
    first = max(0, int(run.first_valid_idx))
    last = min(int(run.last_valid_idx), len(close) - 1)
    if first > last:
        return
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        packed = np.asarray(
            [high[first : last + 1], low[first : last + 1], close[first : last + 1]],
            dtype=np.float32,
        )
    invalid = np.flatnonzero(~np.all(np.isfinite(packed) & (packed > 0.0), axis=0))
    if invalid.size:
        raise ValueError(
            "MPS proxy requires contiguous finite positive float32 H/L/C between "
            "first and last valid indices; "
            f"coin index {coin}, invalid candle at {first + int(invalid[0])}"
        )




def validate_market_order_slippage_fraction(value):
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("market_order_slippage_fraction must be finite and non-negative")
    return value


def _pack_multicoin_price_arrays(values, markets, relation_dtype, fill_buffer,
                                 runs, market_order_slippage_fraction, row_offset=0):
    from passivbot_rust import prepare_gpu_market_execution_ticks

    candle_count, coin_count = values.shape[:2]
    market_execution_ticks = prepare_gpu_market_execution_ticks(
        np.asarray(values[:, :, 2], dtype=np.float64),
        [float(market.price_step) for market in markets],
        market_order_slippage_fraction,
        [int(run.first_valid_idx) for run in runs],
        [int(run.last_valid_idx) for run in runs],
        row_offset,
    )
    if (market_execution_ticks.shape != (candle_count, coin_count, 2)
            or market_execution_ticks.dtype != np.int32
            or not market_execution_ticks.flags.c_contiguous):
        raise ValueError("Native market execution ticks violated their preparation ABI")
    bars = np.array(values[:, :, :4], dtype=np.float32, order="C", copy=True)
    for field in (0, 1, 3):
        field_values = bars[:, :, field]
        field_values[~np.isfinite(field_values)] = 0.0
    arrays = {
        "bars": bars,
        "market_execution_ticks": market_execution_ticks,
        "fill_ticks": np.empty((candle_count, coin_count, 2), dtype=np.int32),
        "touch_ticks": np.empty((candle_count, coin_count, 2), dtype=np.int32),
        "touch_nearest_ticks": np.empty((candle_count, coin_count), dtype=np.int32),
        "touch_min_qty_bits": np.empty((candle_count, coin_count), dtype=np.int32),
        "touch_min_qty_relation": np.empty((candle_count, coin_count), dtype=relation_dtype),
    }
    max_costs = []
    for coin, market in enumerate(markets):
        high, low, close = (values[:, coin, field] for field in range(3))
        high_fill, low_nonfill = _strict_fill_tick_boundaries(
            high, low, market.price_step, fill_buffer
        )
        touch_down, touch_up, touch_nearest = _directional_touch_ticks(close, market.price_step)
        arrays["fill_ticks"][:, coin, 0] = high_fill
        arrays["fill_ticks"][:, coin, 1] = low_nonfill
        arrays["touch_ticks"][:, coin, 0] = touch_down
        arrays["touch_ticks"][:, coin, 1] = touch_up
        arrays["touch_nearest_ticks"][:, coin] = touch_nearest
        bits, relation = _minimum_entry_qty_encoding(close, market)
        arrays["touch_min_qty_bits"][:, coin] = bits
        arrays["touch_min_qty_relation"][:, coin] = relation
        max_costs.append(_maximum_effective_min_cost(close, market))
    return arrays, max_costs


def _spill_multicoin_arrays(values, timestamps, runs, markets, relation_dtype,
                          fill_buffer, market_order_slippage_fraction,
                          include_hourly_ranges, directory, *, compact_hourly_ranges=False):
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from optimization.gpu.residency import (
        PREPARATION_CHUNK_BYTES, compact_hourly_rows, spill_array_file,
    )

    n, coins = values.shape[:2]
    # Packed output plus per-coin float64 scratch stays independent of history length.
    # Include the new int32 pair and a possible f64 close conversion. The
    # native helper reads strided f64 input and allocates only its tick output.
    row_bytes = coins * (
        16 + 8 + 8 + 4 + 4 + np.dtype(relation_dtype).itemsize + 8 + 8
        + (4 if include_hourly_ranges else 0)
    ) + 256
    chunk_rows = max(1, PREPARATION_CHUNK_BYTES // row_bytes)
    paths = {}
    first_hour_observed = np.full(coins, n, dtype=np.int64)
    max_costs = np.zeros(coins, dtype=np.float64)
    if compact_hourly_ranges:
        start_minute = int((timestamps[0] // 60_000) % 60)
        boundary_rows = np.arange(60 - start_minute, n, 60, dtype=np.int64)
        hourly_rows = compact_hourly_rows(n, start_minute_of_hour=start_minute)
    with TemporaryDirectory(prefix="hourly-", dir=directory) as hourly_directory, ExitStack() as stack:
        hourly_paths = []
        if include_hourly_ranges:
            # Preserve the canonical hourly calculation, including partial hours,
            # listing tails and the last known valid boundary. Only one coin's
            # history is allocated at a time; the dense multicoin output is streamed.
            for coin, run in enumerate(runs):
                ranges, valid = _build_hourly_log_range(
                    np.asarray(values[:, coin, 0], dtype=np.float64),
                    np.asarray(values[:, coin, 1], dtype=np.float64), timestamps, run
                )
                if valid.any():
                    first_hour_observed[coin] = int(np.flatnonzero(valid)[0])
                path = Path(hourly_directory) / f"{coin}.npy"
                if compact_hourly_ranges:
                    if np.count_nonzero(valid) != np.count_nonzero(valid[boundary_rows]):
                        raise ValueError("Compact GPU hourly ranges require boundary-only observations")
                    packed_hourly = np.full(hourly_rows, -1.0, dtype=np.float32)
                    packed_hourly[:len(boundary_rows)] = np.where(
                        valid[boundary_rows], ranges[boundary_rows], np.float32(-1.0),
                    )
                else:
                    packed_hourly = np.where(valid, ranges, np.float32(-1.0))
                np.save(path, packed_hourly, allow_pickle=False)
                hourly_paths.append(path)
                del ranges, valid, packed_hourly
        handles = {}
        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            arrays, costs = _pack_multicoin_price_arrays(
                values[start:end], markets, relation_dtype, fill_buffer,
                runs, market_order_slippage_fraction, row_offset=start,
            )
            max_costs = np.maximum(max_costs, costs)
            if include_hourly_ranges and not compact_hourly_ranges:
                hourly = np.empty((end - start, coins), dtype=np.float32)
                for coin, path in enumerate(hourly_paths):
                    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
                    try:
                        hourly[:, coin] = mapped[start:end]
                    finally:
                        mapped._mmap.close()
                arrays["hour_log_ranges"] = hourly
            for name, array in arrays.items():
                if name not in handles:
                    paths[name] = directory / f"{name}.npy"
                    handles[name] = stack.enter_context(spill_array_file(
                        paths[name], (n, *array.shape[1:]), array.dtype,
                    ))
                handles[name].write(memoryview(array).cast("B"))
            del arrays
        if compact_hourly_ranges:
            paths["hour_log_ranges"] = directory / "hour_log_ranges.npy"
            hour_chunk_rows = max(1, PREPARATION_CHUNK_BYTES // (coins * 4))
            with spill_array_file(paths["hour_log_ranges"], (hourly_rows, coins), np.float32) as output:
                for start in range(0, hourly_rows, hour_chunk_rows):
                    end = min(start + hour_chunk_rows, hourly_rows)
                    hourly = np.empty((end - start, coins), dtype=np.float32)
                    for coin, path in enumerate(hourly_paths):
                        mapped = np.load(path, mmap_mode="r", allow_pickle=False)
                        try:
                            hourly[:, coin] = mapped[start:end]
                        finally:
                            mapped._mmap.close()
                    output.write(memoryview(hourly).cast("B"))
                    del hourly
    return paths, max_costs, first_hour_observed


def build_mps_multicoin_data(
    hlcvs,
    timestamps_ms,
    runs: list[ProxyRun],
    markets: list[ProxyMarket],
    *,
    include_hourly_ranges: bool = True,
    limit_order_fill_buffer_fraction: float = 0.0,
    market_order_slippage_fraction: float = 0.0,
    spill_dir=None,
    stream_tick_inputs=False,
    compact_hourly_ranges=False,
):
    """Pack compact multicoin inputs for the shared MPS/CUDA kernel.

    Raw OHLCV stays float32 for unified-memory efficiency. Strict fill and
    order-book touch comparisons are encoded from the original float64 data as
    integer ticks, avoiding the most consequential float32 boundary collapse.
    """

    from optimization.gpu.runtime import gpu_device

    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency path
        raise ModuleNotFoundError(
            "GPU optimization requires the optional GPU dependencies; "
            "install Passivbot with `pip install -e '.[full,gpu-mps]'` (Apple) "
            "or `pip install -e '.[full,gpu-cuda]'` (NVIDIA)"
        ) from exc

    values = np.asarray(hlcvs)
    market_order_slippage_fraction = validate_market_order_slippage_fraction(market_order_slippage_fraction)
    if values.ndim != 3 or values.shape[2] < 4:
        raise ValueError(
            "MPS multicoin proxy expects HLCVs shaped (candles, coins, >=4); "
            f"got {values.shape}"
        )
    candle_count, coin_count, _channels = values.shape
    if not 1 <= coin_count <= MPS_MULTICOIN_MAX_COINS:
        raise ValueError(
            "MPS multicoin proxy supports 1.."
            f"{MPS_MULTICOIN_MAX_COINS} coins; got {coin_count}"
        )
    if len(runs) != coin_count or len(markets) != coin_count:
        raise ValueError(
            "MPS multicoin run/market settings must match the prepared coin count"
        )
    timestamps = np.asarray(timestamps_ms, dtype=np.int64)
    if len(timestamps) != candle_count:
        raise ValueError(
            f"MPS multicoin timestamps length {len(timestamps)} != {candle_count} candles"
        )
    if candle_count < 3:
        raise ValueError("MPS multicoin proxy requires at least three candles")
    intervals = np.diff(timestamps)
    interval_ms = int(runs[0].interval_ms)
    if interval_ms <= 0 or interval_ms % 60_000 != 0:
        raise ValueError(
            "MPS multicoin proxy requires a positive whole-minute candle interval"
        )
    if np.any(intervals != interval_ms):
        raise ValueError("MPS multicoin proxy requires a continuous candle timeline")

    for coin, run in enumerate(runs):
        _require_contiguous_mps_hlc(
            values[:, coin, 0], values[:, coin, 1], values[:, coin, 2], run, coin=coin
        )
    relation_dtype = np.int8 if gpu_device(torch) == "cuda" else np.int32
    from optimization.gpu.residency import (
        check_cuda_invariant_memory, check_mps_invariant_memory, multicoin_invariant_bytes,
        multicoin_resident_bytes, compact_hourly_rows,
        current_gpu_residency, MetalSuiteResidency, CudaSuiteResidency,
    )
    compact_hourly_ranges = bool(
        compact_hourly_ranges and stream_tick_inputs and include_hourly_ranges
        and interval_ms == 60_000
    )
    start_minute_of_hour = int((timestamps[0] // 60_000) % 60)
    invariant_bytes = multicoin_invariant_bytes(
        candle_count, coin_count, device=gpu_device(torch),
        include_hourly_ranges=include_hourly_ranges,
        compact_hourly_ranges=compact_hourly_ranges,
        start_minute_of_hour=start_minute_of_hour,
    )
    if stream_tick_inputs and (spill_dir is None or gpu_device(torch) not in {"mps", "cuda"}):
        raise ValueError("Streamed tick inputs require disk-backed Metal or CUDA preparation")
    resident_bytes = multicoin_resident_bytes(
        candle_count, coin_count, device=gpu_device(torch),
        include_hourly_ranges=include_hourly_ranges, stream_tick_inputs=stream_tick_inputs,
        compact_hourly_ranges=compact_hourly_ranges,
        start_minute_of_hour=start_minute_of_hour,
    )
    # Admission must precede the history-sized packing work, including spill mode.
    if gpu_device(torch) == "mps":
        residency = current_gpu_residency()
        if spill_dir is not None and isinstance(residency, MetalSuiteResidency):
            residency.check_preparation_memory(torch, resident_bytes)
        else:
            # A direct spill has no residency owner yet. Check the nominal
            # budget now; activation owns release and live availability checks.
            check_mps_invariant_memory(torch, resident_bytes, require_free=spill_dir is None)
    elif gpu_device(torch) == "cuda":
        residency = current_gpu_residency()
        if spill_dir is not None and isinstance(residency, CudaSuiteResidency):
            residency.check_preparation_memory(torch, resident_bytes)
        else:
            check_cuda_invariant_memory(torch, resident_bytes)
    first_hour_observed = np.full(coin_count, candle_count, dtype=np.int64)
    if spill_dir is not None:
        arrays, max_costs, first_hour_observed = _spill_multicoin_arrays(
            values, timestamps, runs, markets, relation_dtype,
            limit_order_fill_buffer_fraction, market_order_slippage_fraction,
            include_hourly_ranges, spill_dir, compact_hourly_ranges=compact_hourly_ranges,
        )
    else:
        arrays, max_costs = _pack_multicoin_price_arrays(
            values, markets, relation_dtype, limit_order_fill_buffer_fraction,
            runs, market_order_slippage_fraction,
        )
        if include_hourly_ranges:
            hourly = np.full((candle_count, coin_count), -1.0, dtype=np.float32)
            for coin, run in enumerate(runs):
                ranges, valid = _build_hourly_log_range(
                    np.asarray(values[:, coin, 0], dtype=np.float64),
                    np.asarray(values[:, coin, 1], dtype=np.float64), timestamps, run
                )
                if valid.any():
                    first_hour_observed[coin] = int(np.flatnonzero(valid)[0])
                hourly[valid, coin] = ranges[valid]
            arrays["hour_log_ranges"] = hourly
    coin_settings = np.empty((coin_count, 15), dtype=np.float32)
    for coin, (run, market) in enumerate(zip(runs, markets)):
        if run.interval_ms != interval_ms:
            raise ValueError("MPS multicoin runs must use one shared candle interval")
        close = values[:, coin, 2]
        max_effective_min_cost = max_costs[coin]
        seed_index = min(max(int(run.first_valid_idx), 0), candle_count - 1)
        seed_close = float(close[seed_index])
        high_seed = float(values[seed_index, coin, 0])
        low_seed = float(values[seed_index, coin, 1])
        volume_seed = max(float(values[seed_index, coin, 3]), 0.0)
        typical_seed = (
            (high_seed + low_seed + seed_close) / 3.0
            if high_seed > 0.0 and low_seed > 0.0 and seed_close > 0.0
            else max(seed_close, 1.0)
        )
        validate_age_eligible_indices(run.age_eligible_indices, candle_count)
        coin_settings[coin] = (
            market.qty_step,
            market.price_step,
            market.min_qty,
            market.min_cost,
            market.c_mult,
            market.maker_fee_fraction,
            run.first_valid_idx,
            run.last_valid_idx,
            run.trade_start_idx,
            seed_close if np.isfinite(seed_close) and seed_close > 0.0 else 0.0,
            volume_seed * typical_seed,
            market.taker_fee_fraction,
            max_effective_min_cost,
            *run.age_eligible_indices,
        )

    def tensor(array, *, dtype=None, name):
        if spill_dir is not None:
            path = spill_dir / (name + ".npy")
            np.save(path, array, allow_pickle=False)
            return path
        return torch.as_tensor(array, dtype=dtype, device=gpu_device()).contiguous()

    first_day = int(timestamps[0] // 86_400_000)
    last_day = int(timestamps[-1] // 86_400_000)
    packed = {
        name: value if spill_dir is not None else tensor(value, name=name)
        for name, value in arrays.items()
    }
    packed.update({
        "coin_settings": tensor(coin_settings, dtype=torch.float32, name="coin_settings"),
        "n": candle_count,
        "n_coins": coin_count,
        "n_days": last_day - first_day + 1,
        "ts0": int(timestamps[0]),
        "start_minute_of_day": int((timestamps[0] // 60_000) % 1440),
        "start_minute_of_hour": start_minute_of_hour,
        "invariant_bytes": invariant_bytes,
        "resident_bytes": resident_bytes,
        "stream_tick_inputs": bool(stream_tick_inputs),
        "compact_hourly_ranges": compact_hourly_ranges,
        "hourly_range_rows": (compact_hourly_rows(candle_count, start_minute_of_hour=start_minute_of_hour)
                              if compact_hourly_ranges else candle_count),
        "market_execution_ticks_abi": MARKET_EXECUTION_TICKS_ABI,
        "market_order_slippage_fraction": market_order_slippage_fraction,
        # Exact passive fill cost per (quantity unit, price tick) and fee.
        "passive_cost_terms": tuple(
            (m.qty_step * m.price_step * m.c_mult, m.maker_fee_fraction) for m in markets
        ),
        # Compact factual admission metadata, retained on the host even when
        # invariant tensors are spilled or moved between GPU datasets.
        "hourly_first_observed": tuple(map(int, first_hour_observed)),
        "hourly_coin_ranges": tuple(
            (int(run.first_valid_idx), int(run.last_valid_idx), int(run.trade_start_idx))
            for run in runs
        ),
    })
    return packed
