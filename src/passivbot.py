from __future__ import annotations
import os
import time

# fix Crashes on Windows
from tools.event_loop_policy import set_windows_event_loop_policy

set_windows_event_loop_policy()

from ccxt.base import errors as ccxt_errors
import random
import traceback
import argparse
import asyncio
import json
import hashlib
import sys
import signal
import hjson
import bisect
import pprint
import numpy as np
import inspect
from numbers import Integral
from contextlib import nullcontext
import contextvars
import gc
import weakref
import passivbot_rust as pbr
import logging
import math
import re
from pathlib import Path
from cli_utils import (
    add_help_all_argument,
    build_command_parser,
    expand_help_all_argv,
    get_cli_prog,
    help_all_requested,
)
from candlestick_manager import (
    CandlestickManager,
    CANDLE_DTYPE,
    DEFAULT_NATIVE_SPARSE_GAP_TOLERANCE_MINUTES,
    OhlcvFetchError,
    OhlcvTerminalEmptyPage,
    fetch_candles_with_resolution_ladder,
)
from bitget_fill_history import BITGET_UTA_RETENTION_MS
from fill_events_manager import (
    FillEventCacheContractError,
    FillEventsManager,
    FillRefreshWork,
    PNL_SOURCE_SYNTHETIC_DEGRADED,
    _build_fetcher_for_bot,
    _extract_symbol_pool,
    _hyperliquid_fill_position_chain,
    _read_fill_raw,
    _unique_position_chain_order,
    compute_psize_pprice,
    fee_policy_kwargs_from_config,
    fill_event_net_pnl,
    fill_event_pnl_pending,
    signed_fee_paid_from_payload,
)
from live import (
    candle_ws,
    close_replacement_diagnostics,
    executor,
    held_entry_availability,
    market_data,
    planning_gates,
    reconciler,
    state_refresh,
    unstuck_diagnostics,
)
from live.create_failure_guard import CreateFailureGuard
from live.diagnostic_safety import bounded_traceback_detail as _bounded_traceback_detail
from live import balance_validation, forager_health, hsl_live
from live.order_churn_gate import (
    ORDER_CHURN_GATE_SUPPORTED_EXCHANGES,
    OrderChurnGateState,
    connector_supports_order_churn_gate,
)
from live.balance_composition import (
    balance_composition_signature,
    balance_delta_is_material,
    balance_observation_changed,
    format_balance_composition_sample,
    unavailable_balance_composition,
)
from live.data_packets import (
    ACCOUNT_PACKET_KINDS,
    DataPacketMetadata,
    build_data_packet_metadata,
)
from live.diagnostic_safety import (
    bounded_exception_code,
    bounded_exception_status,
    bounded_exception_type,
    bounded_exchange_error_context,
    exception_text_contains,
    exception_type_name_contains,
)
from live.freshness import ACCOUNT_SURFACES, LIVE_STATE_SURFACES, FreshnessLedger
from live.events import DiagnosticEvent, emit_diagnostic_event, run_diagnostic_step
from live.console_health import (
    readiness_payload,
    log_trailing_recovery,
    ws_presentation_self_echo,
    token,
)
from live.event_bus import (
    ConsoleSummarySink,
    EventTypes,
    FILLS_REFRESH_SLOW_WARNING_MS,
    format_ema_unavailable_console,
    format_entry_distance_percent,
    format_forager_eligibility_console,
    format_market_snapshot_diagnostic_console,
    format_memory_snapshot_console,
    format_periodic_health_summary,
    format_startup_side_activity_summary,
    split_health_console,
    LIVE_EVENT_CONSOLE_ENV,
    LIVE_EVENT_DEBUG_PROFILE_ENV,
    LiveEventContext,
    LiveEventPipeline,
    MonitorEventSink,
    ReasonCodes,
    normalize_live_event_debug_profiles,
    payload_hash_raw,
    resolve_live_event_console_enabled,
)
import live.event_emitters as live_event_emitters
from live.ema_timing import EmaBundleTimings
from monitor_publisher import MonitorPublisher
from runtime_identity import build_runtime_identity, write_runtime_manifest
from live.market_snapshot import (
    MarketSnapshot,
    MarketSnapshotProvider,
    MarketSnapshotUnavailable,
    SHARED_QUOTE_CLEANUP_SECONDS,
    SHARED_QUOTE_CANCEL_GRACE_SECONDS,
)
from live.planning_snapshot import PlanningSnapshot, PlanningSnapshotUnavailable
from passivbot_exceptions import RestartBotException, FatalBotException
from live import exchange_params, planner_inputs
import passivbot_monitor as pb_monitor
from typing import Dict, Iterable, Mapping, Tuple, List, Optional, Any, Callable
from config import get_template_config, load_input_config, prepare_config
from config.schema import STARTER_LIVE_USER
from config.policy import minimum_cost_filter
from config.access import (
    get_optional_config_value,
    get_optional_live_value,
    require_config_value,
    require_live_value,
)
from config.coerce import (
    normalize_hsl_signal_mode,
)
from config.strategy import normalize_strategy_kind
from config.shared_bot import get_grouped_bot_value
from config.schema import MAX_EXCHANGE_SYMBOL_UNAVAILABLE_COOLDOWN_HOURS
from config.pnl_lookback import PnlsLookback
from config.risk_memory import require_loss_realization_policy, risk_bootstrap_horizon_minutes
from config.overrides import parse_overrides
from config.runtime_compile import compile_runtime_config
from risk_limits import (
    effective_we_excess_allowance_fraction,
)
from logging_setup import (
    configure_logging,
    resolve_live_log_file_settings,
    resolve_log_level,
)
from utils import (
    MarketIdentifierResolutionError,
    UnknownMarketIdentifier,
    load_markets,
    coin_to_symbol,
    symbol_to_coin,
    utc_ms,
    ts_to_date,
    format_approved_ignored_coins,
    filter_markets,
    to_ccxt_exchange_id,
    coin_symbol_warning_counts,
    _coins_source_side_is_all,
    normalize_coins_source,
)
from prettytable import PrettyTable
from uuid import uuid4
from copy import deepcopy
from dataclasses import asdict, dataclass
from collections import defaultdict, Counter
from sortedcontainers import SortedDict

# The execution loop may wait this long for a websocket-triggered replan after
# its configured execution delay. Churn-history cadence checks must include
# this normal quiet-period wait or ordinary live operation breaks provenance.
# Preserve the existing client-close allowance after bounded shared-quote teardown.
BOT_CLOSE_TIMEOUT_SECONDS = (
    SHARED_QUOTE_CLEANUP_SECONDS + SHARED_QUOTE_CANCEL_GRACE_SECONDS + 3.0
)
EXECUTION_SCHEDULED_WAIT_SECONDS = 30


from config.universe import get_authored_side_universe_sources, require_side_universe_sources

@dataclass(frozen=True)
class _OrchestratorPreparation:
    symbols: list[str]
    inputs: tuple
    allow_quote_retry: bool
    mode_overrides: dict[str, dict[str, Optional[str]]]
    exchange_unavailable_symbols: set[str]
    m1_close_emas: dict[str, dict[float, float]]
    m1_volume_emas: dict[str, dict[float, float]]
    m1_log_range_emas: dict[str, dict[float, float]]
    h1_log_range_emas: dict[str, dict[float, float]]
    ema_unavailable_symbols: set[str]
    allow_missing_strategy_inputs_symbols: set[str]
    forager_m1_log_range_emas: dict[str, dict[float, float]]
    signed_rms_directionality: dict
    forager_signed_rms_directionality: dict
    rms_directionality_unavailable: dict
    forager_ranking_ready: dict[str, bool]
    # (symbol, pside) pairs held when the EMA bundle was requested. Held sides
    # need close and unstuck inputs that a flat side does not request.
    held_position_sides: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class _OrchestratorEmaSpanRequirements:
    """EMA spans the orchestrator bundle must request for one planning cycle.

    Per-symbol maps are keyed by every planned symbol. Forager spans are the
    per-side global spans; ``required_forager_*`` hold only spans whose
    forager score weight makes them required for ranking.
    """

    need_close_spans: dict[str, set[float]]
    need_unstuck_close_spans: dict[str, set[float]]
    need_m1_lr_spans: dict[str, set[float]]
    need_h1_lr_spans: dict[str, set[float]]
    vol_span_long: float
    lr_span_long: float
    vol_span_short: float
    lr_span_short: float
    m1_volume_spans: list[float]
    m1_lr_spans: list[float]
    required_forager_volume_spans: set[float]
    required_forager_m1_lr_spans: set[float]


@dataclass
class _TrailingAnchor:
    position: tuple[float, float]
    first_observed_ms: int
    wait_started_monotonic: float
    minimum_generation: int
    timestamp: int | None = None
    degraded: dict | None = None


class PendingRealizedPnl(RuntimeError):
    """The exchange has not finalized realized PnL."""

    reason_code = "pending_realized_pnl"


class DegradedRealizedPnl(RuntimeError):
    """History contains a degraded synthetic realization."""

    reason_code = "degraded_realized_pnl"


class FillHistoryCoverageUnavailable(RuntimeError):
    """Raised when live risk gates need fill history whose lookback is unproven."""

    reason_code = "fill_history_coverage_unavailable"


try:
    import psutil  # type: ignore
except Exception:
    psutil = None

try:
    import resource  # type: ignore
except Exception:
    resource = None
from config_utils import (
    add_config_arguments,
    update_config_with_args,
    expand_PB_mode,
    merge_negative_cli_values,
)
from procedures import (
    load_broker_code,
    load_user_info,
)
from utils import get_file_mod_ms
from warmup_utils import (
    ceil_warmup_minutes,
    compute_per_coin_warmup_minutes,
    live_warmup_cap_minutes,
)
from asset_inception import market_inception_identity, resolve_asset_inception
from config.age_policy import minimum_coin_age_days, inception_timestamp_ms
from config.activation import side_activation
from config.forager_hysteresis import forager_score_hysteresis
from config.control_sentinels import FORCED_MODE_PATHS
from strategy_warmup import (
    STRATEGY_WARMUP_1M_PROBE_KEYS,
    STRATEGY_WARMUP_H1_PROBE_KEYS,
    STRATEGY_WARMUP_M1_LOG_RANGE_PROBE_KEYS,
    strategy_abs_max_weight,
    strategy_warmup_requirements,
    strategy_warmup_value,
)

NetworkError = ccxt_errors.NetworkError
RateLimitExceeded = ccxt_errors.RateLimitExceeded
# Some isolated tests stub ccxt.base.errors without RequestTimeout; treat it as a
# NetworkError-class transient startup error when the dedicated symbol is absent.
RequestTimeout = getattr(ccxt_errors, "RequestTimeout", NetworkError)

# Orchestrator-only: ideal orders are computed via Rust orchestrator (JSON API).
# Legacy Python order calculation paths are removed in this branch.

FOREIGN_PASSIVBOT_LOOKBACK_MS = 24 * 60 * 60 * 1000
FOREIGN_PASSIVBOT_GRACE_MS = 15_000
FOREIGN_PASSIVBOT_WINDOW_MS = 60 * 60 * 1000
FOREIGN_PASSIVBOT_MAX_UNIQUE_PER_WINDOW = 3
FOREIGN_PASSIVBOT_FINGERPRINT_MATCH_MS = 5 * 60 * 1000
FOREIGN_PASSIVBOT_AMBIGUOUS_CREATE_LOOKBACK_MS = 15 * 60 * 1000

from custom_endpoint_overrides import (
    apply_rest_overrides_to_ccxt,
    configure_custom_endpoint_loader,
    get_custom_endpoint_source,
    load_custom_endpoint_config,
    resolve_custom_endpoint_override,
)

calc_min_entry_qty = pbr.calc_min_entry_qty_py
round_ = pbr.round_
round_up = pbr.round_up
round_dn = pbr.round_dn
round_dynamic = pbr.round_dynamic
calc_order_price_gap_fraction = pbr.calc_order_price_gap_fraction

DEFAULT_MAX_MEMORY_CANDLES_PER_SYMBOL = 20_000
PARTIAL_FILL_MERGE_MAX_DELAY_MS = 60_000
FILL_EVENT_FETCH_OVERLAP_COUNT = 20
FILL_EVENT_FETCH_OVERLAP_MAX_MS = 86_400_000  # 24 hours
FILL_EVENT_FETCH_LIMIT_DEFAULT = 20
PENDING_PNL_AUTHORITATIVE_RETRY_BASE_SECONDS = 1.0
FIRST_TIMESTAMP_REFRESH_TIMEOUT_SECONDS = 60.0
FIRST_TIMESTAMP_REFRESH_RETRY_SECONDS = 30.0
FIRST_TIMESTAMP_REFRESH_MAX_RETRY_SECONDS = 15 * 60.0
FIRST_TIMESTAMP_PROVISIONAL_RECHECK_SECONDS = 15 * 60.0
FIRST_TIMESTAMP_REFRESH_BATCH_SIZE = 10
PENDING_PNL_AUTHORITATIVE_RETRY_MAX_SECONDS = 60.0
FILL_COVERAGE_AUTHORITATIVE_RETRY_BASE_SECONDS = 30.0
FILL_COVERAGE_AUTHORITATIVE_RETRY_MAX_SECONDS = 300.0


def _parse_balance_override(raw_value: Any) -> Optional[float]:
    """Parse the live sizing override without accepting boolean numerics."""
    if raw_value in (None, ""):
        return None
    if isinstance(raw_value, bool):
        raise ValueError("balance_override must be a positive finite numeric value")
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(
            "balance_override must be a positive finite numeric value"
        ) from None
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError("balance_override must be a positive finite numeric value")
    return parsed


# Match "...0xABCD..." anywhere (case-insensitive)
_TYPE_MARKER_RE = re.compile(r"0x([0-9a-fA-F]{4})", re.IGNORECASE)
# Leading pure-hex fallback: optional 0x then 4 hex at the very start
_LEADING_HEX4_RE = re.compile(r"^(?:0x)?([0-9a-fA-F]{4})", re.IGNORECASE)


def _get_process_rss_bytes() -> Optional[int]:
    """Return current process RSS in bytes or None if unavailable."""
    try:
        if psutil is not None:
            return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        pass
    if resource is not None:
        try:
            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform.startswith("linux"):
                usage = int(usage) * 1024
            else:
                usage = int(usage)
            return int(usage)
        except Exception:
            pass
    return None


def clip_by_timestamp(xs, start_ts, end_ts):
    # assumes xs is already sorted by timestamp
    timestamps = [x["timestamp"] for x in xs]
    i0 = bisect.bisect_left(timestamps, start_ts) if start_ts else 0
    i1 = bisect.bisect_right(timestamps, end_ts) if end_ts else len(xs)
    return xs[i0:i1]


def custom_id_to_snake(custom_id) -> str:
    """Translate a broker custom id into the snake_case order type name."""
    try:
        return snake_of(try_decode_type_id_from_custom_id(custom_id))
    except Exception as e:
        logging.error(f"failed to convert custom_id {custom_id} to str order_type")
        return "unknown"


def try_decode_type_id_from_custom_id(custom_id: str) -> int | None:
    """Extract the 16-bit order type id encoded in a custom order id string."""
    # 1) Preferred: look for "...0x<4-hex>..." anywhere
    m = _TYPE_MARKER_RE.search(custom_id)
    if m:
        return int(m.group(1), 16)

    # 2) Fallback: if string is pure-hex style (no broker code), parse the leading 4
    m = _LEADING_HEX4_RE.match(custom_id)
    if m:
        return int(m.group(1), 16)

    return None


def custom_id_has_explicit_passivbot_marker(custom_id) -> bool:
    """Return True only when the custom id contains the explicit 0xABCD Passivbot marker."""
    try:
        return bool(_TYPE_MARKER_RE.search(str(custom_id)))
    except Exception:
        return False


def order_type_id_to_hex4(type_id: int) -> str:
    """Return the four-hex-digit representation of an order type id."""
    return f"{type_id:04x}"


def type_token(type_id: int, with_marker: bool = True) -> str:
    """Return the printable order type marker, optionally prefixed with `0x`."""
    h4 = order_type_id_to_hex4(type_id)
    return ("0x" + h4) if with_marker else h4


def snake_of(type_id: int) -> str:
    """Map an order type id to its snake_case string representation."""
    try:
        return pbr.order_type_id_to_snake(type_id)
    except Exception:
        return "unknown"


# Legacy EMA helper removed; CandlestickManager provides EMA utilities


def _trailing_bundle_tuple_to_dict(
    bundle_tuple: tuple[float, float, float, float],
) -> dict:
    min_since_open, max_since_min, max_since_open, min_since_max = bundle_tuple
    return {
        "min_since_open": float(min_since_open),
        "max_since_min": float(max_since_min),
        "max_since_open": float(max_since_open),
        "min_since_max": float(min_since_max),
    }


def _trailing_bundle_default_dict() -> dict:
    return _trailing_bundle_tuple_to_dict(pbr.trailing_bundle_default_py())


def _orchestrator_trailing_input(bot, symbol: str, pside: str) -> tuple[dict, bool]:
    unavailable_psides = (
        getattr(bot, "_orchestrator_trailing_unavailable_psides", {}) or {}
    )
    available = pside not in set(unavailable_psides.get(symbol, []))
    trailing = getattr(bot, "trailing_prices", {}).get(symbol, {}).get(pside)
    if not trailing:
        trailing = _trailing_bundle_default_dict()
    return (
        {
            "min_since_open": float(trailing.get("min_since_open", 0.0)),
            "max_since_min": float(trailing.get("max_since_min", 0.0)),
            "max_since_open": float(trailing.get("max_since_open", 0.0)),
            "min_since_max": float(trailing.get("min_since_max", 0.0)),
        },
        available,
    )


def _trailing_bundle_from_arrays(
    highs: np.ndarray, lows: np.ndarray, closes: np.ndarray
) -> dict:
    if highs.size == 0:
        return _trailing_bundle_default_dict()
    bundle_tuple = pbr.update_trailing_bundle_py(
        np.asarray(highs, dtype=np.float64),
        np.asarray(lows, dtype=np.float64),
        np.asarray(closes, dtype=np.float64),
        bundle=None,
    )
    return _trailing_bundle_tuple_to_dict(bundle_tuple)


def calc_pnl(position_side, entry_price, close_price, qty, inverse, c_mult):
    """Calculate trade PnL by delegating to the appropriate Rust helper."""
    try:
        if isinstance(position_side, str):
            if position_side == "long":
                return pbr.calc_pnl_long(entry_price, close_price, qty, c_mult)
            else:
                return pbr.calc_pnl_short(entry_price, close_price, qty, c_mult)
        else:
            # fallback: assume long
            return pbr.calc_pnl_long(entry_price, close_price, qty, c_mult)
    except Exception:
        # rethrow to preserve behavior
        raise


def order_market_diff(side: str, order_price: float, market_price: float) -> float:
    """Return side-aware relative price diff between order and market."""
    return float(calc_order_price_gap_fraction(side, float(order_price), float(market_price)))


from pure_funcs import (
    numpyize,
    filter_orders,
    multi_replace,
    shorten_custom_id,
    determine_side_from_order_tuple,
    str2bool,
    flatten,
    log_dict_changes,
    ensure_millis,
)

ONE_MIN_MS = 60_000
_FORAGER_TERMINAL_EMPTY_RETRY_MS = 15 * ONE_MIN_MS
_FORAGER_TRANSIENT_FAILURE_RETRY_MS = ONE_MIN_MS
_COMPLETED_CANDLE_SYMBOL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9:/._-]{0,159}")
bot = None


def _force_exit_after_repeated_signal(sig):
    """Exit without cleanup or I/O that could wait on a blocked thread."""
    os._exit(128 + int(sig))


def signal_handler(sig, frame):
    """Request graceful shutdown for a running bot."""
    bot = globals().get("bot")
    if bot is not None and (
        getattr(bot, "stop_signal_received", False)
        or getattr(bot, "_shutdown_in_progress", False)
    ):
        _force_exit_after_repeated_signal(sig)

    print("\nReceived shutdown signal. Stopping bot...")
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = None

    if bot is not None:
        try:
            logging.info("[shutdown] signal received; requesting graceful stop")
        except Exception:
            pass
        bot.stop_signal_received = True
        if loop is not None:
            shutdown_task = getattr(bot, "_shutdown_task", None)
            if shutdown_task is None or shutdown_task.done():
                bot._shutdown_task = loop.create_task(bot.shutdown_gracefully())
            loop.call_soon_threadsafe(lambda: None)
    elif loop is not None:
        loop.call_soon_threadsafe(loop.stop)


def get_function_name():
    """Return the caller function name one frame above the current scope."""
    return inspect.currentframe().f_back.f_code.co_name


def get_caller_name():
    """Return the caller name two frames above the current scope."""
    return inspect.currentframe().f_back.f_back.f_code.co_name


def or_default(f, *args, default=None, **kwargs):
    """Execute `f` safely, returning `default` if an exception is raised."""
    try:
        return f(*args, **kwargs)
    except:
        return default


def orders_matching(o0, o1, tolerance_qty=0.01, tolerance_price=0.002):
    """Return True if two orders are equivalent within the supplied tolerances."""
    for k in ["symbol", "side", "position_side"]:
        if o0[k] != o1[k]:
            return False
    if tolerance_price:
        if abs(o0["price"] - o1["price"]) / o0["price"] > tolerance_price:
            return False
    else:
        if o0["price"] != o1["price"]:
            return False
    if tolerance_qty:
        if abs(o0["qty"] - o1["qty"]) / o0["qty"] > tolerance_qty:
            return False
    else:
        if o0["qty"] != o1["qty"]:
            return False
    return True


def order_has_match(order, orders, tolerance_qty=0.01, tolerance_price=0.002):
    """Return the first matching order in `orders` or False if none match."""
    for elm in orders:
        if orders_matching(order, elm, tolerance_qty, tolerance_price):
            return elm
    return False


def _bounded_traceback_origin(exc: BaseException) -> str:
    """Return the innermost traceback location without exception text or paths."""
    try:
        tb = exc.__traceback__
        if tb is None:
            return "unknown"
        while tb.tb_next is not None:
            tb = tb.tb_next
        filename = os.path.basename(str(tb.tb_frame.f_code.co_filename))
        function = str(tb.tb_frame.f_code.co_name)
        line = int(tb.tb_lineno)
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", filename):
            return "unknown"
        if not re.fullmatch(r"[A-Za-z0-9_<>.-]{1,64}", function):
            return "unknown"
        return f"{filename}:{function}:{line}"
    except BaseException:
        return "unknown"


def _bounded_runtime_stage(bot: Any) -> str:
    """Return the current lifecycle stage as a safe diagnostic token."""
    try:
        stage = str(getattr(bot, "_log_silence_watchdog_stage", "unknown"))
    except BaseException:
        return "unknown"
    return stage if re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", stage) else "unknown"


def _process_failure_key_context(exc: BaseException, current_bot: Any) -> str:
    """Expose missing market keys only when independently known to this bot.

    Arbitrary exception arguments can contain credentials, even for KeyError.
    Membership in the market/override map plus symbol syntax provides context
    without formatting an arbitrary exception value.
    """
    try:
        if type(exc) is not KeyError or len(exc.args) != 1:
            return ""
        key = exc.args[0]
        if type(key) is not str or not re.fullmatch(
            r"[A-Za-z0-9_.:-]{1,64}/[A-Z0-9]{1,12}:[A-Z0-9]{1,12}", key
        ):
            return ""
        if any(
            key in getattr(current_bot, attr, {})
            for attr in ("markets_dict", "coin_overrides", "positions", "open_orders")
        ):
            return f"missing_market_key={key}"
    except Exception:
        pass  # Optional diagnostic context must not replace the original failure.
    return ""


def _log_process_failure(
    label: str,
    exc: BaseException,
    *,
    action: str = "restart",
    failure_state: dict | None = None,
    context: dict | None = None,
) -> None:
    current_bot = globals().get("bot")
    if context is None:
        context = (
            getattr(current_bot, "_startup_failure_context", {})
            if action != "cleanup"
            else {}
        )
    stage = context.get("stage", _bounded_runtime_stage(current_bot))
    incident_id = context.get("incident_id", "process")
    detail = _bounded_traceback_detail(exc)
    key_context = _process_failure_key_context(exc, current_bot)
    signature = (
        label,
        action,
        stage,
        detail,
        key_context,
        bounded_exception_status(exc),
        bounded_exception_code(exc),
    )
    now = time.monotonic()
    if isinstance(exc, RestartBotException):
        failure_state = None  # An intentional restart is not a failed-run incident.
    if failure_state is not None:
        failure_state.update(error_type=bounded_exception_type(exc), stage=stage)
        if failure_state.get("signature") == signature:
            failure_state["repeats"] += 1
            if now - failure_state["last_summary"] < 300:
                return
            logging.error(
                "%s | stage=%s action=%s repeated=%s incident_id=%s (traceback unchanged)",
                label,
                stage,
                action,
                failure_state["repeats"],
                incident_id,
            )
            failure_state["last_summary"] = now
            return
        failure_state.update(
            signature=signature, repeats=0, last_summary=now, first_failure=now
        )
    logging.error(
        "%s | error_type=%s status=%s code=%s stage=%s origin=%s action=%s incident_id=%s %s",
        label,
        bounded_exception_type(exc),
        bounded_exception_status(exc) or "-",
        bounded_exception_code(exc) or "-",
        stage,
        _bounded_traceback_origin(exc),
        action,
        incident_id,
        key_context,
    )
    if detail["frame_count"] and not isinstance(exc, RestartBotException):
        lines = ["Traceback (bounded frames; no locals or raw exception text):"]
        for item in detail["exceptions"]:
            lines.append(f"  {item['relation']}: {item['error_type']}")
            for frame in item["frames"]:
                lines.append(
                    f"    {frame['file']}:{frame['line']} in {frame['function']}"
                )
        if detail["truncated"]:
            lines.append("  ... traceback truncated")
        logging.error("%s", "\n".join(lines))


def _log_restart_budget_exhausted(restarts, max_restarts, failure_state):
    """Summarize the existing terminal decision without retaining exception values."""
    logging.error(
        "[bot] stopped reason=restart_budget_exhausted restarts=%d limit=%d window=24h",
        len(restarts),
        max_restarts,
    )
    if failure_state:
        logging.error(
            "[bot] last_failure error_type=%s stage=%s failure_span_s=%.0f",
            failure_state["error_type"],
            failure_state["stage"],
            max(0.0, time.monotonic() - failure_state["first_failure"]),
        )


def _log_startup_observer_failure(
    level: int,
    tag: str,
    message: str,
    action: str,
    exc: BaseException,
) -> None:
    logging.log(
        level,
        "[%s] %s | error_type=%s action=%s",
        tag,
        message,
        bounded_exception_type(exc),
        action,
    )


_EXECUTION_LOOP_ERROR_ENDPOINTS = frozenset(
    {
        "account-overview",
        "accounts",
        "balance",
        "candles",
        "fills",
        "my-trades",
        "ohlcv",
        "open-orders",
        "orders",
        "positions",
        "ticker",
        "tickers",
        "time",
        "trades",
    }
)


def compute_live_warmup_windows(
    symbols_by_side: Dict[str, set],
    bp_lookup: Callable[[str, str, str], float],
    *,
    forager_enabled: Optional[Dict[str, bool]] = None,
    unstuck_eligible_lookup: Optional[Callable[[str, str], bool]] = None,
    strategy_lookup: Optional[Callable[[str, str, str], float]] = None,
    forager_lookup: Optional[Callable[[str, str, str], float]] = None,
    window_candles: Optional[int] = None,
    activation_span_fraction: float = 0.0,
    max_warmup_minutes: Optional[float] = None,
    span_buffer: Optional[float] = None,
    large_span_threshold: int = 2 * 24 * 60,
) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, bool]]:
    """Return per-symbol warmup windows for 1m/1h candles."""
    symbols: set = set()
    for symset in symbols_by_side.values():
        symbols.update(symset or set())

    per_symbol_win: Dict[str, int] = {}
    per_symbol_h1_hours: Dict[str, int] = {}
    per_symbol_skip_historical: Dict[str, bool] = {}

    if not symbols:
        return per_symbol_win, per_symbol_h1_hours, per_symbol_skip_historical

    if forager_enabled is None:
        forager_enabled = {}
    is_forager_long = bool(forager_enabled.get("long"))
    is_forager_short = bool(forager_enabled.get("short"))

    if span_buffer is None:
        try:
            ratio = float(activation_span_fraction)
        except Exception:
            ratio = 0.0
        span_buffer = 1.0 + max(0.0, ratio)

    cap_minutes = None
    try:
        cap_minutes = (
            ceil_warmup_minutes(max_warmup_minutes) if max_warmup_minutes is not None else None
        )
    except Exception:
        cap_minutes = None
    if cap_minutes is not None and cap_minutes <= 0:
        cap_minutes = None
    cap_hours = None
    if cap_minutes is not None:
        cap_hours = max(1, int(math.ceil(cap_minutes / 60.0)))

    def _to_float(val) -> float:
        try:
            out = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid live warmup span value: {val!r}") from exc
        if not math.isfinite(out):
            raise ValueError(f"invalid live warmup span value: {val!r}")
        return out

    def _get_bp(pside: str, key: str, sym: str) -> float:
        try:
            return _to_float(bp_lookup(pside, key, sym))
        except KeyError:
            return 0.0

    def _get_strategy(pside: str, key: str, sym: str) -> float:
        if strategy_lookup is not None:
            return _to_float(strategy_lookup(pside, key, sym))
        if key == "entry_log_range_ema_span_1h_candles":
            legacy_hours = _get_bp(pside, "entry_volatility_ema_span_hours", sym)
            if legacy_hours > 0.0:
                return legacy_hours
        return _get_bp(pside, key, sym)

    def _get_forager(pside: str, key: str, sym: str) -> float:
        if forager_lookup is not None:
            return _to_float(forager_lookup(pside, key, sym))
        if key.endswith("_1m"):
            legacy_key = key[:-3]
            legacy_value = _get_bp(pside, legacy_key, sym)
            if legacy_value > 0.0:
                return legacy_value
        return _get_bp(pside, key, sym)

    if window_candles is not None:
        win = max(1, int(window_candles))
        if cap_minutes is not None:
            win = min(win, cap_minutes)
        h1_hours = max(1, int(math.ceil(win / 60.0)))
        if cap_hours is not None:
            h1_hours = min(h1_hours, cap_hours)
        skip_historical = win <= large_span_threshold
        for sym in sorted(symbols):
            per_symbol_win[sym] = win
            per_symbol_h1_hours[sym] = h1_hours
            per_symbol_skip_historical[sym] = skip_historical
        return per_symbol_win, per_symbol_h1_hours, per_symbol_skip_historical

    for sym in sorted(symbols):
        max_1m_span = 0.0
        max_h1_span = 0.0
        for pside in ("long", "short"):
            if sym not in symbols_by_side.get(pside, set()):
                continue
            if unstuck_eligible_lookup is not None and unstuck_eligible_lookup(
                pside, sym
            ):
                for key in ("unstuck_ema_span_0_minutes", "unstuck_ema_span_1_minutes"):
                    max_1m_span = max(max_1m_span, _get_bp(pside, key, sym))
            for key in STRATEGY_WARMUP_1M_PROBE_KEYS:
                max_1m_span = max(max_1m_span, _get_strategy(pside, key, sym))
            if (pside == "long" and is_forager_long) or (
                pside == "short" and is_forager_short
            ):
                max_1m_span = max(
                    max_1m_span,
                    _get_forager(pside, "forager_volume_ema_span_minutes", sym),
                    _get_forager(pside, "forager_log_range_ema_span_minutes", sym),
                )
            for key in STRATEGY_WARMUP_H1_PROBE_KEYS:
                max_h1_span = max(max_h1_span, _get_strategy(pside, key, sym))

        if max_1m_span > 0.0:
            win = int(math.ceil(max_1m_span * span_buffer))
        else:
            win = 1
        win = max(1, win)
        if cap_minutes is not None:
            win = min(win, cap_minutes)
        per_symbol_win[sym] = win
        per_symbol_skip_historical[sym] = win <= large_span_threshold

        if max_h1_span > 0.0:
            h1_hours = max(1, int(math.ceil(max_h1_span * span_buffer)))
            if cap_hours is not None:
                h1_hours = min(h1_hours, cap_hours)
            per_symbol_h1_hours[sym] = h1_hours
        else:
            per_symbol_h1_hours[sym] = 0

    return per_symbol_win, per_symbol_h1_hours, per_symbol_skip_historical


_HSL_COOLDOWN_HISTORY_TIMEOUT_SECONDS = 5.0


class Passivbot:
    TRAILING_RATIO_MATERIALITY_ABSOLUTE_DELTA = 0.0005
    TRAILING_PRICE_MATERIALITY_RELATIVE_DELTA = 0.005
    STATUS_OPERATOR_HEARTBEAT_INTERVAL_MS = 60 * 60 * 1000
    # Reserve space for timestamp, level, and a bounded exchange/user prefix.
    CANDLE_HEALTH_CONSOLE_MESSAGE_MAX_LEN = 170
    FORAGER_SELECTION_CONSOLE_MESSAGE_MAX_LEN = 196
    EXCHANGE_TIME_SYNC_CONSOLE_MESSAGE_MAX_LEN = 196
    _CANDLE_HEALTH_CONSOLE_SAMPLE_LIMIT = 3
    _CANDLE_HEALTH_CONSOLE_SYMBOL_MAX_LEN = 24
    _CANDLE_HEALTH_CONSOLE_TIMEFRAME_MAX_LEN = 8
    _CANDLE_HEALTH_CONSOLE_INT_MAX = 999_999
    _EXCHANGE_TIME_SYNC_CONSOLE_SOURCE_MAX_LEN = 24
    _EXCHANGE_TIME_SYNC_CONSOLE_ERROR_TYPE_MAX_LEN = 24
    _EXCHANGE_TIME_SYNC_CONSOLE_CLIENT_MAX_LEN = 12

    _begin_live_event_cycle = live_event_emitters.begin_live_event_cycle
    _current_live_event_cycle_id = live_event_emitters.current_live_event_cycle_id
    _emit_live_cycle_completed = live_event_emitters.emit_live_cycle_completed
    _emit_live_cycle_degraded = live_event_emitters.emit_live_cycle_degraded
    _emit_live_event = live_event_emitters.emit_live_event
    _emit_open_orders_snapshot_delta_event = (
        live_event_emitters.emit_open_orders_snapshot_delta_event
    )
    _emit_startup_timing_event = live_event_emitters.emit_startup_timing_event
    _emit_exchange_config_refresh_event = (
        live_event_emitters.emit_exchange_config_refresh_event
    )
    _emit_websocket_reconnect_event = live_event_emitters.emit_websocket_reconnect_event
    _emit_execution_confirmation_requested_event = (
        live_event_emitters.emit_execution_confirmation_requested_event
    )
    _emit_execution_confirmation_satisfied_event = (
        live_event_emitters.emit_execution_confirmation_satisfied_event
    )
    _emit_execution_confirmation_timeout_event = (
        live_event_emitters.emit_execution_confirmation_timeout_event
    )
    _emit_execution_order_event = live_event_emitters.emit_execution_order_event
    _emit_execution_create_filter_event = (
        live_event_emitters.emit_execution_create_filter_event
    )
    _emit_execution_cancel_filter_event = (
        live_event_emitters.emit_execution_cancel_filter_event
    )
    _emit_initial_entry_eligibility_event = (
        live_event_emitters.emit_initial_entry_eligibility_event
    )
    _emit_order_churn_evidence_event = (
        live_event_emitters.emit_order_churn_evidence_event
    )
    _emit_order_churn_admission_event = (
        live_event_emitters.emit_order_churn_admission_event
    )
    _emit_order_churn_actions_accounted_event = (
        live_event_emitters.emit_order_churn_actions_accounted_event
    )
    _emit_action_planned_event = live_event_emitters.emit_action_planned_event
    _emit_rust_orchestrator_called_event = (
        live_event_emitters.emit_rust_orchestrator_called_event
    )
    _emit_rust_orchestrator_returned_event = (
        live_event_emitters.emit_rust_orchestrator_returned_event
    )
    _emit_balance_changed_event = live_event_emitters.emit_balance_changed_event
    _emit_memory_snapshot_event = live_event_emitters.emit_memory_snapshot_event
    _emit_fills_refresh_summary_event = (
        live_event_emitters.emit_fills_refresh_summary_event
    )
    _emit_fill_ingested_event = live_event_emitters.emit_fill_ingested_event
    _emit_fills_ingested_summary_event = (
        live_event_emitters.emit_fills_ingested_summary_event
    )
    _emit_risk_mode_changed_event = live_event_emitters.emit_risk_mode_changed_event
    _emit_realized_loss_gate_blocked_event = (
        live_event_emitters.emit_realized_loss_gate_blocked_event
    )
    _emit_entry_cooldown_delta_anchored_event = (
        live_event_emitters.emit_entry_cooldown_delta_anchored_event
    )
    _emit_entry_min_effective_cost_blocked_event = (
        live_event_emitters.emit_entry_min_effective_cost_blocked_event
    )
    _emit_trailing_status_event = live_event_emitters.emit_trailing_status_event
    _emit_unstuck_status_event = live_event_emitters.emit_unstuck_status_event
    _emit_unstuck_selection_event = live_event_emitters.emit_unstuck_selection_event
    _emit_forager_feature_unavailable_event = (
        live_event_emitters.emit_forager_feature_unavailable_event
    )
    _emit_forager_eligibility_changed_event = (
        live_event_emitters.emit_forager_eligibility_changed_event
    )
    _emit_config_market_compatibility_event = (
        live_event_emitters.emit_config_market_compatibility_event
    )
    _emit_isolated_only_market_blocked_event = (
        live_event_emitters.emit_isolated_only_market_blocked_event
    )
    _emit_hip3_account_mode_unsupported_event = (
        live_event_emitters.emit_hip3_account_mode_unsupported_event
    )
    _emit_forager_selection_event = live_event_emitters.emit_forager_selection_event
    _emit_ema_bundle_started_event = live_event_emitters.emit_ema_bundle_started_event
    _emit_ema_bundle_completed_event = (
        live_event_emitters.emit_ema_bundle_completed_event
    )
    _emit_ema_fallback_used_event = live_event_emitters.emit_ema_fallback_used_event
    _emit_ema_unavailable_event = live_event_emitters.emit_ema_unavailable_event
    _emit_candle_tail_projected_event = (
        live_event_emitters.emit_candle_tail_projected_event
    )
    _emit_candle_coverage_checked_event = (
        live_event_emitters.emit_candle_coverage_checked_event
    )
    _emit_cache_warmup_decision_event = (
        live_event_emitters.emit_cache_warmup_decision_event
    )
    _emit_cache_load_completed_event = (
        live_event_emitters.emit_cache_load_completed_event
    )
    _emit_cache_flush_completed_event = (
        live_event_emitters.emit_cache_flush_completed_event
    )
    _emit_order_wave_started_event = live_event_emitters.emit_order_wave_started_event
    _emit_order_wave_completed_event = (
        live_event_emitters.emit_order_wave_completed_event
    )
    _emit_execution_connector_call_started_event = (
        live_event_emitters.emit_execution_connector_call_started_event
    )
    _emit_position_changed_event = live_event_emitters.emit_position_changed_event
    _emit_health_summary_event = live_event_emitters.emit_health_summary_event
    _emit_market_snapshot_diagnostic_skipped_event = (
        live_event_emitters.emit_market_snapshot_diagnostic_skipped_event
    )
    _emit_execution_loop_error_burst_event = (
        live_event_emitters.emit_execution_loop_error_burst_event
    )
    _emit_exchange_time_sync_event = live_event_emitters.emit_exchange_time_sync_event
    _emit_state_refresh_timing_event = (
        live_event_emitters.emit_state_refresh_timing_event
    )
    _emit_state_refresh_timing_summary_event = (
        live_event_emitters.emit_state_refresh_timing_summary_event
    )
    _emit_state_refresh_progress_event = (
        live_event_emitters.emit_state_refresh_progress_event
    )
    _handle_candle_remote_fetch_event = (
        live_event_emitters.emit_candle_remote_fetch_event
    )
    _next_live_event_remote_call_id = live_event_emitters.next_live_event_remote_call_id
    _set_live_event_context_ids = live_event_emitters.set_live_event_context_ids

    def _live_event_console_available(self) -> bool:
        """Return True when structured live events already feed the console."""
        return bool(
            getattr(self, "live_event_console_enabled", False)
            and getattr(self, "_live_event_pipeline", None) is not None
        )

    def _ema_fallback_structured_console_available(self) -> bool:
        """Return True when the EMA fallback event owns the normal console warning."""
        pipeline = getattr(self, "_live_event_pipeline", None)
        return bool(
            callable(getattr(self, "_emit_ema_fallback_used_event", None))
            and Passivbot._live_event_console_available(self)
            and callable(getattr(pipeline, "emit", None))
            and getattr(pipeline, "console_sink", None) is not None
        )

    def _ema_unavailable_structured_console_available(self) -> bool:
        """Return True when the EMA unavailable event owns the normal console warning."""
        pipeline = getattr(self, "_live_event_pipeline", None)
        return bool(
            callable(getattr(self, "_emit_ema_unavailable_event", None))
            and Passivbot._live_event_console_available(self)
            and callable(getattr(pipeline, "emit", None))
            and getattr(pipeline, "console_sink", None) is not None
        )

    def _market_snapshot_diagnostic_structured_console_available(self) -> bool:
        """Return True when the market-snapshot event owns console/text output."""
        pipeline = getattr(self, "_live_event_pipeline", None)
        return bool(
            callable(
                getattr(self, "_emit_market_snapshot_diagnostic_skipped_event", None)
            )
            and Passivbot._live_event_console_available(self)
            and callable(getattr(pipeline, "emit", None))
            and getattr(pipeline, "console_sink", None) is not None
        )

    def _forager_eligibility_structured_console_available(self) -> bool:
        """Return True when eligibility events own normal console/text output."""
        pipeline = getattr(self, "_live_event_pipeline", None)
        return bool(
            callable(getattr(self, "_emit_forager_eligibility_changed_event", None))
            and Passivbot._live_event_console_available(self)
            and callable(getattr(pipeline, "emit", None))
            and getattr(pipeline, "console_sink", None) is not None
        )

    @staticmethod
    def _format_ema_unavailable_cleared_legacy_console(
        cleared_symbols: Iterable[str],
        *,
        suppressed_cycles: int = 0,
    ) -> str:
        """Format the bounded legacy clear fallback from the structured console formatter."""
        payload: dict[str, Any] = {
            "transition": "cleared",
            "cleared": live_event_emitters._ema_symbol_sample(cleared_symbols),
        }
        if int(suppressed_cycles or 0) > 0:
            payload["suppressed_cycles"] = int(suppressed_cycles)
        return format_ema_unavailable_console(payload)

    @staticmethod
    def _format_forager_eligibility_legacy_console_summary(
        *, list_kind: str, operation: str, changes: dict[str, set[str]]
    ) -> str:
        """Format the bounded legacy fallback from the same membership-change facts."""
        return format_forager_eligibility_console(
            {
                "list_kind": list_kind,
                "operation": operation,
                "changes": [
                    {
                        "pside": pside,
                        "count": len(changes.get(pside, set())),
                        "symbols": sorted(
                            str(symbol) for symbol in changes.get(pside, set())
                        )[:3],
                    }
                    for pside in ("long", "short")
                    if changes.get(pside)
                ],
            }
        )

    @staticmethod
    def _log_symbol(symbol: Any) -> str:
        """Return a compact operator-facing symbol label for logs only."""
        if symbol is None:
            return "unknown"
        sym = str(symbol)
        return symbol_to_coin(sym, verbose=False) or sym

    @staticmethod
    def _log_order_type(order: Any) -> str:
        """Return a bounded order-type label without decoding raw client ids."""
        if not isinstance(order, dict):
            return "unknown"
        value = str(order.get("pb_order_type") or "unknown")
        return value if len(value) <= 64 else f"{value[:64]}..."

    def _log_order_write_failure(
        self,
        *,
        action: str,
        order: Any,
        error: BaseException,
        force: bool = False,
    ) -> None:
        """Emit a bounded fallback when structured execution console is unavailable."""
        if not force and Passivbot._live_event_console_available(self):
            return
        symbol = Passivbot._log_symbol(
            order.get("symbol") if isinstance(order, dict) else None
        )
        if len(symbol) > 80:
            symbol = f"{symbol[:80]}..."
        error_context = bounded_exchange_error_context(error)
        logging.error(
            "[order] write failed | action=%s symbol=%s type=%s error_type=%s "
            "status=%s code=%s label=%s reason=%s",
            action,
            symbol,
            Passivbot._log_order_type(order),
            bounded_exception_type(error),
            error_context.get("error_status", "-"),
            error_context.get("error_code", "-"),
            error_context.get("error_label", "-"),
            error_context.get("error_reason", "-"),
        )

    @staticmethod
    def _format_exchange_time_sync_console_token(value: Any, max_len: int) -> str:
        """Return a bounded single-field token for clock-offset recovery warnings."""
        text = str(value)
        text = "".join(
            (
                char
                if char.isascii()
                and char.isprintable()
                and not char.isspace()
                and char not in {"[", "]", ",", "|"}
                else "_"
            )
            for char in text
        )
        if not text:
            return "?"
        if len(text) <= max_len:
            return text
        return f"{text[: max_len - 3]}..."

    @staticmethod
    def _format_exchange_time_sync_offset(value: Any) -> str:
        """Return a numeric clock-offset token without retaining arbitrary option values."""
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return "?"
        if not math.isfinite(number):
            return "?"
        return f"{number:.6g}"

    @staticmethod
    def _format_exchange_time_sync_warning(
        *,
        source: Any,
        error: BaseException,
        synced_clients: list[str],
        failed_clients: list[str],
        hook_available: bool,
    ) -> str:
        """Format the bounded legacy console projection for time-sync recovery."""
        token = Passivbot._format_exchange_time_sync_console_token

        def client_summary(clients: list[str]) -> str:
            if not clients:
                return "-"
            sample = token(
                clients[0], Passivbot._EXCHANGE_TIME_SYNC_CONSOLE_CLIENT_MAX_LEN
            )
            if len(clients) > 1:
                sample += f",+{len(clients) - 1}"
            return sample

        recovered = bool(synced_clients)
        if not hook_available:
            action = "no_hook"
            status = "skipped"
        elif recovered and not failed_clients:
            action = "offset_refreshed"
            status = "succeeded"
        else:
            action = "offset_refresh_partial"
            status = "degraded"
        return (
            f"[time] clock offset | action={action} "
            f"source={token(source, Passivbot._EXCHANGE_TIME_SYNC_CONSOLE_SOURCE_MAX_LEN)} "
            f"status={status} recovered={str(recovered).lower()} "
            f"synced={len(synced_clients)}[{client_summary(synced_clients)}] "
            f"failed={len(failed_clients)}[{client_summary(failed_clients)}] "
            "error_type="
            f"{token(bounded_exception_type(error), Passivbot._EXCHANGE_TIME_SYNC_CONSOLE_ERROR_TYPE_MAX_LEN)}"
        )

    async def _handle_order_write_failures(
        self, failures: list[tuple[str, Any, BaseException]]
    ) -> None:
        """Log bounded fallbacks and preserve restart-budget handling."""
        if not failures:
            return
        for _action, _order, error in failures:
            if isinstance(error, FatalBotException):
                raise error
        guard = getattr(self, "_create_failure_guard", None)
        for action, order, error in failures:
            if guard is not None:
                guard.check_write_error(self, action, error)
            symbol = order.get("symbol") if isinstance(order, dict) else None
            if symbol:
                self._activate_exchange_symbol_unavailable_cooldown(str(symbol), error)
            self._log_order_write_failure(action=action, order=order, error=error)
        if guard is not None and any(action == "create" for action, _, _ in failures):
            guard.check(self)
        try:
            await self.restart_bot_on_too_many_errors()
        except BaseException:
            if Passivbot._live_event_console_available(self):
                for action, order, error in failures:
                    self._log_order_write_failure(
                        action=action,
                        order=order,
                        error=error,
                        force=True,
                    )
            raise

    @staticmethod
    def _log_symbols(symbols: Iterable[Any], limit: int | None = None) -> str:
        """Format a symbol collection for operator-facing logs."""
        vals = [Passivbot._log_symbol(symbol) for symbol in symbols if symbol]
        if limit is not None and len(vals) > limit:
            return ",".join(vals[:limit]) + f",+{len(vals) - limit} more"
        return ",".join(vals)

    @staticmethod
    def _log_mode_element(elm: str) -> str:
        """Compact mode-change elements like 'long.BTC/USDT:USDT: normal'."""
        try:
            pside, rest = str(elm).split(".", 1)
            symbol, suffix = rest.rsplit(": ", 1)
            return f"{pside}.{Passivbot._log_symbol(symbol)}: {suffix}"
        except Exception:
            return str(elm)

    @staticmethod
    def _log_compact_symbol_payload(obj: Any) -> Any:
        """Compact symbol fields inside diagnostics before rendering operator logs."""
        symbol_keys = {
            "symbol",
            "symbols",
            "changed_symbols",
            "missing_symbols",
            "extra_symbols",
            "invalid_symbols",
        }
        if isinstance(obj, dict):
            out = {}
            for key, val in obj.items():
                if key in symbol_keys:
                    if isinstance(val, (list, tuple, set)):
                        out[key] = [Passivbot._log_symbol(item) for item in val]
                    else:
                        out[key] = Passivbot._log_symbol(val)
                else:
                    out[key] = Passivbot._log_compact_symbol_payload(val)
            return out
        if isinstance(obj, list):
            return [Passivbot._log_compact_symbol_payload(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(Passivbot._log_compact_symbol_payload(item) for item in obj)
        return obj

    def __init__(self, config: dict):
        """Initialise the bot with configuration, user context, and runtime caches."""
        from config.hsl import require_runtime_support, require_live_balance_support

        require_runtime_support(config, supported_modes=("coin", "position_side", "portfolio"))
        require_live_balance_support(config)
        self.config = config
        self._create_failure_guard = CreateFailureGuard()
        try:
            lvl_raw = get_optional_config_value(config, "logging.level", 1)
            lvl = int(float(lvl_raw)) if lvl_raw is not None else 1
        except Exception:
            lvl = 1
        self.logging_level = max(0, min(int(lvl), 3))
        self.user = require_live_value(config, "user")
        self.user_info = load_user_info(self.user)
        self.exchange = self.user_info["exchange"]
        self.broker_code = load_broker_code(self.user_info["exchange"])
        self.exchange_ccxt_id = to_ccxt_exchange_id(self.exchange)
        self.endpoint_override = resolve_custom_endpoint_override(self.exchange_ccxt_id)
        self.ws_enabled = True
        if self.endpoint_override:
            self.ws_enabled = not self.endpoint_override.disable_ws
            source_path = get_custom_endpoint_source()
            logging.info(
                "Custom endpoint override active for %s (disable_ws=%s, source=%s)",
                self.exchange_ccxt_id,
                self.endpoint_override.disable_ws,
                source_path if source_path else "auto-discovered",
            )
        self.custom_id_max_length = 36
        self.sym_padding = 17
        self.action_str_max_len = max(
            len(a)
            for a in [
                "selecting create",
                "cancelling order",
                "removed order",
                "added order",
            ]
        )
        self.order_details_str_len = 34
        self.order_type_str_len = 32
        self.stop_websocket = False
        raw_balance_override = get_optional_live_value(
            self.config, "balance_override", None
        )
        self.balance_override = _parse_balance_override(raw_balance_override)
        self._balance_override_logged = False
        self.balance = 1e-12
        self.balance_raw = 1e-12
        self.previous_hysteresis_balance = None
        self.balance_hysteresis_snap_fraction = float(
            get_optional_live_value(self.config, "balance_hysteresis_snap_fraction", 0.02)
        )
        # hedge_mode controls whether simultaneous long/short on same coin is allowed.
        # This is the config-level setting; exchange-specific bots may override
        # self.hedge_mode to False if the exchange doesn't support two-way mode.
        # Effective hedge_mode = config setting AND exchange capability.
        self._config_hedge_mode = bool(
            get_optional_config_value(self.config, 'bot.portfolio.hedge_mode', True)
        )
        self.hedge_mode = True  # Exchange capability, may be overridden by subclass
        self.inverse = False
        self.active_symbols = []
        self.fetched_positions = []
        self.fetched_open_orders = []
        self.open_orders = {}
        self.positions = {}
        self.symbol_ids = {}
        self.min_costs = {}
        self.min_qtys = {}
        self.qty_steps = {}
        self.price_steps = {}
        self.c_mults = {}
        self.max_leverage = {}
        self.PB_modes = {"long": {}, "short": {}}
        self._order_churn_gate_state = OrderChurnGateState()
        self._order_churn_risk_active_pairs: tuple[tuple[str, str], ...] = ()
        self.approved_coins = {"long": set(), "short": set()}
        self.ignored_coins = {"long": set(), "short": set()}
        self.approved_coins_minus_ignored_coins = {"long": set(), "short": set()}
        # Legacy pnls_cache_filepath removed; FillEventsManager handles caching
        self.quote = "USDT"

        # Legacy EMA caches removed; use CandlestickManager EMA helpers
        # Legacy ohlcvs_1m fields removed in favor of CandlestickManager
        self.stop_signal_received = False
        self.cca = None
        self.ccp = None
        self.create_ccxt_sessions()
        from exchanges.retry_after import install_ccxt_retry_after

        install_ccxt_retry_after(self.cca)
        install_ccxt_retry_after(self.ccp)
        self.debug_mode = False
        self.live_event_debug_profiles = normalize_live_event_debug_profiles(
            os.environ.get(
                LIVE_EVENT_DEBUG_PROFILE_ENV,
                get_optional_config_value(
                    config, "logging.live_event_debug_profiles", ()
                ),
            )
        )
        self.live_event_console_enabled = resolve_live_event_console_enabled(
            env_value=os.environ.get(LIVE_EVENT_CONSOLE_ENV),
            config_value=get_optional_config_value(
                config, "logging.live_event_console", None
            ),
            default=True,
        )
        self.balance_threshold = (
            1.0  # don't create orders if balance is less than threshold
        )
        self.hyst_pct = 0.02
        self.state_change_detected_by_symbol = set()
        self.recent_order_executions = []
        self.recent_order_cancellations = []
        self._authoritative_refresh_plan_surfaces = set()
        self._authoritative_pending_confirmations = {}
        self._trailing_fill_refresh_started_generation = 0
        self._trailing_fill_fetch_generation = 0
        self._trailing_fill_refresh_generation = 0
        self._authoritative_barrier_last_log_key = None
        self._authoritative_barrier_last_log_ms = 0
        self.freshness_ledger = FreshnessLedger(now_ms=utc_ms())
        self._live_data_packets = {}
        self._live_data_packet_revisions = {}
        self._pending_live_data_packet_metadata = {}
        self._disabled_psides_logged = set()
        self._last_coin_symbol_warning_counts = {
            "symbol_to_coin_fallbacks": 0,
            "coin_to_symbol_fallbacks": 0,
        }
        self._last_plan_detail: dict[str, tuple[int, int, int]] = {}
        self._last_action_summary: dict[tuple[str, str], str] = {}
        self._order_wave_seq = 0
        self._order_wave_last_summary_key = None
        self._live_event_cycle_seq = 0
        self._live_event_remote_call_seq = 0
        self._live_event_remote_call_ids = {}
        self._active_candle_incomplete_last_log_ms = {}
        self.start_time_ms = utc_ms()
        self.runtime_identity = build_runtime_identity(
            self.config,
            started_at_ms=self.start_time_ms,
        )
        self._runtime_manifest_written = False
        self.bot_start_exchange_ts = int(self.get_exchange_time())
        self.orders_emitted_to_exchange: list[dict] = []
        self.foreign_passivbot_seen: dict[str, int] = {}
        self._foreign_passivbot_stop_requested = False
        self._bot_ready = False
        self._monitor_last_equity = float(self.balance_raw)
        self._monitor_stop_emitted = False
        self.monitor_publisher: Optional[MonitorPublisher] = None
        self._live_event_pipeline: Optional[LiveEventPipeline] = None
        self.monitor_enabled = bool(
            get_optional_config_value(config, "monitor.enabled", False)
        )
        if self.monitor_enabled:
            try:
                self.monitor_publisher = MonitorPublisher.from_config(
                    exchange=self.exchange,
                    user=self.user,
                    config=require_config_value(config, "monitor"),
                    runtime_identity=self.runtime_identity.to_dict(),
                )
            except Exception as exc:
                _log_startup_observer_failure(
                    logging.ERROR,
                    "monitor",
                    "failed to initialize monitor publisher",
                    "continue_without_monitor_publisher",
                    exc,
                )
                self.monitor_publisher = None
                self._live_event_pipeline = None
        if self.monitor_publisher is not None or self.live_event_console_enabled:
            try:
                self._install_live_event_pipeline()
            except Exception as exc:
                if (
                    self.monitor_publisher is not None
                    and not self.live_event_console_enabled
                ):
                    _log_startup_observer_failure(
                        logging.WARNING,
                        "monitor",
                        "live event pipeline disabled",
                        "continue_without_live_event_pipeline",
                        exc,
                    )
                else:
                    _log_startup_observer_failure(
                        logging.WARNING,
                        "event",
                        "live event pipeline disabled",
                        "continue_without_live_event_pipeline",
                        exc,
                    )
                self._live_event_pipeline = None
        # CandlestickManager settings from config.live
        # Use denormalized exchange name for cache paths (e.g., "binance" not "binanceusdm")
        cm_kwargs = {
            "exchange": self.cca,
            "exchange_name": self.exchange,
            "debug": self.logging_level,
            # Live KuCoin native sparse-candle continuity uses a fixed connector
            # policy. Simulation-only backtest gap tolerance must not alter live
            # EMA readiness.
            "gap_tolerance_ohlcvs_minutes": (
                DEFAULT_NATIVE_SPARSE_GAP_TOLERANCE_MINUTES
            ),
            "provisional_internal_gap_tolerance_minutes": require_live_value(
                config, "max_active_candle_tail_gap_minutes"
            ),
        }
        if self._live_event_pipeline_records_candle_remote_fetch():
            cm_kwargs["remote_fetch_callback"] = self._handle_candle_remote_fetch_event
        mem_cap_raw = require_live_value(config, "max_memory_candles_per_symbol")
        mem_cap_effective = DEFAULT_MAX_MEMORY_CANDLES_PER_SYMBOL
        try:
            if mem_cap_raw is not None:
                mem_cap_effective = int(float(mem_cap_raw))
        except Exception:
            logging.warning(
                "Unable to parse live.candles.max_memory_candles_per_symbol=%r, using default %d",
                mem_cap_raw,
                DEFAULT_MAX_MEMORY_CANDLES_PER_SYMBOL,
            )
            mem_cap_effective = DEFAULT_MAX_MEMORY_CANDLES_PER_SYMBOL
        if mem_cap_effective <= 0:
            logging.warning(
                "live.candles.max_memory_candles_per_symbol=%r is non-positive; using default %d",
                mem_cap_raw,
                DEFAULT_MAX_MEMORY_CANDLES_PER_SYMBOL,
            )
            mem_cap_effective = DEFAULT_MAX_MEMORY_CANDLES_PER_SYMBOL
        cm_kwargs["max_memory_candles_per_symbol"] = mem_cap_effective
        disk_cap = require_live_value(config, "max_disk_candles_per_symbol_per_tf")
        if disk_cap is not None:
            cm_kwargs["max_disk_candles_per_symbol_per_tf"] = int(disk_cap)
        lock_timeout = get_optional_live_value(
            config, "candle_lock_timeout_seconds", None
        )
        if lock_timeout not in (None, ""):
            try:
                cm_kwargs["lock_timeout_seconds"] = float(lock_timeout)
            except Exception:
                logging.warning(
                    "Unable to parse live.candles.candle_lock_timeout_seconds=%r; using default",
                    lock_timeout,
                )
        max_concurrent = get_optional_live_value(
            config, "max_concurrent_api_requests", None
        )
        if max_concurrent not in (None, "", 0):
            try:
                cm_kwargs["max_concurrent_requests"] = int(max_concurrent)
            except Exception:
                logging.warning(
                    "Unable to parse live.api.max_concurrent_api_requests=%r; ignoring",
                    max_concurrent,
                )
        try:
            remote_fetch_min_interval_ms = float(
                self._get_fetch_delay_seconds() * 1000.0
            )
        except Exception:
            remote_fetch_min_interval_ms = 0.0
        if remote_fetch_min_interval_ms > 0.0:
            cm_kwargs["remote_fetch_min_interval_ms"] = remote_fetch_min_interval_ms
        raw_page_debug = get_optional_config_value(
            config, "logging.candle_page_debug_symbols", None
        )
        page_debug_symbols = []
        if raw_page_debug not in (None, "", []):
            if isinstance(raw_page_debug, str):
                raw = raw_page_debug.strip()
                if raw:
                    if raw == "*":
                        page_debug_symbols = ["*"]
                    else:
                        raw = raw.replace(",", " ").replace(";", " ")
                        page_debug_symbols = [s for s in raw.split() if s]
            elif isinstance(raw_page_debug, (list, tuple, set)):
                page_debug_symbols = [str(s) for s in raw_page_debug if s]
            if page_debug_symbols:
                cm_kwargs["page_debug_symbols"] = page_debug_symbols
        # Archive fetching: disabled by default for live bots (avoids timeout issues)
        # Set live.candles.enable_archive_candle_fetch=true to enable if needed
        archive_enabled = get_optional_live_value(
            config, "enable_archive_candle_fetch", False
        )
        cm_kwargs["archive_enabled"] = bool(archive_enabled)
        cm_kwargs["urgent_1m_symbols_provider"] = self._urgent_active_candle_symbols
        self.cm = CandlestickManager(**cm_kwargs)
        self.cm.set_stop_requested_callback(self._shutdown_requested)
        self.market_snapshot_provider = MarketSnapshotProvider(
            exchange_name=self.exchange,
            fetch_tickers=getattr(self, "fetch_tickers", None),
            fetch_tickers_for_symbols=getattr(self, "fetch_tickers_for_symbols", None),
            fetch_market_tickers_for_symbols=getattr(self, "fetch_market_tickers_for_symbols", None),
            fetch_fallback_tickers_for_symbols=(
                getattr(self, "fetch_fallback_tickers_for_symbols", None)
                if callable(getattr(self, "_supports_distinct_symbol_ticker_fallback", None))
                and self._supports_distinct_symbol_ticker_fallback()
                else None
            ),
            supports_distinct_symbol_fallback=(
                self._supports_distinct_symbol_ticker_fallback()
                if callable(getattr(self, "_supports_distinct_symbol_ticker_fallback", None))
                else None
            ),
            ticker_strategy=self._market_snapshot_ticker_strategy(),
            fallback_observer=self._handle_market_snapshot_bulk_fallback_event,
        )
        if self.monitor_publisher is not None or self._live_event_pipeline is not None:
            self.cm.set_persist_batch_observer(self._handle_candle_persist_event)
        if self._live_event_pipeline is not None:
            self.cm.set_disk_load_observer(self._handle_candle_disk_load_event)
            self.cm.set_index_contention_observer(self._handle_candle_index_contention_event)
            self.cm.set_ohlc_repair_observer(self._handle_candle_ohlc_repair_event)
            if hasattr(self.ccp, "set_ohlc_repair_observer"):
                self.ccp.set_ohlc_repair_observer(self._handle_candle_ohlc_repair_event)
        # TTL (minutes) for EMA candles on non-traded symbols
        ttl_min = require_live_value(config, "inactive_coin_candle_ttl_minutes")
        self.inactive_coin_candle_ttl_ms = int(float(ttl_min) * 60_000)
        raw_mem_interval = get_optional_config_value(
            config, "logging.memory_snapshot_interval_minutes", 30.0
        )
        try:
            interval_minutes = float(raw_mem_interval)
        except Exception:
            logging.warning(
                "Unable to parse logging.memory_snapshot_interval_minutes=%r; using fallback 30",
                raw_mem_interval,
            )
            interval_minutes = 30.0
        if interval_minutes <= 0.0:
            logging.warning(
                "logging.memory_snapshot_interval_minutes=%r is non-positive; using fallback 30",
                raw_mem_interval,
            )
            interval_minutes = 30.0
        self.memory_snapshot_interval_ms = max(60_000, int(interval_minutes * 60_000))
        raw_volume_threshold = get_optional_config_value(
            config, "logging.volume_refresh_info_threshold_seconds", 30.0
        )
        try:
            volume_threshold = float(raw_volume_threshold)
        except Exception:
            logging.warning(
                "Unable to parse logging.volume_refresh_info_threshold_seconds=%r; using fallback 30",
                raw_volume_threshold,
            )
            volume_threshold = 30.0
        if volume_threshold < 0:
            logging.warning(
                "logging.volume_refresh_info_threshold_seconds=%r is negative; using 0",
                raw_volume_threshold,
            )
            volume_threshold = 0.0
        self.volume_refresh_info_threshold_seconds = float(volume_threshold)
        raw_candle_check_interval = get_optional_config_value(
            config, "logging.candle_disk_check_interval_minutes", 60.0
        )
        try:
            candle_check_minutes = float(raw_candle_check_interval)
        except Exception:
            logging.warning(
                "Unable to parse logging.candle_disk_check_interval_minutes=%r; using fallback 60",
                raw_candle_check_interval,
            )
            candle_check_minutes = 60.0
        if candle_check_minutes < 0:
            logging.warning(
                "logging.candle_disk_check_interval_minutes=%r is negative; disabling",
                raw_candle_check_interval,
            )
            candle_check_minutes = 0.0
        self.candle_disk_check_interval_ms = int(candle_check_minutes * 60_000)
        raw_tail_slack_min = get_optional_config_value(
            config, "logging.candle_disk_check_tail_slack_minutes", 1.0
        )
        try:
            tail_slack_min = float(raw_tail_slack_min)
        except Exception:
            logging.warning(
                "Unable to parse logging.candle_disk_check_tail_slack_minutes=%r; using 1",
                raw_tail_slack_min,
            )
            tail_slack_min = 1.0
        if tail_slack_min < 0:
            tail_slack_min = 0.0
        self.candle_disk_check_tail_slack_ms = int(tail_slack_min * 60_000)
        raw_tail_slack_hours = get_optional_config_value(
            config, "logging.candle_disk_check_tail_slack_hours", 1.0
        )
        try:
            tail_slack_hours = float(raw_tail_slack_hours)
        except Exception:
            logging.warning(
                "Unable to parse logging.candle_disk_check_tail_slack_hours=%r; using 1",
                raw_tail_slack_hours,
            )
            tail_slack_hours = 1.0
        if tail_slack_hours < 0:
            tail_slack_hours = 0.0
        self.candle_disk_check_tail_slack_hour_ms = int(tail_slack_hours * 60 * 60_000)
        self._candle_disk_check_last_ms = 0
        self._candle_disk_coverage_unhealthy_state: dict[tuple[str, str], dict[str, Any]] = {}
        disapproved_mode = self.live_value("disapproved_position_mode")
        self.PB_mode_stop = {"long": disapproved_mode, "short": disapproved_mode}

        # FillEventsManager for PnL tracking (replaces legacy self.pnls list)
        self._pnls_manager: Optional[FillEventsManager] = None
        self._pnls_initialized = False
        # Live-only cooldown backstop; fill events remain the restart-reconstructable source.
        self._entry_cooldown_prev_pos_sizes: dict[str, dict[str, float]] = {}
        self._entry_cooldown_pos_increase_detected_ts: dict[str, dict[str, int]] = {}
        self._entry_cooldown_delta_guard_last_log_ms: dict[tuple[str, str], int] = {}
        self._entry_cooldown_delta_guard_log_interval_ms = 60_000
        # Connector-classified, RAM-only venue suspensions. These intentionally
        # reset on process restart so a restarted bot immediately rechecks the
        # exchange instead of inheriting stale local availability state.
        self._exchange_symbol_unavailable_until_ms: dict[str, int] = {}
        self._exchange_symbol_unavailable_reason_by_symbol: dict[str, str] = {}
        self._orchestrator_exchange_unavailable_symbols: set[str] = set()

        # Health tracking for periodic summary
        self._health_start_ms = utc_ms()
        self._health_orders_placed = 0
        self._health_orders_cancelled = 0
        self._health_fills = 0
        # Authoritative net realized PnL observed during this process.
        self._health_pnl = 0.0
        self._health_errors = 0
        self._health_ws_reconnects = 0
        self._health_rate_limits = 0
        self._health_last_summary_ms = 0
        self._health_summary_lag_ms = None
        self._health_summary_interval_ms = 15 * 60 * 1000  # 15 minutes
        self._last_loop_duration_ms = 0

        self._log_silence_watchdog_phase = "boot"
        self._log_silence_watchdog_stage = "idle"
        self._bot_ready = False

        self._unstuck_native_observation = None
        self._trailing_last_status_check_ms = 0
        self._trailing_status_check_interval_ms = 5 * 60 * 1000
        self._trailing_unchanged_info_log_interval_ms = (
            self.STATUS_OPERATOR_HEARTBEAT_INTERVAL_MS
        )
        self._trailing_operator_visible_baseline_by_key = {}
        self._trailing_operator_visible_ms_by_key = {}
        self._trailing_unavailable_warning_signature = ()
        self._trailing_unavailable_warning_last_ms = 0
        self._trailing_unavailable_warning_interval_ms = 5 * 60 * 1000
        self._trailing_tail_projection_counts: dict[tuple[str, str], int] = {}
        self._orchestrator_trailing_projection_contexts: dict[str, dict[str, dict]] = {}

        # Realized-loss gate logging throttle
        self._loss_gate_last_log_ms = {}
        self._loss_gate_active_state = {}
        self._loss_gate_log_interval_ms = (
            live_event_emitters.REALIZED_LOSS_GATE_BLOCKED_REMINDER_INTERVAL_MS
        )
        # Effective min-cost gate logging throttle
        self._min_effective_cost_last_log_ms = {}
        self._min_effective_cost_log_interval_ms = 60 * 60 * 1000  # 1 hour
        self._min_effective_cost_summary_last_log_ms = 0
        self._min_effective_cost_summary_log_interval_ms = 60 * 60 * 1000
        self._orchestrator_prev_close_ema = {}
        self._orchestrator_close_ema_fallback_counts = {}
        self._runtime_forced_modes = {"long": {}, "short": {}}

    _monitor_record_event = pb_monitor._monitor_record_event
    _monitor_record_error = pb_monitor._monitor_record_error
    _monitor_emit_stop = pb_monitor._monitor_emit_stop
    _monitor_order_payload = pb_monitor._monitor_order_payload
    _monitor_fill_payload = pb_monitor._monitor_fill_payload
    _monitor_record_fill_history = pb_monitor._monitor_record_fill_history
    _monitor_record_price_ticks = pb_monitor._monitor_record_price_ticks
    _monitor_handle_candlestick_persist = pb_monitor._monitor_handle_candlestick_persist
    _build_health_summary_payload = pb_monitor._build_health_summary_payload
    _monitor_recent_orders_payload = pb_monitor._monitor_recent_orders_payload
    _build_monitor_market_section = pb_monitor._build_monitor_market_section
    _build_monitor_trailing_section = pb_monitor._build_monitor_trailing_section
    _build_monitor_forager_section = pb_monitor._build_monitor_forager_section
    _build_monitor_unstuck_section = pb_monitor._build_monitor_unstuck_section
    _build_monitor_runtime_market_hints = pb_monitor._build_monitor_runtime_market_hints
    _build_monitor_runtime_unstuck_hints = (
        pb_monitor._build_monitor_runtime_unstuck_hints
    )
    _update_monitor_runtime_hints = pb_monitor._update_monitor_runtime_hints
    _build_monitor_recent_section = pb_monitor._build_monitor_recent_section
    _build_monitor_position_side_payload = (
        pb_monitor._build_monitor_position_side_payload
    )
    _build_monitor_positions_section = pb_monitor._build_monitor_positions_section
    _build_monitor_snapshot = pb_monitor._build_monitor_snapshot
    _monitor_flush_snapshot = pb_monitor._monitor_flush_snapshot

    def live_value(self, key: str):
        return require_live_value(self.config, key)

    def _record_order_churn_allowance_attempts(
        self, count: int, *, action_kind: str
    ) -> None:
        if count < 0:
            raise ValueError("order churn action count must be non-negative")
        state = getattr(self, "_order_churn_gate_state", None)
        if (
            count == 0
            or state is None
            or not connector_supports_order_churn_gate(self)
            or int(self.live_value("order_replacement_churn_gate_activation_count"))
            <= 0
        ):
            return
        now_monotonic = time.monotonic()
        state.record_action_attempts(count, now_monotonic=now_monotonic)
        window_seconds = (
            float(self.live_value("order_replacement_churn_gate_window_minutes")) * 60.0
        )
        emitter = getattr(self, "_emit_order_churn_actions_accounted_event", None)
        if callable(emitter):
            try:
                emitter(
                    action_count=count,
                    action_kind=action_kind,
                    rolling_count=state.action_attempt_count(
                        now_monotonic=now_monotonic,
                        window_seconds=window_seconds,
                    ),
                    wave=getattr(self, "_order_wave_in_progress", None),
                )
            except Exception as exc:
                logging.debug(
                    "[event] order churn accounting emitter failed | error_type=%s",
                    type(exc).__name__,
                )

    def _loss_gate_enabled(self) -> bool:
        _, enabled, _ = require_loss_realization_policy(self.config)
        return enabled

    def _unstuck_uses_realized_pnl(self) -> bool:
        symbols: list[Optional[str]] = [None]
        symbols.extend(sorted((getattr(self, "coin_overrides", {}) or {}).keys()))
        for pside in ("long", "short"):
            if (
                float(self.bot_value(pside, "total_wallet_exposure_limit_ratio") or 0.0)
                <= 0.0
            ):
                continue
            for symbol in symbols:
                if (
                    bool(self.bp(pside, "unstuck_enabled", symbol))
                    and float(
                        self.bp(pside, "unstuck_loss_allowance_fraction", symbol) or 0.0
                    )
                    > 0.0
                    and float(self.bp(pside, "unstuck_exposure_trigger_ratio", symbol) or 0.0) > 0.0
                ):
                    return True
        return False

    def _orchestrator_uses_realized_pnl(self) -> bool:
        return (
            self._loss_gate_enabled()
            or self._unstuck_uses_realized_pnl()
        )

    def _live_risk_uses_authoritative_pnl(self) -> bool:
        return self._orchestrator_uses_realized_pnl()

    def bot_value(self, pside: str, key: str):
        bot_side = self.config.get("bot", {}).get(pside, {})
        sentinel = object()
        if "." in key:
            root_key, rest = key.split(".", 1)
            root_value = get_grouped_bot_value(bot_side, root_key, default=sentinel)
            if root_value is not sentinel:
                return require_config_value(
                    {root_key: root_value}, f"{root_key}.{rest}"
                )
        value = get_grouped_bot_value(bot_side, key, default=sentinel)
        if value is not sentinel:
            return value
        return require_config_value(self.config, f"bot.{pside}.{key}")

    def _set_log_silence_watchdog_context(
        self, *, phase: Optional[str] = None, stage: Optional[str] = None
    ) -> None:
        if phase is not None:
            self._log_silence_watchdog_phase = str(phase)
        if stage is not None:
            self._log_silence_watchdog_stage = str(stage)

    def _realized_memory_start_ms(self, now_ms: int) -> int:
        """Keep one factual bootstrap origin throughout an uninterrupted run.

        Moving a finite replay suffix forward on every query would silently turn
        exponential memory back into rolling memory. Corrections replay from the
        same origin, including after clock or bootstrap-horizon changes. A restart
        declares a new approximate bounded origin.
        """
        minutes, _ = risk_bootstrap_horizon_minutes(self.config)
        horizon_ms = int(math.floor(minutes * 60_000 + 0.5))
        requested = max(0, int(now_ms) - horizon_ms)
        origin = getattr(self, "_realized_memory_origin_ms", None)
        if origin is not None:
            return origin
        if (
            getattr(self, "exchange", None) == "bitget"
            and horizon_ms == BITGET_UTA_RETENTION_MS
            and (getattr(self, "is_uta", False) or not getattr(self, "_account_mode_detected", True))
            and not self._fill_history_coverage_status(start_ms=requested, end_ms=now_ms)["ready"]
        ):
            # A readiness probe before first acquisition must not fix the
            # 90-day origin just outside the range UTA can still return.
            return requested
        self._realized_memory_origin_ms = requested
        return requested

    def _pnl_history_acquisition_lookback(self, now_ms=None):
        now_ms = int(self.get_exchange_time() if now_ms is None else now_ms)
        starts = []
        if self._live_risk_uses_authoritative_pnl():
            starts.append(self._strict_pnl_history_start_ms(now_ms))
        if hsl_live.runtime.enabled(self):
            starts.append(hsl_live.runtime.history_start_ms(self, now_ms))
        if any(start is None for start in starts):
            return PnlsLookback("all", math.inf)
        if not starts:
            minutes, _ = risk_bootstrap_horizon_minutes(self.config)
            starts.append(max(0, now_ms - int(math.floor(minutes * 60_000 + 0.5))))
        # Legacy internal acquisition helper uses days; the public v9 fields and
        # the risk recurrence are expressed in minutes.
        return PnlsLookback("window", (now_ms - min(starts)) / 86_400_000.0)

    def _strict_pnl_history_start_ms(self, now_ms):
        if self._orchestrator_uses_realized_pnl():
            return self._realized_memory_start_ms(now_ms)
        return None

    def _pnls_lookback_start_ms(self) -> Optional[int]:
        config = getattr(self, "config", None)
        if config is None:
            return None
        return self._strict_pnl_history_start_ms(int(self.get_exchange_time()))

    def _fill_history_coverage_status(
        self,
        *,
        start_ms: Optional[int],
        end_ms: Optional[int] = None,
    ) -> dict[str, object]:
        manager = getattr(self, "_pnls_manager", None)
        if manager is None:
            return {
                "ready": False,
                "reason": "missing_pnl_manager",
                "history_scope": "unknown",
                "covered_start_ms": 0,
                "oldest_event_ts": 0,
            }
        get_coverage_status = getattr(manager, "get_coverage_status", None)
        if not callable(get_coverage_status):
            return {
                "ready": False,
                "reason": "missing_coverage_api",
                "history_scope": "unknown",
                "covered_start_ms": 0,
                "oldest_event_ts": 0,
            }
        return dict(get_coverage_status(start_ms=start_ms, end_ms=end_ms))

    def _fill_history_coverage_ready(self) -> bool:
        try:
            now_ms = self.get_exchange_time()
            lookback = self._pnl_history_acquisition_lookback(now_ms)
            pnl_start_ms = lookback.fill_cache_age_limit_ms(now_ms)
            coverage_required, start_ms = self._required_fill_history_start_ms(
                now_ms, pnl_start_ms=pnl_start_ms
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            return False
        if not coverage_required:
            return True
        status = self._fill_history_coverage_status(
            start_ms=start_ms,
            end_ms=now_ms,
        )
        return bool(status.get("ready", False))

    @staticmethod
    def _entry_cooldown_fill_lookback_minutes(cooldown_minutes: float) -> int:
        if cooldown_minutes <= 0.0:
            return 0
        return 1 if cooldown_minutes < 1.0 else int(math.ceil(cooldown_minutes)) + 1

    def _entry_cooldown_horizon(self, pside, symbol=None) -> float:
        from config.entry_cooldown import maximum_duration

        return maximum_duration(
            {
                "base_duration_minutes": self.bp(pside, "risk_entry_cooldown_minutes", symbol),
                "min_duration_minutes": self.bp(
                    pside, "entry_cooldown_min_duration_minutes", symbol
                ),
                "max_duration_minutes": self.bp(
                    pside, "entry_cooldown_max_duration_minutes", symbol
                ),
                "weights_minutes": self.bp(pside, "entry_cooldown_weights_minutes", symbol),
            }
        )

    def _max_configured_entry_cooldown_minutes(self) -> float:
        overrides = getattr(self, "coin_overrides", {}) or {}
        config = getattr(self, "config", {})
        source = get_authored_side_universe_sources(config, "approved_coins", {})
        horizons = []
        for pside in ("long", "short"):
            if not self.is_pside_enabled(pside):
                continue
            raw = source.get(pside) if isinstance(source, dict) else source
            approved = getattr(self, "approved_coins_minus_ignored_coins", {}).get(pside)
            explicit = isinstance(raw, (list, tuple, set)) and not any(
                str(coin).strip().lower() == "all" for coin in raw
            )
            held = {
                symbol for symbol, positions in getattr(self, "positions", {}).items()
                if positions.get(pside, {}).get("size", 0.0) != 0.0
            }
            # Held positions can still DCA after removal under graceful stop.
            # Include them even before a restart has resolved per-cycle modes.
            # An explicitly empty source is already resolved. For a nonempty
            # unresolved selection (or an all universe), retain the default.
            # Otherwise each eligible symbol supplies its effective policy.
            if explicit and (approved or not raw):
                eligible = held | {
                    symbol for symbol in (approved or ())
                    if raw and self.is_approved(pside, symbol)
                }
                symbols = sorted(eligible.intersection(overrides))
                if eligible.difference(overrides):
                    symbols.append(None)
            else:
                symbols = [None, *sorted(overrides)]
            horizons.extend(
                Passivbot._entry_cooldown_horizon(self, pside, symbol)
                for symbol in symbols
                if symbol is None or symbol in held or self.is_approved(pside, symbol)
            )
        return max(horizons, default=0.0)

    def _required_pnl_history_start_ms(
        self, now_ms: int, *, pnl_start_ms: Optional[int]
    ) -> tuple[bool, Optional[int]]:
        """Return the earliest fill whose PnL an enabled risk consumer needs."""
        return (
            (True, self._strict_pnl_history_start_ms(now_ms))
            if self._live_risk_uses_authoritative_pnl()
            else (False, None)
        )

    def _required_fill_history_start_ms(
        self, now_ms: int, *, pnl_start_ms: Optional[int]
    ) -> tuple[bool, Optional[int]]:
        """Return whether planning needs historical coverage and its earliest timestamp."""
        pnl_required, pnl_start_ms = self._required_pnl_history_start_ms(
            now_ms,
            pnl_start_ms=pnl_start_ms,
        )
        required_starts: list[Optional[int]] = []
        if pnl_required:
            required_starts.append(pnl_start_ms)
        cooldown_lookback_minutes = self._entry_cooldown_fill_lookback_minutes(
            self._max_configured_entry_cooldown_minutes()
        )
        if cooldown_lookback_minutes > 0:
            required_starts.append(
                max(0, int(now_ms) - cooldown_lookback_minutes * 60_000)
            )
        if not required_starts:
            return False, None
        if any(start is None for start in required_starts):
            return True, None
        return True, min(int(start) for start in required_starts if start is not None)

    def _required_pnl_events(
        self,
        events: list,
        now_ms: int,
        *,
        pnl_start_ms: Optional[int],
        required: bool,
        required_start_ms: Optional[int],
    ) -> list:
        """Select rows that can block the enabled live PnL consumers."""
        if not required:
            return []
        if required_start_ms is None:
            return list(events)
        return [
            event for event in events if int(event.timestamp) >= int(required_start_ms)
        ]

    def _assert_no_pending_pnl_events(self, events: list, *, context: str) -> None:
        try:
            FillEventsManager.assert_no_pending_pnl(events, context=context)
        except RuntimeError as exc:
            raise PendingRealizedPnl(str(exc)) from exc

    @staticmethod
    def _pnl_event_preview(events: Iterable[Any]) -> str:
        preview = ",".join(
            f"{str(getattr(ev, 'id', ''))[:12]}:{getattr(ev, 'symbol', '')}:"
            f"{getattr(ev, 'position_side', '')}:{getattr(ev, 'pb_order_type', '')}"
            for ev in list(events)[:5]
        )
        return preview

    def _assert_pnl_history_safe_for_risk(
        self,
        events: list,
        *,
        context: str,
        start_ms: Optional[int],
        end_ms: Optional[int] = None,
        require_coverage: bool = True,
        allow_incomplete: bool = False,
    ) -> None:
        """Fail before risk gates consume incomplete realized-PnL history.

        `allow_incomplete=True` (B2.1 incomplete-history policy: the `always`
        restart policy with a proven current episode, or the explicit per-run
        operator override) converts coverage-category failures into a loud
        critical log and proceeds. Pending or degraded PnL data still raises:
        corrupt evidence is never acceptable, only provably-incomplete
        evidence can be waived.
        """
        self._assert_no_pending_pnl_events(events, context=context)
        degraded = [
            event
            for event in events
            if str(getattr(event, "pnl_source", "") or "").lower()
            == PNL_SOURCE_SYNTHETIC_DEGRADED
        ]
        if degraded:
            preview = self._pnl_event_preview(degraded)
            suffix = f", +{len(degraded) - 5} more" if len(degraded) > 5 else ""
            raise DegradedRealizedPnl(
                f"{context}: degraded realized PnL for {len(degraded)} close fill(s): "
                f"{preview}{suffix}"
            )
        if not require_coverage or self._pnls_manager is None:
            return
        try:
            self._assert_pnl_history_coverage_for_risk(
                context=context, start_ms=start_ms, end_ms=end_ms
            )
        except FillEventCacheContractError:
            raise
        except (RuntimeError, FillHistoryCoverageUnavailable) as exc:
            if not allow_incomplete:
                raise
            logging.critical(
                "[risk] %s: proceeding on INCOMPLETE fill history by explicit "
                "policy/override; panic/cooldown/no-restart may be wrong | %s",
                context,
                exc,
            )

    def _assert_pnl_history_coverage_for_risk(
        self,
        *,
        context: str,
        start_ms: Optional[int],
        end_ms: Optional[int] = None,
    ) -> None:
        if end_ms is None:
            try:
                end_ms = int(self.get_exchange_time())
            except (AttributeError, TypeError, ValueError):
                end_ms = None

        status = self._fill_history_coverage_status(start_ms=start_ms, end_ms=end_ms)
        reason = str(status.get("reason", "unknown"))
        if reason in {"cache_metadata_event_mismatch", "malformed_known_gap"}:
            raise FillEventCacheContractError(
                f"{context}: fill history cache evidence is contradictory "
                f"(reason={reason})"
            )
        if reason in {"missing_cache", "missing_coverage_api"}:
            raise FillHistoryCoverageUnavailable(
                f"{context}: fill history coverage unavailable; "
                f"missing FillEventsManager cache coverage API (reason={reason})"
            )
        if reason == "known_gap_overlaps_lookback":
            raise FillHistoryCoverageUnavailable(
                f"{context}: fill history gap overlaps risk lookback "
                f"start={start_ms if start_ms is not None else 'all'} "
                f"end={end_ms if end_ms is not None else 'latest'} "
                f"gap={int(status.get('gap_start_ts', 0) or 0)}-"
                f"{int(status.get('gap_end_ts', 0) or 0)} "
                f"reason={status.get('gap_reason', 'unknown')}"
            )

        if bool(status.get("ready", False)):
            return
        history_scope = str(status.get("history_scope", "unknown"))
        if start_ms is None:
            raise FillHistoryCoverageUnavailable(
                f"{context}: fill history coverage unknown for full-history risk lookback "
                f"(history_scope={history_scope})"
            )
        covered_start_ms = int(status.get("covered_start_ms", 0) or 0)
        metadata_oldest = int(status.get("oldest_event_ts", 0) or 0)
        raise FillHistoryCoverageUnavailable(
            f"{context}: fill history coverage unknown for risk lookback "
            f"start={int(start_ms)} covered_start={covered_start_ms} "
            f"oldest_event={metadata_oldest} history_scope={history_scope}"
        )

    _get_exchange_fee_fractions = exchange_params._get_exchange_fee_fractions
    _orchestrator_exchange_params = exchange_params._orchestrator_exchange_params

    def _filter_approved_symbols(self, pside: str, symbols: set[str]) -> set[str]:
        """Hook: exchange-specific filtering for approved symbols used for new entries."""
        return symbols

    def _assert_supported_live_state(self) -> None:
        """Hook: exchange-specific startup/runtime validation for unsupported live state."""
        # Config-only unavailable symbols may be skipped; exchange state cannot.
        for symbol, sides in getattr(self, "positions", {}).items():
            if symbol not in self.markets_dict and any(
                side["size"] != 0 for side in sides.values()
            ):
                raise KeyError(symbol)
        for symbol, orders in getattr(self, "open_orders", {}).items():
            if orders and symbol not in self.markets_dict:
                raise KeyError(symbol)
        dated_symbols = sorted(self._unsupported_dated_futures_symbols_in_live_state())
        if dated_symbols:
            raise FatalBotException(
                "Unsupported dated futures contracts detected in live state: "
                f"{', '.join(dated_symbols)}. Passivbot live supports perpetual swaps; "
                "close/cancel dated futures contracts and remove them from approved coins or "
                "coin overrides before starting the bot."
            )
        return None

    def _market_has_settlement_date(self, market: dict) -> bool:
        if not isinstance(market, dict):
            return False
        if bool(market.get("swap")):
            return False
        if bool(market.get("future")):
            return True
        if str(market.get("type") or "").lower() == "future":
            return True
        for key in ("expiry", "expiryDatetime", "deliveryDate", "settlementDate"):
            if market.get(key) not in (None, "", 0):
                return True
        info = market.get("info")
        if isinstance(info, dict):
            for key in (
                "expiry",
                "expiryDate",
                "expiryTime",
                "deliveryDate",
                "deliveryTime",
                "settlementDate",
            ):
                if info.get(key) not in (None, "", 0):
                    return True
        return False

    def _unsupported_dated_futures_symbols_in_live_state(self) -> set[str]:
        markets = getattr(self, "markets_dict", {}) or {}
        symbols: set[str] = set()
        symbols.update(getattr(self, "active_symbols", []) or [])
        symbols.update(getattr(self, "coin_overrides", {}) or {})
        for side_symbols in getattr(
            self, "approved_coins_minus_ignored_coins", {}
        ).values():
            symbols.update(side_symbols or [])
        for symbol, sides in (getattr(self, "positions", {}) or {}).items():
            if not isinstance(sides, dict):
                continue
            for pside in ("long", "short"):
                try:
                    if float(sides.get(pside, {}).get("size", 0.0) or 0.0) != 0.0:
                        symbols.add(symbol)
                except Exception:
                    continue
        for symbol, orders in (getattr(self, "open_orders", {}) or {}).items():
            if orders:
                symbols.add(symbol)
        return {
            symbol
            for symbol in symbols
            if symbol in markets and self._market_has_settlement_date(markets[symbol])
        }

    def _build_ccxt_options(self, overrides: Optional[dict] = None) -> dict:
        options = {"adjustForTimeDifference": True}
        recv_window = get_optional_live_value(self.config, "recv_window_ms", None)
        if recv_window not in (None, ""):
            try:
                recv_int = int(float(recv_window))
                if recv_int > 0:
                    options["recvWindow"] = recv_int
            except (TypeError, ValueError):
                logging.warning(
                    "Unable to parse live.api.recv_window_milliseconds=%r; ignoring", recv_window
                )
        if overrides:
            options.update(overrides)
        return options

    def _is_exchange_time_sync_error(self, exc: BaseException) -> bool:
        """Return True for CCXT timestamp/nonce errors recoverable by clock sync."""
        needles = (
            "invalidnonce",
            "invalid nonce",
            "kc-api-timestamp",
            "recvwindow",
            "recv window",
            "timestamp for this request",
            "outside of the recvwindow",
            '"code":-1021',
            "'code': -1021",
            "code=-1021",
        )
        pending: list[BaseException] = [exc]
        queued: set[int] = {id(exc)}
        seen: set[int] = set()
        for _ in range(8):
            if not pending:
                break
            current = pending.pop(0)
            current_id = id(current)
            queued.discard(current_id)
            if current_id in seen:
                continue
            seen.add(current_id)
            try:
                if isinstance(current, getattr(ccxt_errors, "InvalidNonce", tuple())):
                    return True
            except BaseException:
                pass
            if exception_type_name_contains(current, ("invalidnonce",)):
                return True
            if exception_text_contains(current, needles):
                return True
            for attr in ("__cause__", "__context__"):
                try:
                    candidate = BaseException.__getattribute__(current, attr)
                except BaseException:
                    continue
                try:
                    candidate_id = id(candidate)
                    if (
                        isinstance(candidate, BaseException)
                        and candidate_id not in seen
                        and candidate_id not in queued
                    ):
                        pending.append(candidate)
                        queued.add(candidate_id)
                except BaseException:
                    continue
        return False

    async def _maybe_recover_exchange_time_sync(
        self, exc: BaseException, *, source: str
    ) -> bool:
        """Force CCXT time-difference refresh after exchange timestamp/nonce drift."""
        if not self._is_exchange_time_sync_error(exc):
            return False
        synced_clients = []
        failed_clients = []
        for client_name in ("cca", "ccp"):
            client = getattr(self, client_name, None)
            if client is None:
                continue
            sync = getattr(client, "load_time_difference", None)
            if sync is None:
                continue
            options = getattr(client, "options", {}) or {}
            before = options.get("timeDifference")
            try:
                result = sync()
                if inspect.isawaitable(result):
                    await result
                after = (getattr(client, "options", {}) or {}).get("timeDifference")
                synced_clients.append(
                    f"{client_name}:{Passivbot._format_exchange_time_sync_offset(before)}"
                    f"->{Passivbot._format_exchange_time_sync_offset(after)}"
                )
            except Exception as sync_exc:
                failed_clients.append(
                    f"{client_name}:{bounded_exception_type(sync_exc)}"
                )
        if not synced_clients and not failed_clients:
            logging.warning(
                "%s",
                Passivbot._format_exchange_time_sync_warning(
                    source=source,
                    error=exc,
                    synced_clients=synced_clients,
                    failed_clients=failed_clients,
                    hook_available=False,
                ),
            )
            self._emit_exchange_time_sync_event(
                source=source,
                error=exc,
                synced_clients=synced_clients,
                failed_clients=failed_clients,
                hook_available=False,
            )
            return False
        now_ms = utc_ms()
        last_ms = int(getattr(self, "_exchange_time_sync_last_log_ms", 0) or 0)
        level = logging.WARNING if now_ms - last_ms >= 60_000 else logging.DEBUG
        self._exchange_time_sync_last_log_ms = now_ms
        logging.log(
            level,
            "%s",
            Passivbot._format_exchange_time_sync_warning(
                source=source,
                error=exc,
                synced_clients=synced_clients,
                failed_clients=failed_clients,
                hook_available=True,
            ),
        )
        self._emit_exchange_time_sync_event(
            source=source,
            error=exc,
            synced_clients=synced_clients,
            failed_clients=failed_clients,
            hook_available=True,
        )
        return bool(synced_clients)

    def _build_startup_side_activity(self) -> dict[str, Any]:
        """Build the bounded per-side permission and effective entry activity observation."""
        activation = side_activation(self.config)
        sides: dict[str, dict[str, Any]] = {}
        for side in ("long", "short"):
            if not activation[side]:
                sides[side] = {
                    "enabled": False,
                    "active": False,
                    "max_positions": None,
                    "total_wallet_exposure_limit_ratio": None,
                    "inactive_reasons": ["side_disabled"],
                }
                continue

            raw_max_positions = float(self.bot_value(side, "n_positions") or 0.0)
            max_positions_finite = math.isfinite(raw_max_positions)
            max_positions = int(round(raw_max_positions)) if max_positions_finite else None
            raw_twel = float(self.bot_value(side, "total_wallet_exposure_limit_ratio") or 0.0)
            twel_finite = math.isfinite(raw_twel)
            twel = raw_twel if twel_finite else None

            has_positions = max_positions is not None and max_positions > 0
            has_twel = twel is not None and twel > 0.0
            is_active = has_positions and has_twel
            inactive_reasons: list[str] = []
            if not has_positions:
                if not max_positions_finite:
                    inactive_reasons.append("max_positions_non_finite")
                elif max_positions == 0:
                    inactive_reasons.append("max_positions_zero")
                else:
                    inactive_reasons.append("max_positions_non_positive")
            if not has_twel:
                if not twel_finite:
                    inactive_reasons.append("twel_non_finite")
                elif twel == 0.0:
                    inactive_reasons.append("twel_zero")
                else:
                    inactive_reasons.append("twel_non_positive")

            sides[side] = {
                "enabled": True,
                "active": is_active,
                "max_positions": max_positions,
                "total_wallet_exposure_limit_ratio": twel,
                "inactive_reasons": inactive_reasons,
            }

        long_active = bool(sides["long"]["active"])
        short_active = bool(sides["short"]["active"])
        if long_active and short_active:
            mode = "LONG + SHORT"
        elif long_active:
            mode = "LONG only"
        elif short_active:
            mode = "SHORT only"
        else:
            mode = "DISABLED"
        return {
            "mode": mode,
            "entries_active": long_active or short_active,
            "sides": sides,
        }

    def _try_build_startup_side_activity(self) -> dict[str, Any] | None:
        """Build startup side activity when prepared bot activation flags are present."""
        config = getattr(self, "config", None)
        bot_cfg = config.get("bot") if isinstance(config, Mapping) else None
        if not (
            isinstance(bot_cfg, Mapping)
            and isinstance(bot_cfg.get("long"), Mapping)
            and isinstance(bot_cfg.get("short"), Mapping)
            and "enabled" in bot_cfg["long"]
            and "enabled" in bot_cfg["short"]
        ):
            return None
        return Passivbot._build_startup_side_activity(self)

    def _log_startup_banner(self) -> None:
        """Log a startup banner with key configuration info."""
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        user = self.user
        exchange = self.exchange

        side_activity = getattr(self, "_startup_side_activity", None)
        if not isinstance(side_activity, Mapping):
            side_activity = Passivbot._build_startup_side_activity(self)
        mode = str(side_activity["mode"])
        sides = side_activity["sides"]

        position_limits = []
        exposure_limits = []
        for side, label in (("long", "L"), ("short", "S")):
            entry = sides[side]
            if not entry["enabled"]:
                position_limits.append(f"{label}:disabled")
                exposure_limits.append(f"{label}:disabled")
            elif entry["active"]:
                position_limits.append(f"{label}:{int(entry['max_positions'])}")
                exposure_limits.append(
                    f"{label}:{float(entry['total_wallet_exposure_limit_ratio']):.0%}"
                )
            else:
                position_limits.append(f"{label}:inactive")
                exposure_limits.append(f"{label}:inactive")

        # Build content lines and calculate width dynamically
        line1 = f"  PASSIVBOT  │  {exchange}:{user}  │  {now}  "
        line2 = (
            f"  Mode: {mode}  │  Max positions: {' '.join(position_limits)}"
            f"  │  TWEL: {' '.join(exposure_limits)}  "
        )
        width = max(len(line1), len(line2), 50)  # minimum 50 chars
        border = "═" * width

        # Pad lines to match width
        line1 = line1.ljust(width)
        line2 = line2.ljust(width)

        logging.info("╔%s╗", border)
        logging.info("║%s║", line1)
        logging.info("╠%s╣", border)
        logging.info("║%s║", line2)
        logging.info("╚%s╝", border)
        if not getattr(self, "_startup_side_activity_projected", False):
            summary = format_startup_side_activity_summary(side_activity)
            if summary:
                logging.info("[boot] side activation | %s", summary)
            if not side_activity["entries_active"]:
                logging.info(
                    "[boot] entries disabled on both sides; held-position management follows configured modes"
                )
        runtime = self.runtime_identity
        dirty_suffix = "+dirty" if runtime.python_git_dirty else ""
        logging.info(
            "[runtime] run=%s pb=%s python=%s%s config=%s rust_source=%s rust_artifact=%s",
            runtime.run_id[:12],
            runtime.passivbot_version,
            runtime.python_git_commit[:12],
            dirty_suffix,
            runtime.config_sha256[:12],
            runtime.rust_source_sha256[:12],
            runtime.rust_artifact_sha256[:12],
        )
        if self._live_market_orders_allowed():
            logging.warning(
                "[order] live market order execution is enabled | "
                "market_order_near_touch_fraction=%s; crossing/near-touch orders may be "
                "submitted as market orders and live exchange slippage controls apply",
                require_config_value(self.config, 'bot.portfolio.execution.market_order_near_touch_fraction'),
            )

    def _format_duration(self, ms: int) -> str:
        """Format milliseconds as human-readable duration (e.g., '2d5h15m')."""
        total_seconds = ms // 1000
        days, remainder = divmod(total_seconds, 86400)
        hours, remainder = divmod(remainder, 3600)
        minutes, seconds = divmod(remainder, 60)
        if days > 0:
            return f"{days}d{hours}h{minutes}m"
        if hours > 0:
            return f"{hours}h{minutes}m"
        if minutes > 0:
            return f"{minutes}m{seconds}s"
        return f"{seconds}s"

    def _maybe_log_health_summary(self) -> None:
        """Log periodic health summary if interval has elapsed."""
        now_ms = utc_ms()
        previous_ms = int(getattr(self, "_health_last_summary_ms", 0) or 0)
        interval_ms = max(0, int(getattr(self, "_health_summary_interval_ms", 0) or 0))
        if (now_ms - previous_ms) < interval_ms:
            return
        if previous_ms > 0:
            self._health_summary_lag_ms = max(
                0, int(now_ms - previous_ms - interval_ms)
            )
        else:
            self._health_summary_lag_ms = None
        self._health_last_summary_ms = now_ms
        self._log_health_summary()

    def _log_health_summary(self) -> None:
        """Log a health summary with uptime and counters."""
        now_ms = utc_ms()
        emit_health_summary = getattr(self, "_emit_health_summary_event", None)
        can_emit = callable(emit_health_summary)
        pipeline = getattr(self, "_live_event_pipeline", None)
        confirm_timing = getattr(pipeline, "confirm_timing_snapshot", None)
        restore_timing = getattr(pipeline, "restore_timing_snapshot", None)
        timing_snapshot_token = None
        try:
            payload_result = self._build_health_summary_payload(
                now_ms=now_ms,
                reset_event_pipeline_timing=can_emit,
            )
            if isinstance(payload_result, tuple):
                health_payload, timing_snapshot_token = payload_result
            else:
                health_payload = payload_result
                timing_snapshot_token = None
            try:
                health_payload.update(readiness_payload(self, now_ms))
            except Exception as exc:
                health_payload["console_readiness"] = "unavailable"
                logging.debug(
                    "[health] readiness projection failed | error_type=%s",
                    type(exc).__name__,
                )
            health_console_available = bool(
                can_emit
                and Passivbot._live_event_console_available(self)
                and getattr(pipeline, "console_sink", None) is not None
            )
            if not health_console_available:
                for line in split_health_console(
                    format_periodic_health_summary(health_payload)
                ):
                    logging.info(line)
            if can_emit:
                emitted = emit_health_summary(health_payload)
                if emitted is None:
                    if callable(restore_timing) and timing_snapshot_token is not None:
                        restore_timing(timing_snapshot_token)
                elif callable(confirm_timing) and timing_snapshot_token is not None:
                    confirm_timing(timing_snapshot_token)
        except Exception as exc:
            if callable(restore_timing) and timing_snapshot_token is not None:
                restore_timing(timing_snapshot_token)
            logging.debug("[event] failed preparing health summary event: %s", exc)
        self._maybe_log_candle_health_summary()

    def _unstuck_loss_allowance_fraction_overrides_for_logging(
        self, pside: str
    ) -> dict[str, float]:
        base_fraction = float(self.bot_value(pside, "unstuck_loss_allowance_fraction") or 0.0)
        out: dict[str, float] = {}
        for symbol in sorted((getattr(self, "coin_overrides", {}) or {}).keys()):
            fraction = float(self.bp(pside, "unstuck_loss_allowance_fraction", symbol) or 0.0)
            if abs(fraction - base_fraction) > 1e-15:
                out[symbol] = fraction
        return out

    def _calc_unstuck_allowance_for_logging(self, pside: str) -> dict:
        """Calculate raw unstuck allowance values for logging (including negative)."""
        twel = float(self.bot_value(pside, "total_wallet_exposure_limit_ratio") or 0.0)
        if twel <= 0.0:
            return {"status": "disabled"}

        fraction = float(self.bot_value(pside, "unstuck_loss_allowance_fraction") or 0.0)
        override_fractions = self._unstuck_loss_allowance_fraction_overrides_for_logging(pside)
        if fraction <= 0.0 and not any(
            override_fraction > 0.0 for override_fraction in override_fractions.values()
        ):
            return {"status": "unstuck_disabled"}

        if self._pnls_manager is None:
            return {"status": "no_pnl_manager"}

        memory = self._get_realized_loss_memory()
        if memory is None:
            return {"status": "realized_memory_unavailable"}
        drawdown = memory["drawdown"]
        balance_raw = self.get_raw_balance()
        balance_peak = balance_raw + drawdown
        change_from_peak_percent = (balance_raw / balance_peak - 1.0) * 100.0
        allowance = float(pbr.calc_auto_unstuck_allowance_v9(balance_raw, fraction, twel, drawdown))
        override_allowances = {
            symbol: float(pbr.calc_auto_unstuck_allowance_v9(balance_raw, override_fraction, twel, drawdown))
            for symbol, override_fraction in override_fractions.items()
        }

        return {
            "status": "ok",
            "allowance": allowance,
            # Signed deficit is observability only; execution uses Rust output.
            "raw_allowance": fraction * twel * balance_peak - drawdown,
            "peak": balance_peak,
            "change_from_peak_percent": change_from_peak_percent,
            "loss_allowance_fraction": fraction,
            "override_loss_allowance_fractions": override_fractions,
            "override_allowances": override_allowances,
        }

    @staticmethod
    def _status_materiality_number(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def _maybe_log_unstuck_status(self) -> None:
        unstuck_diagnostics.maybe_log_status(self)

    def _active_trailing_position_sides(self) -> list[tuple[str, str, dict]]:
        out: list[tuple[str, str, dict]] = []
        positions = getattr(self, "positions", {}) or {}
        if not isinstance(positions, dict):
            return out
        for symbol, pos_entry in sorted(positions.items()):
            if not isinstance(pos_entry, dict):
                continue
            for pside in ("long", "short"):
                pos = pos_entry.get(pside, {})
                if not isinstance(pos, dict):
                    continue
                try:
                    size = float(pos.get("size", 0.0) or 0.0)
                except (TypeError, ValueError):
                    continue
                if size == 0.0:
                    continue
                try:
                    trailing_active = bool(self.is_trailing(symbol, pside))
                except Exception:
                    trailing_active = False
                if trailing_active:
                    out.append((str(symbol), pside, dict(pos)))
        return out

    @staticmethod
    def _trailing_status_float(value, default: float = 0.0) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return float(default)
        return number if math.isfinite(number) else float(default)

    @staticmethod
    def _trailing_status_qualitative_signature(payload: dict) -> tuple:
        return (
            bool(payload.get("diagnostics_supported", True)),
            str(payload.get("strategy_kind") or ""),
            str(payload.get("status") or payload.get("trailing_status") or "unknown"),
            str(payload.get("selected_mode") or ""),
            str(payload.get("order_type") or ""),
            bool(payload.get("triggered", False)),
            bool(payload.get("threshold_met")) if "threshold_met" in payload else None,
            (
                bool(payload.get("retracement_met"))
                if "retracement_met" in payload
                else None
            ),
            str(payload.get("unsupported_reason") or ""),
        )

    @staticmethod
    def _trailing_status_item_key(item: dict) -> tuple[str, str, str]:
        return (
            str(item.get("symbol") or ""),
            str(item.get("pside") or ""),
            str(item.get("kind") or "position"),
        )

    @classmethod
    def _trailing_status_number_materially_changed(
        cls,
        baseline: float | None,
        current: float | None,
        *,
        relative: bool,
    ) -> bool:
        if baseline is None or current is None:
            return baseline != current
        delta = abs(current - baseline)
        if relative:
            boundary = (
                max(abs(baseline), 1e-12)
                * cls.TRAILING_PRICE_MATERIALITY_RELATIVE_DELTA
            )
            return delta > boundary or math.isclose(
                delta, boundary, rel_tol=1e-12, abs_tol=0.0
            )
        boundary = cls.TRAILING_RATIO_MATERIALITY_ABSOLUTE_DELTA
        return delta > boundary or math.isclose(
            delta, boundary, rel_tol=1e-12, abs_tol=0.0
        )

    def _trailing_status_operator_decision(
        self, item: dict, now_ms: int
    ) -> tuple[bool, bool]:
        key = self._trailing_status_item_key(item)
        payload = dict(item.get("payload", {}) or {})
        baselines = getattr(self, "_trailing_operator_visible_baseline_by_key", None)
        if not isinstance(baselines, dict):
            baselines = {}
            self._trailing_operator_visible_baseline_by_key = baselines
        visible_ms = getattr(self, "_trailing_operator_visible_ms_by_key", None)
        if not isinstance(visible_ms, dict):
            visible_ms = {}
            self._trailing_operator_visible_ms_by_key = visible_ms
        values = {
            name: self._status_materiality_number(payload.get(name))
            for name in (
                "threshold_fraction",
                "retracement_fraction",
                "threshold_price",
                "retracement_price",
            )
        }
        qualitative = self._trailing_status_qualitative_signature(payload)
        baseline = baselines.get(key)
        material_changed = baseline is None or qualitative != baseline["qualitative"]
        if not material_changed:
            for name in ("threshold_fraction", "retracement_fraction"):
                if self._trailing_status_number_materially_changed(
                    baseline["values"][name], values[name], relative=False
                ):
                    material_changed = True
                    break
        if not material_changed:
            for name in ("threshold_price", "retracement_price"):
                if self._trailing_status_number_materially_changed(
                    baseline["values"][name], values[name], relative=True
                ):
                    material_changed = True
                    break
        heartbeat_interval_ms = int(
            getattr(
                self,
                "_trailing_unchanged_info_log_interval_ms",
                self.STATUS_OPERATOR_HEARTBEAT_INTERVAL_MS,
            )
        )
        heartbeat = (
            not material_changed
            and now_ms - int(visible_ms.get(key, 0) or 0) >= heartbeat_interval_ms
        )
        if material_changed or heartbeat:
            baselines[key] = {"qualitative": qualitative, "values": values}
            visible_ms[key] = now_ms
        return material_changed or heartbeat, material_changed

    def _unsupported_trailing_status_item(
        self,
        *,
        symbol: str,
        pside: str,
        pos: dict,
        strategy_kind: str,
        reason: str,
    ) -> dict:
        return {
            "symbol": symbol,
            "pside": pside,
            "kind": "position",
            "payload": {
                "kind": "position",
                "diagnostics_supported": False,
                "strategy_kind": strategy_kind,
                "unsupported_reason": reason,
                "status": "active_unsupported",
                "position_size": self._trailing_status_float(pos.get("size")),
                "position_price": self._trailing_status_float(pos.get("price")),
            },
        }

    def _build_trailing_status_items(self) -> list[dict]:
        active_sides = self._active_trailing_position_sides()
        if not active_sides:
            return []
        strategy_kind = normalize_strategy_kind(
            get_optional_config_value(self.config, 'bot.portfolio.strategy_kind')
            if isinstance(getattr(self, "config", None), dict)
            else None
        )
        try:
            market = self._build_monitor_market_section()
        except Exception as exc:
            return [
                self._unsupported_trailing_status_item(
                    symbol=symbol,
                    pside=pside,
                    pos=pos,
                    strategy_kind=strategy_kind,
                    reason=f"market_snapshot_unavailable:{type(exc).__name__}",
                )
                for symbol, pside, pos in active_sides
            ]
        try:
            balance_raw = float(self.get_raw_balance())
        except Exception:
            balance_raw = float(getattr(self, "balance_raw", 0.0) or 0.0)
        try:
            trailing_section = self._build_monitor_trailing_section(
                balance_raw=balance_raw,
                market=market,
            )
        except Exception as exc:
            return [
                self._unsupported_trailing_status_item(
                    symbol=symbol,
                    pside=pside,
                    pos=pos,
                    strategy_kind=strategy_kind,
                    reason=f"diagnostic_build_failed:{type(exc).__name__}",
                )
                for symbol, pside, pos in active_sides
            ]
        meta = (
            trailing_section.get("_meta", {})
            if isinstance(trailing_section, dict)
            else {}
        )
        if isinstance(meta, dict) and meta.get("diagnostics_supported") is False:
            reason = str(meta.get("reason") or "diagnostics_unsupported")
            return [
                self._unsupported_trailing_status_item(
                    symbol=symbol,
                    pside=pside,
                    pos=pos,
                    strategy_kind=str(meta.get("strategy_kind") or strategy_kind),
                    reason=reason,
                )
                for symbol, pside, pos in active_sides
            ]
        out: list[dict] = []
        for symbol, pside, pos in active_sides:
            symbol_section = (
                trailing_section.get(symbol, {})
                if isinstance(trailing_section, dict)
                else {}
            )
            side_section = (
                symbol_section.get(pside, {})
                if isinstance(symbol_section, dict)
                else {}
            )
            if not isinstance(side_section, dict):
                out.append(
                    self._unsupported_trailing_status_item(
                        symbol=symbol,
                        pside=pside,
                        pos=pos,
                        strategy_kind=strategy_kind,
                        reason="diagnostic_unavailable",
                    )
                )
                continue
            emitted = False
            for kind in ("entry", "close"):
                payload = side_section.get(kind)
                if not isinstance(payload, dict):
                    continue
                item_payload = dict(payload)
                item_payload["strategy_kind"] = strategy_kind
                item_payload["position_size"] = self._trailing_status_float(
                    pos.get("size")
                )
                item_payload["position_price"] = self._trailing_status_float(
                    pos.get("price")
                )
                item_payload["diagnostics_supported"] = True
                out.append(
                    {
                        "symbol": symbol,
                        "pside": pside,
                        "kind": kind,
                        "payload": item_payload,
                    }
                )
                emitted = True
            if not emitted:
                out.append(
                    self._unsupported_trailing_status_item(
                        symbol=symbol,
                        pside=pside,
                        pos=pos,
                        strategy_kind=strategy_kind,
                        reason="no_trailing_diagnostic",
                    )
                )
        return out

    def _maybe_log_trailing_status(self) -> None:
        now_ms = utc_ms()
        last_check = int(getattr(self, "_trailing_last_status_check_ms", 0) or 0)
        check_interval = int(
            getattr(self, "_trailing_status_check_interval_ms", 5 * 60 * 1000) or 0
        )
        if check_interval > 0 and (now_ms - last_check) < check_interval:
            return
        self._trailing_last_status_check_ms = now_ms
        try:
            items = self._build_trailing_status_items()
        except Exception as exc:
            logging.debug("[trailing] failed building status event items: %s", exc)
            return
        active_keys = {self._trailing_status_item_key(item) for item in items}
        for state_name in (
            "_trailing_operator_visible_baseline_by_key",
            "_trailing_operator_visible_ms_by_key",
        ):
            state = getattr(self, state_name, None)
            if not isinstance(state, dict):
                continue
            for key in set(state).difference(active_keys):
                state.pop(key, None)
        if not items:
            return
        for item in items:
            payload = dict(item.get("payload", {}) or {})
            operator_visible, status_changed = self._trailing_status_operator_decision(
                item, now_ms
            )
            self._emit_trailing_status_event(
                symbol=str(item.get("symbol") or ""),
                pside=str(item.get("pside") or ""),
                kind=str(item.get("kind") or "position"),
                payload=payload,
                changed=status_changed,
                operator_visible=operator_visible,
            )

    async def start_bot(self):
        """Initialise state, warm cached data, and launch background loops."""
        Passivbot._install_asyncio_runtime_exception_handler(self)
        Passivbot._startup_timing_begin(self)
        side_activity = Passivbot._try_build_startup_side_activity(self)
        self._startup_side_activity = side_activity
        self._startup_side_activity_projected = False
        runtime_data = self.runtime_identity.to_dict()
        if not self._runtime_manifest_written:
            try:
                write_runtime_manifest(
                    self.runtime_identity,
                    root=Path("caches/runtime") / self.exchange / self.user,
                )
                self._runtime_manifest_written = True
            except Exception as exc:
                logging.warning(
                    "[runtime] failed to persist immutable runtime manifest: %s", exc
                )
        self._bot_ready = False
        if not Passivbot._live_event_console_available(self):
            logging.info("[boot] starting bot %s...", self.exchange)
        boot_stage = "start"
        try:
            live_event_debug_profiles = list(
                getattr(self, "live_event_debug_profiles", ()) or ()
            )
            bot_started_data = {
                "pid": os.getpid(),
                "quote": self.quote,
                "start_time_ms": int(self.start_time_ms),
                "runtime": runtime_data,
            }
            if side_activity is not None:
                bot_started_data["side_activity"] = side_activity
            if live_event_debug_profiles:
                bot_started_data["live_event_debug_profiles"] = (
                    live_event_debug_profiles
                )
            self._monitor_record_event(
                "bot.start",
                ("bot", "lifecycle", "start"),
                {
                    "exchange": self.exchange,
                    "user": self.user,
                    "pid": os.getpid(),
                    "quote": self.quote,
                    "start_time_ms": int(self.start_time_ms),
                    "runtime": runtime_data,
                    **(
                        {"side_activity": side_activity}
                        if side_activity is not None
                        else {}
                    ),
                    **(
                        {"live_event_debug_profiles": live_event_debug_profiles}
                        if live_event_debug_profiles
                        else {}
                    ),
                },
                ts=int(self.start_time_ms),
            )
            self._emit_live_event(
                EventTypes.RUNTIME_STARTED,
                level="info",
                component="lifecycle",
                tags=("runtime", "lifecycle", "start"),
                status="started",
                data=runtime_data,
            )
            bot_started_event = self._emit_live_event(
                EventTypes.BOT_STARTED,
                level="info",
                component="lifecycle",
                tags=("bot", "lifecycle", "start"),
                status="started",
                data=bot_started_data,
            )
            pipeline = getattr(self, "_live_event_pipeline", None)
            was_delivered = getattr(pipeline, "was_delivered_to_console", None)
            self._startup_side_activity_projected = bool(
                bot_started_event is not None
                and side_activity is not None
                and Passivbot._live_event_console_available(self)
                and callable(was_delivered)
                and was_delivered(bot_started_event)
            )
            self._log_startup_banner()

            # Random boot stagger to spread API load when multiple bots start simultaneously.
            # Applies BEFORE init_markets() so even the first API calls are staggered.
            boot_stage = "boot_stagger"
            exchange_lower = (self.exchange or "").lower()
            boot_stagger = 30.0 if exchange_lower == "hyperliquid" else 0.0
            if boot_stagger > 0:
                delay = random.uniform(0, boot_stagger)
                logging.info(
                    "[boot] stagger delay: waiting %.1fs before init (max=%.0fs)...",
                    delay,
                    boot_stagger,
                )
                await self._sleep_unless_shutdown(delay, stage="boot_stagger")
                if self.stop_signal_received:
                    self._monitor_emit_stop(
                        "startup_aborted",
                        ts=utc_ms(),
                        payload={"stage": boot_stage, "stop_signal_received": True},
                    )
                    return

            boot_stage = "format_approved_ignored_coins"
            await format_approved_ignored_coins(
                self.config, self.user_info["exchange"], quote=self.quote
            )
            if self.stop_signal_received:
                self._monitor_emit_stop(
                    "startup_aborted",
                    ts=utc_ms(),
                    payload={"stage": boot_stage, "stop_signal_received": True},
                )
                return
            boot_stage = "init_markets"
            await self.init_markets()
            Passivbot._startup_timing_mark(self, "account")
            await self._monitor_flush_snapshot(force=True, ts=utc_ms())
            if self.stop_signal_received:
                self._monitor_emit_stop(
                    "startup_aborted",
                    ts=utc_ms(),
                    payload={"stage": boot_stage, "stop_signal_received": True},
                )
                return
            # Minimal trading-ready warmup first; broad approved-coin catch-up runs in background.
            boot_stage = "warmup_trading_ready_candles"
            await hsl_live.owner(self).during_preparation(hsl_live.owner(self).warmup())
            Passivbot._startup_timing_mark(self, "active-candle")
            if self.stop_signal_received:
                self._monitor_emit_stop(
                    "startup_aborted",
                    ts=utc_ms(),
                    payload={"stage": boot_stage, "stop_signal_received": True},
                )
                return
            if self.stop_signal_received:
                self._monitor_emit_stop(
                    "startup_aborted",
                    ts=utc_ms(),
                    payload={"stage": boot_stage, "stop_signal_received": True},
                )
                return
            boot_stage = "post_init_sleep"
            await self._sleep_unless_shutdown(1, stage="post_init_sleep")
            if self.stop_signal_received:
                self._monitor_emit_stop(
                    "startup_aborted",
                    ts=utc_ms(),
                    payload={"stage": boot_stage, "stop_signal_received": True},
                )
                return
            self._log_memory_snapshot()
            logging.debug("[boot] starting data maintainers...")
            boot_stage = "start_data_maintainers"
            await self.start_data_maintainers()
            boot_stage = "start_background_candle_warmup"
            await self.start_background_candle_warmup()

            boot_stage = "publish_startup_ready"
            Passivbot._startup_timing_mark(self, "startup")
            self._bot_ready = True
            run_diagnostic_step("startup unstuck status", lambda: self._maybe_log_unstuck_status())
            ready_ts = utc_ms()
            ready_data = {"debug_mode": bool(self.debug_mode)}
            if live_event_debug_profiles:
                ready_data["live_event_debug_profiles"] = live_event_debug_profiles
            self._monitor_record_event(
                "bot.ready",
                ("bot", "lifecycle", "ready"),
                ready_data,
                ts=ready_ts,
            )
            self._emit_live_event(
                EventTypes.BOT_READY,
                level="info",
                component="lifecycle",
                tags=("bot", "lifecycle", "ready"),
                status="succeeded",
                data=ready_data,
            )
            await self._monitor_flush_snapshot(force=True, ts=ready_ts)
            if not self.debug_mode:
                boot_stage = "execution_loop"
                await self.run_execution_loop()
        except asyncio.CancelledError:
            if self._shutdown_requested():
                stop_ts = utc_ms()
                logging.debug(
                    "[shutdown] startup/runtime task cancelled during %s", boot_stage
                )
                self._monitor_emit_stop(
                    "startup_aborted",
                    ts=stop_ts,
                    payload={"stage": boot_stage, "stop_signal_received": True},
                )
                try:
                    await self._monitor_flush_snapshot(force=True, ts=stop_ts)
                except Exception:
                    pass
                return
            raise
        except Exception as exc:
            error_ts = utc_ms()
            error_type = bounded_exception_type(exc)
            error_status = bounded_exception_status(exc) or "-"
            error_code = bounded_exception_code(exc) or "-"
            incident_sequence = (
                int(getattr(self, "_startup_incident_sequence", 0) or 0) + 1
            )
            self._startup_incident_sequence = incident_sequence
            runtime_failure = boot_stage == "execution_loop"
            phase = "runtime" if runtime_failure else "startup"
            failure_stage = (
                _bounded_runtime_stage(self) if runtime_failure else boot_stage
            )
            if runtime_failure and failure_stage in {"idle", "unknown"}:
                failure_stage = "execution_loop"
            incident_id = f"{phase}-{error_ts}-{incident_sequence}"
            incident_action = (
                ("stop" if isinstance(exc, FatalBotException) else "restart")
                if runtime_failure else "stop_startup"
            )
            incident_cycle = (
                live_event_emitters.current_live_event_cycle_id(self)
                if runtime_failure
                else "not_started"
            )
            incident_fields = {
                "source": "start_bot",
                "stage": failure_stage,
                "incident_id": incident_id,
                "error_type": error_type,
                "status": error_status,
                "code": error_code,
                "origin": _bounded_traceback_origin(exc),
                "action": incident_action,
                "cycle": incident_cycle,
            }
            self._startup_failure_context = {
                "stage": failure_stage,
                "incident_id": incident_id,
            }
            self._monitor_record_event(
                "error.bot",
                ("error", "bot", phase),
                incident_fields,
                ts=error_ts,
            )
            self._monitor_record_event(
                "error.bot.detail",
                ("error", "bot", phase, "diagnostic"),
                {
                    **incident_fields,
                    "traceback": _bounded_traceback_detail(exc),
                },
                ts=error_ts,
            )
            await self._monitor_flush_snapshot(force=True, ts=error_ts)
            self._monitor_emit_stop(
                ReasonCodes.RUNTIME_ERROR
                if runtime_failure
                else ReasonCodes.STARTUP_ERROR,
                ts=error_ts,
                payload={"stage": failure_stage, "error_type": error_type},
            )

            raise

    def _startup_timing_begin(self) -> None:
        """Initialize one-shot startup readiness timing diagnostics."""
        now_ms = utc_ms()
        self._startup_timing_started_ms = now_ms
        self._startup_timing_last_mark_ms = now_ms
        self._startup_timing_marks = {}

    def _startup_timing_mark(self, label: str, *, details: str = "") -> None:
        """Log first readiness timing for a startup phase."""
        label = str(label or "").strip()
        if not label:
            return
        marks = getattr(self, "_startup_timing_marks", None)
        if not isinstance(marks, dict):
            Passivbot._startup_timing_begin(self)
            marks = self._startup_timing_marks
        if label in marks:
            return
        now_ms = utc_ms()
        started_ms = int(getattr(self, "_startup_timing_started_ms", now_ms) or now_ms)
        previous_ms = int(
            getattr(self, "_startup_timing_last_mark_ms", started_ms) or started_ms
        )
        elapsed_s = max(0.0, (now_ms - started_ms) / 1000.0)
        since_previous_s = max(0.0, (now_ms - previous_ms) / 1000.0)
        marks[label] = now_ms
        self._startup_timing_last_mark_ms = now_ms
        budget_kwargs = {}
        startup_phase_budgets = get_optional_live_value(
            getattr(self, "config", {}), "startup_phase_budgets", {}
        )
        if isinstance(startup_phase_budgets, dict):
            phase_budgets = startup_phase_budgets.get(label)
            if isinstance(phase_budgets, dict):
                for config_key, event_key in (
                    ("elapsed_milliseconds", "elapsed_budget_ms"),
                    ("since_previous_milliseconds", "since_previous_budget_ms"),
                ):
                    value = phase_budgets.get(config_key)
                    if (
                        isinstance(value, int)
                        and not isinstance(value, bool)
                        and value >= 0
                    ):
                        budget_kwargs[event_key] = value
                if budget_kwargs:
                    budget_kwargs["budget_source"] = "config"
        if not Passivbot._live_event_console_available(self):
            suffix = f" | {details}" if details else ""
            logging.info(
                "[boot] startup timing | %s-ready=%.2fs | since_previous=%.2fs%s",
                label,
                elapsed_s,
                since_previous_s,
                suffix,
            )
        Passivbot._emit_startup_timing_event(
            self,
            phase=label,
            elapsed_ms=max(0, int(now_ms - started_ms)),
            since_previous_ms=max(0, int(now_ms - previous_ms)),
            details=str(details or ""),
            **budget_kwargs,
        )

    def _force_cold_startup(self) -> bool:
        """Return True when startup should bypass warm-cache short cuts."""
        raw = get_optional_live_value(
            getattr(self, "config", {}), "force_cold_startup", False
        )
        if isinstance(raw, bool):
            return bool(raw)
        if raw is None:
            return False
        if isinstance(raw, (int, float)):
            return bool(raw)
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    def _warmup_candle_cache_decision(
        self,
        symbol: str,
        *,
        timeframe: str = "1m",
        required_candles: int,
        ttl_ms: Optional[int],
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Decide whether startup warmup can reuse completed local candles."""
        tf_norm = str(timeframe or "1m").strip().lower()
        try:
            required = max(1, int(required_candles))
        except Exception:
            required = 1
        now = utc_ms() if now_ms is None else int(now_ms)
        decision: Dict[str, Any] = {
            "accepted": False,
            "reason_code": "unknown",
            "timeframe": tf_norm,
            "required_candles": int(required),
            "latest_required_ms": None,
            "covered_end_ms": None,
            "last_refresh_ms": 0,
            "refresh_age_ms": None,
            "missing_candles": None,
            "source_fingerprint": (
                f"{getattr(self, 'exchange', '')}:"
                f"{getattr(self, 'user', '')}:{symbol}:{tf_norm}:{required}"
            ),
            "cold_path_required": True,
        }
        if self._force_cold_startup():
            decision["reason_code"] = "force_cold_startup"
            return decision
        cm = getattr(self, "cm", None)
        if cm is None or not hasattr(cm, "get_completed_candle_health"):
            decision["reason_code"] = "no_candlestick_manager"
            return decision
        try:
            health = cm.get_completed_candle_health(
                symbol,
                {tf_norm: {"candles": required, "required": True}},
                now_ms=now,
            )
        except Exception as exc:
            decision["reason_code"] = "cache_probe_failed"
            decision["error_type"] = type(exc).__name__
            return decision
        if not isinstance(health, dict):
            decision["reason_code"] = "invalid_health_report"
            return decision
        report = (health.get("timeframes", {}) or {}).get(tf_norm)
        if not isinstance(report, dict):
            decision["reason_code"] = "missing_timeframe_report"
            return decision

        latest_required = report.get("latest_expected_ts")
        covered_end = report.get("last_cached_ts")
        try:
            last_refresh = int(report.get("last_refresh_ms") or 0)
        except Exception:
            last_refresh = 0
        refresh_age = report.get("refresh_age_ms")
        try:
            missing_candles = int(report.get("missing_candles") or 0)
        except Exception:
            missing_candles = 0
        decision.update(
            {
                "latest_required_ms": latest_required,
                "covered_end_ms": covered_end,
                "last_refresh_ms": last_refresh,
                "refresh_age_ms": refresh_age,
                "missing_candles": missing_candles,
            }
        )

        if not bool(report.get("coverage_ok")):
            decision["reason_code"] = "missing_coverage"
            return decision
        if latest_required is not None and covered_end is None:
            decision["reason_code"] = "missing_cached_end"
            return decision
        if latest_required is not None and covered_end is not None:
            try:
                if int(covered_end) < int(latest_required):
                    decision["reason_code"] = "covered_tail_before_required"
                    return decision
            except Exception:
                decision["reason_code"] = "invalid_coverage_metadata"
                return decision

        # A live 1m manager refreshes latest-tail data based on last_refresh_ms.
        # Reuse the warm cache only when that same TTL proof is already fresh.
        if tf_norm == "1m" and getattr(cm, "exchange", None) is not None:
            try:
                ttl = int(ttl_ms) if ttl_ms is not None else None
            except Exception:
                ttl = None
            if ttl is not None and ttl <= 0:
                decision["reason_code"] = "ttl_forces_refresh"
                return decision
            if ttl is not None and ttl > 0:
                if last_refresh <= 0:
                    decision["reason_code"] = "missing_refresh_metadata"
                    return decision
                if refresh_age is None:
                    refresh_age = max(0, now - int(last_refresh))
                    decision["refresh_age_ms"] = int(refresh_age)
                try:
                    if int(refresh_age) > ttl:
                        decision["reason_code"] = "stale_refresh"
                        return decision
                except Exception:
                    decision["reason_code"] = "invalid_refresh_metadata"
                    return decision

        decision["accepted"] = True
        decision["reason_code"] = "warm_cache_accepted"
        decision["cold_path_required"] = False
        return decision

    def _validate_protective_position_snapshot(self, positions):
        """Connector checks on the exact captured positions used by a close wave."""
        return None

    async def _prepare_protective_account(self):
        """Read-only connector preflight for restored protective execution.

        Connectors override this where routing or hedge mode must be discovered.
        Ordinary configuration writes remain behind their existing readiness gate.
        """
        return None

    async def _load_market_metadata(self, *, verbose=True):
        """Initialize symbol and execution metadata without account/history refresh."""
        # Reuse existing ccxt session when available (ensures shared options such as fetchMarkets types).
        cc_instance = getattr(self, "cca", None)
        markets = await load_markets(
            self.exchange, 0, verbose=False, cc=cc_instance, quote=self.quote
        )
        Passivbot._invalidate_replaced_inception_markets(self, markets)
        self.markets_dict = markets
        if hasattr(self, "refresh_and_log_user_abstraction_state"):
            await self.refresh_and_log_user_abstraction_state()
        # ineligible symbols cannot open new positions
        eligible, _, reasons = filter_markets(
            self.markets_dict, self.exchange, quote=self.quote, verbose=verbose
        )
        self.eligible_symbols = set(eligible)
        self.ineligible_symbols = reasons
        # for prettier printing
        self.max_len_symbol = max([len(s) for s in self.markets_dict])
        self.sym_padding = max(self.sym_padding, self.max_len_symbol + 1)
        # await self.init_flags()
        self.init_coin_overrides()
        self.refresh_approved_ignored_coins_lists()
        self.set_market_specific_settings()
        self._assert_supported_live_state()
        # self.set_live_configs()
        self.set_wallet_exposure_limit_ratios()

    async def init_markets(self, verbose=True):
        """Load exchange market metadata and refresh approval lists."""
        # called at bot startup and once an hour thereafter
        self.init_markets_last_update_ms = utc_ms()
        if not getattr(self, "_bot_ready", False):
            await self._load_market_metadata(verbose=verbose)
            await self._prepare_protective_account()
            return await hsl_live.owner(self).during_preparation(
                self._init_markets_account_config(verbose=verbose, metadata_loaded=True)
            )
        return await self._init_markets_account_config(
            verbose=verbose, metadata_loaded=False
        )

    async def _init_markets_account_config(self, *, verbose, metadata_loaded):
        """Ordinary startup/maintenance work supervised by the selected protection owner."""
        readiness_network_attempt = 0
        while True:
            try:
                exchange_config_ready = await self._exchange_config_write_ready()
            except (RequestTimeout, NetworkError) as e:
                if self.stop_signal_received:
                    return
                readiness_network_attempt += 1
                if readiness_network_attempt == 3:
                    raise
                retry_delay_seconds = 5 * readiness_network_attempt
                logging.warning(
                    "[init_markets] exchange-config readiness error "
                    "(attempt %d/3): error_type=%s – retrying in %ds",
                    readiness_network_attempt,
                    bounded_exception_type(e),
                    retry_delay_seconds,
                )
                await self._sleep_unless_shutdown(
                    retry_delay_seconds,
                    stage="exchange_config_balance_readiness_retry",
                )
                if self.stop_signal_received:
                    return
                continue
            if self.stop_signal_received:
                return
            readiness_network_attempt = 0
            if exchange_config_ready:
                break
            await self._sleep_unless_shutdown(
                5.0,
                stage="exchange_config_balance_readiness",
            )
            if self.stop_signal_received:
                return
        # Retry on transient network errors (TCP + TLS handshake on a fresh
        # aiohttp session can time out; also called hourly so transient errors
        # should not abort the refresh cycle).
        for _attempt in range(1, 4):
            try:
                await self.update_exchange_config()  # set hedge mode
                break
            except (RequestTimeout, NetworkError) as e:
                if _attempt == 3:
                    raise
                logging.warning(
                    "[init_markets] update_exchange_config error (attempt %d/3): %s – retrying in %ds",
                    _attempt,
                    e,
                    5 * _attempt,
                )
                await asyncio.sleep(5 * _attempt)
        if not metadata_loaded:
            await self._load_market_metadata(verbose=verbose)
        authoritative_ready = await self.refresh_authoritative_state()
        while (
            authoritative_ready is False
            and getattr(self, "_last_authoritative_block_reason", None)
            == "balance_consistency_check"
            and not self.stop_signal_received
        ):
            await self._sleep_unless_shutdown(
                5.0,
                stage="initial_balance_consistency_check",
            )
            if self.stop_signal_received:
                return
            authoritative_ready = await self.refresh_authoritative_state()
        self._assert_supported_live_state()
        self.set_market_specific_settings()
        await self.update_effective_min_cost()
        # Legacy: no 1m OHLCV REST maintenance; CandlestickManager handles caching

    def log_once(self, msg: str):
        if not hasattr(self, "log_once_set"):
            self.log_once_set = set()
        if msg in self.log_once_set:
            return
        logging.info(msg)
        self.log_once_set.add(msg)

    def _log_ema_gating(
        self,
        ideal_orders: dict,
        m1_close_emas: dict,
        last_prices: dict,
        symbols: list,
    ) -> None:
        """Log when entries are blocked due to EMA distance gating.

        For symbols in normal mode with no position, if there's no initial entry order,
        check if price is beyond the EMA entry threshold and log the reason.
        """
        if not hasattr(self, "_ema_gating_last_log_ms"):
            self._ema_gating_last_log_ms = {}
        ema_gating_throttle_ms = 300_000  # 5 minutes between logs per symbol/pside
        now_ms = utc_ms()

        for symbol in symbols:
            for pside in ("long", "short"):
                # Check if mode is normal (not graceful_stop, manual, etc.)
                mode = self.PB_modes.get(pside, {}).get(symbol)
                if mode != "normal":
                    continue

                # Check if we have a position already
                pos = self.positions.get(symbol, {}).get(pside, {})
                pos_size = abs(pos.get("size", 0.0))
                if pos_size > 0:
                    continue

                # Check if there's an initial entry order for this symbol/pside
                symbol_orders = ideal_orders.get(symbol, [])
                has_initial_entry = any(
                    f"entry_initial" in (o[2] if len(o) > 2 else "")
                    and pside in (o[2] if len(o) > 2 else "")
                    for o in symbol_orders
                )
                if has_initial_entry:
                    continue

                # No initial entry - check if EMA gating is the reason
                try:
                    span0 = float(self.bp(pside, "entry_ema_span_0_minutes", symbol))
                    span1 = float(self.bp(pside, "entry_ema_span_1_minutes", symbol))
                    ema_dist = float(self.bp(pside, "entry_initial_ema_distance_fraction", symbol))

                    if span0 <= 0 or span1 <= 0:
                        continue

                    span2 = (span0 * span1) ** 0.5
                    emas = m1_close_emas.get(symbol, {})
                    ema0 = emas.get(span0, 0.0)
                    ema1 = emas.get(span1, 0.0)
                    ema2 = emas.get(span2, 0.0)

                    if ema0 <= 0 or ema1 <= 0 or ema2 <= 0:
                        continue

                    ema_lower = min(ema0, ema1, ema2)
                    ema_upper = max(ema0, ema1, ema2)
                    current_price = last_prices.get(symbol, 0.0)

                    if current_price <= 0:
                        continue

                    # Calculate EMA entry threshold and check if gated
                    if pside == "long":
                        ema_entry_price = ema_lower * (1.0 - ema_dist)
                        is_gated = current_price > ema_entry_price
                        dist_pct = (
                            (current_price / ema_entry_price - 1.0) * 100
                            if ema_entry_price > 0
                            else 0
                        )
                    else:  # short
                        ema_entry_price = ema_upper * (1.0 + ema_dist)
                        is_gated = current_price < ema_entry_price
                        dist_pct = (
                            (1.0 - current_price / ema_entry_price) * 100
                            if ema_entry_price > 0
                            else 0
                        )

                    if (
                        is_gated and abs(dist_pct) > 0.1
                    ):  # Only log if meaningfully gated
                        throttle_key = f"{symbol}:{pside}"
                        last_log_ms = self._ema_gating_last_log_ms.get(throttle_key, 0)
                        if (now_ms - last_log_ms) < ema_gating_throttle_ms:
                            continue
                        self._ema_gating_last_log_ms[throttle_key] = now_ms

                        logging.info(
                            "[ema] %s %s entry gated | price=%.4g ema_thresh=%.4g (+%.1f%% away)",
                            Passivbot._log_symbol(symbol),
                            pside,
                            current_price,
                            ema_entry_price,
                            dist_pct,
                        )
                except Exception:
                    pass  # Silently skip on any calculation errors

    def debug_print(self, *args):
        """Emit debug output only when the instance is in debug mode."""
        if hasattr(self, "debug_mode") and self.debug_mode:
            print(*args)

    def _memory_snapshot_is_interesting(
        self,
        *,
        prev: Optional[dict],
        pct_change: Optional[float],
    ) -> bool:
        """Return True when a memory snapshot deserves INFO visibility."""
        if prev is None:
            return True
        if pct_change is not None and abs(pct_change) >= 25.0:
            return True
        return False

    def _log_memory_snapshot(self, *, now_ms: Optional[int] = None) -> None:
        """Log process RSS and key cache metrics for observability."""
        if now_ms is None:
            now_ms = utc_ms()
        rss = _get_process_rss_bytes()
        if rss is None:
            return
        cache_bytes = None
        cache_candles = None
        cache_symbols = None
        cache_top = None
        cache_top_samples = None
        tf_cache_bytes = None
        tf_cache_ranges = None
        tf_cache_top = None
        tf_cache_top_samples = None
        total_tasks = None
        pending = None
        task_top_samples = None
        try:
            cache = getattr(self.cm, "_cache", {}) if hasattr(self, "cm") else {}
            cache_symbols = len(cache)
            stats = []
            for sym, arr in cache.items():
                if arr is None:
                    continue
                arr_bytes = int(getattr(arr, "nbytes", 0))
                arr_rows = int(arr.shape[0]) if hasattr(arr, "shape") else 0
                stats.append((sym, arr_bytes, arr_rows))
            cache_bytes = sum(val for _, val, _ in stats)
            cache_candles = sum(rows for _, _, rows in stats)
            if stats:
                top = sorted(stats, key=lambda item: item[1], reverse=True)[:3]
                cache_top_samples = top
                cache_top = ", ".join(
                    f"{Passivbot._log_symbol(sym)}:{bytes_ / (1024 * 1024):.1f}MiB/{rows}"
                    for sym, bytes_, rows in top
                )
            tf_cache = (
                getattr(self.cm, "_tf_range_cache", {}) if hasattr(self, "cm") else {}
            )
            tf_stats = []
            for sym, entries in tf_cache.items():
                if not isinstance(entries, dict):
                    continue
                for key, val in entries.items():
                    try:
                        tf_label = (
                            key[0] if isinstance(key, tuple) and key else str(key)
                        )
                    except Exception:
                        tf_label = "unknown"
                    arr = val[0] if isinstance(val, tuple) and val else val
                    if not hasattr(arr, "nbytes"):
                        continue
                    arr_bytes = int(getattr(arr, "nbytes", 0))
                    arr_rows = int(arr.shape[0]) if hasattr(arr, "shape") else 0
                    tf_stats.append(((sym, tf_label), arr_bytes, arr_rows))
            if tf_stats:
                tf_cache_bytes = sum(size for _, size, _ in tf_stats)
                tf_cache_ranges = len(tf_stats)
                top_tf = sorted(tf_stats, key=lambda item: item[1], reverse=True)[:3]
                tf_cache_top_samples = top_tf
                tf_cache_top = ", ".join(
                    f"{Passivbot._log_symbol(sym)}:{tf}:{bytes_ / (1024 * 1024):.1f}MiB/{rows}"
                    for (sym, tf), bytes_, rows in top_tf
                )
        except Exception:
            cache_bytes = None
        prev = getattr(self, "_mem_log_prev", None)
        pct_change = None
        if prev and prev.get("rss"):
            prev_rss = prev["rss"]
            if prev_rss:
                pct_change = 100.0 * (rss - prev_rss) / prev_rss
        parts = [f"[memory] rss={rss / (1024 * 1024):.2f} MiB"]
        if pct_change is not None:
            parts.append(f"delta={pct_change:+.2f}% vs previous snapshot")
        if cache_bytes is not None:
            cache_mib = cache_bytes / (1024 * 1024)
            cache_desc = f"cm_cache={cache_mib:.2f} MiB"
            if cache_candles is not None:
                detail = f"{cache_candles} candles"
                if cache_symbols is not None:
                    detail += f" across {cache_symbols} symbols"
                cache_desc += f" ({detail})"
            parts.append(cache_desc)
            if cache_top:
                parts.append(f"cm_top={cache_top}")
        if tf_cache_bytes is not None:
            tf_desc = f"cm_tf_cache={tf_cache_bytes / (1024 * 1024):.2f} MiB"
            if tf_cache_ranges is not None:
                tf_desc += f" ({tf_cache_ranges} ranges)"
            parts.append(tf_desc)
            if tf_cache_top:
                parts.append(f"cm_tf_top={tf_cache_top}")
        try:
            loop = asyncio.get_running_loop()
            tasks = asyncio.all_tasks(loop)
            total_tasks = len(tasks)
            pending = sum(1 for t in tasks if not t.done())
            task_counts: Dict[str, int] = {}
            for t in tasks:
                coro = getattr(t, "get_coro", None)
                name = None
                if callable(coro):
                    try:
                        coro_obj = coro()
                        name = getattr(coro_obj, "__qualname__", None)
                    except Exception:
                        name = None
                if not name:
                    name = getattr(t, "get_name", lambda: None)()
                if not name:
                    name = type(t).__name__
                task_counts[name] = task_counts.get(name, 0) + 1
            task_top_samples = sorted(
                task_counts.items(), key=lambda kv: kv[1], reverse=True
            )[:4]
            top_tasks = ", ".join(f"{name}:{count}" for name, count in task_top_samples)
            parts.append(f"tasks={total_tasks} pending={pending}")
            if top_tasks:
                parts.append(f"task_top={top_tasks}")
        except Exception:
            pass
        detail_message = "; ".join(parts)
        interesting = self._memory_snapshot_is_interesting(
            prev=prev, pct_change=pct_change
        )
        if interesting:
            emit_memory_snapshot = getattr(self, "_emit_memory_snapshot_event", None)
            pipeline = getattr(self, "_live_event_pipeline", None)
            structured_console_available = bool(
                callable(emit_memory_snapshot)
                and Passivbot._live_event_console_available(self)
                and getattr(pipeline, "console_sink", None) is not None
            )
            if callable(emit_memory_snapshot):
                try:
                    emit_memory_snapshot(
                        rss_bytes=rss,
                        rss_delta_percent=pct_change,
                        cache_bytes=cache_bytes,
                        cache_candles=cache_candles,
                        cache_symbols=cache_symbols,
                        cache_samples=cache_top_samples,
                        timeframe_cache_bytes=tf_cache_bytes,
                        timeframe_cache_ranges=tf_cache_ranges,
                        timeframe_cache_samples=tf_cache_top_samples,
                        task_total=total_tasks,
                        task_pending=pending,
                        task_samples=task_top_samples,
                    )
                except Exception as exc:
                    logging.debug(
                        "[event] failed to emit memory snapshot event: %s", exc
                    )
            if not structured_console_available:
                logging.info(
                    "%s",
                    format_memory_snapshot_console(
                        {
                            "rss_bytes": rss,
                            "rss_delta_percent": pct_change,
                            "cache": {
                                "bytes": cache_bytes,
                                "candles": cache_candles,
                                "symbols": cache_symbols,
                            },
                            "timeframe_cache": {
                                "bytes": tf_cache_bytes,
                                "ranges": tf_cache_ranges,
                            },
                            "tasks": {"total": total_tasks, "pending": pending},
                        }
                    ),
                )
        logging.debug("%s", detail_message)
        self._mem_log_prev = {"timestamp": now_ms, "rss": rss}
        if cache_bytes is not None:
            self._mem_log_prev["cm_cache_bytes"] = cache_bytes

    def _begin_order_wave(
        self, to_cancel: list[dict], to_create: list[dict]
    ) -> dict | None:
        """Start a lightweight timing record for one non-empty exchange sync wave."""
        if not to_cancel and not to_create:
            return None
        self._order_wave_seq = int(getattr(self, "_order_wave_seq", 0) or 0) + 1
        symbols = sorted(
            {
                str(order.get("symbol"))
                for order in list(to_cancel or []) + list(to_create or [])
                if order.get("symbol")
            }
        )
        wave = {
            "id": int(self._order_wave_seq),
            "event_id": f"ow_{int(self._order_wave_seq)}",
            "started_ms": int(utc_ms()),
            "planned_cancel": len(to_cancel or []),
            "planned_create": len(to_create or []),
            "symbols": symbols,
            "cancel_posted": 0,
            "create_posted": 0,
            "cancel_ms": None,
            "create_ms": None,
            "skipped_cancel": 0,
            "deferred_create": 0,
            "skipped_create": 0,
            "requested_confirmations": {},
        }
        emit_started = getattr(self, "_emit_order_wave_started_event", None)
        if callable(emit_started):
            emit_started(wave)
        return wave

    def _log_order_wave_summary(self, wave: dict | None) -> None:
        """Emit one compact lifecycle summary for plan-to-exchange timing."""
        if not wave:
            return
        now_ms = int(utc_ms())
        elapsed_ms = max(0, now_ms - int(wave.get("started_ms", now_ms)))
        planned_cancel = int(wave.get("planned_cancel", 0) or 0)
        planned_create = int(wave.get("planned_create", 0) or 0)
        cancel_posted = int(wave.get("cancel_posted", 0) or 0)
        create_posted = int(wave.get("create_posted", 0) or 0)
        skipped_cancel = int(wave.get("skipped_cancel", 0) or 0)
        deferred_create = int(wave.get("deferred_create", 0) or 0)
        skipped_create = int(wave.get("skipped_create", 0) or 0)
        symbols = list(wave.get("symbols") or [])
        summary_key = (
            planned_cancel,
            planned_create,
            cancel_posted,
            create_posted,
            skipped_cancel,
            deferred_create,
            skipped_create,
            tuple(symbols[:12]),
        )
        log_level = (
            logging.INFO
            if elapsed_ms >= 1_000 or cancel_posted or create_posted
            else logging.DEBUG
        )
        emit_completed = getattr(self, "_emit_order_wave_completed_event", None)
        if callable(emit_completed):
            emit_completed(
                wave,
                elapsed_ms=elapsed_ms,
                level=logging.getLevelName(log_level).lower(),
            )
        if Passivbot._live_event_console_available(self):
            return
        if log_level == logging.DEBUG and summary_key == getattr(
            self, "_order_wave_last_summary_key", None
        ):
            return
        self._order_wave_last_summary_key = summary_key
        timings = []
        if wave.get("cancel_ms") is not None:
            timings.append(f"cancel_ms={int(wave['cancel_ms'])}")
        if wave.get("create_ms") is not None:
            timings.append(f"create_ms={int(wave['create_ms'])}")
        if skipped_cancel:
            timings.append(f"skipped_cancel={skipped_cancel}")
        if deferred_create:
            timings.append(f"deferred_create={deferred_create}")
        if skipped_create:
            timings.append(f"skipped_create={skipped_create}")
        logging.log(
            log_level,
            "[order] wave complete | id=%s | elapsed_ms=%d | cancel %d->%d | create %d->%d%s%s",
            wave.get("id", "?"),
            elapsed_ms,
            planned_cancel,
            cancel_posted,
            planned_create,
            create_posted,
            f" | {' '.join(timings)}" if timings else "",
            (
                f" | symbols={Passivbot._log_symbols(symbols, limit=12)}"
                if symbols
                else ""
            ),
        )

    def _track_order_wave_confirmation(self, wave: dict | None) -> None:
        """Remember posted order waves until their authoritative refresh settles."""
        if not wave:
            return
        if not (
            int(wave.get("cancel_posted", 0) or 0)
            or int(wave.get("create_posted", 0) or 0)
        ):
            return
        confirmations = dict(wave.get("requested_confirmations") or {})
        if not confirmations:
            confirmations = dict(
                getattr(self, "_authoritative_pending_confirmations", {}) or {}
            )
        if not confirmations:
            return
        now_ms = int(utc_ms())
        pending = list(getattr(self, "_pending_order_waves", []) or [])
        pending.append(
            {
                "id": int(wave.get("id", 0) or 0),
                "started_ms": int(wave.get("started_ms") or now_ms),
                "posted_ms": now_ms,
                "planned_cancel": int(wave.get("planned_cancel", 0) or 0),
                "planned_create": int(wave.get("planned_create", 0) or 0),
                "cancel_posted": int(wave.get("cancel_posted", 0) or 0),
                "create_posted": int(wave.get("create_posted", 0) or 0),
                "symbols": list(wave.get("symbols") or []),
                "confirmations": {
                    str(surface): int(epoch) for surface, epoch in confirmations.items()
                },
                "timeout_emitted": False,
            }
        )
        self._pending_order_waves = pending[-8:]

    def _log_settled_order_waves(
        self,
        *,
        current_epoch: int,
        fresh_surfaces: set[str],
        changed_surfaces: list[str],
    ) -> None:
        """Log order waves once post-write authoritative confirmation is complete."""
        pending = list(getattr(self, "_pending_order_waves", []) or [])
        if not pending:
            return
        now_ms = int(utc_ms())
        try:
            timeout_ms = max(
                0,
                int(getattr(self, "_order_wave_confirmation_timeout_ms", 60_000) or 0),
            )
        except Exception:
            timeout_ms = 60_000
        remaining = []
        for wave in pending:
            confirmations = dict(wave.get("confirmations") or {})
            settled = bool(confirmations) and all(
                surface in fresh_surfaces and current_epoch >= int(epoch)
                for surface, epoch in confirmations.items()
            )
            if not settled:
                confirm_ms = max(
                    0, now_ms - int(wave.get("posted_ms", now_ms) or now_ms)
                )
                if (
                    timeout_ms
                    and confirm_ms >= timeout_ms
                    and not wave.get("timeout_emitted")
                ):
                    elapsed_ms = max(
                        0, now_ms - int(wave.get("started_ms", now_ms) or now_ms)
                    )
                    emit_confirmation_timeout = getattr(
                        self, "_emit_execution_confirmation_timeout_event", None
                    )
                    if callable(emit_confirmation_timeout):
                        emit_confirmation_timeout(
                            wave=wave,
                            confirmations=confirmations,
                            current_epoch=current_epoch,
                            fresh_surfaces=fresh_surfaces,
                            elapsed_ms=elapsed_ms,
                            confirm_ms=confirm_ms,
                            timeout_ms=timeout_ms,
                        )
                    wave["timeout_emitted"] = True
                remaining.append(wave)
                continue
            elapsed_ms = max(0, now_ms - int(wave.get("started_ms", now_ms) or now_ms))
            confirm_ms = max(0, now_ms - int(wave.get("posted_ms", now_ms) or now_ms))
            symbols = list(wave.get("symbols") or [])
            significant_changed = any(
                str(surface) != "open_orders" for surface in changed_surfaces
            )
            log_level = (
                logging.INFO
                if confirm_ms >= 10_000 or significant_changed
                else logging.DEBUG
            )
            emit_confirmation_satisfied = getattr(
                self, "_emit_execution_confirmation_satisfied_event", None
            )
            if callable(emit_confirmation_satisfied):
                emit_confirmation_satisfied(
                    wave=wave,
                    confirmations=confirmations,
                    current_epoch=current_epoch,
                    fresh_surfaces=fresh_surfaces,
                    changed_surfaces=changed_surfaces,
                    elapsed_ms=elapsed_ms,
                    confirm_ms=confirm_ms,
                    level=logging.getLevelName(log_level).lower(),
                )
            if Passivbot._live_event_console_available(self):
                continue
            logging.log(
                log_level,
                "[order] wave settled | id=%s | elapsed_ms=%d | confirm_ms=%d | "
                "cancel_posted=%d create_posted=%d | confirmed=%s%s%s",
                wave.get("id", "?"),
                elapsed_ms,
                confirm_ms,
                int(wave.get("cancel_posted", 0) or 0),
                int(wave.get("create_posted", 0) or 0),
                ",".join(sorted(confirmations)) if confirmations else "-",
                (
                    f" | changed={','.join(changed_surfaces)}"
                    if changed_surfaces
                    else ""
                ),
                (
                    f" | symbols={Passivbot._log_symbols(symbols, limit=12)}"
                    if symbols
                    else ""
                ),
            )
        self._pending_order_waves = remaining

    def init_coin_overrides(self):
        """Populate coin override map keyed by symbols for quick lookup."""
        resolved_coin_overrides = {}
        override_keys_by_symbol = {}
        unavailable = []
        for key, value in self.config.get("coin_overrides", {}).items():
            try:
                symbol = self.coin_to_symbol(key, verbose=False)
            except UnknownMarketIdentifier:
                unavailable.append(key)
                continue
            if not symbol or symbol not in self.markets_dict:
                unavailable.append(key)
                continue
            if (
                symbol in resolved_coin_overrides
                and resolved_coin_overrides[symbol] != value
            ):
                raise ValueError(
                    f"conflicting coin_overrides keys resolve to {symbol}: "
                    f"{override_keys_by_symbol[symbol]!r} and {key!r}"
                )
            resolved_coin_overrides[symbol] = value
            override_keys_by_symbol.setdefault(symbol, key)
        self.coin_overrides = resolved_coin_overrides
        skipped = tuple(sorted(unavailable))
        if skipped != getattr(self, "_unavailable_coin_overrides", ()):
            if skipped:
                logging.info(
                    "[config] skipping unavailable coin_overrides: exchange=%s count=%d coins=%s",
                    self.exchange,
                    len(skipped),
                    self._log_symbols(
                        [
                            (
                                (key if len(key) <= 32 else key[:29] + "...")
                                if re.fullmatch(r"[A-Za-z0-9_./:-]{1,80}", key)
                                else "[invalid identifier]"
                            )
                            for key in skipped
                        ],
                        limit=3,
                    ),
                )
            else:
                logging.info(
                    "[config] all coin_overrides available: exchange=%s", self.exchange
                )
            self._unavailable_coin_overrides = skipped
        if self.coin_overrides:
            logging.debug(
                "Initialized coin overrides for %s",
                ", ".join(sorted(self.coin_overrides.keys())),
            )

    def config_get(self, path: [str], symbol=None):
        """
        Retrieve a configuration value, preferring per-symbol overrides when provided.
        """
        log_key = None
        if symbol and symbol in self.coin_overrides:
            d = self.coin_overrides[symbol]
            if len(path) == 3 and path[0] == "bot" and path[1] in {"long", "short"}:
                side = d.get("bot", {}).get(path[1], {})
                sentinel = object()
                grouped_value = get_grouped_bot_value(side, path[2], default=sentinel)
                if grouped_value is not sentinel:
                    if path[2] == "entry_cooldown_weights_minutes":
                        return {**self.bot_value(path[1], path[2]), **grouped_value}
                    return grouped_value
            override_found = True
            for p in path:
                if isinstance(d, dict) and p in d:
                    d = d[p]
                else:
                    d = None
                    override_found = False
                    break
            explicit_unforced_mode = override_found and tuple(path) in FORCED_MODE_PATHS
            if d is not None or explicit_unforced_mode:
                log_key = (symbol, ".".join(path))
                if not hasattr(self, "_override_hits_logged"):
                    self._override_hits_logged = set()
                if log_key not in self._override_hits_logged:
                    logging.debug("Using override for %s: %s", symbol, ".".join(path))
                    self._override_hits_logged.add(log_key)
                return d

        # Prepared membership can replace the compiled flat aliases. Resolve
        # side parameters through the canonical owner after coin precedence.
        if len(path) == 3 and path[0] == "bot" and path[1] in {"long", "short"}:
            return self.bot_value(path[1], path[2])

        # fallback to root config
        d = self.config
        for p in path:
            if isinstance(d, dict) and p in d:
                d = d[p]
            else:
                raise KeyError(
                    f"Key path {'.'.join(path)} not found in config or coin overrides."
                )
        return d

    def bp(self, pside, key, symbol=None):
        """
        condensed helper function (bp = bot param) for config_get(['bot', pside, key], symbol)
        """
        return self.config_get(["bot", pside, key], symbol)

    def _live_strategy_warmup_lookup(self):
        """Resolve each strategy once within one synchronous warmup calculation."""
        strategy_cache = {}
        return lambda pside, key, symbol: Passivbot._live_strategy_warmup_value(
            self, pside, key, symbol, strategy_cache=strategy_cache
        )

    def _live_strategy_warmup_value(
        self, pside: str, key: str, symbol: str, *, strategy_cache=None
    ) -> float:
        """Return strategy-scoped indicator spans for live candle warmup."""
        strategy_getter = getattr(self, "_strategy_params_to_rust_dict", None)
        if not callable(strategy_getter):
            try:
                if key == "entry_log_range_ema_span_1h_candles":
                    raw = self.bp(pside, "entry_volatility_ema_span_hours", symbol)
                else:
                    raw = self.bp(pside, key, symbol)
            except KeyError:
                return 0.0
            return Passivbot._positive_finite_warmup_value(
                raw,
                context=f"strategy {pside}.{key}",
                symbol=symbol,
            )

        cache_key = (pside, symbol)
        if strategy_cache is not None and cache_key in strategy_cache:
            strategy_cfg = strategy_cache[cache_key]
        else:
            strategy_cfg = strategy_getter(pside, symbol)
        if not isinstance(strategy_cfg, dict):
            raise TypeError(
                f"live strategy warmup expected dict for {pside}.{key} "
                f"{symbol or ''}; got {type(strategy_cfg).__name__}"
            )

        if strategy_cache is not None:
            strategy_cache[cache_key] = strategy_cfg
        span = strategy_warmup_value(
            strategy_cfg,
            key,
            pside=pside,
            symbol=symbol,
            error_label="live warmup",
        )

        if span > 0.0:
            if key in STRATEGY_WARMUP_H1_PROBE_KEYS:
                if "volatility_ema_span_hours" in strategy_cfg.get("entry", {}):
                    return span
                return Passivbot._required_log_range_span(strategy_cfg, span, "1h", pside, symbol)
            if key in STRATEGY_WARMUP_M1_LOG_RANGE_PROBE_KEYS:
                return Passivbot._required_log_range_span(strategy_cfg, span, "1m", pside, symbol)
        return span

    @staticmethod
    def _required_log_range_span(params, span, horizon, pside, symbol):
        if span <= 0.0:
            return 0.0
        weights = []
        for leg in ("entry", "close"):
            paths = (
                (leg, f"threshold_log_range_{horizon}_slope"),
                (leg, f"retracement_log_range_{horizon}_slope"),
                (f"{leg}_log_range_{horizon}_slope",),
                (f"offset_log_range_{horizon}_slope",),
            )
            weights.append(strategy_abs_max_weight(
                params, paths=paths, context=f"strategy {pside}.{leg} {horizon} log-range slopes",
                symbol=symbol, pside=pside, error_label="live warmup", optional=False,
            ))
        return span if max(weights) > 0.0 else 0.0

    @staticmethod
    def _required_h1_log_range_span_for_strategy(
        strategy_params: dict,
        *,
        pside: str,
        symbol: str,
    ) -> float:
        """Return the native-1h span only when live strategy logic consumes it."""
        requirements = strategy_warmup_requirements(
            strategy_params,
            pside=pside,
            symbol=symbol,
            error_label="live warmup",
        )
        return Passivbot._required_log_range_span(
            strategy_params, requirements.max_h1_span_hours, "1h", pside, symbol,
        )

    def _live_required_h1_log_range_span(self, pside: str, symbol: str) -> float:
        """Return the native-1h span required by this live side and symbol."""
        strategy_getter = getattr(self, "_strategy_params_to_rust_dict", None)
        if callable(strategy_getter):
            strategy_params = strategy_getter(pside, symbol)
        else:

            def legacy_value(key: str) -> float:
                return Passivbot._legacy_bp_warmup_value(self, pside, key, symbol)

            # Read order and the three-key 1h fallback chain are intentional.
            h1_span = legacy_value("entry_log_range_ema_span_1h_candles")
            if h1_span <= 0.0:
                h1_span = legacy_value("entry_volatility_ema_span_hours")
            if h1_span <= 0.0:
                h1_span = legacy_value("log_range_ema_span_1h_candles")
            strategy_params = Passivbot._legacy_strategy_params(
                span0=legacy_value("ema_span_0_minutes"),
                span1=legacy_value("ema_span_1_minutes"),
                m1_span=legacy_value("entry_log_range_ema_span_minutes"),
                h1_span=h1_span,
                entry_m1_weight=legacy_value("entry_log_range_1m_slope"),
                entry_h1_weight=legacy_value("entry_log_range_1h_slope"),
                close_m1_weight=legacy_value("close_log_range_1m_slope"),
                close_h1_weight=legacy_value("close_log_range_1h_slope"),
            )
        return Passivbot._required_h1_log_range_span_for_strategy(
            strategy_params,
            pside=pside,
            symbol=symbol,
        )

    def _legacy_bp_warmup_value(self, pside: str, key: str, symbol: str) -> float:
        """Read one legacy ``bp`` strategy value; a missing key counts as disabled."""
        try:
            raw = self.bp(pside, key, symbol)
        except KeyError:
            return 0.0
        return Passivbot._positive_finite_warmup_value(
            raw,
            context=f"legacy strategy {pside}.{key}",
            symbol=symbol,
        )

    @staticmethod
    def _legacy_strategy_params(
        *,
        span0: float,
        span1: float,
        m1_span: float,
        h1_span: float,
        entry_m1_weight: float,
        entry_h1_weight: float,
        close_m1_weight: float,
        close_h1_weight: float,
    ) -> dict:
        """Shape already-read legacy ``bp`` values as a nested strategy dict.

        Callers read values themselves so each keeps its own read order and
        1h-span fallback chain.
        """
        return {
            "ema_span_0_minutes": span0,
            "ema_span_1_minutes": span1,
            "log_range_ema_span_minutes": m1_span,
            "log_range_ema_span_1h_candles": h1_span,
            "entry": {
                "threshold_log_range_1m_slope": entry_m1_weight,
                "threshold_log_range_1h_slope": entry_h1_weight,
            },
            "close": {
                "threshold_log_range_1m_slope": close_m1_weight,
                "threshold_log_range_1h_slope": close_h1_weight,
            },
        }

    def _live_forager_warmup_value(self, pside: str, key: str, symbol: str) -> float:
        """Return grouped forager indicator spans for live candle warmup."""
        bot_value = getattr(self, "bot_value", None)
        if not callable(bot_value):
            try:
                raw = self.bp(pside, key, symbol)
                if key.endswith("_1m"):
                    try:
                        legacy_raw = self.bp(pside, key[:-3], symbol)
                    except KeyError:
                        legacy_raw = 0.0
                    if float(raw or 0.0) <= 0.0 and float(legacy_raw or 0.0) > 0.0:
                        raw = legacy_raw
            except KeyError:
                return 0.0
            return Passivbot._positive_finite_warmup_value(
                raw,
                context=f"forager {pside}.{key}",
                symbol=symbol,
            )
        return Passivbot._positive_finite_warmup_value(
            bot_value(pside, key),
            context=f"forager {pside}.{key}",
            symbol=symbol,
        )

    @staticmethod
    def _positive_finite_warmup_value(
        value, *, context: str, symbol: str | None
    ) -> float:
        try:
            val = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid live warmup value for {context} "
                f"symbol={Passivbot._log_symbol(symbol)}: {value!r}"
            ) from exc
        if not math.isfinite(val):
            raise ValueError(
                f"invalid live warmup value for {context} "
                f"symbol={Passivbot._log_symbol(symbol)}: {value!r}"
            )
        return val if val > 0.0 else 0.0

    async def warmup_candles_staggered(
        self,
        *,
        concurrency: int | None = None,
        window_candles: int | None = None,
        ttl_ms: int = 300_000,
        symbols_override: Optional[Iterable[str]] = None,
        skip_jitter: bool = False,
        context: str = "warmup",
    ) -> None:
        """Warm up recent candles for all approved symbols in a staggered way.

        - concurrency: max in-flight symbols; if None, uses config or exchange-specific default
        - window_candles: number of 1m candles to warm; defaults to CandlestickManager.default_window_candles
        - ttl_ms: skip refresh if data newer than this TTL exists
        - symbols_override: optional exact symbol set for minimal active-symbol warmup

        Logs a minimal countdown when warming >20 symbols.
        """
        # Build symbol set: lazy warmup. If slots are open, warm eligible symbols for that side.
        # If slots are full, warm only symbols with positions.
        if not hasattr(self, "approved_coins_minus_ignored_coins"):
            return
        symbols_by_side: Dict[str, set] = {}
        forager_needed = {"long": False, "short": False}
        slots_open_by_side: Dict[str, bool] = {}
        pos_counts: Dict[str, int] = {}
        max_counts: Dict[str, int] = {}
        override_symbols = (
            {str(symbol) for symbol in symbols_override if symbol}
            if symbols_override is not None
            else None
        )
        if override_symbols is not None:
            for pside in ("long", "short"):
                try:
                    max_counts[pside] = int(self.get_max_n_positions(pside))
                except Exception:
                    max_counts[pside] = 0
                try:
                    pos_counts[pside] = int(self.get_current_n_positions(pside))
                except Exception:
                    pos_counts[pside] = len(self.get_symbols_with_pos(pside))
                slots_open_by_side[pside] = False
                forager_needed[pside] = False
                symbols_by_side[pside] = set(override_symbols)
        else:
            for pside in ("long", "short"):
                try:
                    max_n = int(self.get_max_n_positions(pside))
                except Exception:
                    max_n = 0
                try:
                    current_n = int(self.get_current_n_positions(pside))
                except Exception:
                    current_n = len(self.get_symbols_with_pos(pside))
                max_counts[pside] = max_n
                pos_counts[pside] = current_n
                slots_open = max_n > current_n
                slots_open_by_side[pside] = bool(slots_open)
                forager_needed[pside] = bool(self.is_forager_mode(pside) and slots_open)
                if slots_open:
                    symbols_by_side[pside] = set(
                        self.get_symbols_approved_or_has_pos(pside)
                    )
                else:
                    symbols_by_side[pside] = set(self.get_symbols_with_pos(pside))
        symbols = sorted(set().union(*symbols_by_side.values()))
        if not symbols:
            return

        # Determine concurrency: explicit arg > config > exchange-specific default
        if concurrency is None:
            concurrency = self._candle_fetch_concurrency(context=context)
        concurrency = max(1, int(concurrency))

        # Random jitter delay to prevent API rate limit storms when multiple bots start simultaneously
        max_jitter = get_optional_live_value(self.config, "warmup_jitter_seconds", 30.0)
        try:
            max_jitter = float(max_jitter)
        except Exception:
            max_jitter = 30.0
        if max_jitter > 0 and not skip_jitter:
            jitter = random.uniform(0, max_jitter)
            if jitter > 5:
                logging.debug(
                    "[boot] warmup jitter: waiting %.1fs before starting (max=%.0fs)...",
                    jitter,
                    max_jitter,
                )
                # For longer waits, log progress every 10 seconds
                waited = 0.0
                while waited < jitter:
                    sleep_chunk = min(10.0, jitter - waited)
                    await self._sleep_unless_shutdown(
                        sleep_chunk, stage="warmup_jitter"
                    )
                    waited += sleep_chunk
                    if waited < jitter:
                        logging.debug(
                            "[boot] warmup jitter: %.0fs remaining...", jitter - waited
                        )
            else:
                logging.debug(
                    "[boot] warmup jitter: sleeping %.1fs (max=%.0fs)",
                    jitter,
                    max_jitter,
                )
                await self._sleep_unless_shutdown(jitter, stage="warmup_jitter")

        n = len(symbols)
        now = utc_ms()
        end_final = (now // ONE_MIN_MS) * ONE_MIN_MS - ONE_MIN_MS
        # Determine window per symbol based on actual EMA needs (lazy & frugal).
        # Fetch max-span * (1 + activation_span_fraction) to give EMAs enough runway without overfetching.
        default_win = int(getattr(self.cm, "default_window_candles", 120))
        try:
            activation_span_fraction = float(
                get_optional_config_value(self.config, 'bot.portfolio.warmup.activation_span_fraction', 0.0)
            )
        except Exception:
            activation_span_fraction = 0.0
        max_warmup_minutes = live_warmup_cap_minutes(self.config)
        large_span_threshold = (
            2 * 24 * 60
        )  # minutes; match CandlestickManager large-span logic

        per_symbol_win, per_symbol_h1_hours, per_symbol_skip_historical = (
            compute_live_warmup_windows(
                symbols_by_side,
                lambda pside, key, sym: self.bp(pside, key, sym),
                unstuck_eligible_lookup=lambda pside, sym: Passivbot._unstuck_ema_required(
                    self,
                    pside,
                    sym,
                    (getattr(self, "PB_modes", {}).get(pside, {}) or {}).get(sym),
                ),
                forager_enabled=forager_needed,
                strategy_lookup=Passivbot._live_strategy_warmup_lookup(self),
                forager_lookup=lambda pside, key, sym: Passivbot._live_forager_warmup_value(
                    self, pside, key, sym
                ),
                window_candles=window_candles,
                activation_span_fraction=activation_span_fraction,
                max_warmup_minutes=max_warmup_minutes,
                large_span_threshold=large_span_threshold,
            )
        )
        end_final_hour = (now // (60 * ONE_MIN_MS)) * (
            60 * ONE_MIN_MS
        ) - 60 * ONE_MIN_MS
        try:
            await self.rebuild_required_candle_indices(
                symbols,
                per_symbol_win,
                per_symbol_h1_hours,
                end_final,
                end_final_hour,
            )
        except Exception as e:
            logging.info(
                "[boot] candle index rebuild skipped | error_type=%s",
                bounded_exception_type(e),
            )

        sem = asyncio.Semaphore(max(1, int(concurrency)))
        completed = 0
        started_ms = utc_ms()
        last_log_ms = started_ms

        # Informative kickoff log
        if n > 0:
            wmins = [per_symbol_win[s] for s in symbols]
            wmin, wmax = (
                (min(wmins), max(wmins)) if wmins else (default_win, default_win)
            )
            logging.debug(
                f"[warmup] {context}: {n} symbols, concurrency={concurrency}, ttl={int(ttl_ms/1000)}s, window=[{wmin},{wmax}]m"
            )
            try:
                longest_span = int(math.ceil(wmax / max(1.0, (1.0 + activation_span_fraction))))
            except Exception:
                longest_span = wmax
            logging.debug(
                "[warmup] target | longest_span=%dm activation_span_fraction=%.3g max_minutes=%s",
                int(longest_span),
                float(activation_span_fraction),
                "none" if not max_warmup_minutes else str(int(max_warmup_minutes)),
            )
            try:
                logging.debug(
                    "[warmup] slot view | long: %d/%d open=%s forager=%s symbols=%d | short: %d/%d open=%s forager=%s symbols=%d",
                    pos_counts.get("long", 0),
                    max_counts.get("long", 0),
                    "yes" if slots_open_by_side.get("long") else "no",
                    "yes" if forager_needed.get("long") else "no",
                    len(symbols_by_side.get("long", set())),
                    pos_counts.get("short", 0),
                    max_counts.get("short", 0),
                    "yes" if slots_open_by_side.get("short") else "no",
                    "yes" if forager_needed.get("short") else "no",
                    len(symbols_by_side.get("short", set())),
                )
            except Exception:
                pass
            try:
                long_syms = symbols_by_side.get("long", set())
                short_syms = symbols_by_side.get("short", set())
                long_wins = [
                    per_symbol_win[s] for s in long_syms if s in per_symbol_win
                ]
                short_wins = [
                    per_symbol_win[s] for s in short_syms if s in per_symbol_win
                ]
                long_min = min(long_wins) if long_wins else 0
                long_max = max(long_wins) if long_wins else 0
                short_min = min(short_wins) if short_wins else 0
                short_max = max(short_wins) if short_wins else 0
                logging.debug(
                    "[warmup] windows | long:[%d,%d]m short:[%d,%d]m",
                    long_min,
                    long_max,
                    short_min,
                    short_max,
                )
            except Exception:
                pass
            # Enable batch mode for zero-candle synthesis warnings during warmup
            self.cm.start_synth_candle_batch()
            # Enable batch mode for candle replacement logs during warmup
            self.cm.start_candle_replace_batch()

        fetch_delay_s = self._get_fetch_delay_seconds()
        background_context = str(context).lower() in {
            "background warmup",
            "background_warmup",
        }
        if background_context:
            # Broad warmup is explicitly lower priority than account-state refresh and execution.
            # Pace it even on exchanges whose per-request delay normally defaults to zero.
            fetch_delay_s = max(fetch_delay_s, 0.5)

        cache_reused_1m = 0
        cache_cold_1m = 0
        cache_reason_counts: Dict[str, int] = {}

        def bump_cache_reason(reason: str) -> None:
            key = str(reason or "unknown")
            cache_reason_counts[key] = int(cache_reason_counts.get(key, 0)) + 1

        async def one(sym: str):
            nonlocal cache_cold_1m, cache_reused_1m, completed, last_log_ms
            did_fetch = False
            async with sem:
                try:
                    win = int(per_symbol_win.get(sym, default_win))
                    skip_hist = bool(per_symbol_skip_historical.get(sym, True))
                    start_ts = int(end_final - ONE_MIN_MS * max(1, win))
                    decision = Passivbot._warmup_candle_cache_decision(
                        self,
                        sym,
                        timeframe="1m",
                        required_candles=win,
                        ttl_ms=ttl_ms,
                        now_ms=now,
                    )
                    if bool(decision.get("accepted")):
                        cache_reused_1m += 1
                        bump_cache_reason(decision.get("reason_code", "accepted"))
                        return
                    cache_cold_1m += 1
                    bump_cache_reason(decision.get("reason_code", "cold_path"))
                    did_fetch = True
                    await self.cm.get_candles(
                        sym,
                        start_ts=start_ts,
                        end_ts=None,
                        max_age_ms=ttl_ms,
                        strict=False,
                        skip_historical_gap_fill=skip_hist,  # allow gap fill on large warmup spans
                        max_lookback_candles=win,
                    )
                except Exception:
                    pass
                finally:
                    if did_fetch and fetch_delay_s > 0:
                        await self._sleep_unless_shutdown(
                            fetch_delay_s, stage="warmup_candles"
                        )
                    completed += 1
                    # Time-based throttle: log every ~2s or on completion
                    if n > 20:
                        now_ms = utc_ms()
                        if (
                            (completed == n)
                            or (now_ms - last_log_ms >= 2000)
                            or completed == 1
                        ):
                            elapsed_s = max(0.001, (now_ms - started_ms) / 1000.0)
                            rate = completed / elapsed_s
                            remaining = max(0, n - completed)
                            eta_s = int(remaining / max(1e-6, rate))
                            pct = int(100 * completed / n)
                            logging.debug(
                                f"[warmup] candles: {completed}/{n} {pct}% elapsed={int(elapsed_s)}s eta~{eta_s}s"
                            )
                            last_log_ms = now_ms

        budget = getattr(self.cm, "remote_fetch_budget", None)
        with budget(45.0 if background_context else 10.0) if callable(budget) else nullcontext():
            await asyncio.gather(*(one(s) for s in symbols))

        reasons = (
            ",".join(
                f"{reason}:{count}"
                for reason, count in sorted(cache_reason_counts.items())
            )
            or "none"
        )
        logging.debug(
            "[warmup] cache decision | context=%s timeframe=1m reused=%d cold=%d reasons=%s elapsed=%.2fs",
            context,
            cache_reused_1m,
            cache_cold_1m,
            reasons,
            max(0.0, (utc_ms() - started_ms) / 1000.0),
        )
        Passivbot._emit_cache_warmup_decision_event(
            self,
            context=str(context),
            timeframe="1m",
            symbol_count=n,
            reused_count=cache_reused_1m,
            cold_count=cache_cold_1m,
            reason_counts=cache_reason_counts,
            elapsed_ms=max(0, int(utc_ms() - started_ms)),
            concurrency=concurrency,
            ttl_ms=ttl_ms,
            window_min_candles=wmin,
            window_max_candles=wmax,
        )

        # Warm 1h candles for grid log-range EMAs
        hour_sem = asyncio.Semaphore(max(1, int(concurrency)))

        async def warm_hour(sym: str):
            async with hour_sem:
                warm_hours = int(per_symbol_h1_hours.get(sym, 0) or 0)
                if warm_hours <= 0:
                    return
                start_ts = int(end_final_hour - warm_hours * 60 * ONE_MIN_MS)
                try:
                    await self.cm.get_candles(
                        sym,
                        start_ts=start_ts,
                        end_ts=None,
                        max_age_ms=ttl_ms,
                        timeframe="1h",
                        strict=False,
                        skip_historical_gap_fill=True,  # Live warmup: don't waste time on old gaps
                        max_lookback_candles=warm_hours,
                    )
                except Exception:
                    pass
                finally:
                    if fetch_delay_s > 0:
                        await self._sleep_unless_shutdown(
                            fetch_delay_s, stage="warmup_hour_candles"
                        )

        with budget(45.0 if background_context else 10.0) if callable(budget) else nullcontext():
            await asyncio.gather(*(warm_hour(s) for s in symbols))

        # Flush batched zero-candle synthesis warnings
        self.cm.flush_synth_candle_batch()
        # Flush batched candle replacement logs
        self.cm.flush_candle_replace_batch()

    def _startup_active_candle_symbols(self) -> list[str]:
        """Return symbols that need completed candles before first execution cycle."""
        symbols: set[str] = set(getattr(self, "active_symbols", []) or [])
        for symbol, pos_data in getattr(self, "positions", {}).items():
            if not isinstance(pos_data, dict):
                continue
            for pside in ("long", "short"):
                try:
                    if (
                        abs(
                            float(
                                (pos_data.get(pside, {}) or {}).get("size", 0.0) or 0.0
                            )
                        )
                        > 0.0
                    ):
                        symbols.add(symbol)
                        break
                except Exception:
                    continue
        for symbol, orders in getattr(self, "open_orders", {}).items():
            if orders:
                symbols.add(symbol)
        return sorted(symbols)

    def _urgent_active_candle_symbols(self) -> list[str]:
        """Return symbols whose completed 1m candles are required before planning.

        In staged mode, ``active_symbols`` is the orchestrator-managed universe and
        can include graceful-stop/flat symbols. Those should be handled by the
        forager staleness budget, not by the per-cycle urgent refresh.
        """
        symbols: set[str] = set()
        for symbol, pos_data in getattr(self, "positions", {}).items():
            if not isinstance(pos_data, dict):
                continue
            for pside in ("long", "short"):
                try:
                    if (
                        abs(
                            float(
                                (pos_data.get(pside, {}) or {}).get("size", 0.0) or 0.0
                            )
                        )
                        > 0.0
                    ):
                        symbols.add(symbol)
                        break
                except Exception:
                    continue
        for symbol, orders in getattr(self, "open_orders", {}).items():
            if orders:
                symbols.add(symbol)

        pb_modes = getattr(self, "PB_modes", {})
        has_pb_modes = False
        if isinstance(pb_modes, dict):
            has_pb_modes = any(bool(v) for v in pb_modes.values())
            for pside in ("long", "short"):
                pside_modes = pb_modes.get(pside, {})
                if not isinstance(pside_modes, dict):
                    continue
                for symbol, mode in pside_modes.items():
                    if str(mode or "").strip().lower() == "normal":
                        symbols.add(symbol)

        if not symbols and not has_pb_modes:
            # Minimal test/legacy fallback: callers that have not populated
            # PB_modes historically used active_symbols as the urgent universe.
            # In forager mode, active_symbols is the full approved candidate
            # universe; claiming flat forager candidates as urgent at startup
            # blocks the background forager refresher and forces synchronous
            # active fetches across every flat candidate.
            is_forager = getattr(self, "is_forager_mode", None)
            if not (callable(is_forager) and bool(is_forager())):
                symbols.update(getattr(self, "active_symbols", []) or [])
            else:
                active = set(getattr(self, "active_symbols", []) or [])
                approved = getattr(self, "approved_coins_minus_ignored_coins", None)
                if isinstance(approved, dict):
                    for pside in ("long", "short"):
                        try:
                            side_is_forager = bool(is_forager(pside))
                        except TypeError:
                            side_is_forager = True
                        if not side_is_forager:
                            symbols.update(
                                active & set(approved.get(pside, set()) or set())
                            )

        return sorted(symbols)

    async def warmup_trading_ready_candles(self) -> None:
        """Synchronously warm only account-active symbols needed for initial safe execution."""
        symbols = self._startup_active_candle_symbols()
        if not symbols:
            logging.info(
                "[boot] trading-ready candle warmup skipped: no positions/open orders"
            )
            return
        started = utc_ms()
        logging.info("[boot] trading-ready candle warmup: %d symbols", len(symbols))
        await self.warmup_candles_staggered(
            symbols_override=symbols,
            skip_jitter=True,
            context="trading-ready warmup",
        )
        logging.info(
            "[boot] trading-ready candle warmup complete: %d symbols elapsed=%.2fs",
            len(symbols),
            max(0.0, (utc_ms() - started) / 1000.0),
        )

    async def _background_candle_warmup_task(self) -> None:
        """Broad approved-coin warmup after bot startup; best-effort and cancellable."""
        try:
            logging.debug("[candle] background warmup starting")
            await self.warmup_candles_staggered(context="background warmup")
            logging.debug("[candle] background warmup complete")
            Passivbot._startup_timing_mark(self, "full-warmup")
        except asyncio.CancelledError:
            logging.debug("[shutdown] background candle warmup cancelled")
            raise
        except Exception as exc:
            logging.error(
                "[candle] background warmup failed | error_type=%s",
                bounded_exception_type(exc),
            )

    async def start_background_candle_warmup(self) -> None:
        """Start broad candle warmup in the background unless config requests legacy blocking."""
        defer = get_optional_live_value(self.config, "defer_broad_candle_warmup", True)
        defer = str(defer).lower() not in {"false", "0", "no", "off"}
        if not defer:
            await self._background_candle_warmup_task()
            return
        if not hasattr(self, "maintainers") or not isinstance(self.maintainers, dict):
            self.maintainers = {}
        existing = self.maintainers.get("background_candle_warmup")
        if existing is not None and not existing.done():
            return
        self.maintainers["background_candle_warmup"] = asyncio.create_task(
            self._background_candle_warmup_task()
        )

    async def rebuild_required_candle_indices(
        self,
        symbols: Iterable[str],
        per_symbol_win: Dict[str, int],
        per_symbol_h1_hours: Dict[str, int],
        end_final: int,
        end_final_hour: int,
    ) -> None:
        """Rebuild candle index metadata for the required warmup ranges."""
        if not getattr(self, "cm", None):
            return

        symbols = list(symbols or [])
        if not symbols:
            return
        if self._shutdown_requested():
            logging.debug("[shutdown] skipping candle index rebuild")
            return

        started = utc_ms()
        logging.debug(
            "[candle] rebuilding index for %d symbols (recent ranges only)",
            len(symbols),
        )

        def _rebuild_sync() -> Tuple[int, int]:
            updated_total = 0
            removed_total = 0
            for sym in symbols:
                if self._shutdown_requested():
                    break
                win = int(per_symbol_win.get(sym, 0) or 0)
                if win > 0 and end_final > 0:
                    start_ts = max(0, int(end_final - win * ONE_MIN_MS))
                    res = self.cm.rebuild_index_for_range(
                        sym,
                        start_ts,
                        int(end_final),
                        timeframe="1m",
                        log_level="debug",
                    )
                    updated_total += int(res.get("updated", 0) or 0)
                    removed_total += int(res.get("removed", 0) or 0)
                warm_hours = int(per_symbol_h1_hours.get(sym, 0) or 0)
                if warm_hours > 0 and end_final_hour > 0:
                    start_ts = max(
                        0, int(end_final_hour - warm_hours * 60 * ONE_MIN_MS)
                    )
                    res = self.cm.rebuild_index_for_range(
                        sym,
                        start_ts,
                        int(end_final_hour),
                        timeframe="1h",
                        log_level="debug",
                    )
                    updated_total += int(res.get("updated", 0) or 0)
                    removed_total += int(res.get("removed", 0) or 0)
            return updated_total, removed_total

        updated_total, removed_total = await asyncio.to_thread(_rebuild_sync)
        elapsed_s = max(0.0, (utc_ms() - started) / 1000.0)
        logging.debug(
            "[candle] index rebuild complete: updated=%d removed=%d elapsed=%.2fs",
            updated_total,
            removed_total,
            elapsed_s,
        )

    def _invalidate_replaced_inception_markets(self, markets):
        previous = getattr(self, "markets_dict", {}) or {}
        timestamps = getattr(self, "first_timestamps", {})
        provisional = getattr(self, "_provisional_first_timestamp_retry_after", {})
        for symbol in list(timestamps):
            current_market = markets.get(symbol)
            if current_market is None or market_inception_identity(
                current_market
            ) != market_inception_identity(previous.get(symbol)):
                timestamps.pop(symbol)
                provisional.pop(symbol, None)
                self._first_timestamp_refresh_retry_after = 0.0

    def _repair_first_timestamp_aliases(self):
        if not hasattr(self, "first_timestamps"):
            self.first_timestamps = {}
        for symbol in sorted(self.first_timestamps):
            symbolf = self.coin_to_symbol(symbol, verbose=False)
            if symbolf not in self.markets_dict:
                continue
            if (
                inception_timestamp_ms(self.first_timestamps[symbol]) is not None
                and inception_timestamp_ms(self.first_timestamps.get(symbolf)) is None
            ):
                self.first_timestamps[symbolf] = self.first_timestamps[symbol]

    def _first_timestamp_needs_refresh(self, symbol, now):
        if inception_timestamp_ms(self.first_timestamps.get(symbol)) is None:
            return True
        provisional = getattr(self, "_provisional_first_timestamp_retry_after", {})
        return symbol in provisional and now >= provisional[symbol]

    def _required_first_timestamp_symbols(self):
        now = time.monotonic()
        return sorted({
            symbol
            for side in ("long", "short")
            if self.is_pside_enabled(side)
            and minimum_coin_age_days(self.config, side) > 0
            for symbol in self.approved_coins_minus_ignored_coins[side]
            if self._first_timestamp_needs_refresh(symbol, now)
        })

    async def _first_timestamp_refresh_task(self, *, deadline):
        """Acquire a bounded batch sequence without delaying protective planning."""
        symbols = self._required_first_timestamp_symbols()
        # Resume after the last dispatched batch if a previous run timed out.
        cursor = bisect.bisect_right(symbols, getattr(self, "_last_first_timestamp_symbol", ""))
        symbols = symbols[cursor:] + symbols[:cursor]
        try:
            for offset in range(0, len(symbols), FIRST_TIMESTAMP_REFRESH_BATCH_SIZE):
                if (
                    Passivbot._shutdown_requested(self)
                    or asyncio.get_running_loop().time() >= deadline
                ):
                    return
                # Policy can change while another batch is in flight.
                required = set(self._required_first_timestamp_symbols())
                batch = [
                    symbol
                    for symbol in symbols[offset:offset + FIRST_TIMESTAMP_REFRESH_BATCH_SIZE]
                    if symbol in required
                ]
                if batch:
                    self._last_first_timestamp_symbol = batch[-1]
                    await self.update_first_timestamps(batch)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logging.warning(
                "[age] inception acquisition failed | error_type=%s action=retry_unknown",
                bounded_exception_type(exc),
            )
        finally:
            unresolved = set(self._required_first_timestamp_symbols())
            delay = FIRST_TIMESTAMP_REFRESH_RETRY_SECONDS
            if unresolved and unresolved == set(symbols):
                delay = min(
                    FIRST_TIMESTAMP_REFRESH_MAX_RETRY_SECONDS,
                    2 * getattr(self, "_first_timestamp_refresh_delay", delay / 2),
                )
            self._first_timestamp_refresh_delay = delay
            self._first_timestamp_refresh_retry_after = asyncio.get_running_loop().time() + delay

    def _schedule_first_timestamp_refresh(self):
        """Keep at most one owned acquisition, including cancellation-resistant work."""
        if Passivbot._shutdown_requested(self):
            return
        self._repair_first_timestamp_aliases()
        if not hasattr(self, "maintainers") or not isinstance(self.maintainers, dict):
            self.maintainers = {}
        key = "first_timestamp_refresh"
        existing = self.maintainers.get(key)
        if existing is not None and not existing.done():
            return
        loop = asyncio.get_running_loop()
        if loop.time() < getattr(self, "_first_timestamp_refresh_retry_after", 0.0):
            return
        if not self._required_first_timestamp_symbols():
            return
        deadline_at = loop.time() + FIRST_TIMESTAMP_REFRESH_TIMEOUT_SECONDS
        task = loop.create_task(self._first_timestamp_refresh_task(deadline=deadline_at))
        self.maintainers[key] = task

        def expire():
            if not task.done():
                logging.warning(
                    "[age] inception acquisition timed out | timeout_seconds=%g action=retry_unknown",
                    FIRST_TIMESTAMP_REFRESH_TIMEOUT_SECONDS,
                )
                task.cancel()

        deadline = loop.call_at(deadline_at, expire)

        def harvest(finished):
            deadline.cancel()
            if not finished.cancelled():
                error = finished.exception()
                if error is not None:
                    logging.error(
                        "[age] inception acquisition task failed | error_type=%s action=retry_unknown",
                        bounded_exception_type(error),
                    )

        task.add_done_callback(harvest)

    async def update_first_timestamps(self, symbols=None):
        """Acquire required inception facts, or exactly the explicitly requested symbols."""
        self._repair_first_timestamp_aliases()
        if symbols is None:
            symbols = self._required_first_timestamp_symbols()
        now = time.monotonic()
        symbols = [
            symbol for symbol in sorted(set(symbols))
            if self._first_timestamp_needs_refresh(symbol, now)
        ]
        if not symbols:
            return
        first_timestamps = {}
        if self.exchange == "fake":
            for symbol in symbols:
                symbolf = self.coin_to_symbol(symbol, verbose=False)
                try:
                    candles = await self.cca.fetch_ohlcv(
                        symbolf, timeframe="1m", since=1
                    )
                except Exception as e:
                    logging.warning(
                        "fake: unable to derive first timestamp for %s: %s",
                        symbolf,
                        e,
                    )
                    candles = []
                first_timestamps[symbol] = int(candles[0][0]) if candles else 0.0
        else:
            market_symbols = {
                symbol: self.coin_to_symbol(symbol, verbose=False) for symbol in symbols
            }
            markets = {
                symbol: [(self.exchange, self.markets_dict[market_symbol])]
                for symbol, market_symbol in market_symbols.items()
                if market_symbol in self.markets_dict
            }
            identities = {
                symbol: market_inception_identity(venues[0][1])
                for symbol, venues in markets.items()
            }
            evidence = await resolve_asset_inception(markets) if markets else {}
            if not hasattr(self, "_provisional_first_timestamp_retry_after"):
                self._provisional_first_timestamp_retry_after = {}
            provisional = self._provisional_first_timestamp_retry_after
            for symbol, fact in evidence.items():
                if symbol not in markets:
                    continue
                market_symbol = market_symbols[symbol]
                current_market = self.markets_dict.get(market_symbol)
                if market_inception_identity(current_market) != identities[symbol]:
                    continue
                for key in {symbol, market_symbol}:
                    first_timestamps[key] = fact.timestamp_ms
                    prior = inception_timestamp_ms(self.first_timestamps.get(key))
                    retains_earlier_provisional = (
                        key in provisional and prior is not None and prior < fact.timestamp_ms
                    )
                    if fact.is_provisional or retains_earlier_provisional:
                        provisional[key] = (
                            time.monotonic() + FIRST_TIMESTAMP_PROVISIONAL_RECHECK_SECONDS
                        )
                    else:
                        provisional.pop(key, None)
        for symbol, value in first_timestamps.items():
            if inception_timestamp_ms(value) is not None:
                old_value = inception_timestamp_ms(self.first_timestamps.get(symbol))
                self.first_timestamps[symbol] = value if old_value is None else min(value, old_value)
        self._repair_first_timestamp_aliases()
        for symbol in symbols:
            if symbol not in self.first_timestamps:
                logging.info(
                    "[age] inception unavailable | symbol=%s action=retry_unknown",
                    Passivbot._log_symbol(symbol),
                )
                self.first_timestamps[symbol] = None

    @staticmethod
    def _normalize_coverage_missing_spans(
        spans: Any,
        *,
        step_ms: int,
    ) -> tuple[tuple[int, int], ...]:
        step = max(1, int(step_ms or ONE_MIN_MS))
        parsed: list[tuple[int, int]] = []
        try:
            iterable = list(spans or [])
        except TypeError:
            iterable = []
        for item in iterable:
            try:
                lo_raw, hi_raw = item
                lo = int(lo_raw)
                hi = int(hi_raw)
            except Exception:
                continue
            if hi < lo:
                lo, hi = hi, lo
            parsed.append((lo, hi))
        if not parsed:
            return ()
        parsed.sort()
        merged: list[tuple[int, int]] = [parsed[0]]
        for lo, hi in parsed[1:]:
            prev_lo, prev_hi = merged[-1]
            if lo <= prev_hi + step:
                merged[-1] = (prev_lo, max(prev_hi, hi))
            else:
                merged.append((lo, hi))
        return tuple(merged)

    @staticmethod
    def _coverage_spans_covered_by(
        current_spans: tuple[tuple[int, int], ...],
        previous_spans: tuple[tuple[int, int], ...],
    ) -> bool:
        if not current_spans or not previous_spans:
            return False
        prev_idx = 0
        prev_len = len(previous_spans)
        for lo, hi in current_spans:
            while prev_idx < prev_len and previous_spans[prev_idx][1] < lo:
                prev_idx += 1
            if prev_idx >= prev_len:
                return False
            prev_lo, prev_hi = previous_spans[prev_idx]
            if not (prev_lo <= lo and hi <= prev_hi):
                return False
        return True

    def _emit_candle_coverage_audit_result(
        self,
        *,
        symbol: str,
        timeframe: str,
        step_ms: int,
        start_ts: int,
        end_ts: int,
        report: Optional[Dict[str, Any]],
        unhealthy_state: Dict[tuple[str, str], Dict[str, Any]],
        audited_scopes: set[tuple[str, str]],
    ) -> None:
        scope_key = (str(symbol), str(timeframe))
        audited_scopes.add(scope_key)
        report_in = dict(report or {})
        ok = bool(report_in.get("ok", False))
        prev = unhealthy_state.get(scope_key)
        if ok:
            if prev is not None:
                unhealthy_state.pop(scope_key, None)
                self._emit_candle_coverage_checked_event(
                    symbol=symbol,
                    timeframe=timeframe,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    report=report,
                    context="required_disk_audit",
                    required=True,
                    level_override="info",
                    status_override="recovered",
                    transition="cleared",
                    suppressed_audits=int(prev.get("suppressed_audits", 0) or 0),
                )
            else:
                self._emit_candle_coverage_checked_event(
                    symbol=symbol,
                    timeframe=timeframe,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    report=report,
                    context="required_disk_audit",
                    required=True,
                )
            return

        step = max(1, int(step_ms or ONE_MIN_MS))
        aligned_end_ts = (int(end_ts) // step) * step
        normalized_spans = Passivbot._normalize_coverage_missing_spans(
            report_in.get("missing_spans"),
            step_ms=step,
        )
        touches_tail = any(hi >= aligned_end_ts for _lo, hi in normalized_spans)
        unchanged_historical = (
            prev is not None
            and bool(normalized_spans)
            and not touches_tail
            and Passivbot._coverage_spans_covered_by(
                normalized_spans,
                tuple(prev.get("spans") or ()),
            )
        )
        if unchanged_historical:
            suppressed = int(prev.get("suppressed_audits", 0) or 0) + 1
            unhealthy_state[scope_key] = {
                "spans": normalized_spans,
                "suppressed_audits": suppressed,
            }
            self._emit_candle_coverage_checked_event(
                symbol=symbol,
                timeframe=timeframe,
                start_ts=start_ts,
                end_ts=end_ts,
                report=report,
                context="required_disk_audit",
                required=True,
                level_override="debug",
                status_override="degraded",
                transition="unchanged",
                suppressed_audits=suppressed,
            )
            return

        transition = "entered" if prev is None else "changed"
        unhealthy_state[scope_key] = {
            "spans": normalized_spans,
            "suppressed_audits": 0,
        }
        self._emit_candle_coverage_checked_event(
            symbol=symbol,
            timeframe=timeframe,
            start_ts=start_ts,
            end_ts=end_ts,
            report=report,
            context="required_disk_audit",
            required=True,
            transition=transition,
        )

    async def audit_required_candle_disk_coverage(
        self, symbols: Optional[Iterable[str]] = None
    ) -> None:
        """Check disk coverage for required candle ranges and log missing spans."""
        try:
            if self.cm is None:
                return
        except Exception:
            return

        unhealthy_state = getattr(self, "_candle_disk_coverage_unhealthy_state", None)
        if not isinstance(unhealthy_state, dict):
            unhealthy_state = {}
            self._candle_disk_coverage_unhealthy_state = unhealthy_state

        # Only log for symbols that are actively relevant to the live bot.
        def _should_log_symbol(sym: str) -> bool:
            try:
                if sym in getattr(self, "active_symbols", []):
                    return True
            except Exception:
                pass
            try:
                if sym in getattr(self, "open_orders", {}) and self.open_orders.get(
                    sym
                ):
                    return True
            except Exception:
                pass
            try:
                return bool(self.has_position(sym))
            except Exception:
                return False

        symbol_filter = set(symbols) if symbols is not None else None
        symbols_by_side: Dict[str, set] = {}
        forager_needed = {"long": False, "short": False}
        for pside in ("long", "short"):
            try:
                max_n = int(self.get_max_n_positions(pside))
            except Exception:
                max_n = 0
            try:
                current_n = int(self.get_current_n_positions(pside))
            except Exception:
                current_n = len(self.get_symbols_with_pos(pside))
            slots_open = max_n > current_n
            forager_needed[pside] = bool(self.is_forager_mode(pside) and slots_open)
            try:
                if slots_open:
                    syms = set(self.get_symbols_approved_or_has_pos(pside))
                else:
                    syms = set(self.get_symbols_with_pos(pside))
            except Exception:
                syms = set()
            if symbol_filter is not None:
                syms = syms & symbol_filter
            symbols_by_side[pside] = syms
        symbol_list = sorted(set().union(*symbols_by_side.values()))
        if not symbol_list:
            if symbol_filter is None:
                unhealthy_state.clear()
            return

        forager_enabled = {
            "long": bool(forager_needed.get("long")),
            "short": bool(forager_needed.get("short")),
        }

        try:
            activation_span_fraction = float(
                get_optional_config_value(self.config, 'bot.portfolio.warmup.activation_span_fraction', 0.0)
            )
        except Exception:
            activation_span_fraction = 0.0
        max_warmup_minutes = live_warmup_cap_minutes(self.config)

        per_symbol_win, per_symbol_h1_hours, _ = compute_live_warmup_windows(
            symbols_by_side,
            lambda pside, key, sym: self.bp(pside, key, sym),
            unstuck_eligible_lookup=lambda pside, sym: Passivbot._unstuck_ema_required(
                self,
                pside,
                sym,
                (getattr(self, "PB_modes", {}).get(pside, {}) or {}).get(sym),
            ),
            forager_enabled=forager_enabled,
            strategy_lookup=Passivbot._live_strategy_warmup_lookup(self),
            forager_lookup=lambda pside, key, sym: Passivbot._live_forager_warmup_value(
                self, pside, key, sym
            ),
            activation_span_fraction=activation_span_fraction,
            max_warmup_minutes=max_warmup_minutes,
        )

        now = utc_ms()
        end_final = (now // ONE_MIN_MS) * ONE_MIN_MS - ONE_MIN_MS
        end_final_hour = (now // (60 * ONE_MIN_MS)) * (
            60 * ONE_MIN_MS
        ) - 60 * ONE_MIN_MS
        tail_slack_ms = int(getattr(self, "candle_disk_check_tail_slack_ms", 0) or 0)
        tail_slack_hour_ms = int(
            getattr(self, "candle_disk_check_tail_slack_hour_ms", 0) or 0
        )
        end_final = max(0, int(end_final) - tail_slack_ms)
        end_final_hour = max(0, int(end_final_hour) - tail_slack_hour_ms)
        audited_scopes: set[tuple[str, str]] = set()

        for sym in symbol_list:
            win = int(per_symbol_win.get(sym, 0) or 0)
            if win > 0 and end_final > 0:
                start_ts = max(0, int(end_final - win * ONE_MIN_MS))
                log_level = "debug"
                report = self.cm.check_disk_coverage(
                    sym,
                    start_ts,
                    int(end_final),
                    timeframe="1m",
                    log_level=log_level,
                )
                self._emit_candle_coverage_audit_result(
                    symbol=sym,
                    timeframe="1m",
                    step_ms=ONE_MIN_MS,
                    start_ts=start_ts,
                    end_ts=int(end_final),
                    report=report,
                    unhealthy_state=unhealthy_state,
                    audited_scopes=audited_scopes,
                )
            warm_hours = int(per_symbol_h1_hours.get(sym, 0) or 0)
            if warm_hours > 0 and end_final_hour > 0:
                start_ts = max(0, int(end_final_hour - warm_hours * 60 * ONE_MIN_MS))
                log_level = "debug"
                report = self.cm.check_disk_coverage(
                    sym,
                    start_ts,
                    int(end_final_hour),
                    timeframe="1h",
                    log_level=log_level,
                )
                self._emit_candle_coverage_audit_result(
                    symbol=sym,
                    timeframe="1h",
                    step_ms=60 * ONE_MIN_MS,
                    start_ts=start_ts,
                    end_ts=int(end_final_hour),
                    report=report,
                    unhealthy_state=unhealthy_state,
                    audited_scopes=audited_scopes,
                )

        if symbol_filter is None:
            for stale_key in list(unhealthy_state):
                if stale_key not in audited_scopes:
                    unhealthy_state.pop(stale_key, None)

    def _required_candle_windows_by_symbol(
        self, symbols: Optional[Iterable[str]] = None
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Return completed-candle windows required by live indicators per symbol.

        The returned windows are candle counts per timeframe. The helper is
        read-only and intentionally includes a one-candle 15m diagnostic window
        even though live planning primarily uses 1m and 1h candles today.
        """
        cm = getattr(self, "cm", None)
        if cm is None:
            return {}

        symbol_filter = set(symbols) if symbols is not None else None
        symbols_by_side: Dict[str, set] = {}
        forager_enabled: Dict[str, bool] = {}
        for pside in ("long", "short"):
            try:
                max_n = int(self.get_max_n_positions(pside))
            except Exception as exc:
                logging.debug(
                    "[candle] unable to read max positions for health windows | pside=%s error_type=%s",
                    pside,
                    bounded_exception_type(exc),
                )
                max_n = 0
            try:
                current_n = int(self.get_current_n_positions(pside))
            except Exception as exc:
                logging.debug(
                    "[candle] unable to read current positions for health windows | pside=%s error_type=%s",
                    pside,
                    bounded_exception_type(exc),
                )
                try:
                    current_n = len(self.get_symbols_with_pos(pside))
                except Exception as fallback_exc:
                    logging.debug(
                        "[candle] unable to infer current positions for health windows | "
                        "pside=%s error_type=%s",
                        pside,
                        bounded_exception_type(fallback_exc),
                    )
                    current_n = 0
            slots_open = max_n > current_n
            try:
                forager_enabled[pside] = bool(
                    self.is_forager_mode(pside) and slots_open
                )
            except Exception as exc:
                logging.debug(
                    "[candle] unable to read forager mode for health windows | pside=%s error_type=%s",
                    pside,
                    bounded_exception_type(exc),
                )
                forager_enabled[pside] = False
            try:
                if slots_open:
                    syms = set(self.get_symbols_approved_or_has_pos(pside))
                else:
                    syms = set(self.get_symbols_with_pos(pside))
            except Exception as exc:
                logging.debug(
                    "[candle] unable to build symbol set for health windows | pside=%s error_type=%s",
                    pside,
                    bounded_exception_type(exc),
                )
                syms = set()
            if symbol_filter is not None:
                syms &= symbol_filter
            symbols_by_side[pside] = syms

        symbol_set = (
            sorted(set().union(*symbols_by_side.values())) if symbols_by_side else []
        )
        if not symbol_set:
            return {}

        try:
            activation_span_fraction = float(
                get_optional_config_value(self.config, 'bot.portfolio.warmup.activation_span_fraction', 0.0)
            )
        except Exception:
            activation_span_fraction = 0.0
        max_warmup_minutes = live_warmup_cap_minutes(self.config)

        per_symbol_win, per_symbol_h1_hours, _ = compute_live_warmup_windows(
            symbols_by_side,
            lambda pside, key, sym: self.bp(pside, key, sym),
            unstuck_eligible_lookup=lambda pside, sym: Passivbot._unstuck_ema_required(
                self,
                pside,
                sym,
                (getattr(self, "PB_modes", {}).get(pside, {}) or {}).get(sym),
            ),
            forager_enabled=forager_enabled,
            strategy_lookup=Passivbot._live_strategy_warmup_lookup(self),
            forager_lookup=lambda pside, key, sym: Passivbot._live_forager_warmup_value(
                self, pside, key, sym
            ),
            activation_span_fraction=activation_span_fraction,
            max_warmup_minutes=max_warmup_minutes,
        )
        windows: Dict[str, Dict[str, int]] = {}
        for symbol in symbol_set:
            one_m = max(1, int(per_symbol_win.get(symbol, 1) or 1))
            raw_one_h = int(per_symbol_h1_hours.get(symbol, 0) or 0)
            one_h = max(1, raw_one_h)
            windows[symbol] = {
                "1m": {"candles": one_m, "required": True},
                "15m": {"candles": 1, "required": False},
                "1h": {"candles": one_h, "required": raw_one_h > 0},
            }
        return windows

    def build_required_candle_health_report(
        self, symbols: Optional[Iterable[str]] = None
    ) -> Dict[str, Any]:
        """Build completed-candle health diagnostics for required live windows."""
        windows_by_symbol = self._required_candle_windows_by_symbol(symbols)
        reports: Dict[str, Any] = {}
        for symbol, windows in windows_by_symbol.items():
            reports[symbol] = self.cm.get_completed_candle_health(symbol, windows)
        unhealthy = {
            symbol: report
            for symbol, report in reports.items()
            if not bool(report.get("ok", False))
        }
        return {
            "ok": not unhealthy,
            "symbols": reports,
            "unhealthy_symbols": sorted(unhealthy),
        }

    @staticmethod
    def _format_candle_health_console_token(value: Any, max_len: int) -> str:
        """Return one bounded, single-field token for the candle health console summary."""
        text = str(value)
        text = "".join(
            (
                char
                if char.isascii()
                and char.isprintable()
                and not char.isspace()
                and char not in {";", "|"}
                else "_"
            )
            for char in text
        )
        if not text:
            return "?"
        if len(text) <= max_len:
            return text
        return f"{text[: max_len - 3]}..."

    @staticmethod
    def _format_candle_health_console_int(value: Any) -> str:
        """Return a fixed-width-safe integer token for the candle health console summary."""
        try:
            number = int(value)
        except (TypeError, ValueError, OverflowError):
            return "0"
        sign = "-" if number < 0 else ""
        magnitude = abs(number)
        if magnitude > Passivbot._CANDLE_HEALTH_CONSOLE_INT_MAX:
            return f"{sign}{Passivbot._CANDLE_HEALTH_CONSOLE_INT_MAX}+"
        return f"{number}"

    @staticmethod
    def _format_candle_health_summary(
        symbol_count: int,
        unhealthy_surface_count: int,
        stale_count: int,
        synthetic_count: int,
        worst_missing: int,
        unhealthy_samples: list[tuple[str, str, int, int | None]],
    ) -> str:
        """Format the bounded human projection without changing health diagnostics."""
        integer = Passivbot._format_candle_health_console_int
        base_message = (
            "[candle] health: "
            f"scope=warmup_cache symbols={integer(symbol_count)} "
            f"unhealthy_surfaces={integer(unhealthy_surface_count)} "
            f"stale={integer(stale_count)} "
            f"synthetic={integer(synthetic_count)} "
            f"worst_missing={integer(worst_missing)}"
        )
        # Counts describe cache surfaces, not blocked trading actions. Keep
        # minute/hour deficiencies distinct even when only a few examples fit.
        timeframe_counts: dict[str, int] = {}
        for _symbol, timeframe, _missing, _tail in unhealthy_samples:
            label = Passivbot._format_candle_health_console_token(
                timeframe, Passivbot._CANDLE_HEALTH_CONSOLE_TIMEFRAME_MAX_LEN
            )
            timeframe_counts[label] = timeframe_counts.get(label, 0) + 1
        timeframe_summary = ",".join(
            f"{timeframe}:{integer(count)}"
            for timeframe, count in sorted(timeframe_counts.items())[:2]
        )
        if len(timeframe_counts) > 2:
            timeframe_summary += f",+{integer(len(timeframe_counts) - 2)}tf"
        if timeframe_summary:
            detailed = f"{base_message} unhealthy_tf={timeframe_summary}"
            if len(detailed) + 18 <= Passivbot.CANDLE_HEALTH_CONSOLE_MESSAGE_MAX_LEN:
                base_message = detailed
        message = base_message
        samples = []
        for symbol, timeframe, missing, tail in unhealthy_samples[
            : Passivbot._CANDLE_HEALTH_CONSOLE_SAMPLE_LIMIT
        ]:
            sample = (
                f"{Passivbot._format_candle_health_console_token(symbol, Passivbot._CANDLE_HEALTH_CONSOLE_SYMBOL_MAX_LEN)} "
                f"{Passivbot._format_candle_health_console_token(timeframe, Passivbot._CANDLE_HEALTH_CONSOLE_TIMEFRAME_MAX_LEN)} "
                f"missing={integer(missing)}"
            )
            if tail is not None:
                sample += f" tail={integer(tail)}"
            samples.append(sample)
        for sample_count in range(1, len(samples) + 1):
            remainder = len(unhealthy_samples) - sample_count
            candidate = f"{base_message} | {'; '.join(samples[:sample_count])}"
            if remainder > 0:
                candidate += f"; +{integer(remainder)} more"
            if len(candidate) > Passivbot.CANDLE_HEALTH_CONSOLE_MESSAGE_MAX_LEN:
                break
            message = candidate
        if unhealthy_samples and message == base_message:
            message += f" | +{integer(len(unhealthy_samples))} more"
        return message

    def _maybe_log_candle_health_summary(self) -> None:
        """Log periodic candle health diagnostics without fetching remote data."""
        try:
            symbols = set(getattr(self, "active_symbols", []) or [])
            symbols |= {
                s for s, orders in getattr(self, "open_orders", {}).items() if orders
            }
            for symbol, pos_data in getattr(self, "positions", {}).items():
                if not isinstance(pos_data, dict):
                    continue
                if any(
                    abs(float((pos_data.get(pside, {}) or {}).get("size", 0.0) or 0.0))
                    > 0.0
                    for pside in ("long", "short")
                ):
                    symbols.add(symbol)
            if not symbols:
                return
            report = self.build_required_candle_health_report(symbols)
            symbol_reports = report.get("symbols", {})
            if not symbol_reports:
                return
            worst_missing = 0
            stale_count = 0
            synthetic_count = 0
            unhealthy_details = []
            unhealthy_samples = []
            stale_minutes = 10.0
            stale_threshold_ms = int(60_000 * max(0.0, stale_minutes))
            for symbol, symbol_report in symbol_reports.items():
                for tf, tf_report in (
                    symbol_report.get("timeframes", {}) or {}
                ).items():
                    required = bool(tf_report.get("required", True))
                    missing = int(tf_report.get("missing_candles", 0) or 0)
                    actionable_missing = self._candle_health_missing_is_actionable(
                        str(tf), required, missing, tf_report
                    )
                    if required and actionable_missing:
                        worst_missing = max(worst_missing, missing)
                    synthetic_count += int(
                        tf_report.get("runtime_synthetic_count", 0) or 0
                    )
                    end_ts = tf_report.get("end_ts")
                    last_cached_ts = tf_report.get("last_cached_ts")
                    if not required:
                        continue
                    if (
                        last_cached_ts is None
                        and end_ts is not None
                        and int(end_ts) >= 0
                    ):
                        stale_count += 1
                    elif last_cached_ts is not None:
                        age_ms = int(max(0, int(end_ts) - int(last_cached_ts)))
                        if age_ms > stale_threshold_ms:
                            stale_count += 1
                    if actionable_missing:
                        tail_note = ""
                        tail_gap_candles = None
                        if bool(tf_report.get("open_tail_gap", False)):
                            tail_gap_candles = int(
                                tf_report.get("tail_gap_candles", 0) or 0
                            )
                            tail_note = f" tail={tail_gap_candles}"
                        display_symbol = Passivbot._log_symbol(symbol)
                        unhealthy_details.append(
                            f"{display_symbol} {tf} missing={missing}{tail_note}"
                        )
                        unhealthy_samples.append(
                            (display_symbol, str(tf), missing, tail_gap_candles)
                        )
            debug_payload = {
                symbol: {
                    tf: {
                        "ok": bool(tf_report.get("coverage_ok", False)),
                        "required": bool(tf_report.get("required", True)),
                        "missing": int(tf_report.get("missing_candles", 0) or 0),
                        "last_cached_ts": tf_report.get("last_cached_ts"),
                        "synthetic": int(
                            tf_report.get("runtime_synthetic_count", 0) or 0
                        ),
                        "open_tail_gap": bool(tf_report.get("open_tail_gap", False)),
                        "tail_gap_candles": int(
                            tf_report.get("tail_gap_candles", 0) or 0
                        ),
                    }
                    for tf, tf_report in (
                        symbol_report.get("timeframes", {}) or {}
                    ).items()
                }
                for symbol, symbol_report in symbol_reports.items()
            }
            logging.debug(
                "[candle] health diagnostics | symbols=%s details=%s",
                len(symbol_reports),
                debug_payload,
            )
            interesting = bool(unhealthy_details or stale_count or synthetic_count)
            last_key = getattr(self, "_candle_health_last_log_key", None)
            key = (
                tuple(sorted(unhealthy_details)),
                int(stale_count),
                int(synthetic_count),
                int(worst_missing),
            )
            if interesting and key != last_key:
                self._candle_health_last_log_key = key
                logging.info(
                    "%s",
                    Passivbot._format_candle_health_summary(
                        len(symbol_reports),
                        len(unhealthy_details),
                        stale_count,
                        synthetic_count,
                        worst_missing,
                        unhealthy_samples,
                    ),
                )
            elif not interesting:
                logging.debug("[candle] health ok | symbols=%d", len(symbol_reports))
        except Exception as exc:
            logging.debug(
                "[candle] health diagnostics failed | error_type=%s",
                bounded_exception_type(exc),
            )

    def _candle_health_missing_is_actionable(
        self, timeframe: str, required: bool, missing: int, tf_report: dict
    ) -> bool:
        if not required or int(missing) <= 0:
            return False
        if str(timeframe) != "1m" or int(missing) > 1:
            return True
        grace_ms = ONE_MIN_MS
        last_cached_age_ms = tf_report.get("last_cached_age_ms")
        refresh_age_ms = tf_report.get("refresh_age_ms")
        if last_cached_age_ms is None:
            return True
        try:
            last_cached_age_ms = int(last_cached_age_ms)
        except Exception:
            return True
        if last_cached_age_ms > ONE_MIN_MS:
            return True
        if refresh_age_ms is None:
            return False
        try:
            return int(refresh_age_ms) > max(0, grace_ms)
        except Exception:
            return True

    def _log_active_candle_refresh_incomplete(
        self, ordered_symbols: list[str], missing: list[dict]
    ) -> None:
        """Log incomplete active-candle refreshes without warning every cycle for the same set."""
        if not missing:
            return
        now_ms = int(utc_ms())
        example_parts = []
        for item in missing[:8]:
            symbol = Passivbot._log_symbol(str(item.get("symbol", "?")))
            reason = str(item.get("reason") or "unknown")
            tail_age_ms = item.get("tail_gap_age_ms")
            max_tail_gap_ms = item.get("max_tail_gap_ms")
            tail_note = ""
            try:
                if tail_age_ms is not None:
                    tail_note = f" tail={float(tail_age_ms) / ONE_MIN_MS:.1f}m"
                    if max_tail_gap_ms is not None:
                        tail_note += f"/{float(max_tail_gap_ms) / ONE_MIN_MS:.1f}m"
            except Exception:
                tail_note = ""
            example_parts.append(f"{symbol}:{reason}{tail_note}")
        examples = ",".join(example_parts) if example_parts else "-"
        missing_symbols = tuple(
            sorted(str(item.get("symbol", "?")) for item in missing)
        )
        key = (len(ordered_symbols), missing_symbols[:20])
        last_by_key = getattr(self, "_active_candle_incomplete_last_log_ms", None)
        if not isinstance(last_by_key, dict):
            last_by_key = {}
            self._active_candle_incomplete_last_log_ms = last_by_key
        likely_publish_lag = True
        for item in missing:
            if str(item.get("reason") or "") != "missing_latest_completed_1m":
                likely_publish_lag = False
                break
            try:
                missing_candles = int(item.get("missing_candles") or 0)
            except Exception:
                missing_candles = 0
            if missing_candles > 1:
                likely_publish_lag = False
                break
        throttle_ms = (15 if likely_publish_lag else 5) * 60 * 1000
        last_ms = int(last_by_key.get(key, 0) or 0)
        base_level = logging.INFO if likely_publish_lag else logging.WARNING
        level = base_level if now_ms - last_ms >= throttle_ms else logging.DEBUG
        if level == base_level:
            last_by_key[key] = now_ms
        logging.log(
            level,
            "[candle] active completed-candle refresh incomplete | symbols=%d missing=%d examples=%s%s",
            len(ordered_symbols),
            len(missing),
            examples,
            " | likely_publish_lag=yes" if likely_publish_lag else "",
        )

    def get_first_timestamp(self, symbol):
        """Return the cached first tradable timestamp for `symbol`, populating defaults."""
        if symbol not in self.first_timestamps:
            logging.info(
                "warning: %s missing from first_timestamps. Setting to zero.",
                Passivbot._log_symbol(symbol),
            )
            self.first_timestamps[symbol] = 0.0
        return self.first_timestamps[symbol]

    def coin_to_symbol(self, coin, verbose=True):
        """Map a coin identifier to the exchange-specific trading symbol."""
        if coin == "":
            return ""
        # The shared resolver already caches maps with file-change detection.
        # A second bot-level result cache would hide newly ambiguous aliases.
        return coin_to_symbol(coin, self.exchange, quote=self.quote, verbose=verbose)

    def has_open_unstuck_order(self) -> bool:
        """Return True if an unstuck order is currently live on the exchange."""
        for orders in getattr(self, "open_orders", {}).values():
            for order in orders or []:
                custom_id = order.get("custom_id") if isinstance(order, dict) else None
                if not custom_id:
                    continue
                type_id = try_decode_type_id_from_custom_id(custom_id)
                if type_id is None:
                    continue
                try:
                    order_type = snake_of(type_id)
                except Exception:
                    continue
                if order_type in {"close_unstuck_long", "close_unstuck_short"}:
                    return True
        return False

    @staticmethod
    def _execution_loop_error_field(
        value: Any, pattern: re.Pattern[str], *, fallback: str = "-"
    ) -> str:
        """Return a bounded token for operator and monitor error projections."""
        if value is None:
            return fallback
        try:
            text = str(value).strip()
        except Exception:
            return fallback
        return text if pattern.fullmatch(text) else fallback

    def _execution_loop_error_fields(self, exc: BaseException) -> dict[str, str]:
        """Return bounded classifications for execution-loop incident projections."""
        return {
            "error_type": bounded_exception_type(exc),
            "status": bounded_exception_status(exc) or "-",
            "code": bounded_exception_code(exc) or "-",
            "endpoint": self._execution_loop_error_endpoint(exc),
            "stage": _bounded_runtime_stage(self),
            "origin": _bounded_traceback_origin(exc),
        }

    def _execution_loop_error_endpoint(self, exc: BaseException) -> str:
        """Extract a bounded endpoint classification without retaining the URL."""
        try:
            error = str(exc)
        except BaseException:
            return "unknown"
        match = re.search(r"https?://[^\s\"'<>]+", error)
        if not match:
            return "unknown"
        url = match.group(0).split("?", 1)[0].rstrip("/")
        endpoint = url.rsplit("/", 1)[-1].lower()
        return endpoint if endpoint in _EXECUTION_LOOP_ERROR_ENDPOINTS else "unknown"

    def _log_execution_loop_error_burst(self, fields: dict[str, str]) -> None:
        """Summarize repeated execution-loop failures without hiding individual errors."""
        now = utc_ms()
        window_ms = 15 * 60 * 1000
        state = getattr(self, "_execution_loop_error_burst", None)
        if (
            not isinstance(state, dict)
            or now - int(state.get("first_ms", now)) > window_ms
        ):
            state = {
                "first_ms": now,
                "last_log_ms": now,
                "count": 0,
                "endpoints": Counter(),
            }
            self._execution_loop_error_burst = state
        state["count"] = int(state.get("count", 0)) + 1
        endpoints = state.get("endpoints")
        if not isinstance(endpoints, Counter):
            endpoints = Counter()
            state["endpoints"] = endpoints
        endpoint = self._execution_loop_error_field(
            fields.get("endpoint"),
            re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,47}"),
            fallback="unknown",
        )
        endpoints[endpoint] += 1
        count = int(state["count"])
        last_log_ms = int(state.get("last_log_ms", 0) or 0)
        should_log = count in {3, 5, 10} or now - last_log_ms >= window_ms
        if not should_log:
            return
        state["last_log_ms"] = now
        top = ",".join(f"{name}:{n}" for name, n in endpoints.most_common(5))
        window_s = max(1, int((now - int(state["first_ms"])) / 1000))
        emit_error_burst = getattr(self, "_emit_execution_loop_error_burst_event", None)
        pipeline = getattr(self, "_live_event_pipeline", None)
        structured_console_available = bool(
            callable(emit_error_burst)
            and Passivbot._live_event_console_available(self)
            and getattr(pipeline, "console_sink", None) is not None
        )
        if callable(emit_error_burst):
            emit_error_burst(
                count=count,
                window_s=window_s,
                endpoints=endpoints,
                latest_fields=fields,
            )
        if structured_console_available:
            return
        logging.warning(
            "[health] execution loop error burst | count=%d window=%ds top=%s latest_type=%s status=%s code=%s action=restart_backoff_continues",
            count,
            window_s,
            top or "-",
            fields.get("error_type", "-"),
            fields.get("status", "-"),
            fields.get("code", "-"),
        )

    async def _handle_execution_loop_failure(
        self, exc: BaseException, *, allow_time_sync_recovery: bool
    ) -> bool:
        """Record a runtime loop failure and apply the existing restart budget policy."""
        if self._shutdown_requested():
            logging.debug(
                "[shutdown] execution loop stopped during in-flight refresh | error_type=%s",
                bounded_exception_type(exc),
            )
            return False
        if allow_time_sync_recovery and await self._maybe_recover_exchange_time_sync(
            exc, source="run_execution_loop"
        ):
            self._health_errors += 1
            self._monitor_record_error(
                "error.exchange",
                exc,
                tags=("error", "exchange", "time_sync"),
                payload={"source": "run_execution_loop"},
            )
            await self.restart_bot_on_too_many_errors()
            await asyncio.sleep(0.5)
            return True
        self._health_errors += 1
        fields = self._execution_loop_error_fields(exc)
        incident_sequence = (
            int(getattr(self, "_execution_loop_incident_sequence", 0) or 0) + 1
        )
        self._execution_loop_incident_sequence = incident_sequence
        incident_id = f"exec-{utc_ms()}-{incident_sequence}"
        incident_action = "record_error_restart_backoff"
        incident_cycle = "abandoned"
        self._monitor_record_event(
            "error.bot",
            ("error", "bot"),
            {
                "source": "run_execution_loop",
                "incident_id": incident_id,
                **fields,
                "action": incident_action,
                "cycle": incident_cycle,
            },
        )
        self._monitor_record_event(
            "error.bot.detail",
            ("error", "bot", "diagnostic"),
            {
                "source": "run_execution_loop",
                "incident_id": incident_id,
                **fields,
                "action": incident_action,
                "cycle": incident_cycle,
                "traceback": _bounded_traceback_detail(exc),
            },
        )
        logging.error(
            "[error] operation=run_execution_loop incident=%s error_type=%s status=%s code=%s endpoint=%s stage=%s origin=%s action=%s cycle=%s",
            incident_id,
            fields["error_type"],
            fields["status"],
            fields["code"],
            fields["endpoint"],
            fields["stage"],
            fields["origin"],
            incident_action,
            incident_cycle,
        )
        self._log_execution_loop_error_burst(fields)
        await self.restart_bot_on_too_many_errors()
        await asyncio.sleep(1.0)
        return True

    async def run_execution_loop(self):
        """Main execution loop coordinating order generation and exchange interaction."""
        current_task = asyncio.current_task()
        execution_loop_stopped = asyncio.Event()
        self._execution_loop_task = current_task
        self._execution_loop_task_is_inline = True
        self._execution_loop_stopped = execution_loop_stopped
        try:
            return await hsl_live.owner(self).run()
        finally:
            self._execution_loop_task = None
            execution_loop_stopped.set()

    def _shutdown_requested(self) -> bool:
        return bool(
            getattr(self, "stop_signal_received", False)
            or getattr(self, "_shutdown_in_progress", False)
        )

    def _candle_fetch_concurrency(self, *, context: str = "runtime") -> int:
        """Return a conservative candle-fetch concurrency for non-critical bulk work."""
        from config.control_sentinels import warmup_concurrency
        from config.access import require_live_value

        cfg_concurrency = warmup_concurrency(require_live_value(self.config, "warmup_concurrency"))
        if cfg_concurrency != "auto":
            return cfg_concurrency
        exchange_lower = str(getattr(self, "exchange", "") or "").lower()
        if str(context).lower() in {"background warmup", "background_warmup"}:
            return 1
        if exchange_lower == "hyperliquid":
            return 1
        if exchange_lower in {"gateio", "kucoin"} and str(context).lower() in {
            "history_replay"
        }:
            return 1
        if str(context).lower() == "history_replay":
            return 2
        return max(1, int(getattr(self, "max_n_concurrent_ohlcvs_1m_updates", 4) or 4))

    @staticmethod
    def _authoritative_fill_retry_delay_seconds(
        retry_count: int, *, block_reason: str
    ) -> float:
        retry_index = max(0, int(retry_count) - 1)
        if block_reason == "fill_history_coverage":
            base_seconds = FILL_COVERAGE_AUTHORITATIVE_RETRY_BASE_SECONDS
            max_seconds = FILL_COVERAGE_AUTHORITATIVE_RETRY_MAX_SECONDS
        else:
            base_seconds = PENDING_PNL_AUTHORITATIVE_RETRY_BASE_SECONDS
            max_seconds = PENDING_PNL_AUTHORITATIVE_RETRY_MAX_SECONDS
        delay = base_seconds * (2**retry_index)
        return float(min(max_seconds, delay))

    def _maybe_log_authoritative_fill_block(
        self, *, retry_delay_seconds: float
    ) -> None:
        pending_count = int(
            getattr(self, "_last_authoritative_pending_pnl_count", 0) or 0
        )
        degraded_count = int(
            getattr(self, "_last_authoritative_degraded_pnl_count", 0) or 0
        )
        now = utc_ms()
        last_log = int(getattr(self, "_authoritative_fill_block_log_ms", 0) or 0)
        if now - last_log < 60_000:
            return
        self._authoritative_fill_block_log_ms = now
        if (
            getattr(self, "_last_authoritative_block_reason", None)
            == "fill_history_coverage"
        ):
            logging.info(
                "[fills] authoritative refresh waiting for fill-history coverage | "
                "action=retry_without_restart retry_in=%.1fs",
                float(retry_delay_seconds),
            )
        else:
            logging.info(
                "[fills] authoritative refresh waiting for realized PnL enrichment | "
                "pending_pnl=%d degraded_pnl=%d action=retry_without_restart retry_in=%.1fs",
                pending_count,
                degraded_count,
                float(retry_delay_seconds),
            )

    def _install_asyncio_runtime_exception_handler(self) -> None:
        """Install a narrow asyncio callback exception classifier for noisy WS libraries."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if getattr(self, "_asyncio_exception_handler_loop", None) is loop:
            return
        self._asyncio_exception_handler_loop = loop
        # The loop outlives in-process restarts and keeps this handler until a
        # replacement bot installs its own. A strong reference would pin the
        # retired bot's whole heap while its replacement is constructed.
        bot_ref = weakref.ref(self)
        failure_log_state: dict = {}

        def _handler(active_loop, context):
            bot = bot_ref()
            try:
                if bot is not None:
                    # Async background faults are observations, not execution
                    # failures: counting them must not consume the restart budget.
                    bot._health_asyncio_errors = (
                        int(getattr(bot, "_health_asyncio_errors", 0)) + 1
                    )
                    if bot._handle_asyncio_runtime_exception(context):
                        return
                exc = context.get("exception") if isinstance(context, dict) else None
                if isinstance(exc, BaseException):
                    _log_process_failure(
                        "[async] unhandled background failure", exc, action="observe",
                        failure_state=failure_log_state,
                        context={"stage": "asyncio", "incident_id": "background"},
                    )
                else:
                    # Only code-owned classifications are printable. The context
                    # can contain request arguments or objects with unsafe reprs.
                    kind = {"Unclosed client session": "unclosed_client_session",
                            "Unclosed connector": "unclosed_connector"}.get(
                                context.get("message"), "unavailable")
                    logging.error("[async] background failure | kind=%s error_type=unavailable", kind)
            except Exception:
                # The asyncio default formatter retains raw callback arguments,
                # exception messages and client objects. Never route those to a sink.
                logging.error("[async] background failure diagnostic unavailable")

        loop.set_exception_handler(_handler)

    def _handle_asyncio_runtime_exception(self, context: dict) -> bool:
        """Return True when a known non-critical callback exception has been logged."""
        exc = context.get("exception") if isinstance(context, dict) else None
        message = str(context.get("message") or "") if isinstance(context, dict) else ""
        exc_text = f"{type(exc).__name__}: {exc}" if exc is not None else ""
        combined = f"{message} {exc_text}".lower()
        future_unretrieved = "future exception was never retrieved" in combined
        callback_like = (
            "exception in callback" in combined
            or future_unretrieved
            or "client.receive_loop" in combined
            or "websocket" in combined
            or " ws " in f" {combined} "
        )
        if not callback_like:
            return False
        kucoin_token_expired = "token is expired" in combined and "kucoin" in combined
        known_transport_error = kucoin_token_expired or any(
            needle in combined
            for needle in (
                "ping timeout",
                "requesttimeout",
                "request timeout",
                "timed out",
                "clientconnectionreseterror",
                "connection reset",
                "connection lost",
                "cannot write to closing transport",
                "transport is closing",
                "connectionclosed",
            )
        )
        if not known_transport_error:
            return False
        if (
            "kucoin" not in combined
            and "websocket" not in combined
            and "ws" not in combined
            and "client.receive_loop" not in combined
            and not future_unretrieved
        ):
            return False
        now_ms = utc_ms()
        last_ms = int(getattr(self, "_asyncio_ws_callback_last_log_ms", 0) or 0)
        if now_ms - last_ms >= 30_000:
            self._asyncio_ws_callback_last_log_ms = now_ms
            level = logging.DEBUG if self._shutdown_requested() else logging.WARNING
            reason = (
                "token expired"
                if kucoin_token_expired
                else (
                    "ping timeout" if "ping timeout" in combined else type(exc).__name__
                )
            )
            if not reason:
                reason = "transport error"
            logging.log(
                level,
                "[ws] %s: websocket callback %s; suppressing callback traceback "
                "and relying on watch_orders reconnect",
                self.exchange,
                reason,
            )
        return True

    def _raise_if_shutdown_requested(self, stage: str) -> None:
        if Passivbot._shutdown_requested(self):
            logging.debug("[shutdown] aborting %s", stage)
            raise asyncio.CancelledError(f"shutdown requested during {stage}")

    async def _sleep_unless_shutdown(self, seconds: float, *, stage: str) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, float(seconds))
        while (remaining := deadline - loop.time()) > 0.0:
            Passivbot._raise_if_shutdown_requested(self, stage)
            await asyncio.sleep(min(remaining, 0.25))
        Passivbot._raise_if_shutdown_requested(self, stage)

    def _should_log_ws_reconnect_warning(
        self, reconnect_no: int, *, now_ms: int | None = None
    ) -> bool:
        """Return whether a websocket reconnect should be operator-visible."""
        reconnect_no = int(reconnect_no or 0)
        if reconnect_no <= 3 or reconnect_no % 10 == 0:
            should_warn = True
        else:
            now = utc_ms() if now_ms is None else int(now_ms)
            last_warning_ms = int(
                getattr(self, "_ws_reconnect_warning_last_ms", 0) or 0
            )
            should_warn = (
                last_warning_ms <= 0 or now - last_warning_ms >= 15 * 60 * 1000
            )
        if should_warn:
            self._ws_reconnect_warning_last_ms = (
                utc_ms() if now_ms is None else int(now_ms)
            )
        return should_warn

    def _log_ws_reconnect(
        self,
        *,
        reconnect_no: int,
        retry_delay_s: float,
        reason: str,
        exc: BaseException | None = None,
        rate_limited: bool = False,
    ) -> None:
        """Throttle noisy websocket reconnects without hiding persistent instability."""
        exchange = str(getattr(self, "exchange", "") or "exchange")
        reconnect_no = int(reconnect_no or 0)
        retry_delay_s = max(0.0, float(retry_delay_s or 0.0))
        reason = str(reason or "connection_lost")
        if reason not in {"connection_lost", "rate_limited", "time_sync"}:
            reason = "other"
        error_type = None
        if exc is not None:
            candidate_error_type = type(exc).__name__
            error_type = (
                candidate_error_type
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", candidate_error_type)
                else "unknown"
            )
        warning_visible = Passivbot._should_log_ws_reconnect_warning(self, reconnect_no)
        level = logging.WARNING if warning_visible else logging.DEBUG
        if rate_limited:
            logging.log(
                level,
                "[ws] %s: rate limited (reconnect #%d), backing off %.1fs",
                exchange,
                reconnect_no,
                retry_delay_s,
            )
        else:
            exc_name = error_type if error_type is not None else reason
            logging.log(
                level,
                "[ws] %s: connection lost (reconnect #%d), retrying in %.1fs: %s",
                exchange,
                reconnect_no,
                retry_delay_s,
                exc_name,
            )
        traceback_emitted = False
        if exc is not None:
            logging.debug(
                "[ws] %s: reconnect reason=%s error_type=%s",
                exchange,
                reason,
                error_type,
            )
            now_ms = utc_ms()
            last_traceback_ms = int(
                getattr(self, "_ws_reconnect_traceback_last_ms", 0) or 0
            )
            if logging.getLogger().isEnabledFor(logging.DEBUG) and (
                reconnect_no <= 1 or now_ms - last_traceback_ms >= 15 * 60 * 1000
            ):
                stack_depth = 0
                current_tb = exc.__traceback__
                while current_tb is not None and stack_depth < 4:
                    stack_depth += 1
                    current_tb = current_tb.tb_next
                if stack_depth:
                    traceback_emitted = True
                    self._ws_reconnect_traceback_last_ms = now_ms
                    logging.debug(
                        "[ws] %s: reconnect stack_frames=%d",
                        exchange,
                        stack_depth,
                    )
        self._emit_websocket_reconnect_event(
            reconnect_no=reconnect_no,
            retry_delay_s=retry_delay_s,
            reason=reason,
            warning_visible=warning_visible,
            traceback_emitted=traceback_emitted,
            exc=exc,
            rate_limited=rate_limited,
        )

    def _handle_candle_ohlc_repair_event(self, payload: dict[str, Any]) -> None:
        """Emit bounded OHLC envelope repair telemetry into the centralized event stream."""
        live_event_emitters.emit_candle_ohlc_envelope_repaired_event(self, payload)

    def _handle_market_snapshot_bulk_fallback_event(self, payload: dict[str, Any]) -> None:
        """Emit bounded bulk-to-symbol ticker fallback telemetry through the centralized event stream."""
        market_data.record_bulk_ticker_fallback_event(self, payload)

    def _handle_candle_index_contention_event(self, payload: dict[str, Any]) -> None:
        """Emit bounded candle-index lock contention telemetry into the centralized event stream."""
        live_event_emitters.emit_candle_index_write_contended_event(self, payload)

    def _handle_candle_disk_load_event(self, payload: dict[str, Any]) -> None:
        """Emit summarized candle disk-load events without flooding monitor storage."""
        try:
            data = dict(payload or {})
            symbol = str(data.get("symbol") or "")
            timeframe = str(data.get("timeframe") or data.get("tf") or "1m")
            key = (symbol, timeframe)
            now = time.monotonic()
            try:
                interval_s = float(
                    getattr(self, "_cache_load_event_throttle_seconds", 60.0)
                )
            except Exception:
                interval_s = 60.0
            interval_s = max(0.0, interval_s)
            last_by_key = getattr(self, "_cache_load_event_last_emit", None)
            if not isinstance(last_by_key, dict):
                last_by_key = {}
                self._cache_load_event_last_emit = last_by_key
            suppressed_by_key = getattr(self, "_cache_load_event_suppressed", None)
            if not isinstance(suppressed_by_key, dict):
                suppressed_by_key = {}
                self._cache_load_event_suppressed = suppressed_by_key
            last_emit = last_by_key.get(key)
            if last_emit is not None and now - float(last_emit) < interval_s:
                suppressed_by_key[key] = int(suppressed_by_key.get(key, 0) or 0) + 1
                return
            suppressed_count = int(suppressed_by_key.pop(key, 0) or 0)
            if suppressed_count > 0:
                data["suppressed_count"] = suppressed_count
            last_by_key[key] = now
            self._emit_cache_load_completed_event(data)
        except Exception as exc:
            logging.debug(
                "[event] failed handling cache load event | "
                "error_type=%s action=return_from_cache_load_observer",
                bounded_exception_type(exc),
            )

    def _handle_candle_persist_event(
        self,
        symbol: str,
        timeframe: str,
        batch: np.ndarray,
    ) -> None:
        try:
            self._monitor_handle_candlestick_persist(symbol, timeframe, batch)
        except Exception as exc:
            logging.debug(
                "[monitor] failed handling candlestick persist | "
                "error_type=%s action=continue_to_cache_flush_observer",
                bounded_exception_type(exc),
            )
        try:
            self._handle_candle_cache_flush_event(symbol, timeframe, batch)
        except Exception as exc:
            logging.debug(
                "[event] failed handling cache flush event | "
                "error_type=%s action=return_from_persist_observer",
                bounded_exception_type(exc),
            )

    def _handle_candle_cache_flush_event(
        self,
        symbol: str,
        timeframe: str,
        batch: np.ndarray,
    ) -> None:
        """Emit summarized candle disk-flush events without flooding monitor storage."""
        try:
            if not isinstance(batch, np.ndarray) or batch.size == 0:
                return
            tf_norm = str(timeframe or "1m")
            sym = str(symbol or "")
            rows = int(batch.shape[0])
            start_ts = None
            end_ts = None
            try:
                start_ts = int(batch["ts"][0])
                end_ts = int(batch["ts"][-1])
            except Exception:
                start_ts = None
                end_ts = None
            key = (sym, tf_norm)
            now = time.monotonic()
            try:
                interval_s = float(
                    getattr(self, "_cache_flush_event_throttle_seconds", 60.0)
                )
            except Exception:
                interval_s = 60.0
            interval_s = max(0.0, interval_s)
            last_by_key = getattr(self, "_cache_flush_event_last_emit", None)
            if not isinstance(last_by_key, dict):
                last_by_key = {}
                self._cache_flush_event_last_emit = last_by_key
            suppressed_by_key = getattr(self, "_cache_flush_event_suppressed", None)
            if not isinstance(suppressed_by_key, dict):
                suppressed_by_key = {}
                self._cache_flush_event_suppressed = suppressed_by_key
            last_emit = last_by_key.get(key)
            if last_emit is not None and now - float(last_emit) < interval_s:
                state = suppressed_by_key.setdefault(key, {"count": 0, "rows": 0})
                try:
                    state["count"] = int(state.get("count", 0) or 0) + 1
                    state["rows"] = int(state.get("rows", 0) or 0) + rows
                except Exception:
                    suppressed_by_key[key] = {"count": 1, "rows": rows}
                return
            data: dict[str, Any] = {
                "symbol": sym,
                "timeframe": tf_norm,
                "persisted_rows": rows,
            }
            if start_ts is not None:
                data["persisted_start_ts"] = start_ts
            if end_ts is not None:
                data["persisted_end_ts"] = end_ts
            suppressed = suppressed_by_key.pop(key, None)
            if isinstance(suppressed, dict):
                suppressed_count = int(suppressed.get("count", 0) or 0)
                suppressed_rows = int(suppressed.get("rows", 0) or 0)
                if suppressed_count > 0:
                    data["suppressed_count"] = suppressed_count
                if suppressed_rows > 0:
                    data["suppressed_rows"] = suppressed_rows
            last_by_key[key] = now
            self._emit_cache_flush_completed_event(data)
        except Exception as exc:
            logging.debug(
                "[event] failed handling cache flush event | "
                "error_type=%s action=return_from_cache_flush_observer",
                bounded_exception_type(exc),
            )

    def _install_live_event_pipeline(self) -> Optional[LiveEventPipeline]:
        publisher = getattr(self, "monitor_publisher", None)
        console_sink = (
            ConsoleSummarySink(logging.getLogger("passivbot.live_event_console"))
            if bool(getattr(self, "live_event_console_enabled", False))
            else None
        )
        if publisher is None and console_sink is None:
            return None
        existing = getattr(self, "_live_event_pipeline", None)
        if existing is not None:
            return existing
        pipeline = LiveEventPipeline(
            context=LiveEventContext(
                exchange=getattr(self, "exchange", None),
                user=getattr(self, "user", None),
                bot_id=getattr(self, "bot_id", None),
            ),
            monitor_sinks=(
                [
                    MonitorEventSink(
                        publisher,
                        publisher_phase_timing=isinstance(publisher, MonitorPublisher),
                    )
                ]
                if publisher is not None
                else []
            ),
            console_sink=console_sink,
            debug_profiles=getattr(self, "live_event_debug_profiles", ()),
        )
        self._live_event_pipeline = pipeline
        return pipeline

    def _live_event_pipeline_records_candle_remote_fetch(self) -> bool:
        return (
            getattr(self, "_live_event_pipeline", None) is not None
            and getattr(self, "monitor_publisher", None) is not None
        )

    def _close_live_event_pipeline(self, *, timeout: float = 2.0) -> bool:
        pipeline = getattr(self, "_live_event_pipeline", None)
        if pipeline is None:
            return True
        try:
            closed = bool(pipeline.close(timeout=float(timeout)))
            if not closed:
                logging.warning("[monitor] live event pipeline close timed out")
            return closed
        except Exception as exc:
            logging.warning(
                "[monitor] live event pipeline close failed (%s)",
                bounded_exception_type(exc),
            )
            return False
        finally:
            self._live_event_pipeline = None

    def _shutdown_elapsed_seconds(self) -> float:
        started = getattr(self, "_shutdown_started_monotonic", None)
        if started is None:
            return 0.0
        try:
            return max(0.0, time.monotonic() - float(started))
        except Exception:
            return 0.0

    def _emit_shutdown_stage(
        self,
        stage: str,
        *,
        status: str = "succeeded",
        level: str = "info",
        message: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        elapsed_s = self._shutdown_elapsed_seconds()
        payload = dict(data or {})
        payload["stage"] = stage
        payload["elapsed_s"] = round(elapsed_s, 3)
        detail_parts = []
        for key in (
            "task_count",
            "timeout_s",
            "cancel_timeout_s",
            "threshold_s",
            "closed",
            "error_type",
            "action",
        ):
            if key in payload:
                detail_parts.append(f"{key}={payload[key]}")
        detail = f" {' '.join(detail_parts)}" if detail_parts else ""
        text = f"{message or stage.replace('_', ' ')}{detail} elapsed={elapsed_s:.2f}s"
        emitted = None
        try:
            emitted = self._emit_live_event(
                EventTypes.BOT_SHUTDOWN_STAGE,
                level=level,
                component="shutdown",
                tags=("bot", "lifecycle", "shutdown"),
                status=status,
                reason_code=stage,
                message=text,
                data=payload,
            )
        except Exception as exc:
            logging.debug(
                "[shutdown] failed emitting shutdown stage %s (%s)",
                stage,
                bounded_exception_type(exc),
            )
        pipeline = getattr(self, "_live_event_pipeline", None)
        was_delivered = getattr(pipeline, "was_delivered_to_console", None)
        if emitted is None or (callable(was_delivered) and not was_delivered(emitted)):
            log_level = logging.INFO
            if level == "warning":
                log_level = logging.WARNING
            elif level == "error":
                log_level = logging.ERROR
            elif level == "critical":
                log_level = logging.CRITICAL
            elif level == "debug":
                log_level = logging.DEBUG
            logging.log(log_level, "[shutdown] %s | status=%s", text, status)

    async def shutdown_gracefully(self):
        if getattr(self, "_shutdown_in_progress", False):
            return
        self._shutdown_in_progress = True
        self.stop_signal_received = True
        self._shutdown_started_monotonic = time.monotonic()
        stop_ts = utc_ms()
        self._emit_live_event(
            EventTypes.BOT_STOPPING,
            level="info",
            component="lifecycle",
            tags=("bot", "lifecycle", "stop"),
            status="started",
            reason_code="shutdown_gracefully",
            data={"reason": "shutdown_gracefully"},
        )
        self._monitor_emit_stop("shutdown_gracefully", ts=stop_ts)
        self._emit_shutdown_stage(
            "requested",
            status="started",
            message="shutdown requested; closing background tasks and sessions",
        )
        snapshots = getattr(self, "market_snapshot_provider", None)
        maintainer_tasks = (
            list(snapshots.pending_tasks()) if snapshots is not None else []
        )
        if snapshots is not None:
            snapshots.begin_shutdown()
        try:
            self.stop_data_maintainers(verbose=False)
            for task_map_name in ("maintainers", "WS_ohlcvs_1m_tasks"):
                task_map = getattr(self, task_map_name, None)
                if not task_map:
                    continue
                for task in task_map.values():
                    if task is not None:
                        maintainer_tasks.append(task)
        except Exception as e:
            error_type = bounded_exception_type(e)
            logging.error("[shutdown] error stopping maintainers (%s)", error_type)
            self._emit_shutdown_stage(
                "maintainers_stop_failed",
                status="failed",
                level="error",
                message="error stopping maintainer tasks",
                data={"error_type": error_type},
            )
        if maintainer_tasks:
            try:
                try:
                    maintainer_grace = float(
                        getattr(self, "_shutdown_maintainer_grace_seconds", 10.0)
                    )
                except Exception:
                    maintainer_grace = 5.0
                maintainer_grace = max(0.0, maintainer_grace)
                maintainer_gather = asyncio.gather(
                    *maintainer_tasks, return_exceptions=True
                )
                self._emit_shutdown_stage(
                    "maintainers_stopping",
                    status="started",
                    message="waiting for maintainer tasks to stop",
                    data={
                        "task_count": len(maintainer_tasks),
                        "timeout_s": maintainer_grace,
                    },
                )
                await asyncio.wait_for(
                    asyncio.shield(maintainer_gather),
                    timeout=maintainer_grace,
                )
                self._emit_shutdown_stage(
                    "maintainers_stopped",
                    message="maintainer tasks stopped",
                    data={"task_count": len(maintainer_tasks)},
                )
            except asyncio.TimeoutError:
                logging.warning(
                    "[shutdown] timed out after %.1fs waiting for maintainers; closing sessions",
                    maintainer_grace,
                )
                self._emit_shutdown_stage(
                    "maintainers_timeout",
                    status="degraded",
                    level="warning",
                    message="maintainer tasks still running; cancelling",
                    data={
                        "task_count": len(maintainer_tasks),
                        "timeout_s": maintainer_grace,
                    },
                )
                for task in maintainer_tasks:
                    if task is not None and not task.done():
                        task.cancel()
                try:
                    # wait_for() waits for cancellation acknowledgement and can
                    # overrun forever when connector cleanup suppresses cancellation.
                    done, _ = await asyncio.wait({maintainer_gather}, timeout=1.0)
                    if not done:
                        raise asyncio.TimeoutError()
                    maintainer_gather.result()
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    self._emit_shutdown_stage(
                        "maintainers_cancel_timeout",
                        status="degraded",
                        level="warning",
                        message="maintainer tasks did not finish after cancellation",
                        data={
                            "task_count": len(maintainer_tasks),
                            "cancel_timeout_s": 1.0,
                        },
                    )
                    pass
            except Exception as e:
                error_type = bounded_exception_type(e)
                logging.error(
                    "[shutdown] error awaiting maintainer cancellation (%s)",
                    error_type,
                )
                self._emit_shutdown_stage(
                    "maintainers_await_failed",
                    status="failed",
                    level="error",
                    message="error awaiting maintainer tasks",
                    data={
                        "task_count": len(maintainer_tasks),
                        "error_type": error_type,
                    },
                )
        if snapshots is not None:
            try:
                snapshots.raise_pending_failure()
            except Exception as exc:
                logging.error(
                    "[shutdown] quote cleanup failed | error_type=%s action=continue_cleanup",
                    bounded_exception_type(exc),
                )
        execution_loop_stopped = getattr(self, "_execution_loop_stopped", None)
        execution_loop_task = getattr(self, "_execution_loop_task", None)
        if execution_loop_task is not None and not execution_loop_task.done():
            try:
                grace_seconds = float(
                    getattr(self, "_shutdown_execution_grace_seconds", 5.0)
                )
            except Exception:
                grace_seconds = 5.0
            grace_seconds = max(0.0, grace_seconds)
            try:
                self._emit_shutdown_stage(
                    "execution_loop_waiting",
                    status="started",
                    message="waiting for execution loop to stop",
                    data={"timeout_s": grace_seconds},
                )
                if execution_loop_stopped is not None:
                    await asyncio.wait_for(
                        execution_loop_stopped.wait(), timeout=grace_seconds
                    )
                else:
                    await asyncio.wait_for(
                        asyncio.shield(execution_loop_task), timeout=grace_seconds
                    )
                self._emit_shutdown_stage(
                    "execution_loop_stopped",
                    message="execution loop stopped",
                )
            except asyncio.TimeoutError:
                logging.debug(
                    "[shutdown] execution loop still active after %.1fs",
                    grace_seconds,
                )
                inline_execution_loop = bool(
                    getattr(self, "_execution_loop_task_is_inline", False)
                )
                self._emit_shutdown_stage(
                    "execution_loop_timeout",
                    status="degraded",
                    level="warning",
                    message=(
                        "execution loop still active; continuing without cancellation"
                        if inline_execution_loop
                        else "execution loop still active; cancelling background task"
                    ),
                    data={"timeout_s": grace_seconds, "inline": inline_execution_loop},
                )
                if not inline_execution_loop:
                    logging.debug(
                        "[shutdown] cancelling background execution loop task"
                    )
                    execution_loop_task.cancel()
                    try:
                        try:
                            cancel_grace = float(
                                getattr(
                                    self,
                                    "_shutdown_execution_cancel_grace_seconds",
                                    1.0,
                                )
                            )
                        except Exception:
                            cancel_grace = 1.0
                        cancel_grace = max(0.0, cancel_grace)
                        await asyncio.wait_for(
                            execution_loop_task, timeout=cancel_grace
                        )
                    except asyncio.CancelledError:
                        pass
                    except asyncio.TimeoutError:
                        logging.debug(
                            "[shutdown] timed out waiting for cancelled execution loop before closing sessions"
                        )
                        self._emit_shutdown_stage(
                            "execution_loop_cancel_timeout",
                            status="degraded",
                            level="warning",
                            message="execution loop did not finish after cancellation",
                            data={"cancel_timeout_s": cancel_grace},
                        )
            except asyncio.CancelledError:
                logging.debug("[shutdown] execution loop cancelled during shutdown")
                self._emit_shutdown_stage(
                    "execution_loop_cancelled",
                    status="degraded",
                    level="warning",
                    message="execution loop cancelled during shutdown",
                )
            except Exception as e:
                error_type = bounded_exception_type(e)
                logging.debug(
                    "[shutdown] error waiting for execution loop (%s)", error_type
                )
                self._emit_shutdown_stage(
                    "execution_loop_wait_failed",
                    status="failed",
                    level="error",
                    message="error waiting for execution loop",
                    data={"error_type": error_type},
                )
            finally:
                try:
                    execution_loop_stopped.set()
                except Exception:
                    pass
        await asyncio.sleep(0)
        try:
            if getattr(self, "ccp", None) is not None:
                await self.ccp.close()
                self.ccp = None
                self._emit_shutdown_stage(
                    "private_session_closed",
                    message="private ccxt session closed",
                )
        except Exception as e:
            error_type = bounded_exception_type(e)
            logging.error(
                "[shutdown] error closing private ccxt session (%s)", error_type
            )
            self._emit_shutdown_stage(
                "private_session_close_failed",
                status="failed",
                level="error",
                message="error closing private ccxt session",
                data={"error_type": error_type},
            )
        try:
            if getattr(self, "cca", None) is not None:
                await self.cca.close()
                self.cca = None
                self._emit_shutdown_stage(
                    "public_session_closed",
                    message="public ccxt session closed",
                )
        except Exception as e:
            error_type = bounded_exception_type(e)
            logging.error(
                "[shutdown] error closing public ccxt session (%s)", error_type
            )
            self._emit_shutdown_stage(
                "public_session_close_failed",
                status="failed",
                level="error",
                message="error closing public ccxt session",
                data={"error_type": error_type},
            )
        await self._monitor_flush_snapshot(force=True, ts=utc_ms())
        self._emit_shutdown_stage(
            "monitor_snapshot_flushed",
            message="monitor snapshot flushed",
        )
        try:
            degraded_after = float(
                getattr(self, "_shutdown_degraded_after_seconds", 15.0)
            )
        except Exception:
            degraded_after = 15.0
        if degraded_after >= 0.0 and self._shutdown_elapsed_seconds() >= degraded_after:
            self._emit_shutdown_stage(
                "shutdown_slow",
                status="degraded",
                level="warning",
                message="shutdown exceeded degraded threshold",
                data={"threshold_s": degraded_after},
            )
        if not getattr(self, "_live_event_bot_stopped_emitted", False):
            self._emit_live_event(
                EventTypes.BOT_STOPPED,
                level="info",
                component="lifecycle",
                tags=("bot", "lifecycle", "stop"),
                status="succeeded",
                reason_code="shutdown_gracefully",
                data={"reason": "shutdown_gracefully"},
            )
            self._live_event_bot_stopped_emitted = True
        self._emit_shutdown_stage(
            "event_pipeline_closing",
            status="started",
            message="closing live event pipeline",
            data={"timeout_s": 2.0},
        )
        pipeline_closed = self._close_live_event_pipeline(timeout=2.0)
        if not pipeline_closed:
            logging.warning(
                "[shutdown] live event pipeline did not close cleanly | elapsed=%.2fs",
                self._shutdown_elapsed_seconds(),
            )
        publisher = getattr(self, "monitor_publisher", None)
        if publisher is not None:
            publisher.close()
            logging.info(
                "[shutdown] monitor publisher closed | elapsed=%.2fs",
                self._shutdown_elapsed_seconds(),
            )
        logging.info(
            "[shutdown] shutdown complete | elapsed=%.2fs",
            self._shutdown_elapsed_seconds(),
        )

    async def update_pos_oos_pnls_ohlcvs(self) -> bool:
        """Refresh positions, open orders, realised PnL, and 1m candles."""
        if self.stop_signal_received:
            return False
        if not await self.refresh_authoritative_state():
            return False
        if self.stop_signal_received:
            return False
        await self.prepare_planning_universe()
        if self.stop_signal_received:
            return False
        return await self.refresh_market_state_if_needed()

    async def refresh_market_state_if_needed(
        self, *, trailing_acquisition_only: bool = False
    ) -> bool:
        """Refresh market data needed before planning/execution."""
        if self.stop_signal_received:
            return False
        if not await self.update_ohlcvs_1m_for_actives():
            return False
        if trailing_acquisition_only:
            await self._preload_trailing_candles()
        else:
            await self.update_trailing_data()
        return True

    def _market_snapshot_ticker_strategy(self) -> str:
        """Choose the cheapest safe ticker endpoint shape for market snapshots."""
        return market_data.market_snapshot_ticker_strategy(self)

    async def refresh_authoritative_state(self) -> bool:
        """Refresh authoritative account state before planning/execution."""
        return await state_refresh.refresh_authoritative_state(self)

    async def refresh_protective_authoritative_state(
        self, *, require_balance: bool = True
    ) -> bool:
        """Refresh only account surfaces needed for protective order execution."""
        return await state_refresh.refresh_protective_authoritative_state(
            self, require_balance=require_balance
        )

    async def _refresh_authoritative_state_staged(self) -> bool:
        """Refresh live account state through the staged authoritative cohort."""
        return await state_refresh.refresh_authoritative_state_staged(self)

    async def _capture_balance_staged_snapshot(self) -> tuple[object, dict, object]:
        """Fetch raw balance, bounded diagnostics, and its normalized value."""
        return await state_refresh.capture_balance_staged_snapshot(self)

    async def _capture_positions_staged_snapshot(self) -> tuple[object, list[dict]]:
        """Fetch a single positions payload and its normalized value for staged refresh."""
        return await state_refresh.capture_positions_staged_snapshot(self)

    def _authoritative_staged_refresh_plan(self) -> set[str]:
        """Return the minimal staged authoritative surfaces needed this cycle."""
        return state_refresh.authoritative_staged_refresh_plan(self)

    def _staged_fills_refresh_due(self) -> bool:
        """Return whether routine staged refresh must fetch fill events this cycle."""
        completed = getattr(self, "_trailing_fill_fetch_generation", 0)
        if any(state.timestamp is None and state.minimum_generation > completed
               for state in getattr(self, "_trailing_anchors", {}).values()):
            return True
        return state_refresh.staged_fills_refresh_due(self)

    def _staged_fills_can_prefetch_routine(self) -> bool:
        """Return whether routine fills may refresh outside the blocking staged cohort."""
        return state_refresh.staged_fills_can_prefetch_routine(self)

    def _schedule_routine_fill_refresh_prefetch(self, *, reason: str) -> bool:
        """Schedule one routine fills refresh if none is already running."""
        return state_refresh.schedule_routine_fill_refresh_prefetch(self, reason=reason)

    async def _routine_fill_refresh_prefetch_task(self, *, reason: str) -> None:
        """Refresh routine fills outside the critical account-state refresh path."""
        return await state_refresh.routine_fill_refresh_prefetch_task(
            self, reason=reason
        )

    async def capture_authoritative_state_staged_snapshot(
        self, plan: set[str], timings_ms: dict[str, int]
    ) -> dict | None:
        """Hook: exchange-specific staged cohort fetch.

        Return `None` to use the default per-surface staged fetch behavior.
        """
        del plan, timings_ms
        return None

    async def _timed_authoritative_fetch(
        self, surface: str, coro, timings_ms: dict[str, int]
    ):
        """Measure one staged authoritative fetch while preserving exceptions."""
        return await state_refresh.timed_authoritative_fetch(
            self, surface, coro, timings_ms
        )

    def _log_staged_refresh_timings(
        self, plan: set[str], timings_ms: dict[str, int], wall_ms: int
    ) -> None:
        """Emit a compact timing line for slow staged refresh cohorts."""
        return state_refresh.log_staged_refresh_timings(self, plan, timings_ms, wall_ms)

    def _record_staged_refresh_timing_summary(
        self,
        plan: set[str],
        timings_ms: dict[str, int],
        wall_ms: int,
        sum_ms: int,
        max_surface_ms: int,
        residual_ms: int,
    ) -> None:
        """Aggregate routine staged refresh timings into periodic operator summaries."""
        return state_refresh.record_staged_refresh_timing_summary(
            self,
            plan,
            timings_ms,
            wall_ms,
            sum_ms,
            max_surface_ms,
            residual_ms,
        )

    async def _log_staged_refresh_progress_until(
        self,
        plan: set[str],
        timings_ms: dict[str, int],
        tasks: dict[str, asyncio.Task],
        wall_started_ms: int,
    ) -> None:
        """Log visible progress when a required staged refresh surface is still pending."""
        return await state_refresh.log_staged_refresh_progress_until(
            self, plan, timings_ms, tasks, wall_started_ms
        )

    async def _fetch_authoritative_state_staged_snapshot(self, plan: set[str]) -> dict:
        """Fetch staged authoritative components concurrently without mutating live state."""
        return await state_refresh.fetch_authoritative_state_staged_snapshot(self, plan)

    def _staged_defer_balance_publication(self) -> bool:
        """Hook: allow exchanges to publish balance only after all staged surfaces are applied."""
        return False

    def _reconcile_balance_after_staged_refresh(self) -> bool:
        """Hook: finalize staged balance after open orders are also authoritative."""
        return self._reconcile_balance_after_open_orders_refresh()

    def _staged_balance_update_source(self) -> str:
        """Hook: describe the staged balance source in operator logs."""
        return "REST"

    def add_to_recent_order_cancellations(self, order):
        """Record a recently cancelled order to throttle repeated cancellations."""
        return reconciler.add_to_recent_order_cancellations(self, order)

    def order_was_recently_cancelled(self, order, max_age_ms=15_000) -> float:
        """Return remaining throttle delay if the order was cancelled within `max_age_ms`."""
        return reconciler.order_was_recently_cancelled(
            self, order, max_age_ms=max_age_ms
        )

    def order_matches_bot_cancellation(self, order, max_age_ms=180_000) -> bool:
        """Return True when an exact recent bot cancellation strongly explains the disappearance."""
        return reconciler.order_matches_bot_cancellation(
            self, order, max_age_ms=max_age_ms
        )

    def add_to_recent_order_executions(self, order):
        """Track newly created orders to limit duplicate submissions."""
        return reconciler.add_to_recent_order_executions(self, order)

    def order_matches_recent_execution(self, order, max_age_ms=180_000) -> bool:
        """Return True when an exact recent bot creation strongly explains a new open order."""
        return reconciler.order_matches_recent_execution(
            self, order, max_age_ms=max_age_ms
        )

    def _local_writes_lack_fill_proof(self) -> bool:
        """Return True when this open-order snapshot leaves a local write unproven."""
        return reconciler.local_writes_lack_fill_proof(self)

    def _limit_orders_are_post_only(self) -> bool:
        """Return whether the connector submits limit creates as post-only.

        Connectors that ignore ``live.execution.time_in_force`` must override this.
        """
        return self.live_value("time_in_force") == "post_only"

    def _create_order_is_post_only(self, order) -> bool:
        """Return whether the connector submits this create as a post-only limit."""
        return (
            Passivbot._order_execution_type(order) == "limit"
            and self._limit_orders_are_post_only()
        )

    def _local_order_open_orders_confirmed(self, max_age_ms=15_000) -> bool:
        """Return True when recent local creates/cancels are reflected in the current open-orders view."""
        return reconciler.local_order_open_orders_confirmed(self, max_age_ms=max_age_ms)

    def order_was_recently_updated(self, order, max_age_ms=15_000) -> float:
        """Return throttle delay if the order was placed within `max_age_ms`."""
        return reconciler.order_was_recently_updated(self, order, max_age_ms=max_age_ms)

    def _extract_order_custom_id(self, order: dict) -> str:
        """Return the first normalized client/custom order id from unified or raw fields."""
        return reconciler.extract_order_custom_id(order)

    def _extract_order_exchange_id(self, order: dict) -> str:
        """Return the exchange-assigned order id from unified or raw fields."""
        return reconciler.extract_order_exchange_id(order)

    def _canonical_passivbot_custom_id(self, custom_id: str) -> str:
        """Normalize broker/exchange wrappers around Passivbot custom ids."""
        return reconciler.canonical_passivbot_custom_id(custom_id)

    def _extract_order_reduce_only(self, order: dict) -> Optional[bool]:
        return reconciler.extract_order_reduce_only(order)

    def _extract_order_float(
        self, order: dict, candidates: tuple[str, ...]
    ) -> Optional[float]:
        return reconciler.extract_order_float(order, candidates)

    def _order_identity_fingerprint(self, order: dict, pb_type: str) -> Optional[dict]:
        return reconciler.order_identity_fingerprint(order, pb_type)

    def _build_emitted_order_record(
        self, order: dict, emitted_ts: int, *, status: str = "acknowledged"
    ) -> Optional[dict]:
        return reconciler.build_emitted_order_record(
            self, order, emitted_ts, status=status
        )

    def _emitted_order_records(self) -> list[dict]:
        """Return recent emitted order records, upgrading legacy custom-id maps if needed."""
        return reconciler.emitted_order_records(self)

    def _prune_emitted_order_custom_ids(self, now_ts: int) -> None:
        """Drop emitted order records outside the foreign-writer lookback window."""
        return reconciler.prune_emitted_order_custom_ids(self, now_ts)

    def _prune_foreign_passivbot_seen(self, now_ts: int) -> None:
        """Drop old foreign Passivbot detections outside the rolling stop window."""
        return reconciler.prune_foreign_passivbot_seen(self, now_ts)

    def _record_emitted_order_custom_id(
        self,
        order: dict,
        emitted_ts: Optional[int] = None,
        *,
        status: str = "acknowledged",
    ) -> None:
        """Remember an acknowledged or ambiguous create so later refreshes can adopt it."""
        return reconciler.record_emitted_order_custom_id(
            self, order, emitted_ts=emitted_ts, status=status
        )

    def _foreign_passivbot_detection_key(
        self, order: dict, custom_id: str, pb_type: str
    ) -> str:
        return reconciler.foreign_passivbot_detection_key(
            self, order, custom_id, pb_type
        )

    def _order_matches_recent_emitted_record(
        self,
        order: dict,
        custom_id: str,
        pb_type: str,
        order_ts: int,
        consumed_record_indices: set[int],
    ) -> bool:
        return reconciler.order_matches_recent_emitted_record(
            self, order, custom_id, pb_type, order_ts, consumed_record_indices
        )

    async def _stop_for_foreign_passivbot_orders(
        self, detections: list[tuple[dict, str, str, int]], unique_count: int
    ) -> None:
        """Stop the bot after repeated evidence of a competing Passivbot writer."""
        return await reconciler.stop_for_foreign_passivbot_orders(
            self, detections, unique_count
        )

    async def _detect_foreign_passivbot_orders(self, open_orders: list[dict]) -> None:
        """Detect newer Passivbot-managed open orders not emitted by this running bot instance."""
        return await reconciler.detect_foreign_passivbot_orders(self, open_orders)

    async def execute_to_exchange(self, *, prepare_cycle: bool = True):
        """Run one execution cycle including config sync and order placement/cancellation."""
        return await executor.execute_to_exchange(self, prepare_cycle=prepare_cycle)

    async def execute_order_plan_to_exchange(
        self,
        to_cancel: list[dict],
        to_create: list[dict],
        *,
        configure_creations: bool = True,
    ):
        """Execute a precomputed cancel/create plan against the exchange."""
        return await executor.execute_order_plan(
            self,
            to_cancel,
            to_create,
            configure_creations=configure_creations,
        )

    async def _filter_fresh_market_snapshot_creations(
        self,
        orders: list[dict],
        *,
        planning_snapshot=None,
    ) -> list[dict]:
        """Block staged order creations unless live market snapshots are still fresh."""
        return await market_data.filter_fresh_market_snapshot_creations(
            self,
            orders,
            **(
                {"planning_snapshot": planning_snapshot}
                if planning_snapshot is not None
                else {}
            ),
        )

    async def execute_orders_parent(self, orders: [dict]) -> [dict]:
        """Submit a batch of orders after throttling and bookkeeping."""
        return await executor.execute_orders_parent(self, orders)

    async def execute_cancellations_parent(self, orders: [dict]) -> [dict]:
        """Submit a batch of cancellations, prioritising reduce-only orders."""
        return await executor.execute_cancellations_parent(self, orders)

    def log_order_action(
        self,
        order,
        action,
        source="passivbot",
        *,
        level=logging.DEBUG,
        context: str | None = None,
        delta: dict | None = None,
    ):
        """Log a structured message describing an order action."""
        pb_order_type = self._resolve_pb_order_type(order)

        def _fmt(val):
            try:
                return f"{float(val):g}"
            except (TypeError, ValueError):
                return str(val)

        side = order.get("side", "?")
        qty = _fmt(order.get("qty", "?"))
        position_side = order.get("position_side", "?")
        price = _fmt(order.get("price", "?"))
        symbol = order.get("symbol", "?")
        coin = symbol_to_coin(symbol, verbose=False) or symbol
        execution_type = self._order_execution_type(order)
        details = f"{side} {qty} {position_side}@{price}"
        extra_parts = []
        if context:
            extra_parts.append(f"context={context}")
        elif order.get("_context"):
            extra_parts.append(f"context={order.get('_context')}")
        if delta:
            parts = []
            po, pn = delta.get("price_old"), delta.get("price_new")
            qo, qn = delta.get("qty_old"), delta.get("qty_new")
            if po is not None and pn is not None:
                parts.append(f"price {po} -> {pn} ({delta.get('price_difference_percent','?')}%)")
            if qo is not None and qn is not None:
                parts.append(f"qty {qo} -> {qn} ({delta.get('qty_difference_percent','?')}%)")
            if parts:
                extra_parts.append("delta=" + "; ".join(parts))
        msg = (
            f"[order] {action: >{self.action_str_max_len}} {coin} | {details} | "
            f"pb_type={pb_order_type} | exec={execution_type} | src={source}"
        )
        if extra_parts:
            msg += " | " + " ".join(extra_parts)
        logging.log(level, msg)

    def _log_open_orders_snapshot_delta(
        self, *, direction: str, order_count: int
    ) -> None:
        """Emit one bulk snapshot event, retaining legacy console fallback."""
        pipeline = getattr(self, "_live_event_pipeline", None)
        emit_delta = getattr(self, "_emit_open_orders_snapshot_delta_event", None)
        structured_console_available = bool(
            callable(emit_delta)
            and Passivbot._live_event_console_available(self)
            and callable(getattr(pipeline, "emit", None))
            and getattr(pipeline, "console_sink", None) is not None
        )
        emitted = None
        if callable(emit_delta):
            try:
                emitted = emit_delta(direction=direction, order_count=order_count)
            except Exception as exc:
                logging.debug(
                    "[event] failed to emit open-orders snapshot delta: %s",
                    bounded_exception_type(exc),
                )
        if emitted is None:
            structured_console_available = False
        if not structured_console_available:
            logging.info("[order] %s %d orders", direction, order_count)

    def _live_market_orders_allowed(self) -> bool:
        value = require_config_value(self.config, 'bot.portfolio.execution.market_orders_allowed')
        if isinstance(value, str):
            return value.strip().lower() in {"true", "t", "1", "yes", "y", "on"}
        return bool(value)

    @staticmethod
    def _order_execution_type(order) -> str:
        if not isinstance(order, dict):
            return "unknown"
        return str(order.get("type") or order.get("execution_type") or "limit").lower()

    @staticmethod
    def _is_market_execution_order(order) -> bool:
        return Passivbot._order_execution_type(order) == "market"

    def _log_market_execution_notice(
        self, order, *, context: str | None = None
    ) -> None:
        """Flag market order attempts after connector admission."""

        def _fmt(val):
            try:
                return f"{float(val):g}"
            except (TypeError, ValueError):
                return str(val)

        symbol = order.get("symbol", "?") if isinstance(order, dict) else "?"
        coin = symbol_to_coin(symbol, verbose=False) or symbol
        msg = (
            "[order] MARKET create candidate | "
            f"symbol={coin} side={order.get('side', '?')} "
            f"pside={order.get('position_side', '?')} qty={_fmt(order.get('qty', '?'))} "
            f"ref_price={_fmt(order.get('price', '?'))} "
            f"pb_type={self._resolve_pb_order_type(order)}"
        )
        if context:
            msg += f" context={context}"
        logging.info(msg)

    def _log_order_action_summary(
        self, grouped_orders: dict[str, list[dict]], action: str
    ) -> None:
        """Emit condensed INFO summaries for batched order actions, skipping repeats."""
        max_entries = 4
        for symbol, orders in grouped_orders.items():
            if not orders:
                continue
            descriptors = []
            for order in orders:
                pb_order_type = self._resolve_pb_order_type(order)
                qty = order.get("qty")
                price = order.get("price")
                qty_str = (
                    f"{float(qty):g}" if isinstance(qty, (int, float)) else str(qty)
                )
                price_str = (
                    f"{float(price):g}"
                    if isinstance(price, (int, float))
                    else str(price)
                )
                desc = (
                    f"{order.get('side','?')} {order.get('position_side','?')} "
                    f"{qty_str}@{price_str} {pb_order_type}"
                )
                extras = []
                context = order.get("_context")
                reason = order.get("_reason")
                if context:
                    extras.append(context)
                if reason and reason != context:
                    extras.append(f"reason={reason}")
                execution_type = self._order_execution_type(order)
                if execution_type == "market":
                    extras.append("exec=market")
                delta = order.get("_delta") or {}
                price_diff = delta.get("price_difference_percent")
                qty_diff = delta.get("qty_difference_percent")
                delta_parts = []
                if isinstance(price_diff, (int, float)) and price_diff:
                    delta_parts.append(f"Δp={price_diff:.3g}%")
                if isinstance(qty_diff, (int, float)) and qty_diff:
                    delta_parts.append(f"Δq={qty_diff:.3g}%")
                extras.extend(delta_parts)
                if extras:
                    desc += f" [{' '.join(extras)}]"
                descriptors.append(desc)
            if not descriptors:
                continue
            display = "; ".join(descriptors[:max_entries])
            if len(descriptors) > max_entries:
                display += f"; ... +{len(descriptors) - max_entries} more"
            key = (symbol, action)
            if self._last_action_summary.get(key) == display:
                continue
            self._last_action_summary[key] = display
            reason_counts = Counter(
                order.get("_reason") for order in orders if order.get("_reason")
            )
            reason_str = ""
            if reason_counts:
                reason_str = " | reasons=" + ", ".join(
                    f"{reason}:{count}"
                    for reason, count in sorted(reason_counts.items())
                )
            coin = symbol_to_coin(symbol, verbose=False) or symbol
            logging.info("[order] %6s %s | %s%s", action, coin, display, reason_str)

    def _resolve_pb_order_type(self, order) -> str:
        """Best-effort decoding of Passivbot order type for logging."""
        if not isinstance(order, dict):
            return "unknown"
        pb_type = order.get("pb_order_type")
        if pb_type:
            return str(pb_type)
        symbol = order.get("symbol")
        if symbol and symbol in self.open_orders:
            for existing in self.open_orders[symbol]:
                if order_has_match(
                    order, [existing], tolerance_price=0.0, tolerance_qty=0.0
                ):
                    existing_type = existing.get("pb_order_type")
                    if existing_type:
                        return str(existing_type)
                    candidate = self._decode_pb_type_from_ids(existing)
                    if candidate:
                        return candidate
        candidate_ids = [
            order.get("custom_id"),
            order.get("customId"),
            order.get("client_order_id"),
            order.get("clientOrderId"),
            order.get("client_oid"),
            order.get("clientOid"),
            order.get("order_link_id"),
            order.get("orderLinkId"),
        ]
        candidate = self._decode_pb_type_from_ids(order, candidate_ids)
        if candidate:
            return candidate
        return "unknown"

    def _build_orchestrator_runtime_hints(self, symbol_to_idx: dict[str, int]) -> dict:
        expand_grid_long: set[int] = set()
        expand_grid_short: set[int] = set()
        expand_close_long: set[int] = set()
        expand_close_short: set[int] = set()
        incumbent_long: set[int] = set()
        incumbent_short: set[int] = set()

        def pos_size(symbol: str, pside: str) -> float:
            pos = (getattr(self, "positions", {}) or {}).get(symbol, {}).get(pside, {})
            return float(pos.get("size", 0.0) or 0.0)

        for symbol, idx in symbol_to_idx.items():
            if pos_size(symbol, "long") != 0.0:
                expand_grid_long.add(idx)
                expand_close_long.add(idx)
            if pos_size(symbol, "short") != 0.0:
                expand_grid_short.add(idx)
                expand_close_short.add(idx)

        for symbol, orders in (getattr(self, "open_orders", {}) or {}).items():
            idx = symbol_to_idx.get(symbol)
            if idx is None:
                continue
            for order in orders or []:
                pside = str(
                    order.get("position_side") or order.get("positionSide") or ""
                ).lower()
                if pside not in {"long", "short"}:
                    continue
                if Passivbot._extract_order_reduce_only(self, order):
                    continue
                pb_type = Passivbot._resolve_pb_order_type(self, order).lower()
                if "entry" not in pb_type:
                    continue
                if pos_size(symbol, pside) != 0.0:
                    continue
                if pside == "long":
                    incumbent_long.add(idx)
                else:
                    incumbent_short.add(idx)

        return {
            "peek_hints": {
                "expand_grid_long": sorted(expand_grid_long),
                "expand_grid_short": sorted(expand_grid_short),
                "expand_close_long": sorted(expand_close_long),
                "expand_close_short": sorted(expand_close_short),
            },
            "forager_hysteresis": {
                "incumbent_long": sorted(incumbent_long),
                "incumbent_short": sorted(incumbent_short),
            },
        }

    def _decode_pb_type_from_ids(
        self, order: dict, candidate_ids: Optional[list] = None
    ) -> Optional[str]:
        ids = candidate_ids
        if ids is None:
            ids = [
                order.get("custom_id"),
                order.get("customId"),
                order.get("client_order_id"),
                order.get("clientOrderId"),
                order.get("client_oid"),
                order.get("clientOid"),
                order.get("order_link_id"),
                order.get("orderLinkId"),
            ]
        for cid in ids:
            if not cid:
                continue
            snake = custom_id_to_snake(str(cid))
            if snake and snake != "unknown":
                return snake
        return None

    def did_create_order(self, executed) -> bool:
        """Return True if the exchange acknowledged order creation."""
        if not isinstance(executed, dict):
            return False
        order_id = executed.get("id")
        if order_id is None or not str(order_id).strip():
            return False
        status = str(executed.get("status") or "").strip().lower()
        info = executed.get("info")
        if not status and isinstance(info, dict):
            status = (
                str(
                    info.get("status")
                    or info.get("state")
                    or info.get("ordStatus")
                    or info.get("orderStatus")
                    or ""
                )
                .strip()
                .lower()
            )
        if status in {"rejected", "canceled", "cancelled", "expired", "failed"}:
            return False
        return True
        # further tests defined in child class

    def did_cancel_order(self, executed, order=None) -> bool:
        """Return True when the exchange response confirms cancellation."""
        if isinstance(executed, list) and len(executed) == 1:
            return self.did_cancel_order(executed[0], order)
        try:
            return "id" in executed and executed["id"] is not None
        except:
            return False
        # further tests defined in child class

    def is_forager_mode(self, pside=None):
        """Return True when the configuration allows forager grid deployment for the side."""
        if pside is None:
            return self.is_forager_mode("long") or self.is_forager_mode("short")
        if self.bot_value(pside, "total_wallet_exposure_limit_ratio") <= 0.0:
            return False
        if self.live_value(f"forced_mode_{pside}"):
            return False
        n_positions = self.get_max_n_positions(pside)
        if n_positions == 0:
            return False
        if n_positions >= len(self.approved_coins_minus_ignored_coins[pside]):
            return False
        return True

    def pad_sym(self, symbol):
        """Return the symbol left-aligned to the configured log width."""
        return f"{symbol: <{self.sym_padding}}"

    def _apply_endpoint_override(self, client) -> None:
        """Apply configured REST endpoint overrides to a ccxt client."""
        if client is None:
            return
        apply_rest_overrides_to_ccxt(client, self.endpoint_override)

    def _candle_staleness_ms(self, symbol: str, *, now_ms: Optional[int] = None) -> int:
        """Return completed-1m candle lag versus the latest finalized minute."""
        now = (
            Passivbot._completed_candle_health_now_ms(self)
            if now_ms is None
            else int(now_ms)
        )
        latest_final = (now // ONE_MIN_MS) * ONE_MIN_MS - ONE_MIN_MS
        try:
            last_final = int(self.cm.get_last_final_ts(symbol) or 0)
        except Exception:
            last_final = 0
        if last_final > 0:
            return max(0, int(latest_final - last_final))
        try:
            last_refresh = int(self.cm.get_last_refresh_ms(symbol) or 0)
        except Exception:
            last_refresh = 0
        if last_refresh > 0:
            return max(0, int(now - last_refresh))
        return int(now)

    def _candidate_candle_surface_health(
        self,
        symbol: str,
        timeframe: str,
        required_candles: int,
        *,
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Return cache-only readiness for one background forager candle surface."""
        now = utc_ms() if now_ms is None else int(now_ms)
        tf = str(timeframe)
        try:
            health = self.cm.get_completed_candle_health(
                symbol,
                {tf: max(1, int(required_candles))},
                now_ms=now,
            )
            report = (health.get("timeframes", {}) or {}).get(tf, {})
            if report:
                last_cached_ts = report.get("last_cached_ts")
                loaded_rows = int(report.get("loaded_rows", 0) or 0)
                no_basis = loaded_rows <= 0 or last_cached_ts is None
                missing_candles = int(report.get("missing_candles", 0) or 0)
                tail_gap_candles = int(report.get("tail_gap_candles", 0) or 0)
                missing_spans = list(report.get("missing_spans", []) or [])
                start_ts = report.get("start_ts")
                leading_gap_only = bool(
                    not report.get("open_tail_gap")
                    and len(missing_spans) == 1
                    and start_ts is not None
                    and len(missing_spans[0]) >= 2
                    and int(missing_spans[0][0]) <= int(start_ts)
                    and last_cached_ts is not None
                    and int(missing_spans[0][1]) < int(last_cached_ts)
                )
                return {
                    "coverage_ok": bool(report.get("coverage_ok")),
                    "refresh_needed": bool(
                        report.get(
                            "refresh_needed",
                            not bool(report.get("coverage_ok")),
                        )
                    ),
                    "age_ms": (
                        int(now)
                        if no_basis
                        else int(report.get("last_cached_age_ms") or 0)
                    ),
                    "last_cached_ts": (
                        None if last_cached_ts is None else int(last_cached_ts)
                    ),
                    "missing_candles": missing_candles,
                    "verified_no_trade_missing_candles": int(
                        report.get("verified_no_trade_missing_candles", 0) or 0
                    ),
                    "deferred_missing_candles": int(
                        report.get("deferred_missing_candles", 0) or 0
                    ),
                    "refreshable_missing_candles": int(
                        report.get("refreshable_missing_candles", missing_candles) or 0
                    ),
                    "refreshable_missing_spans": report.get("refreshable_missing_spans", []),
                    "tail_gap_candles": tail_gap_candles,
                    "tail_only": bool(report.get("open_tail_gap"))
                    and missing_candles > 0
                    and missing_candles == tail_gap_candles,
                    "leading_gap_only": leading_gap_only,
                    "no_basis": no_basis,
                    "last_refresh_ms": int(report.get("last_refresh_ms", 0) or 0),
                    "last_ws_final_ts": report.get("last_ws_final_ts"),
                    "last_ws_persist_ms": int(report.get("last_ws_persist_ms", 0) or 0),
                    "ws_persisted_contributed_to_tail": bool(
                        report.get("ws_persisted_contributed_to_tail")
                    ),
                }
        except Exception:
            # Compatibility fallback for lightweight candle-manager doubles and
            # old cache layouts. The live manager supplies the detailed report.
            if tf != "1m":
                return {
                    "coverage_ok": False,
                    "refresh_needed": True,
                    "age_ms": int(now),
                    "missing_candles": max(1, int(required_candles)),
                    "tail_gap_candles": max(1, int(required_candles)),
                    "tail_only": False,
                    "leading_gap_only": False,
                    "no_basis": True,
                    "last_cached_ts": None,
                }
        age_ms = Passivbot._candle_staleness_ms(self, symbol, now_ms=now)
        return {
            "coverage_ok": age_ms <= 0,
            "refresh_needed": age_ms > 0,
            "age_ms": int(age_ms),
            "missing_candles": 0 if age_ms <= 0 else 1,
            "tail_gap_candles": 0 if age_ms <= 0 else 1,
            "tail_only": age_ms > 0,
            "leading_gap_only": False,
            "no_basis": age_ms >= now,
            "last_cached_ts": None,
        }

    def _forager_ws_rest_audit_due(
        self,
        timeframe: str,
        surface_health: Dict[str, Any],
        *,
        now_ms: int,
    ) -> bool:
        """Return whether a WS-advanced 1m tail needs its REST integrity audit."""
        if str(timeframe) != "1m" or not bool(
            surface_health.get("ws_persisted_contributed_to_tail")
        ):
            return False
        audit_minutes_raw = get_optional_live_value(
            self.config,
            "forager_ws_candle_rest_audit_minutes",
            30.0,
        )
        try:
            audit_ms = int(float(audit_minutes_raw) * 60_000)
        except (TypeError, ValueError):
            audit_ms = 30 * 60_000
        last_refresh_ms = int(surface_health.get("last_refresh_ms", 0) or 0)
        last_ws_persist_ms = int(surface_health.get("last_ws_persist_ms", 0) or 0)
        if last_ws_persist_ms <= last_refresh_ms:
            return False
        return last_refresh_ms <= 0 or int(now_ms) - last_refresh_ms >= max(
            60_000, audit_ms
        )

    def _rank_symbols_by_candle_staleness(
        self, symbols: Iterable[str], *, now_ms: Optional[int] = None
    ) -> list[str]:
        """Return symbols sorted by descending completed-candle staleness."""
        now = utc_ms() if now_ms is None else int(now_ms)
        ranked = [
            (self._candle_staleness_ms(symbol, now_ms=now), str(symbol))
            for symbol in dict.fromkeys(symbols)
            if symbol
        ]
        ranked.sort(key=lambda item: (-int(item[0]), item[1]))
        return [symbol for _, symbol in ranked]

    def _get_fetch_delay_seconds(self) -> float:
        """Return exchange-specific candle fetch pacing delay in seconds.

        The value is wired into CandlestickManager as process-local spacing
        between CCXT OHLCV calls. Existing symbol-level refresh loops also use
        it as a small post-symbol pause for compatibility.
        """
        exchange_lower = self.exchange.lower() if self.exchange else ""
        fetch_delay_ms = (
            200.0 if exchange_lower in ("bybit", "hyperliquid", "kucoin") else 0.0
        )
        return max(0.0, float(fetch_delay_ms) / 1000.0)

    def stop_data_maintainers(self, verbose=True):
        """Cancel background candle/orderbook tasks and log the outcome."""
        hsl_owner = getattr(self, "_hsl_live", None)
        if hsl_owner is not None:
            hsl_owner.cancel_inputs()
        if not hasattr(self, "maintainers"):
            return
        res = {}
        for key in self.maintainers:
            try:
                res[key] = self.maintainers[key].cancel()
            except Exception as e:
                logging.error(
                    "error stopping maintainer %s (%s)",
                    key,
                    bounded_exception_type(e),
                )
        ws_owner = self.maintainers.get("maintain_forager_ws_candles")
        owner_done = getattr(ws_owner, "done", None)
        ws_owner_active = ws_owner is not None and (
            not callable(owner_done) or not owner_done()
        )
        if hasattr(self, "WS_ohlcvs_1m_tasks") and not ws_owner_active:
            res0s = {}
            for key in self.WS_ohlcvs_1m_tasks:
                try:
                    res0 = self.WS_ohlcvs_1m_tasks[key].cancel()
                    res0s[key] = res0
                except Exception as e:
                    logging.error(
                        "error stopping WS_ohlcvs_1m_tasks %s (%s)",
                        key,
                        bounded_exception_type(e),
                    )
            if res0s:
                if verbose:
                    logging.debug(f"stopped ohlcvs watcher tasks {res0s}")
        if verbose:
            logging.debug(f"stopped data maintainers: {res}")
        return res

    async def cleanup_for_restart(self, *, timeout_seconds: float = 10.0) -> None:
        """Close process-local resources before constructing a replacement bot."""
        task_maps = (
            getattr(self, "maintainers", None),
            getattr(self, "WS_ohlcvs_1m_tasks", None),
        )
        snapshots = getattr(self, "market_snapshot_provider", None)
        tasks: list[asyncio.Task] = (
            list(snapshots.pending_tasks()) if snapshots is not None else []
        )
        hsl_owner = getattr(self, "_hsl_live", None)
        if hsl_owner is not None:
            pending_owner_tasks = getattr(hsl_owner, "pending_tasks", None)
            if callable(pending_owner_tasks):
                tasks.extend(pending_owner_tasks())
        if snapshots is not None:
            snapshots.begin_shutdown()
        # stop_data_maintainers cancels HSL owner inputs once along with maintainers.
        self.stop_data_maintainers(verbose=False)
        seen: set[int] = {id(task) for task in tasks}
        for task_map in task_maps:
            if not isinstance(task_map, dict):
                continue
            for task in task_map.values():
                if not isinstance(task, asyncio.Task) or id(task) in seen:
                    continue
                seen.add(id(task))
                tasks.append(task)
        if tasks:
            try:
                done, pending = await asyncio.wait(
                    tasks, timeout=max(0.0, float(timeout_seconds))
                )
                for task in done:
                    if not task.cancelled():
                        task.exception()
                if pending:
                    logging.warning(
                        "[restart] maintainer cleanup timed out | task_count=%d action=cancel_remaining",
                        len(pending),
                    )
                    for task in pending:
                        task.cancel()
                    cancelled, still_pending = await asyncio.wait(pending, timeout=1.0)
                    for task in cancelled:
                        if not task.cancelled():
                            task.exception()
                    if still_pending:
                        logging.warning(
                            "[restart] maintainer cancellation grace expired | task_count=%d action=abandon_pending",
                            len(still_pending),
                        )
            except asyncio.CancelledError:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                raise
            except Exception as exc:
                logging.warning(
                    "[restart] maintainer cleanup failed | error_type=%s action=continue_cleanup",
                    bounded_exception_type(exc),
                )

        if snapshots is not None:
            try:
                snapshots.raise_pending_failure()
            except Exception as exc:
                logging.error(
                    "[restart] quote cleanup failed | error_type=%s action=continue_cleanup",
                    bounded_exception_type(exc),
                )

        cm = getattr(self, "cm", None)
        if isinstance(cm, CandlestickManager):
            # The candle manager's process-exit hook would otherwise pin it, its
            # caches and this bot until the process exits.
            try:
                await cm.aclose()
            except Exception as exc:
                err_type = bounded_exception_type(exc)
                self._emit_shutdown_stage(
                    "candle_archive_close_failed",
                    status="degraded",
                    level="warning",
                    message="candle archive session close failed",
                    data={"error_type": err_type, "action": "continue_cleanup"},
                )
            finally:
                cm.release_exit_hook()

        for attr, label in (("ccp", "public"), ("cca", "private")):
            client = getattr(self, attr, None)
            if client is None:
                continue
            try:
                await client.close()
            except Exception as exc:
                logging.warning(
                    "[restart] %s session close failed | error_type=%s action=continue_cleanup",
                    label,
                    bounded_exception_type(exc),
                )
            finally:
                setattr(self, attr, None)

        pipeline_closed = self._close_live_event_pipeline(timeout=2.0)
        publisher = getattr(self, "monitor_publisher", None)
        if publisher is not None:
            try:
                if pipeline_closed:
                    publisher.close()
                else:
                    logging.warning(
                        "[restart] monitor publisher close skipped "
                        "| reason=event_pipeline_close_incomplete action=abandon_publisher"
                    )
            except Exception as exc:
                logging.warning(
                    "[restart] monitor publisher close failed | error_type=%s",
                    bounded_exception_type(exc),
                )
            finally:
                self.monitor_publisher = None

    def has_position(self, pside=None, symbol=None):
        """Return True if the bot currently holds a position for the given side and symbol."""
        if pside is None:
            return self.has_position("long", symbol) or self.has_position(
                "short", symbol
            )
        if symbol is None:
            return any([self.has_position(pside, s) for s in self.positions])
        return symbol in self.positions and self.positions[symbol][pside]["size"] != 0.0

    def is_trailing(self, symbol, pside=None):
        """Return True when trailing logic is active for the given symbol and side."""
        if pside is None:
            return self.is_trailing(symbol, "long") or self.is_trailing(symbol, "short")
        strategy_kind = normalize_strategy_kind(
            get_optional_config_value(self.config, 'bot.portfolio.strategy_kind')
            if isinstance(getattr(self, "config", None), dict)
            else None
        )
        if strategy_kind != "trailing_martingale":
            return False
        from live.reconciler import strategy_retracement_enabled

        strategy = self._strategy_params_to_rust_dict(pside, symbol)
        return any(strategy_retracement_enabled(strategy, leg, context=f"{symbol} {pside}")
                   for leg in ("entry", "close"))

    @staticmethod
    def _parse_position_anchor_timestamp_ms(candidate) -> int | None:
        if candidate is None or candidate == "" or isinstance(candidate, bool):
            return None
        try:
            anchor_ts = int(float(candidate))
        except (TypeError, ValueError, OverflowError):
            return None
        return anchor_ts if anchor_ts > 0 else None

    def _position_anchor_timestamp_from_row(self, position: dict) -> int | None:
        update_ts = self._position_update_timestamp_from_row(position)
        if update_ts is not None:
            return update_ts
        candidates = [
            position.get("open_time"),
            position.get("openTime"),
            position.get("createdTime"),
            position.get("createTime"),
            position.get("cTime"),
        ]
        info = position.get("info")
        if isinstance(info, dict):
            candidates.extend(
                [
                    info.get("open_time"),
                    info.get("openTime"),
                    info.get("createdTime"),
                    info.get("createTime"),
                    info.get("cTime"),
                ]
            )
        candidates.extend(
            [
                position.get("timestamp"),
                position.get("timestamp_ms"),
            ]
        )
        if isinstance(info, dict):
            candidates.extend(
                [
                    info.get("timestamp"),
                    info.get("timestamp_ms"),
                ]
            )
        for candidate in candidates:
            anchor_ts = self._parse_position_anchor_timestamp_ms(candidate)
            if anchor_ts is not None:
                return anchor_ts
        return None

    def _position_update_timestamp_from_row(self, position: dict) -> int | None:
        """Return an exchange-reported latest position update time, if available.

        Open/creation time and CCXT's generic ``timestamp`` are intentionally
        excluded: exchanges such as WEEX map that unified field to creation time.
        Those fields remain valid candle-anchor fallbacks, but cannot prove that
        cached fill history includes the latest position-changing fill.
        """
        update_keys = (
            "lastUpdateTimestamp",
            "updateTime",
            "updatedTime",
            "update_time",
            "updated_at",
            "uTime",
        )
        candidates = [position.get(key) for key in update_keys]
        info = position.get("info")
        if isinstance(info, dict):
            candidates.extend(info.get(key) for key in update_keys)
        for candidate in candidates:
            update_ts = self._parse_position_anchor_timestamp_ms(candidate)
            if update_ts is not None:
                return update_ts
        return None

    def _position_open_timestamp_from_row(self, position: dict) -> int | None:
        """Return an explicit exchange-reported position opening time."""
        open_keys = (
            "open_time",
            "openTime",
            "createdTime",
            "createTime",
            "cTime",
        )
        candidates = [position.get(key) for key in open_keys]
        info = position.get("info")
        if isinstance(info, dict):
            candidates.extend(info.get(key) for key in open_keys)
        for candidate in candidates:
            open_ts = self._parse_position_anchor_timestamp_ms(candidate)
            if open_ts is not None:
                return open_ts
        return None

    def _position_anchor_timestamp_ms(self, symbol: str, pside: str) -> int | None:
        position = self.positions.get(symbol, {}).get(pside, {})
        return self._position_anchor_timestamp_from_row(position)

    @staticmethod
    def _fill_position_change_fallback_key(event) -> str:
        """Return an immutable content key for a fill without exchange identity."""
        fields = (
            int(event.timestamp),
            str(getattr(event, "symbol", "") or ""),
            str(getattr(event, "position_side", "") or ""),
            str(getattr(event, "side", "") or ""),
            str(getattr(event, "qty", "") or ""),
            str(getattr(event, "price", "") or ""),
        )
        payload = json.dumps(fields, ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]

    @classmethod
    def _fill_position_change_epoch(cls, event, fallback_occurrence: int = 0) -> str:
        timestamp = int(event.timestamp)
        event_id = str(getattr(event, "id", "") or "")
        if not event_id:
            fallback_key = cls._fill_position_change_fallback_key(event)
            event_id = f"fingerprint:{fallback_key}:{int(fallback_occurrence)}"
        return f"fill:{timestamp}:{event_id}"

    @staticmethod
    def _fill_position_size_chain(event) -> tuple[float, float] | None:
        """Return one fill event's unambiguous before/after position sizes."""
        raw = _read_fill_raw(event)
        if raw:
            chain = _hyperliquid_fill_position_chain(
                {
                    "raw": raw,
                    "side": getattr(event, "side", ""),
                    "position_side": getattr(event, "position_side", ""),
                }
            )
            # Raw component boundaries are authoritative. Do not invent a
            # predecessor from an aggregate qty when those components do not
            # themselves form one unambiguous chain.
            return chain
        try:
            after_size = abs(float(getattr(event, "psize")))
            qty = abs(float(getattr(event, "qty")))
        except (AttributeError, TypeError, ValueError, OverflowError):
            return None
        if not all(math.isfinite(value) for value in (after_size, qty)):
            return None
        pside = str(getattr(event, "position_side", "") or "").lower()
        side = str(getattr(event, "side", "") or "").lower()
        if pside == "short":
            adds = side == "sell"
        elif pside == "long":
            adds = side == "buy"
        else:
            return None
        before_size = after_size - qty if adds else after_size + qty
        return before_size, after_size

    @classmethod
    def _terminal_same_timestamp_fill_index(
        cls, events, indexes: list[int]
    ) -> int | None:
        """Return the index of the fill closing an intra-millisecond cohort.

        Exchanges may report several fills sharing one millisecond, and neither
        the connector response nor the cache preserves their execution order.
        Each fill knows the position size it started from, so the cohort forms a
        chain; the terminal link is the only after-state the exchange position
        can match.  Ambiguous cohorts return None so callers keep list order.
        """
        if len(indexes) < 2:
            return indexes[-1] if indexes else None
        chains = []
        for index in indexes:
            event = events[index]
            chain = cls._fill_position_size_chain(event)
            if chain is None:
                return None
            if not all(math.isfinite(value) for value in chain):
                return None
            chains.append(chain)
        chain_order = _unique_position_chain_order(chains)
        if chain_order is None:
            return None
        return indexes[chain_order[-1]]

    def _latest_fill_position_change_anchors(self) -> dict[tuple[str, str], dict]:
        """Return the newest known fill anchor for each symbol and position side."""
        manager = getattr(self, "_pnls_manager", None)
        events = [] if manager is None else manager.get_events()
        anchors: dict[tuple[str, str], dict] = {}
        fallback_occurrences: dict[str, int] = defaultdict(int)
        fallback_occurrence_by_index: dict[int, int] = {}
        for event_index, event in enumerate(events):
            if getattr(event, "id", None):
                continue
            fallback_key = self._fill_position_change_fallback_key(event)
            fallback_occurrence_by_index[event_index] = fallback_occurrences[fallback_key]
            fallback_occurrences[fallback_key] += 1
        latest_cohorts: dict[tuple[str, str], list[int]] = {}
        for event_index, event in enumerate(events):
            key = (str(event.symbol), str(event.position_side))
            cohort = latest_cohorts.get(key)
            if cohort is None:
                latest_cohorts[key] = [event_index]
                continue
            latest_timestamp = int(events[cohort[-1]].timestamp)
            timestamp = int(event.timestamp)
            if timestamp > latest_timestamp:
                latest_cohorts[key] = [event_index]
            elif timestamp == latest_timestamp:
                cohort.append(event_index)
        for key, cohort in latest_cohorts.items():
            terminal = self._terminal_same_timestamp_fill_index(events, cohort)
            index = terminal if terminal is not None else cohort[-1]
            event = events[index]
            anchor = {
                "timestamp": int(event.timestamp),
                "epoch": self._fill_position_change_epoch(
                    event, fallback_occurrence_by_index.get(index, 0)
                ),
            }
            for field in ("psize", "pprice"):
                try:
                    value = float(getattr(event, field))
                except (AttributeError, TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(value):
                    anchor[field] = value
            anchors[key] = anchor
        return anchors

    def _fill_anchor_matches_size(
        self,
        symbol: str,
        size: float,
        anchor: dict | None,
    ) -> bool:
        """Compare exchange contracts to the fill ledger's base-asset quantity."""
        if not anchor or "psize" not in anchor:
            return False
        multiplier = abs(self.c_mults[symbol])
        tolerance = max(self.qty_steps[symbol] * multiplier * 0.5, 1e-12)
        return self._within_absolute_tolerance(
            abs(anchor["psize"]), abs(size) * multiplier, tolerance
        )

    def _effective_position_price_tick(
        self,
        symbol: str,
        price: float,
        comparison_price: float | None = None,
    ) -> float:
        """Return the connector's effective executable-price increment."""
        del price, comparison_price
        return abs(float(getattr(self, "price_steps", {}).get(symbol, 0.0) or 0.0))

    @staticmethod
    def _within_absolute_tolerance(lhs: float, rhs: float, tolerance: float) -> bool:
        """Compare at an inclusive float boundary with scale-aware ULP slack."""
        if not all(math.isfinite(value) for value in (lhs, rhs, tolerance)):
            return False
        if tolerance < 0.0:
            return False
        slack = max(
            math.ulp(lhs),
            math.ulp(rhs),
            math.ulp(tolerance),
            tolerance * 1e-12,
            1e-15,
        )
        return abs(lhs - rhs) <= tolerance + 4.0 * slack

    def _report_trailing_observation(self, symbol, pside, reason, level, data):
        emit_diagnostic_event(
            self,
            DiagnosticEvent.build(
                EventTypes.TRAILING_STATUS,
                ("diagnostic", "trailing"),
                {"kind": reason, **data},
                ts_ms=utc_ms(),
                symbol=symbol,
                pside=pside,
            ),
        )
        logging.log(
            level,
            "[trailing] %s symbol=%s pside=%s %s",
            reason,
            symbol,
            pside,
            " ".join(f"{key}={value}" for key, value in data.items()),
        )

    def _observe_trailing_position(self, key, position):
        from live import position_fill_sync

        if not hasattr(self, "_trailing_anchors"):
            self._trailing_anchors = {}
        state = self._trailing_anchors.get(key)
        if state is None or state.position != position:
            sync = position_fill_sync.state(self)
            # New account changes narrow the fallback window without renewing an open wait.
            first_wait = (
                state.wait_started_monotonic if state and state.timestamp is None else sync.clock()
            )
            state = _TrailingAnchor(
                position,
                self._completed_candle_health_now_ms(),
                first_wait,
                max(
                    getattr(self, "_trailing_fill_refresh_started_generation", 0),
                    getattr(self, "_trailing_fill_fetch_generation", 0),
                )
                + 1,
            )
            if not hasattr(self, "trailing_prices"):
                self.trailing_prices = {}
            self.trailing_prices.setdefault(key[0], {})[key[1]] = _trailing_bundle_default_dict()
            self._trailing_anchors[key] = state
        return state

    def _resolve_trailing_anchor(self, symbol, pside, fill):
        from live import position_fill_sync

        position = self.positions[symbol][pside]
        state = self._observe_trailing_position(
            (symbol, pside), (position["size"], position["price"])
        )
        refreshed = getattr(self, "_trailing_fill_fetch_generation", 0) >= state.minimum_generation
        fill_ts = fill["timestamp"] if fill and fill["epoch"].startswith("fill:") else 0
        if (
            refreshed
            and fill_ts > (state.timestamp or 0)
            and self._fill_anchor_matches_size(symbol, position["size"], fill)
        ):
            fill_price = fill.get("pprice")
            if fill_price is not None and not self._within_absolute_tolerance(
                fill_price,
                position["price"],
                self._effective_position_price_tick(symbol, position["price"], fill_price),
            ):
                self._report_trailing_observation(
                    symbol,
                    pside,
                    "fill_pprice_discrepancy",
                    logging.INFO,
                    dict(exchange_price=position["price"], fill_price=fill_price),
                )
            state.timestamp = fill_ts
            state.degraded = None
        if state.timestamp is not None:
            return state.timestamp, state.degraded
        if not refreshed:
            reason = "post_snapshot_fill_refresh_pending"
        elif fill_ts <= 0:
            reason = "missing_fill_anchor"
        else:
            reason = "fill_size_mismatch"
        wait_s = position_fill_sync.state(self).clock() - state.wait_started_monotonic
        if wait_s < position_fill_sync.MAX_WAIT_SECONDS:
            return None, {
                "failed_predicates": [reason],
                "first_observed_ms": state.first_observed_ms,
            }
        source, timestamp = max(
            (
                ("first_observed", state.first_observed_ms),
                ("fill", fill_ts),
                ("position", self._position_anchor_timestamp_ms(symbol, pside) or 0),
                ("position_open", self._position_open_timestamp_from_row(position) or 0),
            ),
            key=lambda item: item[1],
        )
        state.timestamp = timestamp
        state.degraded = dict(
            reason=reason,
            anchor_source=source,
            anchor_ts=timestamp,
            wait_s=wait_s,
            expected_size=position["size"],
            fill_size=fill.get("psize") if fill else None,
        )
        self._report_trailing_observation(
            symbol, pside, "degraded_anchor_fallback", logging.WARNING, state.degraded
        )
        return timestamp, state.degraded

    def _get_last_position_change_anchors(self, symbol=None):
        """Return the latest fill timestamp and identity per trailing position side."""
        anchors = defaultdict(dict)
        fill_anchors = self._latest_fill_position_change_anchors()
        symbols = [symbol] if symbol is not None else list(self.positions)
        for symbol in symbols:
            if symbol not in self.positions:
                continue
            for pside in ["long", "short"]:
                if self.has_position(pside, symbol) and self.is_trailing(symbol, pside):
                    fill_anchor = fill_anchors.get((symbol, pside))
                    if fill_anchor is not None:
                        anchors[symbol][pside] = dict(fill_anchor)
                    if pside not in anchors.get(symbol, {}):
                        anchor_ts = self._position_anchor_timestamp_ms(symbol, pside)
                        state = getattr(self, "_trailing_anchors", {}).get((symbol, pside))
                        if state is not None:
                            anchor_ts = state.timestamp or anchor_ts or state.first_observed_ms
                        if anchor_ts is not None:
                            anchors[symbol][pside] = {
                                "timestamp": anchor_ts,
                                "epoch": f"position:{anchor_ts}",
                            }
        return anchors

    def _completed_trailing_candle_subset(
        self, arr: np.ndarray, changed_ts: int
    ) -> tuple[np.ndarray, dict | None]:
        """Return available finalized post-anchor candles and coverage context.

        CandlestickManager may synthesize only confirmed internal no-trade gaps as
        zero-volume candles. Those dense rows match backtest continuity and are
        accepted here. A still-open tail may be projected as non-persistent flat
        zero-volume rows within the same bounded grace period used by active EMA
        inputs. Gaps outside this policy are skipped during extrema reconstruction.
        """
        now_ms = self._completed_candle_health_now_ms()
        latest_finalized = (now_ms // ONE_MIN_MS) * ONE_MIN_MS - ONE_MIN_MS
        first_eligible = (int(changed_ts) // ONE_MIN_MS + 1) * ONE_MIN_MS
        subset = arr[(arr["ts"] >= first_eligible) & (arr["ts"] <= latest_finalized)]
        expected = max(0, (latest_finalized - first_eligible) // ONE_MIN_MS + 1)
        gap = {"missing_candles": expected - subset.size, "reason": "missing_minutes"}
        if subset.size == 0:
            return subset, gap if expected else None
        subset = np.sort(subset, order="ts")
        timestamps = subset["ts"].astype(np.int64)
        newest_ts = int(timestamps[-1])
        expected_observed_count = (newest_ts - first_eligible) // ONE_MIN_MS + 1
        if (
            timestamps.size != expected_observed_count
            or int(timestamps[0]) != first_eligible
            or (timestamps.size > 1 and np.any(np.diff(timestamps) != ONE_MIN_MS))
        ):
            return subset, gap
        projection_context = None
        if newest_ts < latest_finalized:
            max_tail_minutes = float(get_optional_live_value(
                self.config, "max_active_candle_tail_gap_minutes", 10.0
            ))
            if (
                not math.isfinite(max_tail_minutes)
                or max_tail_minutes <= 0.0
                or latest_finalized - newest_ts > int(max_tail_minutes * ONE_MIN_MS)
            ):
                return subset, gap
            previous_close = float(subset[-1]["c"])
            if not math.isfinite(previous_close) or previous_close <= 0.0:
                return subset, gap
            projected = np.array(
                [
                    (
                        ts,
                        previous_close,
                        previous_close,
                        previous_close,
                        previous_close,
                        0.0,
                    )
                    for ts in range(
                        newest_ts + ONE_MIN_MS,
                        latest_finalized + ONE_MIN_MS,
                        ONE_MIN_MS,
                    )
                ],
                dtype=CANDLE_DTYPE,
            )
            if projected.size:
                subset = np.concatenate([subset, projected])
                projection_context = {
                    "timeframe": "1m",
                    "consumer": "trailing_extrema",
                    "latest_expected_ts": int(latest_finalized),
                    "last_cached_ts": int(newest_ts),
                    "tail_gap_age_ms": int(latest_finalized - newest_ts),
                    "tail_gap_candles": int(projected.size),
                    "missing_candles": int(projected.size),
                    "max_tail_gap_ms": int(max_tail_minutes * ONE_MIN_MS),
                    "reason": "open_tail_gap_projection",
                }
        return subset, projection_context

    def get_last_position_changes(self, symbol=None):
        """Return the most recent fill timestamp per symbol/side for trailing logic."""
        anchors = self._get_last_position_change_anchors(symbol)
        return {
            symbol: {
                pside: int(anchor["timestamp"])
                for pside, anchor in pside_anchors.items()
            }
            for symbol, pside_anchors in anchors.items()
        }

    # Legacy: wait_for_ohlcvs_1m_to_update removed (CandlestickManager handles freshness)

    # Legacy: get_ohlcvs_1m_filepath removed

    # Legacy: trim_ohlcvs_1m removed

    # Legacy: dump_ohlcvs_1m_to_cache removed

    async def _preload_trailing_candles(
        self, *, allow_remote_fetch: bool = True
    ) -> dict:
        """Acquire possible trailing candles without confirming fill-derived state.

        A later cache-only derivation owns the actual current fill/position
        cohort. Failed acquisition remains an explicit missing input there.
        """
        from ccxt.base.errors import NetworkError

        expected_io = (NetworkError, OSError, OhlcvFetchError)
        anchors = self._get_last_position_change_anchors()
        requests = []
        for symbol, sides in anchors.items():
            starts = []
            for pside, anchor in sides.items():
                timestamp = anchor["timestamp"]
                state = getattr(self, "_trailing_anchors", {}).get((symbol, pside))
                if state and state.timestamp:
                    # Include the working window in case the latest fill cannot confirm.
                    timestamp = state.timestamp
                elif state and not self._fill_anchor_matches_size(symbol, state.position[0], anchor):
                    # Truncated history cannot confirm this fill. Load the fallback window.
                    timestamp = state.first_observed_ms
                starts.append((timestamp // ONE_MIN_MS + 1) * ONE_MIN_MS)
            if starts:
                requests.append((symbol, min(starts)))
        budget = getattr(self.cm, "remote_fetch_budget", None)
        with budget(10.0) if allow_remote_fetch and callable(budget) else nullcontext():
            # One owned gather preserves the complete cohort's concurrent turn.
            # Cancellation propagates through the gather to its children; no
            # unbounded finally-drain or detached task is introduced.
            outcomes = await asyncio.gather(*(
                self.cm.get_candles_with_resolution_ladder(
                    symbol, start_ts=start, end_ts=None, strict=False,
                    **({"allow_remote_fetch": False} if not allow_remote_fetch else {}),
                ) for symbol, start in requests
            ), return_exceptions=True)
        results = {}
        for (symbol, _), outcome in zip(requests, outcomes):
            if isinstance(outcome, expected_io):
                results[symbol] = None
                # Acquisition is not readiness. The final derivation will
                # classify unavailable candle data by symbol and side.
                logging.debug(
                    "[trailing] candle preload unavailable | error_type=%s "
                    "action=derive_from_available_cache",
                    bounded_exception_type(outcome),
                )
            elif isinstance(outcome, BaseException):
                raise outcome
            else:
                results[symbol] = outcome
        return results

    async def update_trailing_data(
        self,
        *,
        allow_remote_fetch: bool = True,
        prepared_candles: dict | None = None,
        quotes: dict | None = None,
    ) -> None:
        """Update trailing price metrics using CandlestickManager candles.

        For each symbol and side with a trailing position, iterate candles since the
        last position change and compute:
        - max_since_open: highest high since open
        - min_since_max: lowest low after the most recent new high
        - min_since_open: lowest low since open
        - max_since_min: highest high (or close per legacy) after the most recent new low
        Fetches per-symbol candles concurrently to reduce latency. Cache-only
        final derivation uses already acquired candle results and never yields
        after consuming fill or pending-confirmation facts.
        """
        if prepared_candles is None:
            # Acquire first, then consume current fill/confirmation facts in one
            # nonyielding derivation for both ordinary HSL and legacy callers.
            prepared_candles = await self._preload_trailing_candles(
                allow_remote_fetch=allow_remote_fetch
            )
        elif allow_remote_fetch:
            raise ValueError("prepared trailing candles require cache-only derivation")
        if not hasattr(self, "trailing_prices"):
            self.trailing_prices = {}
        unavailable_reasons: dict[str, set[str]] = defaultdict(set)
        unavailable_psides: dict[str, set[str]] = defaultdict(set)
        self._orchestrator_trailing_unavailable_symbols = set()
        self._orchestrator_trailing_unavailable_reasons = {}
        self._orchestrator_trailing_unavailable_psides = {}
        previous_projection_counts = dict(
            getattr(self, "_trailing_tail_projection_counts", {}) or {}
        )
        current_projection_counts: dict[tuple[str, str], int] = {}
        projection_contexts: dict[str, dict[str, dict]] = defaultdict(dict)
        position_change_anchors = self._get_last_position_change_anchors()
        last_position_changes = defaultdict(dict)
        symbols = set(self.trailing_prices) | set(self.positions) | set(self.active_symbols)
        for symbol in symbols:
            self.trailing_prices.setdefault(symbol, {})
            self.trailing_prices[symbol].setdefault("long", _trailing_bundle_default_dict())
            self.trailing_prices[symbol].setdefault("short", _trailing_bundle_default_dict())

        required_trailing: dict[str, set[str]] = defaultdict(set)
        for symbol in symbols:
            for pside in ("long", "short"):
                if self.has_position(pside, symbol) and self.is_trailing(symbol, pside):
                    required_trailing[symbol].add(pside)

        confirmation_diagnostics = {}
        for symbol, psides in required_trailing.items():
            for pside in psides:
                anchor = position_change_anchors.get(symbol, {}).get(pside)
                timestamp, detail = self._resolve_trailing_anchor(symbol, pside, anchor)
                if detail:
                    confirmation_diagnostics[symbol, pside] = detail
                if timestamp is None:
                    unavailable_reasons["position_fill_confirmation_pending"].add(symbol)
                    unavailable_psides[symbol].add(pside)
                    continue
                last_position_changes[symbol][pside] = timestamp
        self._trailing_fill_confirmation_diagnostics = confirmation_diagnostics

        previous_resolution_contexts = getattr(self, "_trailing_historical_resolution_contexts", {})
        current_resolution_contexts = {}
        degraded_candles = {}
        for symbol, changes in last_position_changes.items():
            result = prepared_candles.get(symbol)
            arr = result.candles if result is not None else np.empty(0, dtype=CANDLE_DTYPE)
            source_counts = result.source_counts if result is not None else {}
            approximate_sources = {
                timeframe: int(count)
                for timeframe, count in source_counts.items()
                if timeframe != "1m" and int(count) > 0
            }
            if approximate_sources:
                approximate_count = sum(approximate_sources.values())
                context = {
                    "source_counts": approximate_sources,
                    "approximate_until_ts": int(arr[approximate_count - 1]["ts"]),
                    "exact_from_ts": (
                        int(arr[approximate_count]["ts"]) if approximate_count < arr.size else None
                    ),
                }
                current_resolution_contexts[symbol] = context
                if previous_resolution_contexts.get(symbol) != context:
                    logging.info(
                        "[trailing] using approximate old candle prefix | symbol=%s "
                        "sources=%s approximate_until_ts=%d exact_from_ts=%s",
                        Passivbot._log_symbol(symbol),
                        approximate_sources,
                        context["approximate_until_ts"],
                        context["exact_from_ts"],
                    )
            quote = (quotes or {}).get(symbol)
            provider = getattr(self, "market_snapshot_provider", None)
            if quote is None and provider is not None:
                quote = provider.get_cached(
                    symbol, now_ms=utc_ms(), max_age_ms=self._live_market_snapshot_max_age_ms()
                )
            last_price = quote.last if quote else None
            for pside, changed_ts in changes.items():
                subset, projection_context = self._completed_trailing_candle_subset(
                    arr, int(changed_ts)
                )
                if projection_context and projection_context["reason"] == "missing_minutes":
                    key = (symbol, pside)
                    degraded_candles[key] = int(changed_ts)
                    if getattr(self, "_trailing_candle_gaps", {}).get(key) != changed_ts:
                        self._report_trailing_observation(
                            symbol,
                            pside,
                            "degraded_candle_extrema",
                            logging.WARNING,
                            dict(
                                anchor_ts=changed_ts,
                                missing_minutes=projection_context["missing_candles"],
                            ),
                        )
                    projection_context = None
                if last_price is not None and math.isfinite(last_price) and last_price > 0:
                    arrays = [np.append(subset[field], last_price) for field in ("h", "l", "c")]
                elif subset.size:
                    arrays = [subset[field] for field in ("h", "l", "c")]
                else:
                    unavailable_reasons["missing_trailing_candles"].add(symbol)
                    unavailable_psides[symbol].add(pside)
                    continue
                self.trailing_prices[symbol][pside] = _trailing_bundle_from_arrays(*arrays)
                if projection_context is not None:
                    projection_key = (symbol, pside)
                    consecutive_uses = int(previous_projection_counts.get(projection_key, 0)) + 1
                    current_projection_counts[projection_key] = consecutive_uses
                    projection_context = {
                        **projection_context,
                        "consecutive_uses": consecutive_uses,
                    }
                    projection_contexts[symbol][pside] = dict(projection_context)
                    Passivbot._emit_candle_tail_projected_event(
                        self,
                        symbol=symbol,
                        pside=pside,
                        context=projection_context,
                        reason_code="trailing_open_tail_projection",
                        status="degraded",
                    )
        self._trailing_candle_gaps = degraded_candles
        self._trailing_historical_resolution_contexts = current_resolution_contexts
        unavailable_symbols = set()
        unavailable_by_symbol: dict[str, list[str]] = defaultdict(list)
        warning_signature_parts = [
            (reason, tuple(sorted(reason_symbols)))
            for reason, reason_symbols in sorted(unavailable_reasons.items())
            if reason_symbols
        ]
        confirmation_predicate_signature = tuple(
            (
                symbol,
                pside,
                tuple(detail.get("failed_predicates", [])),
            )
            for (symbol, pside), detail in sorted(confirmation_diagnostics.items())
        )
        warning_signature = tuple(warning_signature_parts)
        if confirmation_predicate_signature:
            warning_signature += (
                ("confirmation_predicates", confirmation_predicate_signature),
            )
        now_ms = utc_ms()
        previous_warning_signature = tuple(
            getattr(self, "_trailing_unavailable_warning_signature", ()) or ()
        )
        last_warning_ms = int(
            getattr(self, "_trailing_unavailable_warning_last_ms", 0) or 0
        )
        warning_interval_ms = int(
            getattr(
                self,
                "_trailing_unavailable_warning_interval_ms",
                5 * 60 * 1000,
            )
            or 5 * 60 * 1000
        )
        operator_warning_due = bool(warning_signature) and (
            warning_signature != previous_warning_signature
            or now_ms - last_warning_ms >= warning_interval_ms
        )
        for reason, reason_symbols in sorted(unavailable_reasons.items()):
            if not reason_symbols:
                continue
            unavailable_symbols.update(reason_symbols)
            for symbol in sorted(reason_symbols):
                unavailable_by_symbol[symbol].append(reason)
            if operator_warning_due:
                logging.warning(
                    "[trailing] inputs unavailable reason=%s symbols=%s action=defer_trailing",
                    str(reason)[:56],
                    ",".join(
                        f"{Passivbot._log_symbol(symbol)[:16]}:{'/'.join(sorted(unavailable_psides.get(symbol) or ['both']))}"
                        for symbol in sorted(reason_symbols)[:3]
                    )
                    + (f",+{len(reason_symbols)-3}" if len(reason_symbols) > 3 else ""),
                )
        log_trailing_recovery(self, unavailable_by_symbol, now_ms)
        self._trailing_unavailable_warning_signature = warning_signature
        if operator_warning_due:
            self._trailing_unavailable_warning_last_ms = now_ms
        self._orchestrator_trailing_unavailable_symbols = unavailable_symbols
        self._orchestrator_trailing_unavailable_reasons = {
            symbol: sorted(reasons)
            for symbol, reasons in sorted(unavailable_by_symbol.items())
        }
        self._orchestrator_trailing_unavailable_psides = {
            symbol: sorted(psides)
            for symbol, psides in sorted(unavailable_psides.items())
            if psides
        }
        self._trailing_tail_projection_counts = current_projection_counts
        self._orchestrator_trailing_projection_contexts = {
            symbol: {
                pside: dict(context)
                for pside, context in sorted(pside_contexts.items())
            }
            for symbol, pside_contexts in sorted(projection_contexts.items())
        }

    def symbol_is_eligible(self, symbol):
        """Return True when the symbol passes exchange-specific eligibility rules."""
        return True

    def set_market_specific_settings(self):
        """Initialise per-symbol market metadata (steps, ids, multipliers)."""
        self.symbol_ids = {
            symbol: self.markets_dict[symbol]["id"] for symbol in self.markets_dict
        }
        self.symbol_ids_inv = {v: k for k, v in self.symbol_ids.items()}

    def symbols_requiring_market_sizing(self) -> set[str]:
        """Return symbols whose order sizing metadata must be complete."""
        markets = getattr(self, "markets_dict", {}) or {}
        eligible = getattr(self, "eligible_symbols", None)
        if eligible is None:
            symbols = set(markets)
        else:
            symbols = set(eligible)

        symbols.update(getattr(self, "active_symbols", []) or [])
        symbols.update((getattr(self, "coin_overrides", {}) or {}).keys())

        approved = getattr(self, "approved_coins_minus_ignored_coins", {}) or {}
        if isinstance(approved, dict):
            for side_symbols in approved.values():
                symbols.update(side_symbols or [])

        positions = getattr(self, "positions", {}) or {}
        if isinstance(positions, dict):
            for symbol, sides in positions.items():
                if not isinstance(sides, dict):
                    continue
                for pside in ("long", "short"):
                    side = sides.get(pside, {})
                    if not isinstance(side, dict):
                        continue
                    if float(side.get("size", 0.0) or 0.0) != 0.0:
                        symbols.add(symbol)
                        break

        open_orders = getattr(self, "open_orders", {}) or {}
        if isinstance(open_orders, dict):
            for symbol, orders in open_orders.items():
                if orders:
                    symbols.add(symbol)

        return {symbol for symbol in symbols if symbol in markets}

    def get_symbol_id(self, symbol):
        """Return the exchange-native identifier for `symbol`, caching defaults."""
        try:
            return self.symbol_ids[symbol]
        except:
            logging.debug(
                "symbol %s missing from self.symbol_ids. Using raw symbol.", symbol
            )
            self.symbol_ids[symbol] = symbol
            return symbol

    def to_ccxt_symbol(self, symbol: str) -> str:
        """Convert to ccxt standardized symbol"""
        candidates = []
        try:
            candidates.append(self.get_symbol_id_inv(symbol))
        except:
            pass
        try:
            candidates.append(self.coin_to_symbol(symbol))
        except:
            pass
        if candidates:
            return candidates[0]
        else:
            logging.info(
                f"failed to convert {symbol} to ccxt symbol. Using {symbol} as is."
            )

    def get_symbol_id_inv(self, symbol):
        """Return the human-friendly symbol for an exchange-native identifier."""
        try:
            if symbol in self.symbol_ids_inv:
                return self.symbol_ids_inv[symbol]
            else:
                return self.coin_to_symbol(symbol)
        except:
            logging.info(
                f"failed to convert {symbol} to ccxt symbol. Using {symbol} as is."
            )
            self.symbol_ids_inv[symbol] = symbol
            return symbol

    def is_approved(self, pside, symbol) -> bool:
        """Return True when a symbol is approved, not ignored, and old enough for trading."""
        if symbol not in self.approved_coins_minus_ignored_coins[pside]:
            return False
        if symbol in self.ignored_coins[pside]:
            return False
        if not self.has_position(pside=pside, symbol=symbol) and not self.is_old_enough(pside, symbol):
            return False
        return True

    @staticmethod
    def _format_exchange_config_error(exc: BaseException) -> str:
        """Return bounded structured exchange context without raw response text."""
        error_type = type(exc).__name__
        if (
            not error_type
            or len(error_type) > 40
            or not error_type.isascii()
            or not error_type.replace("_", "").isalnum()
        ):
            error_type = "Exception"
        fields = [f"error_type={error_type}"]
        for key, value in bounded_exchange_error_context(exc).items():
            fields.append(f"{key}={value}")
        return " ".join(fields)

    def _classify_exchange_symbol_unavailable_error(
        self, exc: BaseException
    ) -> str | None:
        """Return a connector-owned reason for a proven symbol suspension.

        Exchange error codes are not portable. Supported connectors must
        override this hook with exact, fixture-tested classifications; generic
        message matching would turn unrelated write failures into trading policy.
        """
        return None

    def _activate_exchange_symbol_unavailable_cooldown(
        self,
        symbol: str,
        exc: BaseException,
        *,
        now_ms: int | None = None,
    ) -> bool:
        """Temporarily suppress entries after a proven venue suspension.

        The state is deliberately per-process and in memory. Flat symbols are
        made nontradable for Rust planning. Held symbols remain tradable under
        entry-blocking mode overrides so closes and panic handling are preserved.
        """
        reason = self._classify_exchange_symbol_unavailable_error(exc)
        if not reason:
            return False
        raw_cooldown_hours = self.live_value(
            "exchange_symbol_unavailable_cooldown_hours"
        )
        try:
            cooldown_hours = float(raw_cooldown_hours)
        except (TypeError, ValueError, OverflowError):
            logging.error(
                "[config] invalid exchange symbol cooldown; not activating | "
                "value_type=%s action=preserve_original_exchange_failure",
                type(raw_cooldown_hours).__name__,
            )
            return False
        if (
            not math.isfinite(cooldown_hours)
            or cooldown_hours < 0.0
            or cooldown_hours > MAX_EXCHANGE_SYMBOL_UNAVAILABLE_COOLDOWN_HOURS
        ):
            logging.error(
                "[config] invalid exchange symbol cooldown; not activating | "
                "hours=%.6g max_hours=%.6g "
                "action=preserve_original_exchange_failure",
                cooldown_hours,
                MAX_EXCHANGE_SYMBOL_UNAVAILABLE_COOLDOWN_HOURS,
            )
            return False
        if cooldown_hours <= 0.0:
            return False
        now = int(utc_ms() if now_ms is None else now_ms)
        cooldown_ms = max(1, int(cooldown_hours * 60.0 * 60.0 * 1000.0))
        cooldowns = getattr(self, "_exchange_symbol_unavailable_until_ms", None)
        if not isinstance(cooldowns, dict):
            cooldowns = {}
            self._exchange_symbol_unavailable_until_ms = cooldowns
        existing_until = int(cooldowns.get(symbol, 0) or 0)
        until_ms = now + cooldown_ms
        cooldowns[symbol] = until_ms
        reasons = getattr(self, "_exchange_symbol_unavailable_reason_by_symbol", None)
        if not isinstance(reasons, dict):
            reasons = {}
            self._exchange_symbol_unavailable_reason_by_symbol = reasons
        reasons[symbol] = str(reason)
        retry_after = getattr(self, "_exchange_config_retry_after_ms", None)
        if isinstance(retry_after, dict):
            retry_after[symbol] = until_ms
        error_context = bounded_exchange_error_context(exc)
        logging.warning(
            "[config] exchange temporarily disabled API trading for symbol | "
            "symbol=%s reason=%s error_code=%s cooldown_hours=%.6g until_ms=%d "
            "action=%s",
            Passivbot._log_symbol(symbol),
            reason,
            error_context.get("error_code", "-"),
            cooldown_hours,
            until_ms,
            (
                "refresh_entry_block_until_retry"
                if existing_until > now
                else "block_entries_until_retry"
            ),
        )
        return True

    def _active_exchange_symbol_unavailable_cooldowns(
        self,
        symbols: Iterable[str] | None = None,
        *,
        now_ms: int | None = None,
    ) -> dict[str, int]:
        """Return active cooldowns, expiring them on the bot's live clock."""
        now = int(utc_ms() if now_ms is None else now_ms)
        cooldowns = getattr(self, "_exchange_symbol_unavailable_until_ms", None)
        if not isinstance(cooldowns, dict):
            cooldowns = {}
            self._exchange_symbol_unavailable_until_ms = cooldowns
        reasons = getattr(self, "_exchange_symbol_unavailable_reason_by_symbol", None)
        if not isinstance(reasons, dict):
            reasons = {}
            self._exchange_symbol_unavailable_reason_by_symbol = reasons
        requested = None if symbols is None else {str(symbol) for symbol in symbols}
        for symbol, raw_until in list(cooldowns.items()):
            until_ms = int(raw_until or 0)
            if until_ms > now:
                continue
            cooldowns.pop(symbol, None)
            reason = reasons.pop(symbol, "exchange_symbol_unavailable")
            retry_after = getattr(self, "_exchange_config_retry_after_ms", None)
            if isinstance(retry_after, dict):
                retry_after.pop(symbol, None)
            retry_attempts = getattr(self, "_exchange_config_retry_attempts", None)
            if isinstance(retry_attempts, dict):
                retry_attempts.pop(symbol, None)
            logging.info(
                "[config] exchange symbol API-trading cooldown expired | "
                "symbol=%s reason=%s action=retry_on_demand",
                Passivbot._log_symbol(symbol),
                reason,
            )
        return {
            str(symbol): int(until_ms)
            for symbol, until_ms in cooldowns.items()
            if int(until_ms or 0) > now
            and (requested is None or str(symbol) in requested)
        }

    def _apply_exchange_symbol_unavailable_planning_policy(
        self,
        symbols: Iterable[str],
        mode_overrides: dict[str, dict[str, Optional[str]]],
        *,
        now_ms: int | None = None,
    ) -> set[str]:
        """Apply entry-only mode overrides and return currently cooled symbols."""
        unavailable_symbols = set(
            Passivbot._active_exchange_symbol_unavailable_cooldowns(
                self, symbols, now_ms=now_ms
            )
        )
        self._orchestrator_exchange_unavailable_symbols = set(unavailable_symbols)
        for pside in ("long", "short"):
            pside_overrides = mode_overrides.setdefault(pside, {})
            for symbol in unavailable_symbols:
                normalized_mode = self._mode_override_to_orchestrator_mode(
                    pside_overrides.get(symbol)
                )
                has_position = bool(self.has_position(symbol=symbol))
                cooldown_mode = "tp_only" if has_position else "graceful_stop"
                if normalized_mode in {None, "normal"} or (
                    has_position and normalized_mode == "graceful_stop"
                ):
                    pside_overrides[symbol] = cooldown_mode
        return unavailable_symbols

    def _exchange_symbol_cooldown_blocks_tradability(
        self, symbol: str, unavailable_symbols: set[str]
    ) -> bool:
        """Block flat planning while preserving management of held positions."""
        return bool(
            symbol in unavailable_symbols and not self.has_position(symbol=symbol)
        )

    async def update_exchange_configs(
        self,
        symbols=None,
        *,
        eligibility_now_ms: int | None = None,
    ):
        """Ensure exchange-specific settings are initialised for all active symbols."""
        if not hasattr(self, "already_updated_exchange_config_symbols"):
            self.already_updated_exchange_config_symbols = set()
        if not hasattr(self, "_exchange_config_retry_attempts"):
            self._exchange_config_retry_attempts = {}
        if not hasattr(self, "_exchange_config_retry_after_ms"):
            self._exchange_config_retry_after_ms = {}
        # This is per-invocation execution evidence, not cumulative state. A
        # connector may use it immediately after this call to charge only
        # actual failed writes to its restart budget; retry-backoff skips must
        # not be counted as new failures.
        self._last_exchange_config_failed_attempt_symbols = set()
        if symbols is None:
            symbols = self.active_symbols
        symbols = list(dict.fromkeys(symbols or []))
        configured_symbols = set()
        symbols_not_done = [
            x for x in symbols if x not in self.already_updated_exchange_config_symbols
        ]
        configured_symbols.update(
            x for x in symbols if x in self.already_updated_exchange_config_symbols
        )
        if symbols_not_done:
            for symbol in symbols_not_done:
                if self._shutdown_requested():
                    return configured_symbols
                retry_after_ms = int(
                    self._exchange_config_retry_after_ms.get(symbol, 0) or 0
                )
                retry_check_now_ms = (
                    int(eligibility_now_ms)
                    if eligibility_now_ms is not None
                    else utc_ms()
                )
                if retry_after_ms > retry_check_now_ms:
                    continue
                try:
                    await self.update_exchange_config_by_symbols([symbol])
                    self.already_updated_exchange_config_symbols.add(symbol)
                    configured_symbols.add(symbol)
                    self._exchange_config_retry_attempts.pop(symbol, None)
                    self._exchange_config_retry_after_ms.pop(symbol, None)
                except RestartBotException:
                    raise
                except Exception as e:
                    self._last_exchange_config_failed_attempt_symbols.add(symbol)
                    attempts = (
                        int(self._exchange_config_retry_attempts.get(symbol, 0) or 0)
                        + 1
                    )
                    self._exchange_config_retry_attempts[symbol] = attempts
                    backoff_s = self._exchange_config_backoff_seconds(attempts)
                    self._exchange_config_retry_after_ms[symbol] = utc_ms() + int(
                        backoff_s * 1000.0
                    )
                    cooldown_handler = getattr(
                        self,
                        "_activate_exchange_symbol_unavailable_cooldown",
                        None,
                    )
                    cooldown_activated = bool(
                        callable(cooldown_handler)
                        and cooldown_handler(symbol, e, now_ms=retry_check_now_ms)
                    )
                    if self._is_rate_limit_like_exception(e):
                        self._health_rate_limits += 1
                        logging.warning(
                            "[rate] exchange config update hit rate limit for %s; retrying in %.1fs",
                            symbol,
                            backoff_s,
                        )
                        break
                    logging.warning(
                        "[config] exchange config update failed | symbol=%s retry_in=%.1fs cooldown=%s %s",
                        symbol,
                        backoff_s,
                        "active" if cooldown_activated else "none",
                        Passivbot._format_exchange_config_error(e),
                    )
                else:
                    if self._shutdown_requested():
                        return configured_symbols
                    pause_s = self._exchange_config_success_pause_seconds()
                    if pause_s > 0.0:
                        await asyncio.sleep(pause_s)
        return configured_symbols

    def _order_requires_exchange_config_before_create(self, order: dict) -> bool:
        """Return whether this creation requires successful per-symbol setup."""
        return order.get("reduce_only") is not True

    def _pending_exchange_config_consumes_error_budget(
        self, blocked_orders: list[dict]
    ) -> bool:
        """Return whether blocked creations should consume the execution error budget."""
        return False

    def _is_rate_limit_like_exception(self, exc: Exception) -> bool:
        if isinstance(exc, RateLimitExceeded):
            return True
        msg = str(exc).lower()
        return any(token in msg for token in ("rate limit", "too many", "429", "10006"))

    def _exchange_config_backoff_seconds(self, attempt: int) -> float:
        base = 2.0
        if getattr(self, "exchange", "") in {"bybit", "hyperliquid"}:
            base = 5.0
        return min(base * (2 ** max(int(attempt) - 1, 0)), 60.0) + random.uniform(
            0.0, 0.5
        )

    def _exchange_config_success_pause_seconds(self) -> float:
        if getattr(self, "exchange", "") in {
            "bybit",
            "hyperliquid",
            "okx",
            "kucoin",
            "bitget",
        }:
            return 0.2
        return 0.05

    async def update_exchange_config_by_symbols(self, symbols):
        """Exchange-specific hook to refresh config for the given symbols."""
        # defined by each exchange child class
        pass

    async def update_exchange_config(self):
        """Exchange-specific hook to refresh global config state."""
        # defined by each exchange child class
        pass

    async def _exchange_config_write_ready(self) -> bool:
        """Return whether startup may perform authenticated exchange config writes."""
        return True

    def is_old_enough(self, pside, symbol):
        """Apply the native admission predicate to factual inception in every selection mode."""
        return pbr.coin_age_eligible(
            int(self.get_exchange_time()),
            inception_timestamp_ms(getattr(self, "first_timestamps", {}).get(symbol)),
            minimum_coin_age_days(self.config, pside),
        )

    async def prepare_planning_universe(self):
        """Build the final symbol universe before refreshing market data."""
        await self.update_effective_min_cost()
        self.refresh_approved_ignored_coins_lists()
        self.set_wallet_exposure_limit_ratios()
        self._schedule_first_timestamp_refresh()
        self._assert_supported_live_state()
        self.active_symbols = self._build_live_symbol_universe()
        for symbol in self.active_symbols:
            if symbol not in self.positions:
                self.positions[symbol] = {
                    "long": {"size": 0.0, "price": 0.0},
                    "short": {"size": 0.0, "price": 0.0},
                }
            if symbol not in self.open_orders:
                self.open_orders[symbol] = []
        self.set_wallet_exposure_limit_ratios()

    async def execution_cycle(self):
        """Compatibility wrapper for callers that prepare and plan in one step."""
        await self.prepare_planning_universe()
        await self.update_trailing_data()

    def _log_mode_changes(self, res: dict, previous_PB_modes: dict) -> None:
        """Log mode changes with DEBUG for all details and INFO for user-relevant events.

        DEBUG: All mode changes (full detail, no throttling)
        INFO: Selective logging:
          - "added" with "normal" -> forager selection (with slot context)
          - "added" with "graceful_stop" -> only on startup
          - "removed" -> coin exiting (useful)
          - "changed" normal<->graceful_stop -> suppress (oscillation noise)
          - "changed" to/from tp_only/manual/panic -> significant, always log
        """
        is_first_run = previous_PB_modes is None

        # Collect slot info for context
        slot_info = {}
        for pside in ["long", "short"]:
            try:
                max_n = self.get_max_n_positions(pside)
                current_n = self.get_current_n_positions(pside)
                slots_open = max_n > current_n
                slot_info[pside] = {
                    "max": max_n,
                    "current": current_n,
                    "open": slots_open,
                }
            except Exception:
                slot_info[pside] = {"max": 0, "current": 0, "open": False}

        # Initialize throttle cache if needed (for INFO level only)
        if not hasattr(self, "_mode_change_last_log_ms"):
            self._mode_change_last_log_ms = {}
        mode_change_throttle_ms = 300_000  # startup/selection reminders only
        now_ms = utc_ms()
        visible_changes = []

        for change_type, changes in res.items():
            for elm in changes:
                # Always log at DEBUG (full detail)
                logging.debug("[mode] %s %s", change_type, elm)

                # Determine if this should be logged at INFO
                should_log_info = False
                info_suffix = ""

                try:
                    # Parse element: "long.XRP/USDT:USDT: normal" or "long.XRP/USDT:USDT: old -> new"
                    parts = elm.split(".")
                    pside = parts[0] if parts else "long"
                    pside_info = slot_info.get(
                        pside, {"max": 0, "current": 0, "open": False}
                    )

                    if change_type == "added":
                        # New coin entering mode system
                        if ": normal" in elm:
                            # Forager selection - always useful
                            should_log_info = True
                            if pside_info["open"]:
                                info_suffix = f" (forager slot {pside_info['current']+1}/{pside_info['max']})"
                            else:
                                info_suffix = f" (slot {pside_info['current']}/{pside_info['max']})"
                        elif is_first_run:
                            # First run - show all modes for visibility
                            should_log_info = True
                        # else: "added" with graceful_stop when not first run -> skip INFO

                    elif change_type == "removed":
                        # Coin exiting - always useful
                        should_log_info = True

                    elif change_type == "changed":
                        # Mode changed - check if it's oscillation or significant
                        is_oscillation = (
                            "normal -> graceful_stop" in elm
                            or "graceful_stop -> normal" in elm
                        )
                        if is_oscillation:
                            # Oscillation - suppress at INFO (already logged at DEBUG)
                            should_log_info = False
                        else:
                            # Significant mode change (tp_only, manual, panic, etc.)
                            should_log_info = True

                except Exception:
                    # On parse error, log at INFO to be safe
                    should_log_info = True

                if should_log_info:
                    # Apply throttle for INFO level
                    try:
                        symbol_part = elm.split(":")[0]
                        throttle_key = f"info:{change_type}:{symbol_part}"
                        last_log_ms = self._mode_change_last_log_ms.get(throttle_key, 0)
                        if (
                            change_type != "changed"
                            and (now_ms - last_log_ms) < mode_change_throttle_ms
                        ):
                            continue
                        self._mode_change_last_log_ms[throttle_key] = now_ms
                    except Exception:
                        pass
                    visible_changes.append((change_type, elm, info_suffix))

        # Group identical transitions into one bounded record, while never
        # throttling a recovery behind its preceding outage on the same symbol.
        groups = {}
        for change_type, elm, suffix in visible_changes:
            label, _, transition = elm.partition(": ")
            side, _, symbol = label.partition(".")
            cause = (
                getattr(self, "_hsl_mode_override_reasons", {}).get((side, symbol))
                if transition.endswith("manual") else None
            )
            key = (change_type, side, transition, suffix, cause)
            groups.setdefault(key, []).append((elm, symbol))
        for (change_type, side, transition, suffix, cause), rows in groups.items():
            reason = f" reason={cause}" if cause else ""
            if len(rows) == 1:
                logging.info(
                    "[mode] %s %s%s%s", change_type,
                    Passivbot._log_mode_element(rows[0][0]), suffix, reason,
                )
            else:
                sample = ",".join(
                    Passivbot._format_candle_health_console_token(
                        Passivbot._log_symbol(symbol), 24
                    ) for _, symbol in rows[:3]
                )
                logging.info(
                    "[mode] %s %s: %s%s count=%d symbols=%s%s", change_type,
                    side, transition, reason, len(rows), sample,
                    f",+{len(rows)-3}" if len(rows) > 3 else "",
                )

    def get_max_n_positions(self, pside):
        """Return the configured maximum number of concurrent positions for a side."""
        max_n_positions = min(
            self.bot_value(pside, "n_positions"),
            len(self.approved_coins_minus_ignored_coins[pside]),
        )
        return max(0, int(round(max_n_positions)))

    def get_current_n_positions(self, pside):
        """Count open positions for the side, excluding inactive forced modes."""
        n_positions = 0
        for symbol in self.positions:
            if self.positions[symbol][pside]["size"] != 0.0:
                forced_mode = self.get_forced_PB_mode(pside, symbol)
                if forced_mode in ["normal", "graceful_stop"]:
                    n_positions += 1
                else:
                    n_positions += 1
        return n_positions

    def get_forced_PB_mode(self, pside, symbol=None):
        """Return an explicitly forced mode for the side or symbol, if configured."""
        if symbol is not None:
            runtime_forced = (
                getattr(self, "_runtime_forced_modes", {}).get(pside, {}).get(symbol)
            )
            if runtime_forced:
                return str(runtime_forced)
        mode = self.config_get(["live", "modes", pside], symbol)
        if mode:
            return expand_PB_mode(mode)
        elif symbol and not self.markets_dict[symbol]["active"]:
            return "tp_only"
        return None

    def set_wallet_exposure_limit_ratios(self):
        """Recalculate wallet exposure limits for both sides and per-symbol overrides."""
        from config.bot_inheritance import reconciled_bot_policy, install_bot_policy

        policy = reconciled_bot_policy(self.config)
        aliases = self.config["bot"]._runtime_aliases if policy is not None else frozenset()
        for pside in ["long", "short"]:
            self.config["bot"][pside]["wallet_exposure_limit_ratio"] = (
                self.get_wallet_exposure_limit_ratio(pside)
            )
            for symbol in self.coin_overrides:
                ov_conf = self.coin_overrides[symbol].get("bot", {}).get(pside, {})
                if "wallet_exposure_limit_ratio" in ov_conf:
                    self.coin_overrides[symbol]["bot"][pside][
                        "wallet_exposure_limit_ratio"
                    ] = self.get_wallet_exposure_limit_ratio(pside, symbol)
        if policy is not None:
            # These calculated allocation values serve live consumers, never
            # public policy. Rebaseline only at their actual trusted writer.
            aliases |= frozenset((side, "wallet_exposure_limit_ratio") for side in ("long", "short"))
            install_bot_policy(self.config, policy, effective_bot=self.config["bot"],
                               runtime_aliases=aliases)

    def get_wallet_exposure_limit_ratio(self, pside, symbol=None):
        """Return side WEL from fixed config denominator, honoring per-symbol overrides."""
        if symbol:
            fwel = (
                self.coin_overrides.get(symbol, {})
                .get("bot", {})
                .get(pside, {})
                .get("wallet_exposure_limit_ratio")
            )
            if fwel is not None:
                return fwel
        twel = self.bot_value(pside, "total_wallet_exposure_limit_ratio")
        if twel <= 0.0:
            return 0.0
        n_positions = int(round(self.bot_value(pside, "n_positions")))
        if n_positions <= 0:
            return 0.0
        return round(twel / n_positions, 8)

    def is_pside_enabled(self, pside):
        """Return whether explicit activation and capacity permit side entries."""
        from config.activation import side_enabled

        if not side_enabled(self.config, pside):
            return False
        twel = float(self.bot_value(pside, "total_wallet_exposure_limit_ratio") or 0.0)
        raw_n_positions = float(self.bot_value(pside, "n_positions") or 0.0)
        return (
            math.isfinite(twel)
            and twel > 0.0
            and math.isfinite(raw_n_positions)
            and int(round(raw_n_positions)) > 0
        )

    def _strategy_initial_sizing_fraction(
        self, pside: str, symbol: str | None = None
    ) -> float:
        """Return the active strategy's initial sizing fraction."""
        config = getattr(self, "config", None)
        if not isinstance(config, dict):
            return float(self.bp(pside, "entry_initial_qty_fraction", symbol))
        bot_cfg = config.get("bot")
        if not isinstance(bot_cfg, dict) or not isinstance(bot_cfg.get(pside), dict):
            return float(self.bp(pside, "entry_initial_qty_fraction", symbol))
        strategy_kind = normalize_strategy_kind(config["bot"]["portfolio"]["strategy_kind"])
        strategy_cfg = self._strategy_params_to_rust_dict(pside, symbol)
        if strategy_kind == "ema_anchor":
            return float(strategy_cfg["base_qty_fraction"])
        if strategy_kind == "trailing_martingale":
            entry_cfg = strategy_cfg.get("entry")
            if not isinstance(entry_cfg, dict) or "initial_qty_fraction" not in entry_cfg:
                raise KeyError(
                    f"missing required strategy key {pside}.entry.initial_qty_fraction"
                )
            return float(entry_cfg["initial_qty_fraction"])
        raise ValueError(f"unsupported strategy kind {strategy_kind!r}")

    def effective_min_cost_is_low_enough(self, pside, symbol):
        """Check whether the symbol meets the effective minimum cost requirement."""
        if not minimum_cost_filter(self.config, pside):
            return True
        base_limit = self.get_wallet_exposure_limit_ratio(pside, symbol)
        allowance_fraction = float(self.bp(pside, "risk_we_excess_allowance_fraction", symbol))
        twel = float(self.bot_value(pside, "total_wallet_exposure_limit_ratio") or 0.0)
        effective_allowance_fraction = effective_we_excess_allowance_fraction(
            wallet_exposure_limit_ratio=base_limit,
            risk_we_excess_allowance_fraction=allowance_fraction,
            total_wallet_exposure_limit_ratio=twel,
        )
        allowance_multiplier = 1.0 + effective_allowance_fraction
        effective_limit = base_limit * allowance_multiplier
        initial_sizing_fraction = self._strategy_initial_sizing_fraction(pside, symbol)
        return (
            self.get_hysteresis_snapped_balance()
            * effective_limit
            * initial_sizing_fraction
            >= self.effective_min_cost.get(symbol, float("inf"))
        )

    def get_hysteresis_snapped_balance(self) -> float:
        """Return hysteresis-snapped balance used for sizing."""
        return float(getattr(self, "balance", 0.0) or 0.0)

    def get_raw_balance(self) -> float:
        """Return raw wallet balance (fallback to snapped for legacy test stubs)."""
        if hasattr(self, "balance_raw"):
            return float(getattr(self, "balance_raw", 0.0) or 0.0)
        return self.get_hysteresis_snapped_balance()

    def _begin_authoritative_refresh_epoch(self) -> None:
        """Start a new authoritative state refresh cohort for execution gating."""
        self._ensure_freshness_ledger().begin_epoch(now_ms=utc_ms())

    def _record_authoritative_surface(self, surface: str, signature) -> bool:
        """Record a fresh authoritative surface snapshot and whether it changed."""
        ledger = self._ensure_freshness_ledger()
        changed = ledger.stamp(surface, signature, now_ms=utc_ms())
        if surface in ACCOUNT_PACKET_KINDS:
            self._finalize_live_data_packet_metadata(surface, signature=signature)
        return changed

    def _positions_signature(self, positions: list[dict]) -> tuple:
        return tuple(
            sorted(
                (
                    str(position.get("symbol") or ""),
                    str(position.get("position_side") or ""),
                    round(float(position.get("size") or 0.0), 12),
                    round(float(position.get("price") or 0.0), 12),
                )
                for position in positions
            )
        )

    def _open_orders_signature(self, orders: list[dict]) -> tuple:
        def numeric_fact(value):
            try:
                number = float(value or 0.0)
            except (TypeError, ValueError, OverflowError):
                # Keep malformed values comparable without using them as prices
                # or quantities. Reconciliation validates the original row.
                return (1, str(value))
            return (0, round(number, 12)) if math.isfinite(number) else (1, str(number))

        return tuple(
            sorted(
                (
                    str(order.get("id") or ""),
                    str(order.get("symbol") or ""),
                    str(order.get("side") or ""),
                    str(order.get("position_side") or ""),
                    numeric_fact(order.get("qty", order.get("amount"))),
                    numeric_fact(order.get("price")),
                    bool(order.get("reduce_only") or order.get("reduceOnly")),
                    str(
                        order.get("custom_id")
                        or order.get("customId")
                        or order.get("client_order_id")
                        or order.get("clientOrderId")
                        or order.get("client_oid")
                        or order.get("clientOid")
                        or order.get("order_link_id")
                        or order.get("orderLinkId")
                        or ""
                    ),
                )
                for order in orders
            )
        )

    def _fill_events_signature(self, events) -> tuple:
        def _event_key(ev):
            source_ids = tuple(
                str(x) for x in (getattr(ev, "source_ids", None) or ()) if x
            )
            return (
                int(getattr(ev, "timestamp", 0) or 0),
                str(getattr(ev, "id", "") or ""),
                source_ids,
                str(getattr(ev, "symbol", "") or ""),
                str(getattr(ev, "position_side", "") or ""),
                str(getattr(ev, "side", "") or ""),
                round(float(getattr(ev, "qty", 0.0) or 0.0), 12),
                round(float(getattr(ev, "price", 0.0) or 0.0), 12),
                round(float(getattr(ev, "pnl", 0.0) or 0.0), 12),
                str(getattr(ev, "pnl_status", "complete") or "complete").lower(),
                round(float(getattr(ev, "fee_paid", 0.0) or 0.0), 12),
            )

        return tuple(_event_key(ev) for ev in events)

    def _authoritative_required_surfaces(self) -> set[str]:
        pending = set(getattr(self, "_authoritative_pending_confirmations", {}) or {})
        if pending:
            return pending
        planned = set(
            getattr(self, "_authoritative_refresh_plan_surfaces", set()) or set()
        )
        return planned if planned else {"balance", "positions", "open_orders", "fills"}

    def _authoritative_full_confirmation_surfaces(self) -> set[str]:
        return {"balance", "positions", "open_orders", "fills"}

    def _ensure_freshness_ledger(self) -> FreshnessLedger:
        ledger = getattr(self, "freshness_ledger", None)
        if ledger is None:
            ledger = FreshnessLedger(now_ms=utc_ms())
            self.freshness_ledger = ledger
        return ledger

    def _ensure_live_data_packet_state(self) -> None:
        if not isinstance(getattr(self, "_live_data_packets", None), dict):
            self._live_data_packets = {}
        if not isinstance(getattr(self, "_live_data_packet_revisions", None), dict):
            self._live_data_packet_revisions = {}
        if not isinstance(
            getattr(self, "_pending_live_data_packet_metadata", None), dict
        ):
            self._pending_live_data_packet_metadata = {}

    def _stage_live_data_packet_metadata(self, packet: DataPacketMetadata) -> None:
        if packet.kind not in ACCOUNT_PACKET_KINDS:
            return
        self._ensure_live_data_packet_state()
        self._pending_live_data_packet_metadata[packet.kind] = packet

    def _capture_live_data_packet_fetch_metadata(
        self,
        surface: str,
        result,
        *,
        call_started_ts_ms: int,
        response_received_ts_ms: int,
    ) -> None:
        """Stage fetch metadata for account-critical packets without mutating trading state."""
        cycle_hint = int(self._ensure_freshness_ledger().epoch)
        source = f"{getattr(self, 'exchange', '') or 'exchange'}.staged_refresh"

        def stage(kind: str, value, raw_payload=None) -> None:
            self._stage_live_data_packet_metadata(
                build_data_packet_metadata(
                    kind=kind,
                    value=value,
                    raw_payload=raw_payload,
                    cycle_hint=cycle_hint,
                    call_started_ts_ms=call_started_ts_ms,
                    response_received_ts_ms=response_received_ts_ms,
                    source=source,
                )
            )

        if surface == "positions_balance":
            raw_snapshot, positions, balance = result
            raw_balance = (
                raw_snapshot.get("balance")
                if isinstance(raw_snapshot, dict) and "balance" in raw_snapshot
                else raw_snapshot
            )
            raw_positions = (
                raw_snapshot.get("positions")
                if isinstance(raw_snapshot, dict) and "positions" in raw_snapshot
                else raw_snapshot
            )
            stage("positions", positions, raw_positions)
            stage("balance", balance, raw_balance)
        elif surface == "balance":
            if isinstance(result, (tuple, list)) and len(result) == 3:
                raw_balance, _balance_composition, balance = result
            elif isinstance(result, (tuple, list)) and len(result) == 2:
                # Compatibility for exchange cohort hooks which still return
                # the established raw/normalized balance pair.
                raw_balance, balance = result
            else:
                return
            stage("balance", balance, raw_balance)
        elif surface == "positions":
            raw_positions, positions = result
            stage("positions", positions, raw_positions)
        elif surface == "open_orders":
            stage("open_orders", result, None)

    def _finalize_live_data_packet_metadata(self, surface: str, *, signature) -> None:
        def finalize() -> None:
            self._finalize_live_data_packet_metadata_inner(surface, signature=signature)

        run_diagnostic_step(
            f"finalize {surface} data packet metadata",
            finalize,
        )

    def _finalize_live_data_packet_metadata_inner(
        self, surface: str, *, signature
    ) -> None:
        if surface not in ACCOUNT_PACKET_KINDS:
            return
        self._ensure_live_data_packet_state()
        current_revision = int(self._live_data_packet_revisions.get(surface, 0) or 0)
        revision = current_revision + 1
        self._live_data_packet_revisions[surface] = revision
        pending = self._pending_live_data_packet_metadata.pop(surface, None)
        if pending is None:
            pending = build_data_packet_metadata(
                kind=surface,
                value=signature,
                raw_payload=None,
                cycle_hint=int(self._ensure_freshness_ledger().epoch),
                response_received_ts_ms=utc_ms(),
                source="authoritative_surface",
                quality="ok",
                freshness_status="fresh",
            )
        packet = pending.with_revision(
            revision,
            cycle_hint=int(self._ensure_freshness_ledger().epoch),
        )
        self._live_data_packets[surface] = packet
        emit_diagnostic_event(
            self,
            DiagnosticEvent.build(
                "data_packet.updated",
                ("diagnostic", "data_packet", surface),
                packet.to_dict(),
                ts_ms=utc_ms(),
            ),
        )

    def _planning_data_packets(
        self, required: set[str] | frozenset[str] | tuple[str, ...]
    ) -> dict[str, DataPacketMetadata]:
        self._ensure_live_data_packet_state()
        return {
            surface: packet
            for surface, packet in self._live_data_packets.items()
            if surface in set(required)
        }

    def _emit_snapshot_built_diagnostic(
        self, snapshot: PlanningSnapshot, *, context: str
    ) -> None:
        surface_ages = []
        for surface in snapshot.surfaces:
            try:
                age_ms = max(0, int(snapshot.ts_ms) - int(surface.updated_ms))
            except (TypeError, ValueError):
                continue
            surface_ages.append(
                {
                    "name": str(surface.name),
                    "age_ms": int(age_ms),
                    "epoch": int(surface.epoch),
                    "min_epoch": int(surface.min_epoch),
                }
            )
        market_snapshot_ages = []
        market_snapshot_sources = set()
        for row in snapshot.market_snapshots:
            try:
                age_ms = max(0, int(snapshot.ts_ms) - int(row.fetched_ms))
            except (TypeError, ValueError):
                continue
            market_snapshot_ages.append(int(age_ms))
            market_snapshot_sources.add(str(row.source))
        market_snapshot_summary = {
            "count": len(snapshot.market_snapshots),
            "symbol_count": len(snapshot.symbols),
            "missing_count": max(
                0, len(snapshot.symbols) - len(snapshot.market_snapshots)
            ),
            "max_age_ms": max(market_snapshot_ages) if market_snapshot_ages else None,
            "min_age_ms": min(market_snapshot_ages) if market_snapshot_ages else None,
            "mean_age_ms": (
                int(round(sum(market_snapshot_ages) / len(market_snapshot_ages)))
                if market_snapshot_ages
                else None
            ),
            "configured_max_age_ms": int(snapshot.market_snapshot_max_age_ms),
            "sources": sorted(market_snapshot_sources)[:8],
            "sources_count": len(market_snapshot_sources),
        }
        completed_candle_summary = self._completed_candle_summary_from_snapshot(
            snapshot
        )
        emit_diagnostic_event(
            self,
            DiagnosticEvent.build(
                "snapshot.built",
                ("diagnostic", "snapshot", "planning"),
                {
                    "snapshot_id": snapshot.snapshot_id,
                    "cycle_id": int(snapshot.epoch),
                    "context": str(context),
                    "symbols": list(snapshot.symbols),
                    "required_surfaces": list(snapshot.required_surfaces),
                    "surface_ages": surface_ages,
                    "market_snapshot_summary": {
                        key: value
                        for key, value in market_snapshot_summary.items()
                        if value is not None
                    },
                    **(
                        {"completed_candle_summary": completed_candle_summary}
                        if completed_candle_summary is not None
                        else {}
                    ),
                    "data_packets": [
                        {
                            "kind": packet.kind,
                            "revision": int(packet.revision),
                            "freshness": packet.freshness.to_dict(),
                            "quality": packet.quality,
                            "raw_ref": packet.raw_ref,
                            "raw_hash": packet.raw_hash,
                        }
                        for packet in snapshot.data_packets
                    ],
                },
                ts_ms=snapshot.ts_ms,
                cycle_id=self._current_live_event_cycle_id(),
                snapshot_id=snapshot.snapshot_id,
            ),
        )

    def _completed_candle_summary_from_snapshot(
        self, snapshot: PlanningSnapshot
    ) -> dict | None:
        """Project frozen 1m candle signature freshness into bounded diagnostics only."""
        if "completed_candles" not in set(snapshot.required_surfaces):
            return None

        signature = snapshot.completed_candle_signature
        rows = list(signature) if isinstance(signature, (list, tuple)) else []
        source_row_count = len(rows)
        invalid_row_count = 0 if isinstance(signature, (list, tuple)) else 1
        expected_close_ages = []
        real_close_ages = []
        fallback_symbols = set()
        fallback_count = 0
        tail_gap_ages = []

        def _timestamp(value) -> int | None:
            if isinstance(value, bool) or not isinstance(value, Integral):
                return None
            parsed = int(value)
            return parsed if parsed >= 0 else None

        snapshot_ts_ms = _timestamp(snapshot.ts_ms)
        if snapshot_ts_ms is None:
            snapshot_ts_ms = 0
            invalid_row_count += len(rows)
            rows = []
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) not in (2, 5):
                invalid_row_count += 1
                continue
            symbol = row[0]
            expected_open_ms = _timestamp(row[1])
            if (
                not isinstance(symbol, str)
                or _COMPLETED_CANDLE_SYMBOL_RE.fullmatch(symbol) is None
                or expected_open_ms is None
            ):
                invalid_row_count += 1
                continue
            real_open_ms = expected_open_ms
            tail_gap_age_ms = None
            if len(row) == 5:
                if row[2] != "tail_gap_fallback":
                    invalid_row_count += 1
                    continue
                real_open_ms = _timestamp(row[3])
                tail_gap_age_ms = _timestamp(row[4])
                if (
                    real_open_ms is None
                    or tail_gap_age_ms is None
                    or expected_open_ms < real_open_ms
                    or tail_gap_age_ms != expected_open_ms - real_open_ms
                ):
                    invalid_row_count += 1
                    continue
            expected_close_ages.append(
                max(0, int(snapshot_ts_ms) - int(expected_open_ms + ONE_MIN_MS))
            )
            real_close_ages.append(
                max(0, int(snapshot_ts_ms) - int(real_open_ms + ONE_MIN_MS))
            )
            if tail_gap_age_ms is not None:
                fallback_count += 1
                fallback_symbols.add(symbol)
                tail_gap_ages.append(int(tail_gap_age_ms))

        def _age_summary(values: list[int]) -> dict | None:
            if not values:
                return None
            return {
                "min_ms": int(min(values)),
                "mean_ms": int(round(sum(values) / len(values))),
                "max_ms": int(max(values)),
            }

        fallback_samples = sorted(fallback_symbols)[:8]
        result = {
            "required": True,
            "timeframe": "1m",
            "source_row_count": source_row_count,
            "valid_row_count": len(expected_close_ages),
            "invalid_row_count": int(invalid_row_count),
            "tail_gap_fallback_count": int(fallback_count),
            "tail_gap_fallback_symbol_count": len(fallback_symbols),
            "tail_gap_fallback_symbol_samples": fallback_samples,
            "tail_gap_fallback_symbols_truncated": len(fallback_symbols)
            > len(fallback_samples),
        }
        expected_summary = _age_summary(expected_close_ages)
        real_summary = _age_summary(real_close_ages)
        if expected_summary is not None:
            result["expected_close_age"] = expected_summary
        if real_summary is not None:
            result["last_real_close_age"] = real_summary
        if tail_gap_ages:
            result["max_tail_gap_age_ms"] = int(max(tail_gap_ages))
        try:
            result["configured_max_tail_gap_ms"] = int(
                self._active_candle_tail_gap_max_ms()
            )
        except (AttributeError, TypeError, ValueError):
            pass
        return result

    def _emit_planning_unavailable_diagnostic(self, details: dict) -> None:
        emit_diagnostic_event(
            self,
            DiagnosticEvent.build(
                "planning_unavailable",
                ("diagnostic", "planning", "unavailable"),
                {
                    "cycle_id": int(details.get("epoch", 0) or 0),
                    "context": str(details.get("context") or "planning"),
                    "missing": list(details.get("missing") or []),
                    "required": list(details.get("required") or []),
                    "min_epochs": dict(details.get("min_epochs") or {}),
                    "invalid": details.get("invalid") or {},
                    **(
                        {"operator_visible": False}
                        if details.get("operator_visible") is False else {}
                    ),
                    **(
                        {"invalid_counts": dict(details["invalid_counts"])}
                        if details.get("invalid_counts") else {}
                    ),
                    **(
                        {"changed_account_facts": list(details["changed_account_facts"])}
                        if details.get("changed_account_facts") else {}
                    ),
                    "defer_reason": details.get("defer_reason"),
                },
                ts_ms=utc_ms(),
            ),
        )

    def _cancel_result_requires_full_authoritative_confirmation(self, executed) -> bool:
        if isinstance(executed, list):
            return any(
                self._cancel_result_requires_full_authoritative_confirmation(elm)
                for elm in executed
            )
        if not isinstance(executed, dict):
            return False
        if executed.get("_passivbot_cancel_requires_full_authoritative_confirmation"):
            return True
        if str(executed.get("status")).lower() in {"filled", "closed", "partially_filled"}:
            return True
        # A reported filled quantity is authoritative. Some venues report zero
        # remaining on a cancelled order, so remaining is used only without it.
        filled = executed.get("filled")
        if filled not in (None, ""):
            try:
                filled = float(filled)
            except (ValueError, TypeError):
                return True
            return not math.isfinite(filled) or filled != 0
        remaining, amount = executed.get("remaining"), executed.get("amount")
        if remaining in (None, "") or amount in (None, ""):
            return False
        try:
            remaining, amount = float(remaining), float(amount)
        except (ValueError, TypeError):
            return True
        if not (math.isfinite(remaining) and math.isfinite(amount)):
            return True
        # Below amount reports a fill; above it is an inconsistent pair.
        return not math.isclose(remaining, amount, rel_tol=1e-9, abs_tol=1e-12)

    def _ambiguous_cancel_success_result(self, order: dict) -> dict:
        result = {
            "status": "success",
            "_passivbot_cancel_requires_full_authoritative_confirmation": True,
        }
        for key in (
            "id",
            "symbol",
            "side",
            "position_side",
            "qty",
            "price",
            "reduce_only",
        ):
            if key in order:
                result[key] = order[key]
        return result

    def _request_authoritative_confirmation(
        self,
        surfaces: str | list[str] | set[str] | tuple[str, ...],
        *,
        min_epoch: int | None = None,
    ) -> None:
        """Require fresh authoritative confirmation surfaces before the next execution."""
        if isinstance(surfaces, str):
            requested = {surfaces}
        else:
            requested = set(surfaces)
        if not requested:
            return
        if not hasattr(self, "_authoritative_pending_confirmations"):
            self._authoritative_pending_confirmations = {}
        target_epoch = int(
            min_epoch
            if min_epoch is not None
            else int(self._ensure_freshness_ledger().epoch) + 1
        )
        current_wave = getattr(self, "_order_wave_in_progress", None)
        if isinstance(current_wave, dict):
            wave_confirmations = current_wave.setdefault("requested_confirmations", {})
        emit_confirmation_requested = getattr(
            self, "_emit_execution_confirmation_requested_event", None
        )
        if callable(emit_confirmation_requested):
            emit_confirmation_requested(
                surfaces=requested,
                target_epoch=target_epoch,
                wave=current_wave,
                min_epoch=min_epoch,
            )
        for surface in requested:
            prev = int(self._authoritative_pending_confirmations.get(surface, 0) or 0)
            self._authoritative_pending_confirmations[surface] = max(prev, target_epoch)
            if isinstance(current_wave, dict):
                prev_wave = int(wave_confirmations.get(surface, 0) or 0)
                wave_confirmations[surface] = max(prev_wave, target_epoch)

    def _clear_authoritative_confirmations(self, surfaces: set[str]) -> None:
        if not hasattr(self, "_authoritative_pending_confirmations"):
            return
        for surface in surfaces:
            self._authoritative_pending_confirmations.pop(surface, None)

    def _authoritative_execution_barrier_state(self) -> tuple[bool, dict]:
        """Return whether execution must be skipped until authoritative state settles."""
        required = self._authoritative_required_surfaces()
        ledger = self._ensure_freshness_ledger()
        current_epoch = int(ledger.epoch)
        fresh = set(ledger.surfaces_at_epoch(current_epoch))
        changed_all = set(ledger.changed_surfaces_at_epoch(current_epoch))
        changed = sorted(changed_all & {"positions", "open_orders", "fills"})
        pending = dict(getattr(self, "_authoritative_pending_confirmations", {}) or {})
        missing = sorted(
            surface
            for surface in required
            if surface not in fresh or current_epoch < int(pending.get(surface, 0) or 0)
        )
        blocked = bool(missing)
        if not blocked:
            self._log_settled_order_waves(
                current_epoch=current_epoch,
                fresh_surfaces=fresh,
                changed_surfaces=changed,
            )
            self._clear_authoritative_confirmations(required)
        return blocked, {
            "missing": missing,
            "changed": changed,
            "required": sorted(required),
        }

    def _log_authoritative_execution_barrier(self, details: dict) -> None:
        """Log why execution is being delayed until exchange state is coherent."""
        missing = tuple(details.get("missing", ()))
        changed = tuple(details.get("changed", ()))
        required = tuple(details.get("required", ()))
        log_key = (missing, changed, required)
        now_ms = utc_ms()
        last_log_ms = int(getattr(self, "_authoritative_barrier_last_log_ms", 0) or 0)
        if (
            log_key == getattr(self, "_authoritative_barrier_last_log_key", None)
            and now_ms - last_log_ms < 15_000
        ):
            return
        self._authoritative_barrier_last_log_key = log_key
        self._authoritative_barrier_last_log_ms = now_ms
        parts = []
        if required:
            parts.append(f"pending confirmations={','.join(required)}")
        if missing:
            parts.append(f"missing fresh surfaces={','.join(missing)}")
        if changed:
            parts.append(f"state changed this cycle={','.join(changed)}")
        logging.info("[state] execution barrier active | %s", " | ".join(parts))

    def _authoritative_confirmation_retry_delay_seconds(
        self, *, details: dict
    ) -> float:
        """Use a tighter retry cadence while waiting for narrow confirmation refreshes."""
        base_delay = float(self.live_value("execution_delay_seconds"))
        required = set(details.get("required", ()) or ())
        if required == {"open_orders"}:
            return min(base_delay, 1.0) if base_delay > 0.0 else 0.5
        return base_delay

    def _finalize_authoritative_refresh_consistency(
        self, refreshed_surfaces: set[str]
    ) -> None:
        """Escalate follow-up confirmations only when the current refresh cohort was insufficient."""
        refreshed_surfaces = set(refreshed_surfaces or set())
        changed_all = set(self._ensure_freshness_ledger().changed_surfaces_at_epoch())
        # Every open-order refresh, including the owner's three-surface read,
        # must prove that recent local writes did not fill.
        if "open_orders" in refreshed_surfaces and self._local_writes_lack_fill_proof():
            self._request_authoritative_confirmation(
                {"balance", "positions", "open_orders", "fills"}
            )
        if "positions" in changed_all and (
            "fills" not in refreshed_surfaces or "fills" not in changed_all
        ):
            self._request_authoritative_confirmation(
                {"balance", "positions", "open_orders", "fills"}
            )
        if getattr(self, "_console_close_replacements", None):
            run_diagnostic_step(
                "observe close replacement confirmation",
                lambda: close_replacement_diagnostics.observe_confirmation(self, int(utc_ms())),
            )
            run_diagnostic_step(
                "observe confirmed close replacements",
                lambda: close_replacement_diagnostics.observe_account(
                    self, refreshed_surfaces, int(utc_ms())
                ),
            )

    def _mark_account_critical_state_dirty(
        self,
        *,
        reason: str,
        symbols: Iterable[str] | None = None,
        source: str = "unknown",
        level: int = logging.DEBUG,
    ) -> None:
        """Force a coherent account-state refresh before the next execution cycle."""
        return reconciler.mark_account_critical_state_dirty(
            self, reason=reason, symbols=symbols, source=source, level=level
        )

    def _staged_planner_required_surfaces(
        self, *, include_market_snapshot: bool = True
    ) -> frozenset[str]:
        """Return live input surfaces required before staged order planning may proceed."""
        return planning_gates.staged_planner_required_surfaces(
            self, include_market_snapshot=include_market_snapshot
        )

    def _staged_planner_surface_min_epochs(
        self, required: set[str] | frozenset[str]
    ) -> dict[str, int]:
        """Return minimum acceptable ledger epoch per staged planner input surface."""
        return planning_gates.staged_planner_surface_min_epochs(self, required)

    def _completed_candle_freshness_signature(
        self, symbols: Iterable[str], *, now_ms: int | None = None
    ) -> tuple[tuple, list[dict]]:
        """Return required completed-1m candle target signature plus missing details.

        The signature is intentionally limited to the required completed minute
        per symbol. Cache internals such as last cached timestamp and synthetic
        count may improve after this surface is stamped by background refreshes;
        those improvements must not invalidate a cycle that already had the
        required completed candle coverage.
        """
        ordered_symbols = tuple(
            sorted(dict.fromkeys(str(symbol) for symbol in symbols if symbol))
        )
        if not ordered_symbols:
            return tuple(), []
        now = utc_ms() if now_ms is None else int(now_ms)
        signature = []
        missing = []
        cm = getattr(self, "cm", None)
        for symbol in ordered_symbols:
            if cm is None:
                missing.append(
                    {"symbol": symbol, "reason": "missing_candlestick_manager"}
                )
                continue
            if hasattr(cm, "get_completed_candle_health"):
                try:
                    report = cm.get_completed_candle_health(
                        symbol,
                        {"1m": 1},
                        now_ms=now,
                    )
                    tf_report = (report.get("timeframes") or {}).get("1m") or {}
                    if not bool(report.get("ok")) or not bool(
                        tf_report.get("coverage_ok")
                    ):
                        allowed, fallback_signature, reason = (
                            Passivbot._completed_candle_tail_gap_fallback_signature(
                                self, symbol, tf_report
                            )
                        )
                        if allowed:
                            signature.append(fallback_signature)
                            continue
                        missing.append(
                            {
                                "symbol": symbol,
                                "reason": reason or "missing_latest_completed_1m",
                                "latest_expected_ts": tf_report.get(
                                    "latest_expected_ts"
                                ),
                                "last_cached_ts": tf_report.get("last_cached_ts"),
                                "missing_candles": tf_report.get("missing_candles"),
                                "tail_gap_candles": tf_report.get("tail_gap_candles"),
                                "tail_gap_age_ms": tf_report.get("tail_gap_age_ms"),
                                "max_tail_gap_ms": Passivbot._active_candle_tail_gap_max_ms(
                                    self
                                ),
                            }
                        )
                        continue
                    signature.append(
                        (
                            symbol,
                            int(tf_report.get("latest_expected_ts") or 0),
                        )
                    )
                    continue
                except Exception as exc:
                    missing.append(
                        {
                            "symbol": symbol,
                            "reason": "candle_health_failed",
                            "error_type": bounded_exception_type(exc),
                        }
                    )
                    continue
            try:
                last_final = (
                    int(cm.get_last_final_ts(symbol))
                    if hasattr(cm, "get_last_final_ts")
                    else int(cm.get_last_refresh_ms(symbol) or 0)
                )
            except Exception:
                last_final = 0
            if last_final <= 0:
                missing.append(
                    {"symbol": symbol, "reason": "unknown_latest_completed_1m"}
                )
                continue
            signature.append((symbol, int(last_final)))
        Passivbot._log_completed_candle_tail_gap_fallbacks(self, signature)
        return tuple(signature), missing

    def _completed_candle_health_now_ms(self) -> int:
        """Return the timebase used for completed-candle freshness checks.

        Real live bots use the default exchange time implementation, which is
        UTC wall time. Fake live overrides get_exchange_time() with scenario
        time, so historical replay does not look stale by wall-clock months.
        """
        try:
            now = int(self.get_exchange_time())
        except Exception:
            now = int(utc_ms())
        if now <= 0:
            now = int(utc_ms())
        return now

    def _active_candle_tail_gap_max_ms(self) -> int:
        """Maximum open-ended active 1m candle tail gap allowed before hard block."""
        raw_minutes = get_optional_live_value(
            getattr(self, "config", {}) or {},
            "max_active_candle_tail_gap_minutes",
            10,
        )
        try:
            minutes = float(raw_minutes)
        except (TypeError, ValueError):
            minutes = 10.0
        if not math.isfinite(minutes) or minutes <= 0.0:
            minutes = 10.0
        return max(ONE_MIN_MS, int(minutes * ONE_MIN_MS))

    def _completed_candle_tail_gap_fallback_signature(
        self, symbol: str, tf_report: dict
    ) -> tuple[bool, tuple, str]:
        """Allow bounded open-ended 1m tails to use the last real candle/EMA state.

        This is intentionally narrow: only a pure trailing gap after a known
        cached candle is allowed. Bounded historical gaps, absent candle history,
        and stale tails beyond the configured threshold still block planning.
        """
        if not isinstance(tf_report, dict):
            return False, tuple(), "missing_latest_completed_1m"
        if str(tf_report.get("timeframe") or "1m") != "1m":
            return False, tuple(), "missing_latest_completed_1m"
        if not bool(tf_report.get("open_tail_gap", False)):
            return False, tuple(), "missing_latest_completed_1m"
        last_cached_ts = tf_report.get("last_cached_ts")
        latest_expected_ts = tf_report.get("latest_expected_ts")
        if last_cached_ts is None or latest_expected_ts is None:
            return False, tuple(), "missing_latest_completed_1m"
        try:
            last_cached_i = int(last_cached_ts)
            latest_expected_i = int(latest_expected_ts)
        except Exception:
            return False, tuple(), "missing_latest_completed_1m"
        if last_cached_i <= 0 or latest_expected_i < last_cached_i:
            return False, tuple(), "missing_latest_completed_1m"
        missing_spans = tf_report.get("missing_spans") or []
        if len(missing_spans) != 1:
            return False, tuple(), "missing_latest_completed_1m"
        try:
            missing_start = int(missing_spans[0][0])
            missing_end = int(missing_spans[0][1])
        except Exception:
            return False, tuple(), "missing_latest_completed_1m"
        if missing_end != latest_expected_i or missing_start <= last_cached_i:
            return False, tuple(), "missing_latest_completed_1m"
        try:
            tail_age_ms = int(
                tf_report.get("tail_gap_age_ms")
                if tf_report.get("tail_gap_age_ms") is not None
                else max(0, latest_expected_i - last_cached_i)
            )
        except Exception:
            tail_age_ms = max(0, latest_expected_i - last_cached_i)
        max_tail_gap_ms = int(Passivbot._active_candle_tail_gap_max_ms(self))
        if tail_age_ms > max_tail_gap_ms:
            return False, tuple(), "active_candle_tail_gap_exceeded"
        return (
            True,
            (
                str(symbol),
                int(latest_expected_i),
                "tail_gap_fallback",
                int(last_cached_i),
                int(tail_age_ms),
            ),
            "",
        )

    def _active_tail_gap_projection_context(self, symbol: str) -> dict | None:
        """Return bounded open-tail projection context for one symbol, if allowed."""
        cm = getattr(self, "cm", None)
        if cm is None or not hasattr(cm, "get_completed_candle_health"):
            return None
        now = Passivbot._completed_candle_health_now_ms(self)
        report = cm.get_completed_candle_health(symbol, {"1m": 1}, now_ms=now)
        tf_report = (report.get("timeframes") or {}).get("1m") or {}
        if bool(report.get("ok")) and bool(tf_report.get("coverage_ok")):
            return None
        allowed, signature, reason = (
            Passivbot._completed_candle_tail_gap_fallback_signature(
                self, symbol, tf_report
            )
        )
        if not allowed:
            return None
        try:
            latest_expected = int(signature[1])
            last_cached = int(signature[3])
            tail_gap_age_ms = int(signature[4])
        except Exception:
            return None
        return {
            "symbol": str(symbol),
            "latest_expected_ts": latest_expected,
            "last_cached_ts": last_cached,
            "tail_gap_age_ms": tail_gap_age_ms,
            "tail_gap_candles": int(tf_report.get("tail_gap_candles") or 0),
            "max_tail_gap_ms": int(Passivbot._active_candle_tail_gap_max_ms(self)),
            "reason": reason or "open_tail_gap_projection",
        }

    def _log_completed_candle_tail_gap_fallbacks(
        self, signatures: Iterable[tuple]
    ) -> None:
        """Operator-visible batch log for bounded open-tail EMA projection."""
        try:
            fallbacks = [
                sig
                for sig in signatures
                if isinstance(sig, tuple)
                and len(sig) >= 5
                and sig[2] == "tail_gap_fallback"
            ]
            if not fallbacks:
                last_state = getattr(
                    self, "_completed_candle_tail_gap_last_state", None
                )
                if isinstance(last_state, dict) and last_state.get("active"):
                    previous_age_ms = int(last_state.get("max_age_ms") or 0)
                    previous_level = int(last_state.get("last_level", logging.DEBUG))
                    recovery_level = (
                        logging.INFO
                        if previous_age_ms > ONE_MIN_MS
                        or previous_level >= logging.WARNING
                        else logging.DEBUG
                    )
                    logging.log(
                        recovery_level,
                        "[candle] active tail gap recovered | previous_symbols=%s previous_max_tail_age=%.1fm action=resume_completed_candle_truth",
                        Passivbot._log_symbols(
                            tuple(last_state.get("symbols") or ()), limit=8
                        ),
                        float(previous_age_ms) / ONE_MIN_MS,
                    )
                self._completed_candle_tail_gap_last_state = {"active": False}
                return
            max_tail_gap_ms = int(Passivbot._active_candle_tail_gap_max_ms(self))
            parsed = []
            for sig in fallbacks:
                try:
                    parsed.append(
                        (
                            str(sig[0]),
                            int(sig[1]),
                            int(sig[3]),
                            int(sig[4]),
                        )
                    )
                except Exception:
                    continue
            if not parsed:
                return
            symbols = tuple(sorted({item[0] for item in parsed}))
            max_age_ms = max(item[3] for item in parsed)
            newest_expected = max(item[1] for item in parsed)
            oldest_real = min(item[2] for item in parsed)
            now_ms = utc_ms()
            age_bucket = int(max_age_ms // ONE_MIN_MS)
            last_state = getattr(self, "_completed_candle_tail_gap_last_state", None)
            if not isinstance(last_state, dict):
                last_state = {}
            last_info_ms = int(
                getattr(self, "_completed_candle_tail_gap_last_info_ms", 0) or 0
            )
            last_warning_ms = int(
                getattr(self, "_completed_candle_tail_gap_last_warning_ms", 0) or 0
            )
            near_limit = max_age_ms >= max(ONE_MIN_MS, int(max_tail_gap_ms * 0.8))
            first_active = not bool(last_state.get("active"))
            age_increased = age_bucket > int(last_state.get("age_bucket", -1) or -1)
            periodic_info = now_ms - last_info_ms >= 30 * 60 * 1000
            periodic_warning = now_ms - last_warning_ms >= 15 * 60 * 1000
            level = logging.DEBUG
            if near_limit and (first_active or age_increased or periodic_warning):
                level = logging.WARNING
                self._completed_candle_tail_gap_last_warning_ms = now_ms
                self._completed_candle_tail_gap_last_info_ms = now_ms
            elif max_age_ms > ONE_MIN_MS and (
                first_active or age_increased or periodic_info
            ):
                level = logging.INFO
                self._completed_candle_tail_gap_last_info_ms = now_ms
            self._completed_candle_tail_gap_last_state = {
                "active": True,
                "symbols": symbols,
                "age_bucket": age_bucket,
                "max_age_ms": max_age_ms,
                "newest_expected": newest_expected,
                "oldest_real": oldest_real,
                "last_level": level,
            }
            logging.log(
                level,
                "[candle] active tail gap EMA projection | symbols=%s count=%d expected=%s oldest_real=%s max_tail_age=%.1fm max=%.1fm action=project_open_tail_ema",
                Passivbot._log_symbols(symbols, limit=8),
                len(parsed),
                ts_to_date(newest_expected)[:19],
                ts_to_date(oldest_real)[:19],
                max_age_ms / ONE_MIN_MS,
                max_tail_gap_ms / ONE_MIN_MS,
            )
        except Exception as exc:
            logging.debug(
                "[candle] active tail-gap fallback log failed | error_type=%s",
                bounded_exception_type(exc),
            )

    def _staged_planner_precondition_state(
        self,
        *,
        include_market_snapshot: bool = True,
        symbols: Iterable[str] | None = None,
    ) -> tuple[bool, dict]:
        """Return staged planner input-completeness state for the current planning pass."""
        return planning_gates.staged_planner_precondition_state(
            self,
            include_market_snapshot=include_market_snapshot,
            symbols=symbols,
        )

    def _assert_staged_planner_preconditions(
        self,
        *,
        include_market_snapshot: bool = True,
        context: str = "planning",
        symbols: Iterable[str] | None = None,
    ) -> None:
        """Hard-fail before Rust planning if staged live inputs are incomplete."""
        return planning_gates.assert_staged_planner_preconditions(
            self,
            include_market_snapshot=include_market_snapshot,
            context=context,
            symbols=symbols,
        )

    def _staged_execution_ready_state(
        self,
        *,
        include_market_snapshot: bool = True,
        context: str = "planning",
        symbols: Iterable[str] | None = None,
    ) -> tuple[bool, dict]:
        """Return whether live execution may proceed without raising on transient staleness."""
        return planning_gates.staged_execution_ready_state(
            self,
            include_market_snapshot=include_market_snapshot,
            context=context,
            symbols=symbols,
        )

    def _format_staged_execution_defer_message(self, details: dict) -> str:
        """Return an operator-facing staged-defer summary."""
        return planning_gates.format_staged_execution_defer_message(self, details)

    def _handle_staged_execution_precondition_error(
        self, exc: RuntimeError
    ) -> tuple[bool, dict]:
        """Classify staged precondition failures as safe live-loop defers.

        Direct planner calls still fail loudly. The live execution loop can safely defer instead
        of consuming restart budget because no Rust planning result is executed from stale inputs.
        """
        return planning_gates.handle_staged_execution_precondition_error(self, exc)

    def _log_staged_execution_defer(
        self, details: dict, *, ordinary_discard: bool = False
    ) -> None:
        """Report a staged defer or an explicit ordinary discard."""
        return planning_gates.log_staged_execution_defer(
            self, details, ordinary_discard=ordinary_discard
        )

    async def _defer_staged_execution_cycle(
        self, details: dict, loop_start_ms: int
    ) -> None:
        """Skip trading for this loop while staged planner inputs settle."""
        return await planning_gates.defer_staged_execution_cycle(
            self, details, loop_start_ms
        )

    def _build_staged_planning_snapshot(
        self, symbols: Iterable[str], market_snapshots: dict[str, MarketSnapshot]
    ) -> PlanningSnapshot:
        """Capture and validate the exact staged data set handed to Rust."""
        return planning_gates.build_staged_planning_snapshot(
            self, symbols, market_snapshots
        )

    def _current_planning_snapshot_invalid_for_creations(
        self, symbols: Iterable[str]
    ) -> list[dict]:
        """Return reasons the current staged planning snapshot is unsafe for creations."""
        return planning_gates.current_planning_snapshot_invalid_for_creations(
            self, symbols
        )

    def add_new_order(self, order, source="WS"):
        """No-op placeholder; subclasses update open orders through REST synchronisation."""
        return  # only add new orders via REST in self.update_open_orders()

    def remove_order(self, order: dict, source="WS", reason="cancelled"):
        """No-op placeholder; subclasses remove open orders through REST synchronisation."""
        return  # only remove orders via REST in self.update_open_orders()

    def _summarize_order_update_batch(
        self, upd_list: list[dict]
    ) -> tuple[tuple, str, str]:
        """Return a compact, operator-facing summary for websocket order updates."""
        symbols = sorted(
            {
                str(symbol)
                for symbol in (
                    order.get("symbol") for order in upd_list if isinstance(order, dict)
                )
                if symbol
            }
        )
        statuses = sorted(
            {
                str(status).lower()
                for status in (
                    order.get("status") for order in upd_list if isinstance(order, dict)
                )
                if status
            }
        )
        status_set = set(statuses)
        if getattr(self, "exchange", None) == "weex":
            aliases = {"pending": "open", "canceling": "canceled"}
            status_set = {aliases.get(status, status) for status in statuses}
        if status_set == {"closed"}:
            cause = "fill_hint"
        elif status_set and status_set <= {"canceled", "cancelled"}:
            cause = "cancel_hint"
        elif status_set == {"open"}:
            cause = "open_hint"
        elif "open" in status_set and status_set & {"canceled", "cancelled"}:
            cause = "replace_hint"
        else:
            cause = "mixed_hint"
        symbol_preview = (
            Passivbot._log_symbols(symbols, limit=3) if symbols else "unknown"
        )
        status_preview = ",".join(statuses[:3]) if statuses else "unknown"
        if len(statuses) > 3:
            status_preview += f",+{len(statuses) - 3} more"
        key = (
            len(upd_list),
            tuple(symbols[:6]),
            len(symbols),
            tuple(statuses[:6]),
            len(statuses),
            cause,
        )
        msg = (
            "[ws] account refresh requested cause=%s events=%d symbols=%s statuses=%s"
        ) % (cause, len(upd_list), symbol_preview, status_preview)
        return key, msg, cause

    def _ws_order_update_is_self_echo(self, upd_list: list[dict]) -> bool:
        """Return True when a WS batch only confirms recent local creates/cancels."""
        if not upd_list or hsl_live.active_ordinary_create_wave(self) is not None:
            return False
        cancel_wave = hsl_live.active_ordinary_cancel_wave(self)
        scope_wave = hsl_live.active_ordinary_scope_wave(self)
        recognized = 0
        for order in upd_list:
            if not isinstance(order, dict):
                return False
            if order.get("_pb_order_update_requires_authoritative_refresh") is True:
                return False
            # A self-echo cannot report a fill; one with fill evidence needs
            # full account and fill confirmation.
            if self._cancel_result_requires_full_authoritative_confirmation(order):
                return False
            if scope_wave is not None and executor.write_reply_reports_fill_or_conflict(order):
                return False
            status = str(order.get("status") or "").lower()
            if getattr(self, "exchange", None) == "weex" and status in {"pending", "canceling"}:
                # Provisional rows must share an identity with a recorded write,
                # or exactly echo a create whose reply is still being recorded.
                if cancel_wave is not None:
                    return False
                if status == "pending":
                    matched = reconciler.order_matches_local_write_identity(
                        self, order, "recent_order_executions"
                    ) or reconciler.order_matches_inflight_create(self, order)
                else:
                    matched = reconciler.order_matches_local_write_identity(
                        self, order, "recent_order_cancellations"
                    )
                if not matched:
                    return False
                recognized += 1
                continue
            if status == "open":
                if scope_wave is not None:
                    if scope_wave.action != "create" or not reconciler.order_matches_inflight_create(
                        self, order
                    ):
                        return False
                elif cancel_wave is not None or not (
                    self.order_matches_recent_execution(order)
                    or reconciler.order_matches_inflight_create(self, order)
                ):
                    return False
                recognized += 1
                continue
            if status in ("canceled", "cancelled"):
                if scope_wave is not None and (
                    scope_wave.action != "cancel"
                    or not any(
                        order.get("symbol") == submitted["symbol"]
                        and reconciler.extract_order_exchange_id(order) == str(submitted["id"])
                        and not reconciler.write_reply_conflicts_with_target(submitted, order)
                        for submitted in scope_wave.submitted
                    )
                ):
                    return False
                if cancel_wave is not None and (
                    not cancel_wave.matches_submission(order)
                    or not self.cca.ordinary_cancel_echo_has_no_fill(order)
                ):
                    return False
                if not self.order_matches_bot_cancellation(order):
                    return False
                recognized += 1
                continue
            return False
        return recognized == len(upd_list)

    def handle_order_update(self, upd_list):
        """Mark the execution loop dirty when websocket order updates arrive."""
        if upd_list:
            _log_key = None
            _log_msg = None
            _cause = None
            _symbols = sorted(
                {
                    str(order.get("symbol") or "")
                    for order in upd_list
                    if isinstance(order, dict) and order.get("symbol")
                }
            )
            # Provisional venue states are useful console hints. They still require
            # the authoritative refresh that resolves the final order state.
            provisional = getattr(self, "exchange", None) == "weex" and any(
                isinstance(order, dict) and str(order.get("status", "")).lower() in {"pending", "canceling"}
                for order in upd_list
            )
            self_echo = self._ws_order_update_is_self_echo(upd_list)
            if provisional or not self_echo:
                _log_key, _log_msg, _cause = self._summarize_order_update_batch(
                    upd_list
                )
                now = time.time()
                last_log_key = getattr(self, "_ws_order_update_last_log_key", None)
                last_log_ts = float(
                    getattr(self, "_ws_order_update_last_log_ts", 0.0) or 0.0
                )
                if _log_key != last_log_key or now - last_log_ts >= 5.0:
                    presentation_echo = self_echo or ws_presentation_self_echo(self, upd_list)
                    routine_hint = not provisional and _cause in {"open_hint", "cancel_hint", "replace_hint"}
                    (logging.debug if presentation_echo or routine_hint else logging.info)(_log_msg)
                    self._ws_order_update_last_log_key = _log_key
                    self._ws_order_update_last_log_ts = now
            if not self_echo:
                self._mark_account_critical_state_dirty(
                    reason=f"order_ws_{_cause or 'update'}",
                    symbols=_symbols,
                    source="order_ws",
                )
            elif provisional:
                # A provisional self-echo of a fill-free local write only needs
                # fresh open orders to resolve its final venue state.
                min_epoch = int(self._ensure_freshness_ledger().epoch) + 1
                self._request_authoritative_confirmation(
                    executor.OPEN_ORDER_CONFIRMATION_SURFACES, min_epoch=min_epoch
                )
                self.execution_scheduled = True
            else:
                self.execution_scheduled = True
        return

    async def handle_balance_update(self, source="REST"):
        if not hasattr(self, "_previous_balance_raw"):
            self._previous_balance_raw = 0.0
        if not hasattr(self, "_previous_balance_snapped"):
            self._previous_balance_snapped = 0.0
        balance_raw = self.get_raw_balance()
        balance_snapped = self.get_hysteresis_snapped_balance()
        composition = getattr(self, "_balance_composition", None)
        observation = (balance_raw, balance_snapped, balance_composition_signature(composition))
        previous = getattr(self, "_balance_update_observation", None)
        if previous is None:
            previous = self._balance_update_observation = (
                self._previous_balance_raw,
                self._previous_balance_snapped,
                None,
            )
        balance_changed = (
            balance_raw != self._previous_balance_raw
            or balance_snapped != self._previous_balance_snapped
        )
        try:
            if balance_observation_changed(previous, observation):
                equity = balance_raw + (await self.calc_upnl_sum())
                self._monitor_last_equity = float(equity)
                if (
                    balance_delta_is_material(previous[1], balance_snapped)
                    and not Passivbot._live_event_console_available(self)
                ):
                    composition_sample = format_balance_composition_sample(composition)
                    logging.info(
                        "[balance] raw %.6f -> %.6f | snap %.6f -> %.6f | equity: %.4f source: %s%s",
                        previous[0],
                        balance_raw,
                        previous[1],
                        balance_snapped,
                        equity,
                        source,
                        f" assets={composition_sample}" if composition_sample else "",
                    )
                self._monitor_record_event(
                    "account.balance",
                    ("account", "balance"),
                    {
                        "previous_balance_raw": float(previous[0]),
                        "balance_raw": float(balance_raw),
                        "previous_balance_snapped": float(previous[1]),
                        "balance_snapped": float(balance_snapped),
                        "equity": float(equity),
                        "source": str(source),
                    },
                )
                emit_balance_changed = getattr(
                    self, "_emit_balance_changed_event", None
                )
                if callable(emit_balance_changed):
                    emit_balance_changed(
                        previous_balance_raw=float(previous[0]),
                        balance_raw=float(balance_raw),
                        previous_balance_snapped=float(previous[1]),
                        balance_snapped=float(balance_snapped),
                        equity=float(equity),
                        source=str(source),
                        balance_composition=composition,
                    )
                self._balance_update_observation = observation
        except Exception as e:
            if not self._log_noncritical_market_snapshot_error("balance equity diagnostics", e):
                logging.error(
                    "[balance] equity diagnostics failed | "
                    "error_type=%s action=preserve_balance_anchors_and_schedule",
                    bounded_exception_type(e),
                )
        finally:
            self._previous_balance_raw = balance_raw
            self._previous_balance_snapped = balance_snapped
            if balance_changed:
                self.execution_scheduled = True

    @staticmethod
    def _is_market_snapshot_error(exc: Exception) -> bool:
        msg = str(exc)
        return (
            "[market]" in msg
            or "market snapshot" in msg
            or "live market snapshots" in msg
        )

    def _log_noncritical_market_snapshot_error(
        self, context: str, exc: Exception
    ) -> bool:
        if not self._is_market_snapshot_error(exc):
            return False
        emit_market_snapshot_event = getattr(
            self, "_emit_market_snapshot_diagnostic_skipped_event", None
        )
        event_emitted = False
        if callable(emit_market_snapshot_event):
            try:
                event_emitted = bool(
                    emit_market_snapshot_event(context=context, error=exc)
                )
            except Exception as event_exc:
                logging.debug(
                    "[event] failed to emit market snapshot diagnostic skipped event error_type=%s",
                    bounded_exception_type(event_exc),
                )
        if not (
            event_emitted
            and Passivbot._market_snapshot_diagnostic_structured_console_available(self)
        ):
            logging.warning(
                "%s",
                format_market_snapshot_diagnostic_console(
                    context=context,
                    error_type=bounded_exception_type(exc),
                    cycle_id=Passivbot._current_live_event_cycle_id(self),
                ),
            )
        return True

    async def calc_upnl_sum(self):
        """Compute unrealised PnL across fetched positions using latest prices."""
        upnl_sum = 0.0
        last_prices = await self._get_live_last_prices(
            set([x["symbol"] for x in self.fetched_positions]),
            max_age_ms=60_000,
            context="upnl",
        )
        for elm in self.fetched_positions:
            try:
                upnl = calc_pnl(
                    elm["position_side"],
                    elm["price"],
                    last_prices[elm["symbol"]],
                    elm["size"],
                    self.inverse,
                    self.c_mults[elm["symbol"]],
                )
                if upnl:
                    upnl_sum += upnl
            except Exception as e:
                logging.error(
                    "[balance] upnl calculation failed error_type=%s action=return_zero",
                    bounded_exception_type(e),
                )
                return 0.0
        return upnl_sum

    async def init_pnls(self):
        """Initialize FillEventsManager for PnL tracking."""
        if self._pnls_initialized:
            return

        init_started_ms = utc_ms()
        try:
            logging.debug("[fills] initializing FillEventsManager")

            # Extract symbol pool from config
            symbol_pool = _extract_symbol_pool(self.config, None)

            # Build the fetcher for this bot
            fetcher = _build_fetcher_for_bot(self, symbol_pool)

            # Create the FillEventsManager with its own cache path
            cache_path = Path(f"caches/fill_events/{self.exchange}/{self.user}")

            self._pnls_manager = FillEventsManager(
                exchange=self.exchange,
                user=self.user,
                fetcher=fetcher,
                cache_path=cache_path,
                runtime_identity=self.runtime_identity.to_dict(),
                **fee_policy_kwargs_from_config(self.config),
            )

            doctor_mode = (
                str(os.getenv("PASSIVBOT_FILL_EVENTS_DOCTOR", "")).strip().lower()
            )
            doctor_disabled = doctor_mode in (
                "0",
                "false",
                "off",
                "disable",
                "disabled",
            )

            def emit_fill_cache_doctor_event(
                *,
                reason_code: str,
                refresh_mode: str,
                report: dict | None = None,
                status: str = "succeeded",
                level: str = "debug",
                doctor_action: str | None = None,
                doctor_mode_value: str | None = None,
                auto_repair: bool | None = None,
                start_ms: int | None = None,
                end_ms: int | None = None,
                history_scope: str | None = None,
                quarantine_created: bool | None = None,
                quarantine_reason: str | None = None,
            ) -> None:
                report_data = report or {}
                self._emit_fills_refresh_summary_event(
                    source="startup",
                    refresh_mode=refresh_mode,
                    status=status,
                    reason_code=reason_code,
                    elapsed_ms=int(max(0, utc_ms() - init_started_ms)),
                    history_scope=history_scope,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    doctor_mode=doctor_mode_value,
                    doctor_action=doctor_action,
                    auto_repair=auto_repair,
                    anomaly_events=report_data.get("anomaly_events"),
                    repaired=report_data.get("repaired"),
                    degraded_events_after=report_data.get("degraded_events_after"),
                    legacy_files_quarantined=report_data.get(
                        "legacy_files_quarantined"
                    ),
                    quarantine_created=quarantine_created,
                    quarantine_reason=quarantine_reason,
                    level=level,
                )

            async def rebuild_fill_cache_from_lookback() -> None:
                observed_at_ms = int(self.get_exchange_time())
                lookback = self._pnl_history_acquisition_lookback(observed_at_ms)
                age_limit = lookback.fill_cache_age_limit_ms(observed_at_ms)
                start_ms = None if age_limit is None else int(age_limit)
                history_scope = "all" if lookback.is_all else "window"
                logging.warning(
                    "[fills] rebuilding fill-event cache after legacy contract quarantine | start=%s scope=%s",
                    ts_to_date(start_ms)[:19] if start_ms is not None else "all",
                    history_scope,
                )
                emit_fill_cache_doctor_event(
                    reason_code=ReasonCodes.FILL_CACHE_REBUILD_STARTED,
                    refresh_mode="cache_rebuild",
                    start_ms=start_ms,
                    end_ms=None,
                    history_scope=history_scope,
                )
                observation = (
                    {"observed_at_ms": observed_at_ms}
                    if getattr(self._pnls_manager, "bitget_uta_history", False) is True
                    else {}
                )
                await self._pnls_manager.refresh(start_ms=start_ms, end_ms=None, **observation)
                cache = getattr(self._pnls_manager, "cache", None)
                mark_covered_start = getattr(cache, "mark_covered_start", None)
                if start_ms is not None and callable(mark_covered_start):
                    mark_covered_start(int(start_ms))
                self._pnls_manager.set_history_scope(history_scope)

            # Load cached events
            try:
                await self._pnls_manager.ensure_loaded()
            except FillEventCacheContractError:
                if doctor_disabled:
                    raise
                report = await self._pnls_manager.run_doctor(auto_repair=True)
                doctor_action = str(report.get("action") or "")
                if (
                    not doctor_action
                    and self.exchange == "kucoin"
                    and "degraded_events_after" in report
                ):
                    doctor_action = "continue_with_degraded_kucoin_repairs"
                logging.info(
                    "[fills-doctor] startup legacy cache report anomalies=%s repaired=%s action=%s mode=%s",
                    report.get("anomaly_events", 0),
                    report.get("repaired", False),
                    doctor_action,
                    doctor_mode or "auto",
                )
                emit_fill_cache_doctor_event(
                    reason_code=ReasonCodes.FILL_CACHE_DOCTOR_REPORT,
                    refresh_mode="doctor",
                    report=report,
                    doctor_action=doctor_action,
                    doctor_mode_value=doctor_mode or "auto",
                    auto_repair=True,
                )
                if report.get("repaired", False):
                    if doctor_action == "quarantine_legacy_files":
                        emit_fill_cache_doctor_event(
                            reason_code=ReasonCodes.FILL_CACHE_QUARANTINED,
                            refresh_mode="cache_quarantine",
                            report=report,
                            status="succeeded",
                            level="warning",
                            quarantine_created=bool(
                                report.get("legacy_files_quarantined", 0) or 0
                            ),
                            quarantine_reason="legacy_pnl_contract",
                        )
                        await rebuild_fill_cache_from_lookback()
                elif self.exchange == "kucoin" and "degraded_events_after" in report:
                    logging.warning(
                        "[fills-doctor] startup KuCoin repair left %s degraded fill(s); continuing with current cache for refresh/enrichment",
                        report.get("degraded_events_after", 0),
                    )
                else:
                    quarantine_path = self._pnls_manager.quarantine_cache_for_rebuild(
                        reason="legacy_pnl_contract"
                    )
                    logging.warning(
                        "[fills] quarantined legacy fill-event cache for rebuild | exchange=%s user=%s backup=%s",
                        self.exchange,
                        self.user,
                        quarantine_path or "none",
                    )
                    emit_fill_cache_doctor_event(
                        reason_code=ReasonCodes.FILL_CACHE_QUARANTINED,
                        refresh_mode="cache_quarantine",
                        status="succeeded",
                        level="warning",
                        quarantine_created=quarantine_path is not None,
                        quarantine_reason="legacy_pnl_contract",
                    )
                    await rebuild_fill_cache_from_lookback()

            # Bybit cache doctor runs by default on startup to self-heal known duplicate-fill issues.
            if self.exchange == "bybit":
                if not doctor_disabled:
                    auto_repair = doctor_mode not in ("check", "scan", "detect")
                    report = await self._pnls_manager.run_doctor(
                        auto_repair=auto_repair
                    )
                    logging.info(
                        "[fills-doctor] startup report anomalies=%s repaired=%s mode=%s",
                        report.get("anomaly_events", 0),
                        report.get("repaired", False),
                        doctor_mode or ("repair" if auto_repair else "check"),
                    )
                    emit_fill_cache_doctor_event(
                        reason_code=ReasonCodes.FILL_CACHE_DOCTOR_REPORT,
                        refresh_mode="doctor",
                        report=report,
                        doctor_mode_value=doctor_mode
                        or ("repair" if auto_repair else "check"),
                        auto_repair=auto_repair,
                    )
            elif doctor_mode:
                auto_repair = doctor_mode in (
                    "1",
                    "true",
                    "yes",
                    "repair",
                    "fix",
                    "auto",
                )
                report = await self._pnls_manager.run_doctor(auto_repair=auto_repair)
                logging.info(
                    "[fills-doctor] startup report anomalies=%s repaired=%s mode=%s",
                    report.get("anomaly_events", 0),
                    report.get("repaired", False),
                    doctor_mode,
                )
                emit_fill_cache_doctor_event(
                    reason_code=ReasonCodes.FILL_CACHE_DOCTOR_REPORT,
                    refresh_mode="doctor",
                    report=report,
                    doctor_mode_value=doctor_mode,
                    auto_repair=auto_repair,
                )

            cached_count = len(self._pnls_manager._events)
            logging.info("[fills] cache ready: %d cached events loaded", cached_count)
            history_scope = None
            try:
                get_history_scope = getattr(
                    self._pnls_manager, "get_history_scope", None
                )
                if callable(get_history_scope):
                    history_scope = get_history_scope()
            except Exception as exc:
                logging.debug(
                    "[event] failed to read fill-cache history scope | error_type=%s",
                    bounded_exception_type(exc),
                )
            self._emit_fills_refresh_summary_event(
                source="startup",
                refresh_mode="cache_load",
                status="succeeded",
                reason_code=ReasonCodes.FILL_CACHE_READY,
                elapsed_ms=int(max(0, utc_ms() - init_started_ms)),
                history_scope=history_scope,
                event_count_after=cached_count,
                level="debug",
            )

            self._pnls_initialized = True

        except Exception as e:
            logging.error(
                "Failed to initialize FillEventsManager | error_type=%s status=%s code=%s",
                bounded_exception_type(e),
                bounded_exception_status(e) or "-",
                bounded_exception_code(e) or "-",
            )
            raise

    async def update_pnls(
        self,
        *,
        source: str = "direct",
        since_ms: Optional[int] = None,
        prove_hsl_window: bool = False,
        fallback_since_ms: Optional[int] = None,
    ):
        """Fetch latest fills using FillEventsManager and update the cache."""
        self._last_fill_refresh_retry_after_seconds = 0.0
        if self.stop_signal_received:
            self._last_fill_refresh_block_reason = None
            return False

        if not hasattr(self, "_pnls_refresh_lock"):
            self._pnls_refresh_lock = asyncio.Lock()
        async with self._pnls_refresh_lock:
            return await self._update_pnls_locked(
                source=source,
                since_ms=since_ms,
                prove_hsl_window=prove_hsl_window,
                fallback_since_ms=fallback_since_ms,
            )

    async def _update_pnls_locked(
        self,
        *,
        source: str = "direct",
        since_ms: Optional[int] = None,
        prove_hsl_window: bool = False,
        fallback_since_ms: Optional[int] = None,
    ):
        """Fetch latest fills while holding the fill-cache single-flight lock."""
        self._last_fill_refresh_retry_after_seconds = 0.0
        if self.stop_signal_received:
            self._last_fill_refresh_block_reason = None
            return False
        from live import position_fill_sync

        if not position_fill_sync.fetch_ready(self):
            self._last_fill_refresh_block_reason = "position_fill_settling"
            return False
        self._last_fill_refresh_block_reason = None
        self._last_fill_refresh_hsl_window_attempted = True
        fill_refresh_attempt_generation = (
            max(
                int(getattr(self, "_trailing_fill_refresh_started_generation", 0) or 0),
                int(getattr(self, "_trailing_fill_fetch_generation", 0) or 0),
                int(getattr(self, "_trailing_fill_refresh_generation", 0) or 0),
            )
            + 1
        )
        self._trailing_fill_refresh_started_generation = fill_refresh_attempt_generation
        refresh_started_ms = utc_ms()
        ledger = self._ensure_freshness_ledger()
        position_observation = ledger.surfaces["positions"]
        hsl_fill_observation = (
            (ledger.epoch, position_observation.revision)
            if position_observation.epoch == ledger.epoch
            else None
        )
        self._hsl_fill_tail_observation = None
        # Factual acquisition interval for the hsl estimator. A local cache
        # read, skipped fetch or failed attempt cannot renew this observation.
        # It is not a readiness certificate or a persisted trading decision.
        self._hsl_fill_capture_interval = None
        fill_capture_interval = None
        refresh_mode = "unknown"
        overlap_minutes: Optional[float] = None
        before_events_count = 0
        coverage_status: dict[str, Any] = {}
        post_refresh_coverage_status: dict[str, Any] = {}
        lookback_config_value = None
        enriched_events: list[tuple[object, object]] = []
        new_events: list[object] = []
        seen_new_source_ids: set[str] = set()
        account_confirmation_requested = False
        refresh_work = None

        def request_account_confirmation() -> None:
            nonlocal account_confirmation_requested
            if account_confirmation_requested:
                return
            self._request_authoritative_confirmation(ACCOUNT_SURFACES)
            account_confirmation_requested = True

        def flush_enriched_events() -> list[tuple[object, object]]:
            return []

        def flush_new_fill_events() -> list[object]:
            return []

        async def refresh_evidence(operation, *, confirms_tail=True, **kwargs):
            nonlocal fill_capture_interval, refresh_work
            started_ms = int(utc_ms())
            sync = position_fill_sync.state(self)
            if not sync.fetch_ready():
                raise position_fill_sync.Settling()
            receipt = sync.begin_fetch()
            try:
                result = await operation(**kwargs)
                if result is False:
                    raise position_fill_sync.FetchSkipped()
                refresh_work = result if isinstance(result, FillRefreshWork) else None
                if confirms_tail:
                    sync.finish_fetch(receipt)
                fill_capture_interval = (
                    (
                        started_ms
                        if fill_capture_interval is None
                        else fill_capture_interval[0]
                    ),
                    int(utc_ms()),
                )
                return result
            except ValueError as exc:
                if source != "hsl_emergency":
                    raise
                # Only fetched-fill parsing belongs to this optional boundary.
                # Configuration parsing and unrelated orchestration errors remain
                # outside it and retain their normal propagation policy.
                raise state_refresh.AuthoritativeSurfaceUnavailable(
                    "fills", "optional fill refresh returned unusable evidence"
                ) from exc

        await self.init_pnls()  # will do nothing if already initiated

        if self._pnls_manager is None:
            return False

        try:
            # Acquisition/coverage is separate from exponential risk memory.
            exchange_time_ms = self.get_exchange_time()
            lookback = self._pnl_history_acquisition_lookback(exchange_time_ms)
            lookback_config_value = lookback.display_value
            pnl_age_limit = lookback.fill_cache_age_limit_ms(exchange_time_ms)
            pnl_required, required_pnl_start_ms = self._required_pnl_history_start_ms(
                exchange_time_ms,
                pnl_start_ms=pnl_age_limit,
            )

            def scoped_pnl_events(
                events: list,
                now_ms: int,
                required: bool,
                start_ms: Optional[int],
            ) -> list:
                return self._required_pnl_events(
                    events,
                    now_ms,
                    pnl_start_ms=pnl_age_limit,
                    required=required,
                    required_start_ms=start_ms,
                )

            coverage_required, age_limit = self._required_fill_history_start_ms(
                exchange_time_ms,
                pnl_start_ms=pnl_age_limit,
            )

            handled_enrichment_keys: set[str] = set()

            def event_identity_keys(event: object) -> set[str]:
                keys = {
                    f"source:{str(value)}"
                    for value in getattr(event, "source_ids", None) or ()
                    if value
                }
                event_id = str(getattr(event, "id", "") or "")
                if event_id:
                    keys.add(f"id:{event_id}")
                return keys

            def event_structure(event: object) -> tuple[object, ...]:
                raw_source_ids = getattr(event, "source_ids", None)
                if raw_source_ids:
                    if len(raw_source_ids) == 1:
                        first_sid = raw_source_ids[0]
                        source_ids = (str(first_sid),) if first_sid else ()
                    else:
                        source_ids = tuple(
                            sorted(str(value) for value in raw_source_ids if value)
                        )
                else:
                    source_ids = ()
                if not source_ids:
                    event_id = str(getattr(event, "id", "") or "")
                    source_ids = (event_id,) if event_id else ()
                return (
                    source_ids,
                    getattr(event, "timestamp", None),
                    getattr(event, "symbol", None),
                    getattr(event, "side", None),
                    getattr(event, "qty", None),
                    getattr(event, "price", None),
                    getattr(event, "pb_order_type", None),
                    getattr(event, "position_side", None),
                    getattr(event, "client_order_id", None),
                    getattr(event, "psize", None),
                    getattr(event, "pprice", None),
                    getattr(event, "c_mult", None),
                )

            def index_existing_fills(events: list):
                by_id: dict[str, tuple[tuple[object, ...], object | None]] = {}
                by_source_id: dict[str, tuple[tuple[object, ...], object | None]] = {}
                existing_source_ids: set[str] = set()
                for event in events:
                    pnl_source = str(getattr(event, "pnl_source", "") or "").lower()
                    needs_enrichment = fill_event_pnl_pending(
                        event
                    ) or pnl_source.startswith("synthetic_")
                    summary = (event_structure(event), event if needs_enrichment else None)
                    event_id = getattr(event, "id", None)
                    if event_id:
                        by_id[str(event_id)] = summary
                    source_ids = getattr(event, "source_ids", None)
                    if source_ids:
                        for value in source_ids:
                            if value:
                                source_id = str(value)
                                existing_source_ids.add(source_id)
                                by_source_id[source_id] = summary
                    elif event_id:
                        sid = str(event_id)
                        existing_source_ids.add(event_id)
                        by_source_id[sid] = summary
                return by_id, by_source_id, existing_source_ids

            def collect_enriched_events() -> list[tuple[object, object]]:
                transitions: list[tuple[object, object]] = []
                structural_transition = False
                for current in self._pnls_manager.get_events():
                    current_keys = event_identity_keys(current)
                    summary = existing_by_id.get(str(getattr(current, "id", "") or ""))
                    if summary is None:
                        for source_id in getattr(current, "source_ids", None) or ():
                            summary = existing_by_source_id.get(str(source_id))
                            if summary is not None:
                                break
                    if summary is None:
                        continue
                    previous_structure, previous = summary
                    # Completed rows can also be corrected under the same
                    # identity. Their changed structure requires a new account
                    # observation before optional HSL evidence can consume it.
                    if previous_structure != event_structure(current):
                        structural_transition = True
                    if (
                        previous is not None
                        and not current_keys & handled_enrichment_keys
                        and not fill_event_pnl_pending(current)
                        and not FillEventsManager.synthetic_pnl_events([current])
                    ):
                        transitions.append((previous, current))
                        handled_enrichment_keys.update(current_keys)
                if transitions:
                    self._log_enriched_fill_events(transitions)
                    enriched_events.extend(transitions)
                if structural_transition:
                    request_account_confirmation()
                return transitions

            def collect_new_fill_events() -> list[object]:
                batch_new_events: list[object] = []
                batch_mixed_source_confirmation = False
                for ev in self._pnls_manager.get_events():
                    src_ids = getattr(ev, "source_ids", None)
                    if src_ids:
                        src_ids = [str(x) for x in src_ids if x]
                    else:
                        src_ids = [ev.id] if getattr(ev, "id", None) else []
                    if not src_ids:
                        continue
                    unseen_source_ids = [
                        src_id
                        for src_id in src_ids
                        if src_id not in existing_source_ids
                        and src_id not in seen_new_source_ids
                    ]
                    if not unseen_source_ids:
                        continue
                    has_known_source = any(
                        src_id in existing_source_ids or src_id in seen_new_source_ids
                        for src_id in src_ids
                    )
                    seen_new_source_ids.update(unseen_source_ids)
                    if has_known_source:
                        batch_mixed_source_confirmation = True
                        continue
                    batch_new_events.append(ev)
                if batch_new_events:
                    self._log_new_fill_events(batch_new_events)
                    new_events.extend(batch_new_events)
                if batch_new_events or batch_mixed_source_confirmation:
                    request_account_confirmation()
                return batch_new_events

            # Check whether the cache proves the configured fill-history
            # lookback before fill-dependent planning.
            before_proof_digest = getattr(
                getattr(self._pnls_manager, "_empty_refresh_proof", None), "digest", None
            )
            events = self._pnls_manager.get_events()
            before_events_count = len(events)
            existing_by_id, existing_by_source_id, existing_source_ids = index_existing_fills(
                events
            )
            flush_enriched_events = collect_enriched_events
            flush_new_fill_events = collect_new_fill_events
            has_degraded_pnl = bool(
                FillEventsManager.degraded_pnl_events(
                    scoped_pnl_events(
                        events, exchange_time_ms, pnl_required, required_pnl_start_ms
                    )
                )
            )
            del events
            if coverage_required:
                coverage_status = self._fill_history_coverage_status(
                    start_ms=age_limit,
                    end_ms=exchange_time_ms,
                )
                coverage_ready = bool(coverage_status.get("ready", False))
            else:
                coverage_status = {
                    "ready": True,
                    "reason": "historical_coverage_not_required",
                    "history_scope": "recent",
                    "covered_start_ms": 0,
                    "oldest_event_ts": 0,
                }
                coverage_ready = True
            needs_full_refresh = (
                coverage_required and age_limit is None and not coverage_ready
            )
            needs_lookback_refresh = (
                coverage_required and age_limit is not None and not coverage_ready
            )
            fill_fetch_completed = False
            degraded_repair_attempted = False
            history_scope = str(coverage_status.get("history_scope", "unknown"))
            repair_degraded = getattr(
                self._pnls_manager, "refresh_degraded_pnl_events", None
            )
            if (
                pnl_required
                and coverage_ready
                and has_degraded_pnl
                and callable(repair_degraded)
            ):
                degraded_repair_attempted = True
                try:
                    await refresh_evidence(
                        repair_degraded,
                        confirms_tail=False,
                        start_ms=(
                            None
                            if required_pnl_start_ms is None
                            else int(required_pnl_start_ms)
                        ),
                        end_ms=int(self.get_exchange_time()),
                    )
                finally:
                    flush_enriched_events()
            if needs_full_refresh:
                cache_key = "_fills_full_refresh_logged"
                if not getattr(self, cache_key, False):
                    setattr(self, cache_key, True)
                    logging.debug(
                        "[fills] Cache history scope %s is narrower than requested full history; doing full refresh",
                        history_scope,
                    )

            if needs_full_refresh:
                # Full refresh with proper lookback window
                refresh_mode = "full"
                await refresh_evidence(
                    self._pnls_manager.refresh,
                    start_ms=None if age_limit is None else int(age_limit),
                    end_ms=None,
                )
                fill_fetch_completed = True
                cache = getattr(self._pnls_manager, "cache", None)
                mark_covered_start = getattr(cache, "mark_covered_start", None)
                if age_limit is not None and callable(mark_covered_start):
                    mark_covered_start(int(age_limit))
                self._pnls_manager.set_history_scope(
                    "all" if lookback.is_all else "window"
                )
            elif needs_lookback_refresh:
                refresh_mode = "lookback_bootstrap"
                logging.info(
                    "[fills] proving fill-history lookback before fill-dependent planning | "
                    "start=%s scope=%s covered_start=%s reason=%s",
                    ts_to_date(age_limit)[:19] if age_limit is not None else "all",
                    history_scope,
                    int(coverage_status.get("covered_start_ms", 0) or 0),
                    str(coverage_status.get("reason", "unknown")),
                )
                refresh_for_lookback = getattr(
                    self._pnls_manager, "refresh_for_lookback", None
                )
                if age_limit is not None and callable(refresh_for_lookback):
                    observation = (
                        {"observed_at_ms": exchange_time_ms}
                        if getattr(self._pnls_manager, "bitget_uta_history", False) is True
                        else {}
                    )
                    fill_fetch_completed = bool(
                        await refresh_evidence(
                            refresh_for_lookback, start_ms=int(age_limit), **observation
                        )
                    )
                else:
                    await refresh_evidence(
                        self._pnls_manager.refresh,
                        start_ms=None if age_limit is None else int(age_limit),
                        end_ms=None,
                    )
                    fill_fetch_completed = True
                    cache = getattr(self._pnls_manager, "cache", None)
                    mark_covered_start = getattr(cache, "mark_covered_start", None)
                    if age_limit is not None and callable(mark_covered_start):
                        mark_covered_start(int(age_limit))
                self._pnls_manager.set_history_scope("window")
                if (
                    prove_hsl_window
                    and age_limit is not None
                    and hsl_live.runtime.enabled(self)
                    and hsl_live.runtime.history_start_ms(self, exchange_time_ms)
                    < int(age_limit)
                ):
                    self._last_fill_refresh_hsl_window_attempted = False
            else:
                # Incremental refresh
                pending = dict(
                    getattr(self, "_authoritative_pending_confirmations", {}) or {}
                )
                confirmation_refresh = "fills" in pending
                refresh_mode = (
                    "incremental_confirm"
                    if confirmation_refresh
                    else "incremental_recent"
                )
                overlap_minutes_key = (
                    "fills_confirmation_overlap_minutes"
                    if confirmation_refresh
                    else "fills_recent_overlap_minutes"
                )
                overlap_minutes = float(
                    get_optional_live_value(
                        self.config,
                        overlap_minutes_key,
                        60.0 if confirmation_refresh else 10.0,
                    )
                )
                overlap_minutes = max(0.0, overlap_minutes)
                effective_since_ms = since_ms
                if (
                    effective_since_ms is None
                    and prove_hsl_window
                    and hsl_live.runtime.enabled(self)
                ):
                    hsl_start_ms = hsl_live.runtime.history_start_ms(
                        self, exchange_time_ms
                    )
                    if not self._fill_history_coverage_status(
                        start_ms=hsl_start_ms,
                        end_ms=exchange_time_ms,
                    ).get("ready", False):
                        effective_since_ms = hsl_start_ms
                if effective_since_ms is None and fallback_since_ms is not None:
                    effective_since_ms = fallback_since_ms
                if effective_since_ms is not None:
                    refresh_mode = "incremental_bounded"
                    bounded_start_ms = max(0, int(effective_since_ms))
                    refresh_for_lookback = getattr(
                        self._pnls_manager, "refresh_for_lookback", None
                    )
                    observation = (
                        {"observed_at_ms": exchange_time_ms}
                        if getattr(self._pnls_manager, "bitget_uta_history", False) is True
                        else {}
                    )
                    if bounded_start_ms > 0 and callable(refresh_for_lookback):
                        lookback_kwargs = dict(observation)
                        if isinstance(self._pnls_manager, FillEventsManager):
                            lookback_kwargs["last_refresh_overlap_ms"] = int(
                                overlap_minutes * 60 * 1000
                            )
                        fill_fetch_completed = bool(
                            await refresh_evidence(
                                refresh_for_lookback,
                                start_ms=bounded_start_ms,
                                **lookback_kwargs,
                            )
                        )
                    else:
                        await refresh_evidence(
                            self._pnls_manager.refresh,
                            start_ms=bounded_start_ms,
                            end_ms=None,
                            **observation,
                        )
                        fill_fetch_completed = True
                        if bounded_start_ms > 0:
                            cache = getattr(self._pnls_manager, "cache", None)
                            mark_covered_start = getattr(cache, "mark_covered_start", None)
                            if callable(mark_covered_start):
                                mark_covered_start(bounded_start_ms)
                    if bounded_start_ms > 0 and fill_fetch_completed:
                        current_scope = str(
                            self._pnls_manager.get_history_scope() or "unknown"
                        ).lower()
                        if current_scope == "unknown" and self._fill_history_coverage_status(
                            start_ms=bounded_start_ms,
                            end_ms=exchange_time_ms,
                        ).get("ready", False):
                            self._pnls_manager.set_history_scope("window")
                else:
                    has_refresh_checkpoint = False
                    if not coverage_required and before_events_count == 0:
                        cache = getattr(self._pnls_manager, "cache", None)
                        load_metadata = getattr(cache, "load_metadata", None)
                        if callable(load_metadata):
                            try:
                                metadata = load_metadata()
                                raw_last_refresh = (
                                    metadata.get("last_refresh_ms", 0)
                                    if isinstance(metadata, dict)
                                    else 0
                                )
                                has_refresh_checkpoint = (
                                    not isinstance(raw_last_refresh, bool)
                                    and int(raw_last_refresh or 0) > 0
                                )
                            except (TypeError, ValueError, OverflowError):
                                has_refresh_checkpoint = False
                    if (
                        not coverage_required
                        and before_events_count == 0
                        and not has_refresh_checkpoint
                    ):
                        refresh_mode = "incremental_bounded"
                        bounded_start_ms = max(
                            0,
                            int(exchange_time_ms) - int(overlap_minutes * 60 * 1000),
                        )
                        await refresh_evidence(
                            self._pnls_manager.refresh,
                            start_ms=bounded_start_ms,
                            end_ms=None,
                        )
                        current_scope = str(
                            self._pnls_manager.get_history_scope() or "unknown"
                        ).lower()
                        if current_scope != "all":
                            cache = getattr(self._pnls_manager, "cache", None)
                            mark_covered_start = getattr(cache, "mark_covered_start", None)
                            if callable(mark_covered_start):
                                mark_covered_start(bounded_start_ms)
                            if current_scope == "unknown":
                                self._pnls_manager.set_history_scope("window")
                    else:
                        await refresh_evidence(
                            self._pnls_manager.refresh_latest,
                            overlap=20,
                            last_refresh_overlap_ms=int(overlap_minutes * 60 * 1000),
                        )
                    fill_fetch_completed = True
            if degraded_repair_attempted:
                refresh_mode = f"{refresh_mode}_with_degraded_pnl_repair"

            if fill_fetch_completed:
                self._hsl_fill_capture_interval = fill_capture_interval
                if True and fill_capture_interval is not None:
                    # Capture before yielding again. A later cache mutation or
                    # replacement cannot inherit this remote observation time.
                    self._hsl_fill_observation = hsl_live.runtime.observe_fills(
                        self, fill_capture_interval
                    )

            # Find and log new events (those not in cache before refresh)
            all_events = self._pnls_manager.get_events()
            after_proof_digest = getattr(
                getattr(self._pnls_manager, "_empty_refresh_proof", None), "digest", None
            )
            tape_unchanged_by_proof = (
                refresh_work is not None
                and refresh_work.replay_reused
                and not degraded_repair_attempted
                and before_proof_digest is not None
                and after_proof_digest == before_proof_digest
                and len(all_events) == before_events_count
            )
            guard = getattr(self, "_create_failure_guard", None)
            if guard is not None and fill_fetch_completed:
                guard.confirm(
                    self,
                    (
                        (event.symbol, getattr(event, "client_order_id", ""))
                        for event in reversed(all_events)
                    ),
                )
            if not tape_unchanged_by_proof:
                flush_enriched_events()
            # Trailing fill confirmation only needs proof that a fill-cache
            # refresh completed after the position snapshot. Keep this
            # separate from the planning-authoritative fills generation below.
            # Coverage is always required; PnL enrichment is required only
            # when an enabled live risk feature consumes realized PnL.
            if fill_fetch_completed:
                self._trailing_fill_fetch_generation = fill_refresh_attempt_generation
            if not tape_unchanged_by_proof:
                flush_new_fill_events()
            # Certify only an ordered post-position tail with no new or
            # structurally corrected fills awaiting account confirmation.
            if fill_fetch_completed and not account_confirmation_requested:
                self._hsl_fill_tail_observation = hsl_fill_observation
            if (
                fill_fetch_completed
                and getattr(self._pnls_manager, "bitget_uta_history", False) is True
                and self._orchestrator_uses_realized_pnl()
            ):
                # Pin a newly proven boundary at the same observation used for acquisition.
                self._realized_memory_start_ms(exchange_time_ms)
            post_now_ms = self.get_exchange_time()
            post_pnl_required, post_pnl_start_ms = self._required_pnl_history_start_ms(
                post_now_ms,
                pnl_start_ms=pnl_age_limit,
            )
            relevant_pnl_events = scoped_pnl_events(
                all_events,
                post_now_ms,
                post_pnl_required,
                post_pnl_start_ms,
            )
            pending_pnl_blockers = FillEventsManager.pending_pnl_events(
                relevant_pnl_events
            )
            degraded_pnl_blockers = FillEventsManager.degraded_pnl_events(
                relevant_pnl_events
            )
            pending_pnl_events = FillEventsManager.pending_pnl_events(all_events)
            degraded_pnl_events = [
                event
                for event in FillEventsManager.degraded_pnl_events(all_events)
                if pnl_age_limit is None or int(event.timestamp) >= int(pnl_age_limit)
            ]
            self._last_fill_refresh_pending_pnl_count = len(pending_pnl_events)
            self._last_fill_refresh_degraded_pnl_count = len(degraded_pnl_events)
            pnls_safe = not pending_pnl_blockers and not degraded_pnl_blockers
            post_coverage_required, post_age_limit = (
                self._required_fill_history_start_ms(
                    post_now_ms,
                    pnl_start_ms=pnl_age_limit,
                )
            )
            if post_coverage_required:
                post_refresh_coverage_status = self._fill_history_coverage_status(
                    start_ms=post_age_limit,
                    end_ms=post_now_ms,
                )
                coverage_ready_after = bool(
                    post_refresh_coverage_status.get("ready", False)
                )
            else:
                post_refresh_coverage_status = dict(coverage_status)
                coverage_ready_after = True
            fills_ready = coverage_ready_after and (pnls_safe or not post_pnl_required)
            if fills_ready:
                cached_sig = getattr(self, "_cached_fill_events_signature", None)
                if (
                    after_proof_digest is not None
                    and cached_sig is not None
                    and cached_sig[0] is self._pnls_manager
                    and cached_sig[1] == after_proof_digest
                    and len(cached_sig[2]) == len(all_events)
                ):
                    fill_signature = cached_sig[2]
                else:
                    fill_signature = self._fill_events_signature(all_events)
                    if after_proof_digest is not None:
                        self._cached_fill_events_signature = (
                            self._pnls_manager,
                            after_proof_digest,
                            fill_signature,
                        )
                    else:
                        self._cached_fill_events_signature = None
                self._record_authoritative_surface("fills", fill_signature)
                recovery = getattr(
                    getattr(self, "cca", None), "ordinary_create_recovery", None
                )
                if (
                    recovery is not None
                    and fill_fetch_completed
                    and fill_capture_interval is not None
                ):
                    recovery.record_fill_refresh(self._pnls_manager, fill_capture_interval)
                self._trailing_fill_refresh_generation = fill_refresh_attempt_generation
                if getattr(self, "_console_close_replacements", None):
                    run_diagnostic_step(
                        "observe close replacement confirmation",
                        lambda: close_replacement_diagnostics.observe_confirmation(
                            self, int(utc_ms())
                        ),
                    )
            elif not coverage_ready_after:
                self._last_fill_refresh_block_reason = "fill_history_coverage"
                logging.warning(
                    "[fills] fill-history lookback still unproven after refresh; "
                    "deferring authoritative fills | reason=%s scope=%s covered_start=%s",
                    str(post_refresh_coverage_status.get("reason", "unknown")),
                    str(post_refresh_coverage_status.get("history_scope", "unknown")),
                    int(post_refresh_coverage_status.get("covered_start_ms", 0) or 0),
                )
            elapsed_ms = int(max(0, utc_ms() - refresh_started_ms))
            blocking_or_confirmation_refresh = (
                refresh_mode
                in {
                    "full",
                    "lookback_bootstrap",
                    "incremental_confirm",
                    "trailing_confirmation_recovery",
                }
                or "confirm" in str(source)
                or "staged" in str(source)
            )
            structured_event_level = (
                logging.INFO
                if new_events
                or blocking_or_confirmation_refresh
                or elapsed_ms >= FILLS_REFRESH_SLOW_WARNING_MS
                else logging.DEBUG
            )
            logging.debug(
                "[fills] refresh timing | source=%s mode=%s | elapsed=%dms | "
                "before=%d after=%d new=%d | lookback=%s scope=%s "
                "coverage_ready=%s coverage_reason=%s overlap_minutes=%s "
                "pending_pnl=%d degraded_pnl=%d",
                source,
                refresh_mode,
                elapsed_ms,
                before_events_count,
                len(all_events),
                len(new_events),
                str(lookback_config_value),
                self._pnls_manager.get_history_scope(),
                coverage_ready_after,
                str(post_refresh_coverage_status.get("reason", "unknown")),
                (f"{overlap_minutes:.3f}" if overlap_minutes is not None else "-"),
                len(pending_pnl_events),
                len(degraded_pnl_events),
            )
            self._emit_fills_refresh_summary_event(
                source=source,
                refresh_mode=refresh_mode,
                status="succeeded" if fills_ready else "deferred",
                reason_code=(
                    "fills_refresh_succeeded"
                    if fills_ready
                    else (
                        "pending_pnl_enrichment"
                        if post_pnl_required and pending_pnl_blockers
                        else (
                            "degraded_pnl_enrichment"
                            if post_pnl_required and degraded_pnl_blockers
                            else "fill_history_coverage_unavailable"
                        )
                    )
                ),
                elapsed_ms=elapsed_ms,
                lookback=lookback_config_value,
                history_scope=self._pnls_manager.get_history_scope(),
                event_count_before=before_events_count,
                event_count_after=len(all_events),
                new_count=len(new_events),
                enriched_count=len(enriched_events),
                pending_pnl_count=len(pending_pnl_events),
                degraded_pnl_count=len(degraded_pnl_events),
                coverage_before=coverage_status,
                coverage_after=post_refresh_coverage_status,
                overlap_minutes=overlap_minutes,
                refresh_work=asdict(refresh_work) if refresh_work is not None else None,
                level=logging.getLevelName(structured_event_level).lower(),
            )

            return fills_ready

        except position_fill_sync.FetchSkipped:
            flush_enriched_events()
            flush_new_fill_events()
            self._last_fill_refresh_block_reason = "fill_refresh_skipped"
            return False

        except position_fill_sync.Settling:
            flush_enriched_events()
            flush_new_fill_events()
            self._last_fill_refresh_block_reason = "position_fill_settling"
            return False

        except RateLimitExceeded as e:
            self._last_fill_refresh_retry_after_seconds = max(
                0.0, float(getattr(e, "retry_after_seconds", 0.0) or 0.0)
            )
            flush_enriched_events()
            flush_new_fill_events()
            if self._shutdown_requested():
                logging.debug(
                    "[shutdown] fill refresh stopped during rate-limit handling"
                )
                return False
            self._health_rate_limits += 1
            self._monitor_record_event(
                "error.exchange",
                ("error", "exchange", "rate_limit"),
                {"source": "update_pnls", "message": "rate limit exceeded"},
            )
            logging.warning(
                "[rate] hit rate limit while fetching fill events; retrying next cycle"
            )
            self._emit_fills_refresh_summary_event(
                source=source,
                refresh_mode=refresh_mode,
                status="deferred",
                reason_code="rate_limit",
                elapsed_ms=int(max(0, utc_ms() - refresh_started_ms)),
                lookback=lookback_config_value,
                event_count_before=before_events_count,
                coverage_before=coverage_status,
                error=e,
                level="warning",
            )
            return False
        except Exception as e:
            flush_enriched_events()
            flush_new_fill_events()
            if self._shutdown_requested():
                logging.debug(
                    "[shutdown] fill refresh stopped during in-flight request | error_type=%s",
                    bounded_exception_type(e),
                )
                return False
            if await self._maybe_recover_exchange_time_sync(e, source="update_pnls"):
                self._emit_fills_refresh_summary_event(
                    source=source,
                    refresh_mode=refresh_mode,
                    status="deferred",
                    reason_code="exchange_time_resync",
                    elapsed_ms=int(max(0, utc_ms() - refresh_started_ms)),
                    lookback=lookback_config_value,
                    event_count_before=before_events_count,
                    coverage_before=coverage_status,
                    coverage_after=post_refresh_coverage_status,
                    error=e,
                    level="warning",
                )
                return False
            self._monitor_record_error(
                "error.exchange",
                e,
                tags=("error", "exchange"),
                payload={"source": "update_pnls"},
            )
            logging.error(
                "[fills] Failed to update FillEventsManager | error_type=%s status=%s code=%s",
                bounded_exception_type(e),
                bounded_exception_status(e) or "-",
                bounded_exception_code(e) or "-",
            )
            self._emit_fills_refresh_summary_event(
                source=source,
                refresh_mode=refresh_mode,
                status="failed",
                reason_code="fill_refresh_failed",
                elapsed_ms=int(max(0, utc_ms() - refresh_started_ms)),
                lookback=lookback_config_value,
                event_count_before=before_events_count,
                coverage_before=coverage_status,
                coverage_after=post_refresh_coverage_status,
                error=e,
                level="error",
            )
            raise

    # -------------------------------------------------------------------------
    # FillEventsManager Helpers
    # -------------------------------------------------------------------------

    def _log_fill_event(self, event) -> str:
        """Format a FillEvent for logging.

        Format: [fill] BTC long entry +0.001 @ 100000.00 id=abc123
        For closes: [fill] BTC long close -0.001 @ 100500.00, pnl=+5.50 USDT id=abc123
        For unknown orders: [fill] BTC long unknown -0.2 @ 2.05, pnl=-0.005 USDT (coid=abc123) id=xyz789
        """
        coin = symbol_to_coin(event.symbol, verbose=False) or event.symbol
        pside = event.position_side.lower()
        order_type = event.pb_order_type.lower() if event.pb_order_type else "fill"

        # Format qty with sign (+ for buys, - for sells)
        qty_sign = "+" if event.side.lower() == "buy" else "-"
        qty_str = f"{qty_sign}{abs(event.qty):.6g}"

        # Include timestamp to make historical fills obvious in logs
        fill_ts = ""
        if getattr(event, "timestamp", 0):
            fill_ts = ts_to_date(event.timestamp)[:19]
        elif getattr(event, "datetime", ""):
            fill_ts = str(event.datetime)[:19]

        if fill_ts:
            msg = f"[fill] {fill_ts} {coin} {pside} {order_type} {qty_str} @ {event.price:.2f}"
        else:
            msg = f"[fill] {coin} {pside} {order_type} {qty_str} @ {event.price:.2f}"

        # Add pnl for close orders (always show, even if 0.0)
        # Close orders have "close" in their type (e.g., close_grid_long, close_unstuck_long)
        is_close = "close" in order_type
        if is_close or event.pnl != 0.0:
            if fill_event_pnl_pending(event):
                msg += ", pnl=pending"
            else:
                pnl_sign = "+" if event.pnl >= 0 else ""
                msg += f", pnl={pnl_sign}{round_dynamic(event.pnl, 3)} USDT"

        # Add client_order_id for unknown orders
        if order_type == "unknown" and event.client_order_id:
            msg += f" (coid={event.client_order_id})"

        # Always add fill ID at the end for traceability
        fill_id = getattr(event, "id", None)
        if fill_id:
            # Truncate long IDs for readability (show first 12 chars)
            short_id = str(fill_id)[:12] if len(str(fill_id)) > 12 else str(fill_id)
            msg += f" id={short_id}"

        return msg

    def _log_new_fill_events(self, new_events: list) -> None:
        """Log new fill events. Truncates to summary if > 20 events."""
        if not new_events:
            return

        # Track fills and PnL for health summary
        self._health_fills += len(new_events)
        for event in new_events:
            if fill_event_pnl_pending(event) or FillEventsManager.synthetic_pnl_events(
                [event]
            ):
                continue
            self._health_pnl += fill_event_net_pnl(event)

        batch_summary = len(new_events) > 20
        pending_count = 0
        known_pnl_count = 0
        total_pnl = 0.0
        if batch_summary:
            # Truncate to summary
            pending_count = sum(1 for ev in new_events if fill_event_pnl_pending(ev))
            known_pnl_count = len(new_events) - pending_count
            total_pnl = sum(
                fill_event_net_pnl(ev)
                for ev in new_events
                if not fill_event_pnl_pending(ev)
            )
        if not self._live_event_console_available():
            if batch_summary:
                if known_pnl_count:
                    pnl_sign = "+" if total_pnl >= 0 else ""
                    pnl_label = f"{pnl_sign}{round_dynamic(total_pnl, 3)} USDT"
                else:
                    pnl_label = "-"
                pending_suffix = (
                    f", pnl_pending={pending_count}" if pending_count else ""
                )
                logging.info(
                    "[fill] %d fills, pnl=%s, pnl_known=%d%s",
                    len(new_events),
                    pnl_label,
                    known_pnl_count,
                    pending_suffix,
                )
            else:
                # Log each event
                for event in sorted(new_events, key=lambda e: e.timestamp):
                    logging.info(self._log_fill_event(event))

        for event in sorted(new_events, key=lambda e: e.timestamp):
            self._monitor_record_fill_history(event)
            fill_payload = self._monitor_fill_payload(event)
            self._monitor_record_event(
                "order.filled",
                ("order", "fill"),
                fill_payload,
                symbol=getattr(event, "symbol", None),
                pside=str(getattr(event, "position_side", "") or "").lower() or None,
                ts=int(getattr(event, "timestamp", 0) or 0) or None,
            )
            emit_fill_ingested = getattr(self, "_emit_fill_ingested_event", None)
            if callable(emit_fill_ingested):
                emit_fill_ingested(
                    event,
                    payload=fill_payload,
                    operator_visible=not batch_summary,
                )
        if batch_summary:
            emit_summary = getattr(self, "_emit_fills_ingested_summary_event", None)
            if callable(emit_summary):
                emit_summary(
                    count=len(new_events),
                    known_net_realized_pnl=total_pnl,
                    known_pnl_count=known_pnl_count,
                    pending_pnl_count=pending_count,
                )

    def _log_enriched_fill_events(
        self, transitions: list[tuple[object, object]]
    ) -> None:
        """Log authoritative PnL replacing pending or synthetic cached values."""
        if not transitions:
            return
        for previous, event in sorted(transitions, key=lambda item: item[1].timestamp):
            authoritative_net_pnl = fill_event_net_pnl(event)
            self._health_pnl += authoritative_net_pnl
            previous_source = str(
                getattr(previous, "pnl_source", "") or "pending"
            ).lower()
            logging.info(
                "[fill] authoritative realized pnl replaced cached estimate | "
                "previous_source=%s authoritative_net_pnl=%+.8g | %s",
                previous_source,
                authoritative_net_pnl,
                self._log_fill_event(event),
            )

    def _fills_confirmed_for_risk(self):
        ledger = self._ensure_freshness_ledger()
        minimum = self._staged_planner_surface_min_epochs({"fills"})["fills"]
        return ledger.surface_epoch("fills") >= minimum

    _FILL_RISK_TRANSIENT_REASONS = frozenset({"fills_unconfirmed"})
    _FILL_RISK_WARNING_GRACE_SECONDS = 30.0

    def _clear_fill_risk_degradation(self, consumer):
        first_seen = getattr(self, "_fill_risk_first_seen", None)
        if first_seen:
            for key in [k for k in first_seen if k[0] == consumer]:
                del first_seen[key]
        reports = getattr(self, "_fill_risk_reports", None)
        if reports:
            reports.pop(consumer, None)

    def _report_fill_risk_degradation(self, consumer, reason, **data):
        now = time.monotonic()
        first_seen = getattr(self, "_fill_risk_first_seen", {})
        for key in [k for k in first_seen if k[0] == consumer and k[1] != reason]:
            del first_seen[key]
        if reason in self._FILL_RISK_TRANSIENT_REASONS:
            key = (consumer, reason)
            started = first_seen.get(key)
            if started is None or now < started:
                started = first_seen[key] = now
            self._fill_risk_first_seen = first_seen
            level = (
                "warning"
                if now - started >= self._FILL_RISK_WARNING_GRACE_SECONDS
                else "debug"
            )
        else:
            level = "warning"
        reports = getattr(self, "_fill_risk_reports", {})
        last = reports.get(consumer)
        if (
            last
            and last[0] == reason
            and last[1] == data
            and (len(last) < 4 or last[3] == level)
            and now - last[2] < 60
        ):
            return
        reports[consumer] = (reason, data, now, level)
        self._fill_risk_reports = reports
        self._emit_live_event(
            EventTypes.RISK_INPUT_STATUS, level=level, component="risk.fill_history",
            status="degraded", reason_code=reason,
            message=f"{consumer} restricted by unavailable fill history ({reason})",
            data={"consumer": consumer, **data},
        )

    def _cooldown_history_unavailable_reason(self, start_ms, now_ms) -> str | None:
        if not self._fills_confirmed_for_risk():
            return "fills_unconfirmed"
        try:
            self._assert_pnl_history_coverage_for_risk(
                context="entry cooldown", start_ms=start_ms, end_ms=now_ms
            )
        except FillHistoryCoverageUnavailable as exc:
            return exc.reason_code
        return None

    def _cooldown_history_ready(self, start_ms, now_ms):
        return self._cooldown_history_unavailable_reason(start_ms, now_ms) is None

    def _restrict_uncovered_entry_cooldowns(self, symbols, modes, now_ms):
        readiness = {}
        blocked = []
        reasons = set()
        for symbol in symbols:
            for side in ("long", "short"):
                if modes[side].get(symbol) in {
                    "panic", "manual", "tp_only", "tp_only_with_active_entry_cancellation"
                }:
                    continue
                minutes = self._entry_cooldown_fill_lookback_minutes(
                    Passivbot._entry_cooldown_horizon(self, side, symbol)
                )
                if not minutes:
                    continue
                if minutes not in readiness:
                    start = max(0, now_ms - minutes * 60_000)
                    readiness[minutes] = self._cooldown_history_unavailable_reason(start, now_ms)
                reason = readiness[minutes]
                if reason is not None:
                    # Pause new entries only. Resting entries were admitted with
                    # proven history; a transient fill refresh must not cancel them.
                    modes[side][symbol] = "tp_only"
                    blocked.append((symbol, side))
                    reasons.add(reason)
        if blocked:
            non_transient = sorted(reasons - self._FILL_RISK_TRANSIENT_REASONS)
            reason = non_transient[0] if non_transient else sorted(reasons)[0]
            self._report_fill_risk_degradation(
                "entry_cooldown", reason,
                affected_count=len(blocked), affected=blocked[:8],
            )
        else:
            self._clear_fill_risk_degradation("entry_cooldown")

    def _unavailable_realized_loss_memory(self, now_ms, reason):
        self._report_fill_risk_degradation("realized_loss_memory", reason)
        # Admission uses the decision cutoff even when the loss budget is zero.
        self._realized_loss_memory_diagnostics = {"now": now_ms, "drawdown": None}
        return None

    def _get_realized_loss_memory(self) -> dict | None:
        """Replay the account's canonical net-realized fills from the fixed origin."""
        if not self._orchestrator_uses_realized_pnl():
            self._clear_fill_risk_degradation("realized_loss_memory")
            self._realized_loss_memory_diagnostics = None
            return None
        now_ms = int(self.get_exchange_time())
        if getattr(self, "_pnls_manager", None) is None:
            return self._unavailable_realized_loss_memory(now_ms, "missing_fill_manager")
        from live.realized_facts import canonical_realized_facts

        span, _, _ = require_loss_realization_policy(self.config)
        origin = self._realized_memory_start_ms(now_ms)
        events = self._pnls_manager.get_events(start_ms=origin, end_ms=now_ms)
        try:
            self._assert_pnl_history_safe_for_risk(
                events, context="account realized-loss memory", start_ms=origin, end_ms=now_ms,
            )
        except (PendingRealizedPnl, DegradedRealizedPnl, FillHistoryCoverageUnavailable) as exc:
            return self._unavailable_realized_loss_memory(now_ms, exc.reason_code)
        if not self._fills_confirmed_for_risk():
            return self._unavailable_realized_loss_memory(now_ms, "fills_unconfirmed")
        ordered = canonical_realized_facts(events)
        known_origin = origin == 0
        initialization = "known_zero_origin" if known_origin else "unknown_prefix_zero"
        payload = {
            "start": origin,
            "now": now_ms,
            "known_origin": known_origin,
            "memory_ema_span_minutes": span,
            "fills": list(ordered.fills),
        }
        try:
            memory = json.loads(pbr.realized_memory_v9(json.dumps(payload, allow_nan=False)))
            if (
                not isinstance(memory, dict)
                or type(memory["start"]) is not int or memory["start"] != origin
                or type(memory["now"]) is not int or memory["now"] != now_ms
                or type(memory["drawdown"]) not in (int, float)
                or not math.isfinite(memory["drawdown"]) or memory["drawdown"] < 0
                or type(memory["fills"]) is not int or memory["fills"] != len(ordered.fills)
                or type(memory["unknown_prefix"]) is not bool
                or memory["unknown_prefix"] == known_origin
                or memory["initialization"] != initialization
                or type(memory["initial_drawdown"]) not in (int, float)
                or memory["initial_drawdown"] != 0.0
                or type(memory["prefix_attenuation"]) not in (int, float)
                or not 0.0 <= memory["prefix_attenuation"] <= 1.0
                or type(memory["span_minutes"]) not in (int, float)
                or memory["span_minutes"] != span
            ):
                raise ValueError("invalid realized-loss memory envelope")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise FatalBotException("invalid v9 realized-loss memory producer output") from exc

        memory["ordering_reasons"] = list(ordered.reasons)
        memory["ambiguous_cohort_count"] = ordered.ambiguous_cohort_count
        memory["proven_pair_chain_count"] = ordered.proven_pair_chain_count
        previous = getattr(self, "_realized_loss_memory_diagnostics", None)
        if not known_origin and (
            previous is None or previous.get("start") != origin or previous["span_minutes"] != span
        ):
            logging.warning(
                "[risk] realized-loss memory uses an approximate zero initializer "
                "for unknown history before %s | span_minutes=%s prefix_attenuation=%s "
                "(attenuation is not an economic error bound)",
                origin, span, memory["prefix_attenuation"],
            )
        self._clear_fill_risk_degradation("realized_loss_memory")
        self._realized_loss_memory_diagnostics = memory
        return memory

    @staticmethod
    def _fill_event_increases_position(pside: str, side: str, qty: float) -> bool:
        if qty != 0.0:
            if pside == "long":
                return qty > 0.0
            if pside == "short":
                return qty < 0.0
        side = str(side or "").lower()
        if pside == "long":
            return side == "buy"
        if pside == "short":
            return side == "sell"
        return False

    def _get_last_increase_fill_timestamps(
        self, symbols: Iterable[str], *, now_ms: Optional[int] = None
    ) -> dict[str, dict[str, Optional[int]]]:
        out = {symbol: {"long": None, "short": None} for symbol in symbols}
        if self._pnls_manager is None:
            return out

        relevant_pairs: set[tuple[str, str]] = set()
        max_cooldown_minutes = 0.0
        for symbol in out:
            for pside in ("long", "short"):
                cooldown_minutes = Passivbot._entry_cooldown_horizon(self, pside, symbol)
                if cooldown_minutes > 0.0:
                    relevant_pairs.add((symbol, pside))
                    max_cooldown_minutes = max(max_cooldown_minutes, cooldown_minutes)
        if not relevant_pairs:
            return out

        if now_ms is None:
            now_ms = int(self.get_exchange_time())
        lookback_minutes = self._entry_cooldown_fill_lookback_minutes(
            max_cooldown_minutes
        )
        start_ms = max(0, int(now_ms) - lookback_minutes * 60_000)
        events = self._pnls_manager.get_events(start_ms=start_ms)
        unresolved = set(relevant_pairs)
        for event in reversed(events):
            symbol = str(getattr(event, "symbol", "") or "")
            pside = str(getattr(event, "position_side", "") or "").lower()
            key = (symbol, pside)
            if key not in unresolved:
                continue
            qty = float(getattr(event, "qty", 0.0) or 0.0)
            side = str(getattr(event, "side", "") or "").lower()
            if not self._fill_event_increases_position(pside, side, qty):
                continue
            out[symbol][pside] = int(getattr(event, "timestamp", 0) or 0)
            unresolved.remove(key)
            if not unresolved:
                break
        return out

    def _ensure_entry_cooldown_delta_guard_state(self) -> None:
        if not hasattr(self, "_entry_cooldown_prev_pos_sizes"):
            self._entry_cooldown_prev_pos_sizes = {}
        if not hasattr(self, "_entry_cooldown_pos_increase_detected_ts"):
            self._entry_cooldown_pos_increase_detected_ts = {}
        if not hasattr(self, "_entry_cooldown_delta_guard_last_log_ms"):
            self._entry_cooldown_delta_guard_last_log_ms = {}
        if not hasattr(self, "_entry_cooldown_delta_guard_log_interval_ms"):
            self._entry_cooldown_delta_guard_log_interval_ms = 60_000

    def _entry_cooldown_enabled_pairs(
        self, symbols: Iterable[str]
    ) -> set[tuple[str, str]]:
        pairs: set[tuple[str, str]] = set()
        for symbol in symbols:
            for pside in ("long", "short"):
                cooldown_minutes = Passivbot._entry_cooldown_horizon(self, pside, symbol)
                if cooldown_minutes > 0.0:
                    pairs.add((symbol, pside))
        return pairs

    def _entry_cooldown_current_abs_position_size(
        self, symbol: str, pside: str
    ) -> float:
        positions = getattr(self, "positions", None)
        if not isinstance(positions, dict):
            return 0.0
        symbol_positions = positions.get(symbol)
        if not isinstance(symbol_positions, dict):
            return 0.0
        pos = symbol_positions.get(pside)
        if not isinstance(pos, dict):
            return 0.0
        raw_size = pos.get("size")
        size = 0.0 if raw_size is None else float(raw_size)
        if not math.isfinite(size):
            raise ValueError(
                f"non-finite position size for entry cooldown guard: {symbol} {pside} {size}"
            )
        return abs(size)

    def _log_entry_cooldown_delta_guard(
        self,
        *,
        symbol: str,
        pside: str,
        previous_abs_size: float,
        current_abs_size: float,
        qty_step: float,
        epsilon: float,
        now_ms: int,
    ) -> None:
        self._ensure_entry_cooldown_delta_guard_state()
        key = (symbol, pside)
        raw_last_log_ms = self._entry_cooldown_delta_guard_last_log_ms.get(key)
        last_log_ms = 0 if raw_last_log_ms is None else int(raw_last_log_ms)
        text_log_emitted = not (
            last_log_ms > 0
            and now_ms - last_log_ms
            < int(self._entry_cooldown_delta_guard_log_interval_ms)
        )
        self._emit_entry_cooldown_delta_anchored_event(
            symbol=symbol,
            pside=pside,
            previous_abs_size=previous_abs_size,
            current_abs_size=current_abs_size,
            qty_step=qty_step,
            epsilon=epsilon,
            anchor_ts_ms=int(now_ms),
            text_log_emitted=text_log_emitted,
        )
        if not text_log_emitted:
            return
        self._entry_cooldown_delta_guard_last_log_ms[key] = int(now_ms)
        logging.warning(
            "[risk] add-entry cooldown anchored symbol=%s pside=%s size=%.8g->%.8g "
            "reason=position_size_increase source=exchange_position_delta",
            Passivbot._log_symbol(symbol),
            pside,
            previous_abs_size,
            current_abs_size,
        )

    def _update_entry_cooldown_position_delta_guard(
        self, symbols: Iterable[str], *, now_ms: int
    ) -> dict[str, dict[str, Optional[int]]]:
        symbols = list(symbols)
        out = {symbol: {"long": None, "short": None} for symbol in symbols}
        enabled_pairs = self._entry_cooldown_enabled_pairs(symbols)
        if not enabled_pairs:
            return out

        self._ensure_entry_cooldown_delta_guard_state()
        for symbol, pside in sorted(enabled_pairs):
            current_abs = self._entry_cooldown_current_abs_position_size(symbol, pside)
            prev_by_side = self._entry_cooldown_prev_pos_sizes.setdefault(symbol, {})
            detected_by_side = self._entry_cooldown_pos_increase_detected_ts.setdefault(
                symbol, {}
            )
            previous_abs_raw = prev_by_side.get(pside)
            if previous_abs_raw is None:
                prev_by_side[pside] = current_abs
                continue
            previous_abs = float(previous_abs_raw)
            if not math.isfinite(previous_abs):
                raise ValueError(
                    f"non-finite previous position size for entry cooldown guard: "
                    f"{symbol} {pside} {previous_abs}"
                )
            qty_steps = getattr(self, "qty_steps", None)
            raw_qty_step = (
                qty_steps.get(symbol) if isinstance(qty_steps, dict) else None
            )
            qty_step = 0.0 if raw_qty_step is None else float(raw_qty_step)
            if not math.isfinite(qty_step) or qty_step < 0.0:
                qty_step = 0.0
            epsilon = max(1e-12, qty_step * 0.5)
            if current_abs > previous_abs + epsilon:
                detected_by_side[pside] = int(now_ms)
                self._log_entry_cooldown_delta_guard(
                    symbol=symbol,
                    pside=pside,
                    previous_abs_size=previous_abs,
                    current_abs_size=current_abs,
                    qty_step=qty_step,
                    epsilon=epsilon,
                    now_ms=int(now_ms),
                )
            existing_ts = detected_by_side.get(pside)
            if existing_ts is not None:
                out[symbol][pside] = int(existing_ts)
            prev_by_side[pside] = current_abs
        return out

    @staticmethod
    def _merge_entry_cooldown_anchors(
        fill_ts: dict[str, dict[str, Optional[int]]],
        delta_ts: dict[str, dict[str, Optional[int]]],
    ) -> dict[str, dict[str, Optional[int]]]:
        symbols = sorted(set(fill_ts) | set(delta_ts))
        out: dict[str, dict[str, Optional[int]]] = {}
        for symbol in symbols:
            out[symbol] = {"long": None, "short": None}
            fill_by_side = fill_ts.get(symbol)
            delta_by_side = delta_ts.get(symbol)
            for pside in ("long", "short"):
                candidates = []
                fill_value = (
                    fill_by_side.get(pside) if isinstance(fill_by_side, dict) else None
                )
                delta_value = (
                    delta_by_side.get(pside)
                    if isinstance(delta_by_side, dict)
                    else None
                )
                if fill_value is not None:
                    candidates.append(int(fill_value))
                if delta_value is not None:
                    candidates.append(int(delta_value))
                if candidates:
                    out[symbol][pside] = max(candidates)
        return out

    def _log_realized_loss_gate_blocks(
        self, out: dict, idx_to_symbol: dict[int, str]
    ) -> None:
        """Emit visible warnings for close orders blocked by realized-loss gate."""
        if not isinstance(out, dict):
            return
        diagnostics = out.get("diagnostics", {})
        blocks = (
            diagnostics.get("loss_gate_blocks", [])
            if isinstance(diagnostics, dict)
            else []
        )
        last_log_map = getattr(self, "_loss_gate_last_log_ms", None)
        if not isinstance(last_log_map, dict):
            last_log_map = {}
            self._loss_gate_last_log_ms = last_log_map
        active_state_map = getattr(self, "_loss_gate_active_state", None)
        if not isinstance(active_state_map, dict):
            active_state_map = {}
            self._loss_gate_active_state = active_state_map
        if not isinstance(blocks, list) or not blocks:
            last_log_map.clear()
            active_state_map.clear()
            return
        valid_blocks = []
        active_keys = set()
        for block in blocks:
            if not isinstance(block, dict):
                continue
            symbol = idx_to_symbol.get(int(block.get("symbol_idx", -1)), "unknown")
            pside = str(block.get("pside", "unknown"))
            order_type = str(block.get("order_type", "unknown"))
            throttle_key = f"{symbol}:{pside}:{order_type}"
            active_keys.add(throttle_key)
            valid_blocks.append((block, symbol, pside, order_type, throttle_key))
        for stale_key in list(last_log_map):
            if stale_key not in active_keys:
                last_log_map.pop(stale_key, None)
        for stale_key in list(active_state_map):
            if stale_key not in active_keys:
                active_state_map.pop(stale_key, None)
        if not valid_blocks:
            return
        emit_blocked_event = getattr(
            self, "_emit_realized_loss_gate_blocked_event", None
        )
        pipeline = getattr(self, "_live_event_pipeline", None)
        structured_console_available = bool(
            callable(emit_blocked_event)
            and Passivbot._live_event_console_available(self)
            and getattr(pipeline, "console_sink", None) is not None
        )
        interval_ms = getattr(
            self,
            "_loss_gate_log_interval_ms",
            live_event_emitters.REALIZED_LOSS_GATE_BLOCKED_REMINDER_INTERVAL_MS,
        )
        now_ms = utc_ms()
        for block, symbol, pside, order_type, throttle_key in valid_blocks:
            loss_gate_enabled = bool(block["loss_gate_enabled"])
            max_drawdown_fraction = block["loss_gate_max_drawdown_fraction"]
            material_state = (
                loss_gate_enabled,
                live_event_emitters._safe_float(max_drawdown_fraction),
            )
            previous_state = active_state_map.get(throttle_key)
            last_log_ms = last_log_map.get(throttle_key)
            material_change = previous_state != material_state
            reminder_due = last_log_ms is None or (now_ms - last_log_ms) >= interval_ms
            if not material_change and not reminder_due:
                continue
            last_log_map[throttle_key] = now_ms
            active_state_map[throttle_key] = material_state
            qty = float(block.get("qty", 0.0) or 0.0)
            price = float(block.get("price", 0.0) or 0.0)
            projected_pnl = float(block.get("projected_pnl", 0.0) or 0.0)
            projected_balance = float(block.get("projected_balance_after", 0.0) or 0.0)
            balance_floor = float(block.get("balance_floor", 0.0) or 0.0)
            if not structured_console_available:
                logging.warning(
                    "[risk] order blocked by realized-loss gate | %s %s %s qty=%.10g price=%.10g "
                    "projected_pnl=%.6f projected_balance=%.6f floor=%.6f loss_gate_max_drawdown_fraction=%.6f | "
                    "adjust bot.portfolio.risk.loss_realization.loss_gate to change behavior",
                    Passivbot._log_symbol(symbol),
                    pside,
                    order_type,
                    qty,
                    price,
                    projected_pnl,
                    projected_balance,
                    balance_floor,
                    max_drawdown_fraction,
                )
            if callable(emit_blocked_event):
                emit_blocked_event(
                    symbol=symbol,
                    pside=pside,
                    order_type=order_type,
                    qty=qty,
                    price=price,
                    projected_pnl=projected_pnl,
                    projected_balance=projected_balance,
                    balance_floor=balance_floor,
                    loss_gate_enabled=block["loss_gate_enabled"],
                    loss_gate_max_drawdown_fraction=max_drawdown_fraction,
                )

    def _log_min_effective_cost_blocks(
        self, out: dict, idx_to_symbol: dict[int, str]
    ) -> None:
        """Emit visible warnings for initial entries blocked by effective min-cost gating."""
        diagnostics = out.get("diagnostics", {}) if isinstance(out, dict) else {}
        blocks = diagnostics.get("min_effective_cost_blocks", [])
        if not isinstance(blocks, list) or not blocks:
            return
        if not hasattr(self, "_min_effective_cost_last_log_ms"):
            self._min_effective_cost_last_log_ms = {}
        if not hasattr(self, "_min_effective_cost_log_interval_ms"):
            self._min_effective_cost_log_interval_ms = 60 * 60 * 1000
        if not hasattr(self, "_min_effective_cost_summary_last_log_ms"):
            self._min_effective_cost_summary_last_log_ms = 0
        if not hasattr(self, "_min_effective_cost_summary_log_interval_ms"):
            self._min_effective_cost_summary_log_interval_ms = 60 * 60 * 1000
        now_ms = utc_ms()
        eligible_blocks = []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            symbol = idx_to_symbol.get(int(block.get("symbol_idx", -1)), "unknown")
            pside = str(block.get("pside", "unknown"))
            if pside not in ("long", "short") or not self.is_pside_enabled(pside):
                continue
            eligible_blocks.append((symbol, pside, block))
        if not eligible_blocks:
            return
        blocked_signature = tuple(
            sorted(
                f"{Passivbot._log_symbol(symbol)}:{pside}"
                for symbol, pside, _ in eligible_blocks
            )
        )
        last_signature = getattr(self, "_min_effective_cost_last_signature", None)
        try:
            detail_interval_ms = max(
                60 * 60 * 1000, int(self._min_effective_cost_log_interval_ms)
            )
        except Exception:
            detail_interval_ms = 60 * 60 * 1000
        last_signature_log_ms = int(
            getattr(self, "_min_effective_cost_signature_last_log_ms", 0) or 0
        )
        if (
            blocked_signature == last_signature
            and now_ms - last_signature_log_ms < detail_interval_ms
        ):
            logging.debug(
                "[entry] initial entries blocked by min effective cost suppressed by unchanged set | blocked=%d examples=%s",
                len(eligible_blocks),
                ",".join(blocked_signature[:12]),
            )
            return
        self._min_effective_cost_last_signature = blocked_signature
        self._min_effective_cost_signature_last_log_ms = now_ms
        per_symbol_last_log_ms = self._min_effective_cost_last_log_ms
        visible_blocks = []
        suppressed_blocks = []
        for symbol, pside, block in eligible_blocks:
            throttle_key = f"{symbol}:{pside}"
            last_log_ms = int(per_symbol_last_log_ms.get(throttle_key, 0) or 0)
            if last_log_ms <= 0 or now_ms - last_log_ms >= detail_interval_ms:
                visible_blocks.append((symbol, pside, block))
                per_symbol_last_log_ms[throttle_key] = now_ms
            else:
                suppressed_blocks.append((symbol, pside, block))
        if suppressed_blocks:
            logging.debug(
                "[entry] initial entries blocked by min effective cost suppressed by symbol throttle | blocked=%d suppressed=%d examples=%s",
                len(eligible_blocks),
                len(suppressed_blocks),
                ",".join(
                    f"{Passivbot._log_symbol(symbol)}:{pside}"
                    for symbol, pside, _ in suppressed_blocks[:12]
                ),
            )
        if not visible_blocks:
            return
        detail_limit = 3
        emit_blocked_event = getattr(
            self, "_emit_entry_min_effective_cost_blocked_event", None
        )
        pipeline = getattr(self, "_live_event_pipeline", None)
        structured_console_available = bool(
            callable(emit_blocked_event)
            and Passivbot._live_event_console_available(self)
            and getattr(pipeline, "console_sink", None) is not None
        )
        for symbol, pside, block in visible_blocks[:detail_limit]:
            balance = float(block.get("balance", 0.0) or 0.0)
            effective_limit = float(block.get("effective_limit", 0.0) or 0.0)
            entry_initial_qty_fraction = float(
                block.get("entry_initial_qty_fraction", 0.0) or 0.0
            )
            projected_initial_cost = float(
                block.get("projected_initial_cost", 0.0) or 0.0
            )
            effective_min_cost = float(block.get("effective_min_cost", 0.0) or 0.0)
            if not structured_console_available:
                logging.info(
                    "[entry] initial entry blocked by min effective cost | %s %s notional wanted/required=%.6f/%.6f action=skip_create docs=docs/configuration.md#filter_by_min_effective_cost",
                    Passivbot._log_symbol(symbol),
                    pside,
                    projected_initial_cost,
                    effective_min_cost,
                )
            logging.debug(
                "[entry] initial entry min effective cost detail | symbol=%s pside=%s projected_initial_cost=%.6f required_effective_min_cost=%.6f balance=%.6f effective_limit=%.6f entry_initial_qty_fraction=%.6f next_steps=increase_balance_or_reduce_bot.%s.risk.max_positions_or_increase_per_slot_sizing override=bot.%s.universe.filter_by_min_effective_cost=false caution=override_may_create_exchange-min-sized_entries",
                Passivbot._log_symbol(symbol),
                pside,
                projected_initial_cost,
                effective_min_cost,
                balance,
                effective_limit,
                entry_initial_qty_fraction,
                pside,
                pside,
            )
            if callable(emit_blocked_event):
                emit_blocked_event(
                    symbol=symbol,
                    pside=pside,
                    projected_initial_cost=projected_initial_cost,
                    effective_min_cost=effective_min_cost,
                    balance=balance,
                    effective_limit=effective_limit,
                    entry_initial_qty_fraction=entry_initial_qty_fraction,
                )
        if len(eligible_blocks) > detail_limit:
            examples = ",".join(
                f"{Passivbot._log_symbol(symbol)}:{pside}"
                for symbol, pside, _ in eligible_blocks[:3]
            )
            summary_interval = int(self._min_effective_cost_summary_log_interval_ms)
            if (
                now_ms - int(self._min_effective_cost_summary_last_log_ms)
                >= summary_interval
            ):
                self._min_effective_cost_summary_last_log_ms = now_ms
                logging.info(
                    "[entry] min-cost gate blocked=%d detailed=%d suppressed=%d examples=%s",
                    len(eligible_blocks),
                    min(detail_limit, len(visible_blocks)),
                    len(suppressed_blocks),
                    examples,
                )
            else:
                logging.debug(
                    "[entry] initial entries blocked by min effective cost summary suppressed by throttle | blocked=%d detailed=%d suppressed=%d examples=%s",
                    len(eligible_blocks),
                    min(detail_limit, len(visible_blocks)),
                    len(suppressed_blocks),
                    examples,
                )

    @staticmethod
    def _format_forager_selection_console_token(value: Any, max_len: int) -> str:
        """Return one bounded token for the human forager-selection projection."""
        text = str(value)
        text = "".join(
            (
                char
                if char.isascii()
                and char.isprintable()
                and not char.isspace()
                and char not in {",", ";", "|", "=", "<", ">", "[", "]", "(", ")"}
                else "_"
            )
            for char in text
        )
        if not text:
            return "?"
        if len(text) <= max_len:
            return text
        return f"{text[: max_len - 3]}..."

    @staticmethod
    def _format_forager_selection_console_float(value: Any) -> str:
        """Return a compact finite numeric token for the human selection projection."""
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return "0"
        if number != number or abs(number) == float("inf"):
            return "0"
        return f"{number:.3g}"

    @staticmethod
    def _format_forager_selection_console_rank(value: Any) -> str:
        """Return a short rank token without allowing unbounded console width."""
        try:
            rank = int(value)
        except (TypeError, ValueError, OverflowError):
            return "0"
        if rank > 999:
            return "999+"
        if rank < -999:
            return "-999+"
        return str(rank)

    @staticmethod
    def _format_forager_selection_summary(
        *,
        pside: Any,
        slots_to_fill: Any,
        selected_symbols: tuple[str, ...],
        incumbent_symbols: tuple[str, ...],
        score_hysteresis_margin: Any,
        reason: Any,
        top_scores: list[tuple[str, Any, Any]],
        hysteresis_events: list[tuple[str, str, Any, bool]],
    ) -> str:
        """Format the bounded INFO projection without changing diagnostics or admission."""
        token = Passivbot._format_forager_selection_console_token
        integer = Passivbot._format_candle_health_console_int
        number = Passivbot._format_forager_selection_console_float

        def compact_symbols(symbols: tuple[str, ...]) -> str:
            if not symbols:
                return "-"
            shown = [token(symbol, 8) for symbol in symbols[:3]]
            if len(symbols) > len(shown):
                shown.append(f"+{integer(len(symbols) - len(shown))}")
            return ",".join(shown)

        def append_samples(
            message: str, label: str, samples: list[str], total: int
        ) -> str:
            result = message
            for sample_count in range(1, len(samples) + 1):
                candidate = f"{message} {label}={','.join(samples[:sample_count])}"
                omitted = total - sample_count
                if omitted > 0:
                    candidate += f",+{integer(omitted)}"
                if len(candidate) > Passivbot.FORAGER_SELECTION_CONSOLE_MESSAGE_MAX_LEN:
                    break
                result = candidate
            return result

        reason_token = token(reason, 24)
        if reason_token.endswith("..."):
            reason_token = token(reason, 8)
        message = (
            f"[forager] {token(pside, 8)} selection | "
            f"slots={integer(slots_to_fill)} "
            f"selected={compact_symbols(selected_symbols)} "
            f"incumbents={compact_symbols(incumbent_symbols)} "
            f"hyst={number(score_hysteresis_margin)} "
            f"reason={reason_token}"
        )
        event_samples = [
            f"{'kept' if kept_incumbent else 'replaced'}:{token(incumbent, 6)}<->{token(challenger, 6)} gap={number(gap)}"
            for incumbent, challenger, gap, kept_incumbent in hysteresis_events[:1]
        ]
        top_samples = [
            f"{Passivbot._format_forager_selection_console_rank(rank)}:{token(symbol, 8)}={number(score)}"
            for symbol, rank, score in top_scores[:3]
        ]
        message = append_samples(
            message, "events", event_samples, len(hysteresis_events)
        )
        return append_samples(message, "top", top_samples, len(top_scores))

    def _log_forager_selection_diagnostics(
        self, out: dict, idx_to_symbol: dict[int, str],
        *,
        active_entry_cooldowns: set[tuple[int, str]] | None = None,
        orchestrator_input: dict | None = None,
    ) -> None:
        """Emit throttled Rust-owned forager score and hysteresis diagnostics."""
        diagnostics = out.get("diagnostics", {}) if isinstance(out, dict) else {}
        selections = diagnostics.get("forager_selections", [])
        self._forager_ranking_required_by_side = {"long": False, "short": False}
        if not isinstance(selections, list) or not selections:
            self._forager_health_state = {}
            return
        selected_indices_by_pside = {
            selection["pside"]: list(selection.get("selected_symbol_indices") or ())
            for selection in selections
            if isinstance(selection, dict) and selection.get("pside") in ("long", "short")
        }
        planned_orders = out.get("orders") if isinstance(out, dict) else None
        twel_saturated = forager_health.twel_saturated_from_orchestrator_input(
            orchestrator_input,
            selected_symbol_indices=selected_indices_by_pside,
            planned_orders=planned_orders,
        )
        health_inputs = {
            selection["pside"]: {
                **selection,
                **(
                    {"twel_saturated": twel_saturated[selection["pside"]]}
                    if selection["pside"] in twel_saturated
                    else {}
                ),
                "forager_mode": selection["ranking_required"] or (
                    hasattr(self, "approved_coins_minus_ignored_coins")
                    and self.is_forager_mode(selection["pside"])
                ),
                "excluded_candidates": [
                    {
                        "symbol": idx_to_symbol[row["symbol_idx"]],
                        "feature": row["feature"],
                        "reason": row["reason"],
                    }
                    for row in selection["excluded_candidates"]
                ],
            }
            for selection in selections
        }
        health = forager_health.observe(
            self,
            health_inputs,
            now_ms=time.monotonic_ns() // 1_000_000,
            active_entry_cooldowns=active_entry_cooldowns,
        )
        if not hasattr(self, "_forager_selection_log_state"):
            self._forager_selection_log_state = {}
        if not hasattr(self, "_forager_selection_info_interval_ms"):
            self._forager_selection_info_interval_ms = 30 * 60 * 1000
        if not hasattr(self, "_forager_selection_debug_interval_ms"):
            self._forager_selection_debug_interval_ms = 5 * 60 * 1000

        def _symbol(idx) -> str:
            try:
                idx_int = int(idx)
            except (TypeError, ValueError):
                return "idx:unknown"
            symbol = idx_to_symbol.get(idx_int)
            if symbol is None:
                return f"idx:{idx_int}"
            return symbol_to_coin(symbol, verbose=False) or symbol

        def _event_symbol(idx) -> str:
            try:
                idx_int = int(idx)
            except (TypeError, ValueError):
                return "idx:unknown"
            symbol = idx_to_symbol.get(idx_int)
            if symbol is None:
                return f"idx:{idx_int}"
            return str(symbol)

        def _fmt_top(items: list[dict], limit: int, *, with_components: bool) -> str:
            parts = []
            for item in items[:limit]:
                if not isinstance(item, dict):
                    continue
                symbol = _symbol(item.get("symbol_idx"))
                score = float(item.get("score", 0.0) or 0.0)
                rank = int(item.get("rank", len(parts) + 1) or len(parts) + 1)
                markers = []
                if bool(item.get("selected")):
                    markers.append("sel")
                if bool(item.get("incumbent")):
                    markers.append("inc")
                suffix = f"({','.join(markers)})" if markers else ""
                if with_components:
                    vol = float(item.get("volume_component", 0.0) or 0.0)
                    ema = float(item.get("ema_readiness_component", 0.0) or 0.0)
                    vlt = float(item.get("log_range_component", 0.0) or 0.0)
                    parts.append(
                        f"{rank}:{symbol}={score:.6f}{suffix}"
                        f"[vol={vol:.3f},ema={ema:.3f},vlt={vlt:.3f}]"
                    )
                else:
                    parts.append(f"{rank}:{symbol}={score:.6f}{suffix}")
            return ",".join(parts) if parts else "-"

        def _fmt_events(events: list[dict], limit: int = 4) -> str:
            parts = []
            for event in events[:limit]:
                if not isinstance(event, dict):
                    continue
                incumbent = _symbol(event.get("incumbent_symbol_idx"))
                challenger = _symbol(event.get("challenger_symbol_idx"))
                gap = float(event.get("score_gap", 0.0) or 0.0)
                action = "kept" if bool(event.get("kept_incumbent")) else "replaced"
                parts.append(f"{action}:{incumbent}<->{challenger} gap={gap:.6f}")
            return ",".join(parts) if parts else "-"

        now_ms = utc_ms()
        for selection in selections:
            if not isinstance(selection, dict):
                continue
            pside = str(selection.get("pside") or "unknown")
            if pside in self._forager_ranking_required_by_side:
                self._forager_ranking_required_by_side[pside] = bool(
                    selection.get("ranking_required", False)
                )
            top_scores = [
                item
                for item in selection.get("top_scores", [])
                if isinstance(item, dict)
            ]
            events = [
                event
                for event in selection.get("hysteresis_events", [])
                if isinstance(event, dict)
            ]
            selected_symbols = tuple(
                _symbol(idx) for idx in selection.get("selected_symbol_indices", [])
            )
            incumbent_symbols = tuple(
                _symbol(idx) for idx in selection.get("incumbent_symbol_indices", [])
            )
            score_key = tuple(
                (
                    _symbol(item.get("symbol_idx")),
                    round(float(item.get("score", 0.0) or 0.0), 8),
                    bool(item.get("selected")),
                    bool(item.get("incumbent")),
                )
                for item in top_scores[:8]
            )
            event_key = tuple(
                (
                    _symbol(event.get("incumbent_symbol_idx")),
                    _symbol(event.get("challenger_symbol_idx")),
                    bool(event.get("kept_incumbent")),
                )
                for event in events
            )
            replacement_event_key = tuple(
                (
                    _symbol(event.get("incumbent_symbol_idx")),
                    _symbol(event.get("challenger_symbol_idx")),
                )
                for event in events
                if not bool(event.get("kept_incumbent"))
            )
            selected_set_key = tuple(sorted(selected_symbols))
            slots_to_fill = int(selection.get("slots_to_fill", 0) or 0)
            top_score_payload = []
            for item in top_scores[:8]:
                top_score_payload.append(
                    {
                        "symbol": _event_symbol(item.get("symbol_idx")),
                        "rank": int(
                            item.get("rank", len(top_score_payload) + 1)
                            or len(top_score_payload) + 1
                        ),
                        "score": float(item.get("score") or 0.0),
                        "volume_component": float(item.get("volume_component") or 0.0),
                        "ema_readiness_component": float(
                            item.get("ema_readiness_component") or 0.0
                        ),
                        "log_range_component": float(
                            item.get("log_range_component") or 0.0
                        ),
                        "selected": bool(item.get("selected")),
                        "incumbent": bool(item.get("incumbent")),
                    }
                )
            entry_health = health[pside]
            persistent = entry_health["persistent_exclusions"]
            deferral_reason = selection["deferral_reason"]
            reason_code = "rust_orchestrator_selection"
            if entry_health["stall_warning_due"]:
                reason_code = ReasonCodes.NO_ENTRIES_WITH_FREE_SLOTS
            elif persistent:
                reason_code = ReasonCodes.PERSISTENT_FEATURE_EXCLUSION
            elif deferral_reason:
                reason_code = deferral_reason
            exclusions = health_inputs[pside]["excluded_candidates"]
            status = "succeeded" if selected_symbols else "skipped"
            if deferral_reason:
                status = "deferred"
            Passivbot._emit_forager_selection_event(
                self,
                pside=pside,
                candidate_count=selection["candidate_count"],
                eligible_count=selection["eligible_count"],
                ranking_required=selection["ranking_required"],
                excluded_candidates=exclusions,
                feature_unavailable_count=len(exclusions),
                deferral_reason=deferral_reason,
                persistent_exclusions=persistent,
                entry_stall_ms=entry_health["stall_ms"],
                level="warning" if entry_health["stall_warning_due"] or persistent else "info",
                selected_symbols=tuple(
                    _event_symbol(idx)
                    for idx in (selection.get("selected_symbol_indices") or [])
                ),
                incumbent_symbols=tuple(
                    _event_symbol(idx)
                    for idx in (selection.get("incumbent_symbol_indices") or [])
                ),
                slots_open=slots_to_fill > 0,
                max_n_positions=None,
                slots_to_fill=slots_to_fill,
                volatility_drop_pct=None,
                score_hysteresis_margin=float(
                    selection.get("score_hysteresis_margin") or 0.0
                ),
                max_age_ms=None,
                fetch_budget=None,
                top_scores=top_score_payload,
                hysteresis_event_count=len(events),
                source="rust_orchestrator",
                status=status,
                reason_code=reason_code,
            )
            # Empty eligibility has no selection to change when only capacity
            # changes. Retain the real slot count in the durable/debug payload.
            info_key = (selected_set_key, slots_to_fill if selected_symbols else None)
            debug_key = (info_key, score_key)
            state = self._forager_selection_log_state.setdefault(pside, {})
            last_info_key = state.get("info_key")
            last_debug_key = state.get("debug_key")
            last_event_key = state.get("event_key")
            last_replacement_event_key = state.get("replacement_event_key")
            info_last_ms = int(state.get("info_last_ms", 0) or 0)
            debug_last_ms = int(state.get("debug_last_ms", 0) or 0)
            info_changed = info_key != last_info_key
            debug_changed = debug_key != last_debug_key
            event_changed = bool(event_key) and event_key != last_event_key
            replacement_changed = (
                bool(replacement_event_key)
                and replacement_event_key != last_replacement_event_key
            )
            periodic_info = (
                now_ms - info_last_ms
            ) >= self._forager_selection_info_interval_ms
            periodic_debug = (
                now_ms - debug_last_ms
            ) >= self._forager_selection_debug_interval_ms
            first_info = last_info_key is None
            quiet_selection_change = (
                info_changed and not incumbent_symbols and not event_key
            )

            if (
                first_info
                or replacement_changed
                or (periodic_info and bool(selected_symbols or incumbent_symbols))
                or (
                    info_changed
                    and (not quiet_selection_change or not selected_symbols)
                )
            ):
                reason = (
                    "hysteresis_replacement"
                    if replacement_changed
                    else "selection_changed" if info_changed else "periodic"
                )
                logging.info(
                    Passivbot._format_forager_selection_summary(
                        pside=pside,
                        slots_to_fill=selection.get("slots_to_fill", 0),
                        selected_symbols=selected_symbols,
                        incumbent_symbols=incumbent_symbols,
                        score_hysteresis_margin=selection.get("score_hysteresis_margin", 0.0),
                        reason=reason,
                        top_scores=[
                            (
                                _symbol(item.get("symbol_idx")),
                                item.get("rank", index + 1),
                                item.get("score", 0.0),
                            )
                            for index, item in enumerate(top_scores)
                        ],
                        hysteresis_events=[
                            (
                                _symbol(event.get("incumbent_symbol_idx")),
                                _symbol(event.get("challenger_symbol_idx")),
                                event.get("score_gap", 0.0),
                                bool(event.get("kept_incumbent")),
                            )
                            for event in events
                        ],
                    )
                )
                state["info_key"] = info_key
                state["event_key"] = event_key
                state["replacement_event_key"] = replacement_event_key
                state["info_last_ms"] = now_ms
            elif quiet_selection_change:
                logging.debug(
                    "[forager] %s selection changed without incumbents/events | slots=%s selected=%s "
                    "hyst=%.6f top=%s",
                    pside,
                    int(selection.get("slots_to_fill", 0) or 0),
                    ",".join(selected_symbols) if selected_symbols else "-",
                    float(selection.get("score_hysteresis_margin", 0.0) or 0.0),
                    _fmt_top(top_scores, 5, with_components=False),
                )
                state["info_key"] = info_key
            if debug_changed or event_changed or periodic_debug:
                logging.debug(
                    "[forager] %s score detail | slots=%s selected=%s incumbents=%s "
                    "hyst=%.6f top=%s events=%s",
                    pside,
                    int(selection.get("slots_to_fill", 0) or 0),
                    ",".join(selected_symbols) if selected_symbols else "-",
                    ",".join(incumbent_symbols) if incumbent_symbols else "-",
                    float(selection.get("score_hysteresis_margin", 0.0) or 0.0),
                    _fmt_top(top_scores, 12, with_components=True),
                    _fmt_events(events, limit=12),
                )
                state["debug_key"] = debug_key
                state["debug_last_ms"] = now_ms

    # Legacy init_fill_events, update_fill_events, etc. removed - using FillEventsManager

    async def update_open_orders(self):
        """Refresh open orders from the exchange and reconcile the local cache."""
        if not hasattr(self, "open_orders"):
            self.open_orders = {}
        if self.stop_signal_received:
            return False
        try:
            return await self._apply_open_orders_snapshot(await self.fetch_open_orders())
        except RateLimitExceeded:
            self._health_rate_limits = (
                int(getattr(self, "_health_rate_limits", 0) or 0) + 1
            )
            logging.warning(
                "[rate] hit rate limit while fetching open orders; retrying next cycle"
            )
            return False

    def get_exchange_time(self):
        """Return current exchange time in milliseconds."""
        return utc_ms()

    async def log_position_changes(self, positions_old, positions_new, rd=6):
        """Log position transitions for debugging when differences are detected."""
        psold = {
            (x["symbol"], x["position_side"]): {k: x[k] for k in ["size", "price"]}
            for x in positions_old
        }
        psnew = {
            (x["symbol"], x["position_side"]): {k: x[k] for k in ["size", "price"]}
            for x in positions_new
        }

        if psold == psnew:
            return  # No changes

        # Ensure both dicts have all keys
        for k in psnew:
            if k not in psold:
                psold[k] = {"size": 0.0, "price": 0.0}
        for k in psold:
            if k not in psnew:
                psnew[k] = {"size": 0.0, "price": 0.0}

        changed = []
        for k in psnew:
            if psold[k] != psnew[k]:
                changed.append(k)

        if not changed:
            return

        # Pre-calculate total WE per side for TWEL% display
        total_we_by_pside = {"long": 0.0, "short": 0.0}
        balance_raw = self.get_raw_balance()
        for pos in positions_new:
            sym = pos["symbol"]
            ps = pos["position_side"]
            sz = pos.get("size", 0.0)
            px = pos.get("price", 0.0)
            if sz != 0 and balance_raw > 0 and sym in self.c_mults:
                total_we_by_pside[ps] += (
                    pbr.qty_to_cost(sz, px, self.c_mults[sym]) / balance_raw
                )

        # Create PrettyTable for aligned output
        table = PrettyTable()
        table.border = False
        table.header = False
        table.padding_width = 0

        changed_symbols = list(dict.fromkeys(symbol for symbol, _pside in changed))
        from live.diagnostic_valuation import (
            DIAGNOSTIC_MAX_AGE_MS,
            observe_signed_entry_distance_fraction,
            remember_position_quotes,
        )

        snapshots = await self._get_live_market_snapshots(
            changed_symbols,
            max_age_ms=DIAGNOSTIC_MAX_AGE_MS,
            context="position_change_log",
            allow_completed_candle_fallback=True,
        )
        remember_position_quotes(self, snapshots, positions_new, now_ms=utc_ms())
        last_prices = {symbol: quote.last for symbol, quote in snapshots.items()}

        for symbol, pside in changed:
            old = psold[(symbol, pside)]
            new = psnew[(symbol, pside)]

            # classify action ------------------------------------------------
            if old["size"] == 0.0 and new["size"] != 0.0:
                action = "    new"
            elif new["size"] == 0.0:
                action = " closed"
            elif abs(new["size"]) > abs(old["size"]):
                action = "  added"
            elif abs(new["size"]) < abs(old["size"]):
                action = "reduced"
            else:
                action = "unknown"

            # Compute metrics for new pos
            wallet_exposure = (
                pbr.qty_to_cost(new["size"], new["price"], self.c_mults[symbol])
                / balance_raw
                if new["size"] != 0 and balance_raw > 0
                else 0.0
            )
            wel = float(self.bp(pside, "wallet_exposure_limit_ratio", symbol))
            allowance_fraction = float(
                self.bp(pside, "risk_we_excess_allowance_fraction", symbol)
            )
            twel = float(self.bot_value(pside, "total_wallet_exposure_limit_ratio") or 0.0)
            effective_allowance_fraction = effective_we_excess_allowance_fraction(
                wallet_exposure_limit_ratio=wel,
                risk_we_excess_allowance_fraction=allowance_fraction,
                total_wallet_exposure_limit_ratio=twel,
            )
            effective_wel = wel * (1.0 + effective_allowance_fraction)
            # WEL% = ratio against base WEL, WELe% = ratio against effective WEL (with excess allowance)
            WEL_ratio = wallet_exposure / wel if wel > 0.0 else 0.0
            WELe_ratio = wallet_exposure / effective_wel if effective_wel > 0.0 else 0.0

            last_price = last_prices.get(symbol)
            signed_entry_distance = None
            if new["size"] != 0.0 and math.isfinite(new["size"]):
                signed_entry_distance = observe_signed_entry_distance_fraction(
                    pside, new["price"], last_price
                )

            try:
                upnl = (
                    calc_pnl(
                        pside,
                        new["price"],
                        last_price,
                        new["size"],
                        self.inverse,
                        self.c_mults[symbol],
                    )
                    if last_price
                    else 0.0
                )
            except:
                upnl = 0.0

            emit_position_changed = getattr(self, "_emit_position_changed_event", None)
            if callable(emit_position_changed):
                emit_position_changed(
                    symbol=symbol,
                    pside=pside,
                    action=action.strip(),
                    old=old,
                    new=new,
                    wallet_exposure=wallet_exposure,
                    wel_ratio=WEL_ratio,
                    wele_ratio=WELe_ratio,
                    twel_ratio=total_we_by_pside[pside] / twel if twel > 0.0 else 0.0,
                    signed_entry_distance_fraction=signed_entry_distance,
                    upnl=upnl,
                    last_price=last_price,
                )

            coin = symbol_to_coin(symbol, verbose=False) or symbol
            # Format WEL percentages with padding for alignment
            wel_pct = round(WEL_ratio * 100)
            wele_pct = round(WELe_ratio * 100)
            # TWEL% = total WE for this side / TWEL
            twel = float(self.bot_value(pside, "total_wallet_exposure_limit_ratio") or 0.0)
            twel_pct = round(total_we_by_pside[pside] / twel * 100) if twel > 0.0 else 0
            wel_str = f"| {wel_pct:3d}% WEL, {wele_pct:3d}% WELe, {twel_pct:3d}% TWEL |"
            table.add_row(
                [
                    action + " ",
                    coin + " ",
                    pside + " ",
                    round_dynamic(old["size"], rd),
                    " @ ",
                    round_dynamic(old["price"], rd),
                    " -> ",
                    round_dynamic(new["size"], rd),
                    " @ ",
                    round_dynamic(new["price"], rd),
                    " WE: ",
                    pbr.round_dynamic(wallet_exposure, 3),
                    " ",
                    wel_str,
                    " Entry Distance: ",
                    format_entry_distance_percent(signed_entry_distance),
                    " upnl: ",
                    pbr.round_dynamic(upnl, 3),
                ]
            )

        if Passivbot._live_event_console_available(self):
            return

        # Print aligned table with [pos] prefix
        for line in table.get_string().splitlines():
            logging.info("[pos] %s", line)

    def _apply_positions_snapshot(
        self, positions_list_new: list[dict]
    ) -> tuple[list[dict], list[dict]]:
        """Apply a normalized positions snapshot and return (old_positions, new_positions)."""
        if not hasattr(self, "positions"):
            self.positions = {}
        if not hasattr(self, "fetched_positions"):
            self.fetched_positions = []
        active_symbols = list(getattr(self, "active_symbols", []) or [])
        fetched_positions_old = deepcopy(self.fetched_positions)
        self.fetched_positions = positions_list_new
        positions_new = {
            sym: {
                "long": {"size": 0.0, "price": 0.0},
                "short": {"size": 0.0, "price": 0.0},
            }
            for sym in set(list(self.positions) + active_symbols)
        }
        for elm in positions_list_new:
            symbol, pside, pprice = elm["symbol"], elm["position_side"], elm["price"]
            psize = abs(elm["size"]) * (
                -1.0 if elm["position_side"] == "short" else 1.0
            )
            if symbol not in positions_new:
                positions_new[symbol] = {
                    "long": {"size": 0.0, "price": 0.0},
                    "short": {"size": 0.0, "price": 0.0},
                }
            normalized_position = {"size": psize, "price": pprice}
            open_ts = self._position_open_timestamp_from_row(elm)
            if open_ts is not None:
                normalized_position["openTime"] = open_ts
            anchor_ts = self._position_anchor_timestamp_from_row(elm)
            if anchor_ts is not None:
                normalized_position["timestamp"] = anchor_ts
            update_ts = self._position_update_timestamp_from_row(elm)
            if update_ts is not None:
                normalized_position["lastUpdateTimestamp"] = update_ts
            positions_new[symbol][pside] = normalized_position
        self.positions = positions_new
        position_state = {
            (symbol, pside): (
                round(float(position.get("size") or 0.0), 12),
                round(float(position.get("price") or 0.0), 12),
            )
            for symbol, by_pside in positions_new.items()
            for pside, position in by_pside.items()
        }
        from live import position_fill_sync

        position_fill_sync.observe(self, position_state)
        held = {key for key, state in position_state.items() if state[0] and self.is_trailing(*key)}
        for key in set(getattr(self, "_trailing_anchors", {})) - held:
            del self._trailing_anchors[key]
            self.trailing_prices[key[0]][key[1]] = _trailing_bundle_default_dict()
        for key in held:
            position = positions_new[key[0]][key[1]]
            self._observe_trailing_position(key, (position["size"], position["price"]))
        return fetched_positions_old, self.fetched_positions

    def _normalize_balance_diagnostics(self, _raw_balance) -> dict:
        """Return the stable diagnostic state for connectors without a balance parser."""
        return unavailable_balance_composition()

    def _apply_balance_snapshot(self, balance_raw, balance_composition=None) -> bool:
        """Validate and apply a fetched balance snapshot to raw/snapped fields."""
        prepared = self._prepare_balance_snapshot(balance_raw)
        if prepared is None:
            return False
        prepared["balance_composition"] = (
            balance_composition
            if balance_composition is not None
            else unavailable_balance_composition(reason="raw_only_refresh")
        )
        self._commit_balance_snapshot(prepared)
        return True

    def _prepare_balance_snapshot(self, balance_raw) -> dict | None:
        """Validate and normalize a balance snapshot without committing it."""
        if not hasattr(self, "balance_override"):
            self.balance_override = None
        if not hasattr(self, "_balance_override_logged"):
            self._balance_override_logged = False
        if not hasattr(self, "previous_hysteresis_balance"):
            self.previous_hysteresis_balance = None
        if not hasattr(self, "balance_hysteresis_snap_fraction"):
            self.balance_hysteresis_snap_fraction = 0.02
        if not hasattr(self, "balance_raw"):
            self.balance_raw = self.get_raw_balance()
        if not hasattr(self, "_exchange_reported_balance_raw"):
            self._exchange_reported_balance_raw = self.balance_raw

        exchange_balance_raw = None
        exchange_balance_error = "none" if balance_raw is None else None
        if isinstance(balance_raw, bool):
            exchange_balance_error = "non-numeric"
        elif balance_raw is not None:
            try:
                exchange_balance_raw = float(balance_raw)
            except (TypeError, ValueError):
                exchange_balance_error = "non-numeric"
            else:
                if not math.isfinite(exchange_balance_raw):
                    exchange_balance_raw = None
                    exchange_balance_error = "non-finite"

        if self.balance_override is not None:
            try:
                if isinstance(self.balance_override, bool):
                    raise ValueError("boolean balance override")
                balance_raw = float(self.balance_override)
            except (TypeError, ValueError):
                logging.warning(
                    "non-numeric balance override; keeping previous balance"
                )
                return None
            if not math.isfinite(balance_raw):
                logging.warning("non-finite balance override; keeping previous balance")
                return None
            if exchange_balance_raw is not None:
                exchange_reported_balance_raw = exchange_balance_raw
            else:
                exchange_reported_balance_raw = self._exchange_reported_balance_raw
            return {
                "balance_raw": balance_raw,
                "balance_snapped": balance_raw,
                "exchange_reported_balance_raw": exchange_reported_balance_raw,
                "previous_hysteresis_balance": self.previous_hysteresis_balance,
                "used_override": True,
            }
        else:
            if exchange_balance_raw is None:
                exchange = getattr(self, "exchange", "unknown")
                user = getattr(self, "user", "unknown")
                quote = getattr(self, "quote", "unknown")
                raise RuntimeError(
                    "invalid exchange balance fetch result "
                    f"({exchange_balance_error}) for {exchange}/{user}/{quote}: {balance_raw!r}"
                )
            balance_raw = exchange_balance_raw
            if self.previous_hysteresis_balance is None:
                previous_hysteresis_balance = balance_raw
            else:
                previous_hysteresis_balance = self.previous_hysteresis_balance
            balance_snapped = pbr.hysteresis(
                balance_raw,
                previous_hysteresis_balance,
                self.balance_hysteresis_snap_fraction,
            )
            return {
                "balance_raw": balance_raw,
                "balance_snapped": balance_snapped,
                "exchange_reported_balance_raw": balance_raw,
                "previous_hysteresis_balance": balance_snapped,
                "used_override": False,
            }

    def _commit_balance_snapshot(self, prepared: dict) -> None:
        """Commit a prevalidated balance snapshot."""
        if prepared.get("used_override") and not self._balance_override_logged:
            logging.info("Using balance override: %.6f", float(prepared["balance_raw"]))
            self._balance_override_logged = True
        self._exchange_reported_balance_raw = prepared["exchange_reported_balance_raw"]
        self.previous_hysteresis_balance = prepared["previous_hysteresis_balance"]
        self.balance_raw = prepared["balance_raw"]
        self.balance = prepared["balance_snapped"]
        if "balance_composition" in prepared:
            self._balance_composition = prepared["balance_composition"]

    async def _apply_open_orders_snapshot(
        self,
        open_orders: list[dict] | None,
        *,
        allow_followup_positions_refresh: bool = True,
        reconcile_balance: bool = True,
    ) -> bool:
        """Apply a normalized open-orders snapshot, preserving legacy diff logging."""
        if open_orders in [None, False]:
            return False
        if not hasattr(self, "open_orders"):
            self.open_orders = {}
        if not hasattr(self, "state_change_detected_by_symbol"):
            self.state_change_detected_by_symbol = set()
        self.fetched_open_orders = open_orders
        guard = getattr(self, "_create_failure_guard", None)
        if guard is not None:
            guard.confirm(
                self,
                (
                    (order.get("symbol"), reconciler.extract_order_custom_id(order))
                    for order in open_orders
                ),
            )
        self._record_authoritative_surface(
            "open_orders", self._open_orders_signature(open_orders)
        )
        oo_ids_old = {
            elm["id"] for sublist in self.open_orders.values() for elm in sublist
        }
        oo_ids_new = {elm["id"] for elm in open_orders}
        added_orders = [oo for oo in open_orders if oo["id"] not in oo_ids_old]
        removed_orders = [
            oo
            for oo in [elm for sublist in self.open_orders.values() for elm in sublist]
            if oo["id"] not in oo_ids_new
        ]
        unexpected_open_orders_change = False
        schedule_update_positions = False
        unexpected_removed_symbols = set()
        if len(removed_orders) > 20:
            self._log_open_orders_snapshot_delta(
                direction="removed", order_count=len(removed_orders)
            )
        for order in removed_orders:
            cancelled_by_bot = False
            if hasattr(self, "order_matches_bot_cancellation"):
                cancelled_by_bot = self.order_matches_bot_cancellation(order)
            else:
                cancelled_by_bot = Passivbot.order_matches_bot_cancellation(self, order)
            if not cancelled_by_bot and not self.order_was_recently_cancelled(order):
                unexpected_open_orders_change = True
                schedule_update_positions = True
                unexpected_removed_symbols.add(order["symbol"])
                if len(removed_orders) <= 20:
                    self.log_order_action(
                        order, "missing order", "fetch_open_orders", level=logging.INFO
                    )
            elif len(removed_orders) <= 20:
                self.log_order_action(
                    order,
                    "removed order",
                    "fetch_open_orders",
                    level=logging.DEBUG,
                    context="bot_cancel_confirmed" if cancelled_by_bot else None,
                )
        if len(added_orders) > 20:
            self._log_open_orders_snapshot_delta(
                direction="added", order_count=len(added_orders)
            )
        else:
            for order in added_orders:
                created_by_bot = False
                if hasattr(self, "order_matches_recent_execution"):
                    created_by_bot = self.order_matches_recent_execution(order)
                else:
                    created_by_bot = Passivbot.order_matches_recent_execution(
                        self, order
                    )
                if not created_by_bot:
                    unexpected_open_orders_change = True
                self.log_order_action(
                    order, "added order", "fetch_open_orders", level=logging.DEBUG
                )
        self.open_orders = {}
        for elm in open_orders:
            if elm["symbol"] not in self.open_orders:
                self.open_orders[elm["symbol"]] = []
            self.open_orders[elm["symbol"]].append(elm)
        await self._detect_foreign_passivbot_orders(open_orders)
        balance_reconciled = False
        if reconcile_balance:
            balance_reconciled = self._reconcile_balance_after_open_orders_refresh()
        if balance_reconciled:
            await self.handle_balance_update(source="REST+open_orders")
        if schedule_update_positions:
            self.execution_scheduled = True
            self.state_change_detected_by_symbol.update(unexpected_removed_symbols)
            self._request_authoritative_confirmation(ACCOUNT_SURFACES)
            if allow_followup_positions_refresh:
                await asyncio.sleep(1.5)
                await self.update_positions_and_balance()
        elif unexpected_open_orders_change and not allow_followup_positions_refresh:
            self._request_authoritative_confirmation(ACCOUNT_SURFACES)
        return True

    async def _fetch_and_apply_positions(self):
        """Fetch raw positions, apply them to local state and return snapshots.

        Returns:
            Tuple of (success: bool, old_positions, new_positions).

        Raises:
            Exception: On API errors (caller handles via restart_bot_on_too_many_errors).
        """
        if not hasattr(self, "positions"):
            self.positions = {}
        res = await self.fetch_positions()
        if res is None:
            return False, None, None
        fetched_positions_old, fetched_positions_new = self._apply_positions_snapshot(
            res
        )
        return True, fetched_positions_old, fetched_positions_new

    async def update_positions(self, *, log_changes: bool = True):
        """Fetch positions, update local caches, and optionally log any changes."""
        ok, fetched_positions_old, fetched_positions_new = (
            await self._fetch_and_apply_positions()
        )
        if not ok:
            return False
        if log_changes and fetched_positions_old is not None:
            try:
                await self.log_position_changes(
                    fetched_positions_old, fetched_positions_new
                )
            except Exception as e:
                if not self._log_noncritical_market_snapshot_error(
                    "position-change diagnostics", e
                ):
                    logging.error(
                        "[pos] position-change diagnostics failed | "
                        "error_type=%s action=return_updated_positions",
                        bounded_exception_type(e),
                    )
        return True

    async def update_balance(self):
        """Fetch and apply the latest wallet balance.

        Returns:
            bool: True on success, False if balance_override is used but invalid.

        Raises:
            Exception: On API errors (caller handles via restart_bot_on_too_many_errors).
        """
        balance_override = getattr(self, "balance_override", None)
        if balance_override is not None:
            balance_raw = self.get_raw_balance()
        else:
            if not hasattr(self, "fetch_balance"):
                logging.debug("update_balance: no fetch_balance implemented")
                return False
            try:
                balance_raw = await self.fetch_balance()
            except state_refresh.AuthoritativeSurfaceUnavailable as exc:
                if exc.surface != "balance":
                    raise
                self._last_authoritative_block_reason = exc.reason
                return False
        return self._apply_balance_snapshot(balance_raw)

    def _reconcile_balance_after_open_orders_refresh(self) -> bool:
        """Exchange hook: adjust balance after fresh open-order state if needed."""
        return False

    def _reconcile_balance_after_positions_and_balance_refresh(self) -> bool:
        """Exchange hook: adjust balance after fresh positions+balance state if needed."""
        return False

    async def update_positions_and_balance(self):
        """Convenience helper to refresh both positions and balance concurrently."""
        balance_task = asyncio.create_task(self.update_balance())
        positions_task = asyncio.create_task(self._fetch_and_apply_positions())
        try:
            balance_ok, positions_res = await asyncio.gather(
                balance_task, positions_task
            )
        except Exception:
            for task in (balance_task, positions_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(balance_task, positions_task, return_exceptions=True)
            raise
        positions_ok, fetched_positions_old, fetched_positions_new = positions_res
        if positions_ok and fetched_positions_old is not None:
            try:
                await self.log_position_changes(
                    fetched_positions_old, fetched_positions_new
                )
            except Exception as e:
                if not self._log_noncritical_market_snapshot_error(
                    "position-change diagnostics", e
                ):
                    logging.error(
                        "[pos] position-change diagnostics failed | "
                        "error_type=%s action=continue_balance_reconciliation",
                        bounded_exception_type(e),
                    )
        if positions_ok:
            self._record_authoritative_surface(
                "positions", self._positions_signature(fetched_positions_new)
            )
        if balance_ok and positions_ok:
            self._reconcile_balance_after_positions_and_balance_refresh()
            self._record_authoritative_surface(
                "balance", round(float(self.get_hysteresis_snapped_balance()), 12)
            )
            await self.handle_balance_update(source="REST")
        return balance_ok, positions_ok

    def _calc_effective_min_cost_at_price(self, symbol: str, price: float) -> float:
        """Return executable min order cost at the given price for filter/gating logic."""
        qty_step = float(self.qty_steps[symbol])
        min_qty = float(self.min_qtys[symbol])
        min_cost = float(self.min_costs[symbol])
        c_mult = float(self.c_mults[symbol])
        if min_qty <= 0.0 and qty_step > 0.0:
            min_qty = qty_step
        min_entry_qty = pbr.calc_min_entry_qty_py(price, c_mult, qty_step, min_qty, min_cost)
        return float(pbr.qty_to_cost(min_entry_qty, price, c_mult))

    def _report_missing_quotes(self, reason, missing, *, refreshed_symbol=None):
        reports = getattr(self, "_missing_quote_reports", {})
        previous, last_report = reports.get(reason, (set(), 0.0))
        missing = set(missing)
        if refreshed_symbol is not None:
            # A single-symbol cost refresh has no new evidence about other quotes.
            if not missing and refreshed_symbol not in previous:
                return
            missing.update(previous - {refreshed_symbol})
        if not missing:
            reports.pop(reason, None)
            return
        now = time.monotonic()
        if missing == previous and now - last_report < 60:
            return
        reports[reason] = (missing, now)
        self._missing_quote_reports = reports
        self._emit_live_event(
            EventTypes.RISK_INPUT_STATUS, component="market.quotes", level="warning",
            status="degraded", reason_code=reason,
            data={"symbol_count": len(missing), "symbols": sorted(missing)[:8]},
        )

    async def update_effective_min_cost(self, symbol=None):
        """Refresh the legacy minimum-cost filter from an explicit market snapshot."""
        if not hasattr(self, "effective_min_cost"):
            self.effective_min_cost = {}
        symbols = sorted(self.get_symbols_approved_or_has_pos()) if symbol is None else [symbol]
        for requested in symbols:
            self.effective_min_cost.pop(requested, None)

        async def read(group):
            options = {}
            if group != symbols and market_data._accepts_kwarg(
                self._get_live_last_prices, "prefer_symbols"
            ):
                options["prefer_symbols"] = True
            return await self._get_live_last_prices(
                group, max_age_ms=600_000, context="effective_min_cost", **options
            )

        last_prices = await market_data.partition_market_quotes(
            symbols,
            read,
            max_age_ms=self._live_market_snapshot_max_age_ms(),
            partial_value=lambda snap: float(snap.last),
            on_retired_task=getattr(
                getattr(self, "market_snapshot_provider", None),
                "_register_retired_connector_task",
                None,
            ),
        )
        missing = []
        for requested in symbols:
            price = last_prices.get(requested)
            if price is None or not math.isfinite(price) or price <= 0.0:
                missing.append(requested)
                continue
            self.effective_min_cost[requested] = self._calc_effective_min_cost_at_price(
                requested, price
            )
        self._report_missing_quotes(
            "effective_min_cost_quote_unavailable", missing, refreshed_symbol=symbol
        )

    async def calc_ideal_orders(self):
        """Compute desired entry and exit orders for every active symbol."""
        ideal_orders = await self.calc_ideal_orders_orchestrator()
        return await self._finalize_exchange_ideal_orders(ideal_orders)

    async def _finalize_exchange_ideal_orders(self, ideal_orders, *, market_prices=None):
        return ideal_orders

    def _venue_executable_price(self, symbol, side, price):
        """Return the price `_finalize_exchange_ideal_orders` will submit."""
        return price

    def _protective_panic_target_psides_by_symbol(self) -> dict[str, set[str]]:
        """Return symbols/psides whose current live mode explicitly requires panic supervision."""
        candidate_symbols: set[str] = set()

        def position_size(pos_by_pside: dict, pside: str) -> Optional[float]:
            side_pos = pos_by_pside.get(pside)
            if not isinstance(side_pos, dict) or "size" not in side_pos:
                return None
            size_raw = side_pos["size"]
            if size_raw is None:
                return None
            return float(size_raw)

        for symbol, pos in (getattr(self, "positions", {}) or {}).items():
            if not isinstance(pos, dict):
                continue
            for pside in ("long", "short"):
                size = position_size(pos, pside)
                if size is not None and size != 0.0:
                    candidate_symbols.add(str(symbol))
                    break
        for symbol, orders in (getattr(self, "open_orders", {}) or {}).items():
            if orders:
                candidate_symbols.add(str(symbol))

        mode_getter = getattr(self, "_orchestrator_mode_override", None)
        forced_getter = getattr(self, "get_forced_PB_mode", None)
        runtime_forced = getattr(self, "_runtime_forced_modes", {}) or {}
        targets: dict[str, set[str]] = {}
        for symbol in sorted(candidate_symbols):
            for pside in ("long", "short"):
                mode = None
                if callable(mode_getter):
                    mode = mode_getter(pside, symbol)
                elif callable(forced_getter):
                    mode = forced_getter(pside, symbol)
                else:
                    forced_by_pside = runtime_forced.get(pside)
                    if isinstance(forced_by_pside, dict):
                        mode = forced_by_pside.get(symbol)
                if str(mode or "").strip().lower() == "panic":
                    targets.setdefault(symbol, set()).add(pside)
        return targets

    async def calc_protective_panic_ideal_orders_orchestrator(
        self,
        *,
        target_psides_by_symbol=None,
        market_snapshots=None,
        execution_types=None,
    ):
        """Compute panic-close ideal orders without normal EMA/candle/fill prerequisites."""
        self._current_planning_snapshot = None
        if not hasattr(self, "_hsl_protective_unavailable_symbols"):
            self._hsl_protective_unavailable_symbols = set()
        if target_psides_by_symbol is None:
            target_psides_by_symbol = (
                Passivbot._protective_panic_target_psides_by_symbol(self)
            )
        self._protective_panic_reconcile_psides_by_symbol = {
            symbol: set(psides) for symbol, psides in target_psides_by_symbol.items()
        }
        position_symbols = set()
        for symbol, pos in (getattr(self, "positions", {}) or {}).items():
            for pside in ("long", "short"):
                target_psides = target_psides_by_symbol.get(symbol)
                if target_psides is None or pside not in target_psides:
                    continue
                side_pos = pos.get(pside)
                if not isinstance(side_pos, dict) or "size" not in side_pos:
                    continue
                size_raw = side_pos["size"]
                if size_raw is None:
                    continue
                size = float(size_raw)
                if size != 0.0:
                    position_symbols.add(symbol)
        reconcile_symbols = sorted(target_psides_by_symbol)
        self._protective_panic_reconcile_symbols = reconcile_symbols
        symbols = sorted(position_symbols)
        self._hsl_protective_unavailable_symbols.difference_update(
            symbol
            for symbol in set(reconcile_symbols) - position_symbols
            if all(
                float(position.get("size", 0.0)) == 0.0
                for position in self.positions.get(symbol, {}).values()
            )
        )
        if not symbols:
            return {}

        try:
            if market_snapshots is None:
                market_snapshots = await self._get_orchestrator_market_snapshots(
                    symbols
                )
        except MarketSnapshotUnavailable as exc:
            # A quote outage in one scope must not strand independently ready
            # exits. Partition inputs before Rust; never discard part of its output.
            market_snapshots = {}
            max_age_ms = self._live_market_snapshot_max_age_ms()
            partial = getattr(exc, "partial_snapshots", None)
            if isinstance(partial, dict):
                now_ms = utc_ms()
                for symbol in symbols:
                    snap = partial.get(symbol)
                    if (
                        snap is not None
                        and snap.is_valid()
                        and snap.is_fresh(
                            now_ms,
                            market_data.effective_snapshot_max_age_ms(snap.source, max_age_ms),
                        )
                    ):
                        market_snapshots[symbol] = snap
            harvested_partials = set(market_snapshots)
            remaining = [symbol for symbol in symbols if symbol not in market_snapshots]
            if remaining and len(symbols) > 1:
                # Reserve half the fetch-to-hard-TTL headroom for planning, and cap
                # sibling waits against the actual remaining TTL of any ready quote
                # (including WS fallbacks harvested in partials or recovered by retry)
                # so a stalled probe cannot age out independently ready panic closes.
                timeout = (
                    max(
                        0.0,
                        float(max_age_ms)
                        - float(self._live_market_snapshot_fetch_max_age_ms()),
                    )
                    / 2000.0
                )
                loop = asyncio.get_running_loop()
                deadline = loop.time() + timeout

                def _tighten_deadline_for_ready_quote(snap) -> None:
                    nonlocal deadline
                    fetched_ms = getattr(snap, "fetched_ms", None)
                    source = getattr(snap, "source", None)
                    if fetched_ms is None or source is None:
                        return
                    eff_ttl_ms = market_data.effective_snapshot_max_age_ms(
                        source, max_age_ms
                    )
                    age_s = max(0.0, (utc_ms() - int(fetched_ms)) / 1000.0)
                    rem_s = max(0.0, (float(eff_ttl_ms) / 1000.0) - age_s)
                    deadline = min(deadline, loop.time() + rem_s * 0.5)

                for snap in market_snapshots.values():
                    _tighten_deadline_for_ready_quote(snap)

                slots = asyncio.Semaphore(8)
                abort_exc: BaseException | None = None
                tasks: list[asyncio.Task] = []
                already_cancelled: set[asyncio.Task] = set()
                retired_tasks: set[asyncio.Task] = set()

                def _cancel_once(task: asyncio.Task) -> None:
                    if (
                        not task.done()
                        and not task.cancelling()
                        and task not in already_cancelled
                    ):
                        already_cancelled.add(task)
                        task.cancel()

                def _abort_all(err: BaseException) -> None:
                    nonlocal abort_exc
                    current = asyncio.current_task()
                    if current in retired_tasks:
                        return
                    if abort_exc is None:
                        abort_exc = err
                    for task in tasks:
                        if task is not current and task not in retired_tasks:
                            _cancel_once(task)

                async def fetch_one(symbol):
                    if abort_exc is not None:
                        return {}
                    if deadline - loop.time() <= 0.0:
                        return {}
                    try:
                        async with slots:
                            current_task = asyncio.current_task()

                            def _probe_expired() -> bool:
                                return (
                                    abort_exc is not None
                                    or deadline - loop.time() <= 0.0
                                    or (
                                        current_task is not None
                                        and current_task in retired_tasks
                                    )
                                )

                            if _probe_expired():
                                return {}
                            options = {}
                            if market_data._accepts_kwarg(
                                self._get_orchestrator_market_snapshots, "prefer_symbols"
                            ):
                                options["prefer_symbols"] = True
                            from live.market_snapshot import (
                                bind_quote_probe_guard,
                                reset_quote_probe_guard,
                            )

                            guard_token = bind_quote_probe_guard(_probe_expired)
                            try:
                                return await self._get_orchestrator_market_snapshots(
                                    [symbol], **options
                                )
                            finally:
                                reset_quote_probe_guard(guard_token)
                    except asyncio.CancelledError:
                        if abort_exc is not None:
                            return {}
                        raise
                    except (MarketSnapshotUnavailable, TimeoutError):
                        return {}
                    except Exception as probe_exc:
                        _abort_all(probe_exc)
                        raise

                def _retire_stalled_tasks(stalled_tasks) -> None:
                    provider = getattr(self, "market_snapshot_provider", None)
                    register = getattr(provider, "_register_retired_connector_task", None)
                    for stalled in stalled_tasks:
                        if stalled in retired_tasks:
                            continue
                        retired_tasks.add(stalled)
                        if callable(register):
                            register(stalled)
                        else:
                            stalled.add_done_callback(
                                lambda t: None if t.cancelled() else t.exception()
                            )

                tasks = [asyncio.create_task(fetch_one(symbol)) for symbol in remaining]
                deadline_cancelled: set[asyncio.Task] = set()
                pending: set[asyncio.Task] = set(tasks)
                try:
                    while pending:
                        if abort_exc is not None:
                            done, still_pending = await asyncio.wait(
                                pending, timeout=0.05
                            )
                            if still_pending:
                                _retire_stalled_tasks(still_pending)
                            pending = set()
                            break
                        wait_s = max(0.0, deadline - loop.time())
                        if wait_s <= 0.0:
                            for ptask in list(pending):
                                deadline_cancelled.add(ptask)
                                _cancel_once(ptask)
                            _retire_stalled_tasks(pending)
                            pending = set()
                            break
                        done, pending = await asyncio.wait(
                            pending,
                            timeout=wait_s,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if not done and pending:
                            for ptask in list(pending):
                                deadline_cancelled.add(ptask)
                                _cancel_once(ptask)
                            _retire_stalled_tasks(pending)
                            pending = set()
                            break
                        for finished in done:
                            if finished.cancelled():
                                continue
                            if finished.exception() is not None:
                                continue
                            res = finished.result()
                            if isinstance(res, dict) and res:
                                market_snapshots.update(res)
                                for snap in res.values():
                                    _tighten_deadline_for_ready_quote(snap)
                    if deadline_cancelled and abort_exc is None:
                        await asyncio.sleep(0)
                except asyncio.CancelledError:
                    for task in tasks:
                        _cancel_once(task)
                    try:
                        unfinished = [t for t in tasks if not t.done()]
                        if unfinished:
                            await asyncio.wait(unfinished, timeout=0.05)
                    finally:
                        _retire_stalled_tasks(tasks)
                    raise
                completed_failures: list[BaseException] = []
                seen_failure_ids: set[int] = set()
                for task in tasks:
                    if task in retired_tasks:
                        continue
                    if task.done() and not task.cancelled():
                        task_exc = task.exception()
                        if task_exc is not None and id(task_exc) not in seen_failure_ids:
                            seen_failure_ids.add(id(task_exc))
                            completed_failures.append(task_exc)
                if abort_exc is not None and id(abort_exc) not in seen_failure_ids:
                    completed_failures.insert(0, abort_exc)
                if abort_exc is not None or completed_failures:
                    # Yield once so newly cancelled unwatched provider-owned fallback tasks
                    # process their CancelledError before the caller observes backoff.
                    # Keep this yield inside the cancellation ownership boundary so a parent
                    # cancel here still transfers every completed and unfinished probe task.
                    try:
                        await asyncio.sleep(0)
                    except asyncio.CancelledError:
                        _retire_stalled_tasks(tasks)
                        raise
                    unfinished = [t for t in tasks if not t.done()]
                    if unfinished:
                        _retire_stalled_tasks(unfinished)
                    from live.market_snapshot import combine_quote_failures

                    raise combine_quote_failures(completed_failures)
                for task in tasks:
                    if task in retired_tasks:
                        continue
                    if not task.done():
                        if task in deadline_cancelled:
                            continue
                    if task.cancelled():
                        if task in deadline_cancelled:
                            continue
                        raise asyncio.CancelledError()
            # Re-verify validity and source-specific age after probing so a harvested
            # partial that aged out during slow sibling probes excludes only itself
            # rather than deferring unrelated ready protective closes.
            now_after_probe = utc_ms()
            market_snapshots = {
                symbol: snap
                for symbol, snap in market_snapshots.items()
                if snap is not None
                and (
                    not callable(getattr(snap, "is_valid", None))
                    or (
                        snap.is_valid()
                        and snap.is_fresh(
                            now_after_probe,
                            market_data.effective_snapshot_max_age_ms(
                                getattr(snap, "source", None), max_age_ms
                            ),
                        )
                    )
                )
            }
            accepted_partial_degraded = {
                symbol: market_snapshots[symbol]
                for symbol in (harvested_partials & set(market_snapshots))
                if getattr(market_snapshots[symbol], "source", None)
                in market_data.DEGRADED_QUOTE_SOURCES
            }
            if accepted_partial_degraded:
                fallback_meta = {
                    symbol: {
                        "age_ms": max(0, now_after_probe - int(snap.fetched_ms)),
                        "max_age_ms": market_data.effective_snapshot_max_age_ms(
                            snap.source, max_age_ms
                        ),
                    }
                    for symbol, snap in accepted_partial_degraded.items()
                }
                market_data._record_degraded_quote_fallback_usage(
                    self,
                    accepted_partial_degraded,
                    fallback_meta,
                    context="orchestrator",
                    error_type=getattr(exc, "primary_error_type", None),
                )
            accepted_partial_primary = [
                symbol
                for symbol in (harvested_partials & set(market_snapshots))
                if getattr(market_snapshots[symbol], "source", None)
                not in market_data.DEGRADED_QUOTE_SOURCES
                and getattr(market_snapshots[symbol], "source", None)
                != "completed_candle_fallback"
            ]
            if accepted_partial_primary:
                market_data._record_primary_quote_recovery(
                    self, accepted_partial_primary, context="orchestrator"
                )
            unavailable = set(symbols) - set(market_snapshots)
            self._hsl_protective_unavailable_symbols.update(unavailable)
            logging.warning(
                "[risk] protective quote unavailable; retaining scoped orders | symbols=%s",
                ",".join(sorted(unavailable)),
            )
            if not market_snapshots:
                raise state_refresh.AuthoritativeSurfaceUnavailable(
                    "protective_planning_inputs",
                    "current protective market unavailable",
                ) from exc
            symbols = sorted(set(symbols) - unavailable)
            target_psides_by_symbol = {
                symbol: psides
                for symbol, psides in target_psides_by_symbol.items()
                if symbol not in unavailable
            }
            self._protective_panic_reconcile_symbols = sorted(target_psides_by_symbol)
            self._protective_panic_reconcile_psides_by_symbol = {
                symbol: set(psides)
                for symbol, psides in target_psides_by_symbol.items()
            }
            # Singleton quote reads replace the ledger signature. Record the exact
            # combined input cohort, preserving each quote's original fetched time.
            self._record_market_snapshot_surface(symbols, market_snapshots)
        try:
            planning_snapshot = planning_gates.build_protective_planning_snapshot(
                self, symbols, market_snapshots
            )
        except RuntimeError as exc:
            if isinstance(exc, PlanningSnapshotUnavailable):
                _, details = self._handle_staged_execution_precondition_error(exc)
                run_diagnostic_step(
                    "log protective planning snapshot unavailability",
                    lambda: self._log_staged_execution_defer(details),
                )
            elif not str(exc).startswith(
                "protective planning snapshot invalid before capture:"
            ):
                raise
            # Only known input readiness failures may defer before Rust.
            # Structural failures and native output validation remain fatal.
            raise state_refresh.AuthoritativeSurfaceUnavailable(
                "protective_planning_inputs", "current protective snapshot unavailable"
            ) from exc
        self._hsl_protective_unavailable_symbols.difference_update(symbols)
        self._current_planning_snapshot = planning_snapshot
        last_prices = planning_snapshot.last_prices()
        Passivbot._monitor_record_price_ticks(
            self,
            last_prices,
            ts=utc_ms(),
            source="protective_panic_market_snapshot_staged",
        )

        idx_to_symbol = dict(enumerate(symbols))
        inputs = []
        for idx, symbol in idx_to_symbol.items():
            snap = market_snapshots[symbol]
            for pside in sorted(target_psides_by_symbol[symbol]):
                policy = hsl_live.policy(self, pside, symbol)
                inputs.append(
                    {
                        "symbol_idx": idx,
                        "pside": pside,
                        "position_size": float(self.positions[symbol][pside]["size"]),
                        "order_book": {"bid": float(snap.bid), "ask": float(snap.ask)},
                        "price_step": float(self.price_steps[symbol]),
                        "execution_type": (
                            execution_types[symbol, pside]
                            if execution_types is not None
                            else (
                                policy["panic_close_order_type"]
                                if policy["enabled"]
                                else "limit"
                            )
                        ),
                    }
                )
        orders = reconciler.parse_and_validate_protective_closes(
            pbr.compute_protective_closes_json(json.dumps(inputs)),
            inputs,
        )
        ideal_orders: dict[str, list] = {}
        for order in orders:
            symbol = idx_to_symbol[int(order["symbol_idx"])]
            order_type = str(order["order_type"])
            order_type_id = int(pbr.order_type_snake_to_id(order_type))
            if "execution_type" not in order:
                raise ValueError(
                    f"Rust orchestrator order missing execution_type: {order!r}"
                )
            execution_type = str(order["execution_type"])
            execution_priority = str(order.get("execution_priority") or "")
            if execution_priority not in {"ordinary", "risk_critical"}:
                raise ValueError(
                    f"Rust orchestrator order missing valid execution_priority: {order!r}"
                )
            ideal_orders.setdefault(symbol, []).append(
                (
                    float(order["qty"]),
                    float(order["price"]),
                    order_type,
                    order_type_id,
                    execution_type,
                    execution_priority,
                )
            )
        ideal_orders_f, _wel_blocked = self._to_executable_orders(
            ideal_orders, last_prices
        )
        return self._finalize_reduce_only_orders(ideal_orders_f, last_prices)

    _strategy_params_to_rust_dict = planner_inputs.strategy_params_to_rust_dict
    _strategy_value = planner_inputs.strategy_value
    _bot_params_to_rust_dict = planner_inputs.bot_params_to_rust_dict

    def _unstuck_ema_required(
        self, pside: str, symbol: str, mode: Optional[str]
    ) -> bool:
        """Static input eligibility shared by live planning and candle warmup."""
        return bool(
            self.bp(pside, "unstuck_enabled", symbol)
            and self.bp(pside, "unstuck_ema_gating_enabled", symbol)
            and Passivbot._mode_override_to_orchestrator_mode(self, mode)
            not in {"manual", "panic"}
            and all(
                self.bp(pside, key, symbol) > 0.0
                for key in (
                    "unstuck_loss_allowance_fraction",
                    "unstuck_exposure_trigger_ratio",
                    "total_wallet_exposure_limit_ratio",
                )
            )
            and self.has_position(pside=pside, symbol=symbol)
        )

    def _pb_mode_to_orchestrator_mode(self, mode: str) -> str:
        m = (mode or "").strip().lower()
        if m == "tp_only_with_active_entry_cancellation":
            return "tp_only"
        if m in {"normal", "panic", "graceful_stop", "tp_only", "manual"}:
            return m
        return "manual"

    def _pside_blocks_new_entries(self, pside: str) -> bool:
        from config.activation import side_enabled
        if not side_enabled(self.config, pside):
            return True
        forced_mode = self.get_forced_PB_mode(pside)
        return forced_mode in {
            "panic",
            "graceful_stop",
            "tp_only",
            "tp_only_with_active_entry_cancellation",
            "manual",
        }

    def _build_live_symbol_universe(self) -> list[str]:
        symbols: set[str] = set()
        symbols |= set(getattr(self, "positions", {}))
        symbols |= set(getattr(self, "open_orders", {}))
        symbols |= set(getattr(self, "coin_overrides", {}))
        for pside in ("long", "short"):
            if self._pside_blocks_new_entries(pside):
                continue
            approved = self.approved_coins_minus_ignored_coins.get(pside, set())
            for symbol in approved:
                if self.is_approved(pside, symbol):
                    symbols.add(symbol)
        return sorted(symbols)

    def _mode_override_to_orchestrator_mode(self, mode: Optional[str]) -> Optional[str]:
        if mode is None:
            return None
        m = str(mode).strip().lower()
        if m == "tp_only_with_active_entry_cancellation":
            return "tp_only"
        if m in {"normal", "panic", "graceful_stop", "tp_only", "manual"}:
            return m
        return "manual"

    def _python_mode_from_orchestrator_state(
        self,
        pside: str,
        symbol: str,
        side_state: dict,
        explicit_override: Optional[str],
    ) -> str:
        if explicit_override:
            return str(explicit_override)
        if bool(side_state.get("active", False)):
            return "normal"
        return self.PB_mode_stop[pside]

    def _apply_orchestrator_symbol_states(
        self,
        diagnostics: dict,
        idx_to_symbol: dict[int, str],
        explicit_overrides: dict[str, dict[str, Optional[str]]],
    ) -> None:
        previous_PB_modes = (
            deepcopy(self.PB_modes) if hasattr(self, "PB_modes") else None
        )
        symbol_states = (
            diagnostics.get("symbol_states", [])
            if isinstance(diagnostics, dict)
            else []
        )
        if not symbol_states:
            return
        pb_modes = {"long": {}, "short": {}}
        for row in symbol_states:
            if not isinstance(row, dict):
                continue
            symbol = idx_to_symbol.get(int(row.get("symbol_idx", -1)))
            if symbol is None:
                continue
            for pside in ("long", "short"):
                side_state = row.get(pside, {})
                explicit_override = explicit_overrides.get(pside, {}).get(symbol)
                pb_modes[pside][symbol] = self._python_mode_from_orchestrator_state(
                    pside,
                    symbol,
                    side_state if isinstance(side_state, dict) else {},
                    explicit_override,
                )

        for symbol in (
            set(self.positions)
            | set(self.open_orders)
            | set(pb_modes["long"])
            | set(pb_modes["short"])
        ):
            for pside in ("long", "short"):
                if symbol not in pb_modes[pside]:
                    explicit_override = explicit_overrides.get(pside, {}).get(symbol)
                    if explicit_override:
                        pb_modes[pside][symbol] = str(explicit_override)
                    else:
                        pb_modes[pside][symbol] = self.PB_mode_stop[pside]

        forager_side_enabled: dict[str, bool] = {}
        for pside in ("long", "short"):
            try:
                forager_side_enabled[pside] = bool(self.is_forager_mode(pside))
            except Exception:
                forager_side_enabled[pside] = False

        newly_normal_forager_symbols: set[str] = set()
        if previous_PB_modes is not None or any(forager_side_enabled.values()):
            for pside in ("long", "short"):
                if not forager_side_enabled.get(pside, False):
                    continue
                prev_modes = (
                    previous_PB_modes.get(pside, {})
                    if isinstance(previous_PB_modes, dict)
                    else {}
                )
                for symbol, mode in pb_modes[pside].items():
                    if self._pb_mode_to_orchestrator_mode(mode) != "normal":
                        continue
                    prev_mode = (
                        prev_modes.get(symbol) if isinstance(prev_modes, dict) else None
                    )
                    if self._pb_mode_to_orchestrator_mode(prev_mode) != "normal":
                        newly_normal_forager_symbols.add(symbol)
        if newly_normal_forager_symbols:
            pending = set(
                getattr(self, "_forager_new_normal_warmup_symbols", set()) or set()
            )
            pending.update(newly_normal_forager_symbols)
            self._forager_new_normal_warmup_symbols = pending

        self.PB_modes = pb_modes
        self.active_symbols = sorted(
            set(pb_modes["long"]) | set(pb_modes["short"]) | set(self.open_orders)
        )
        res = log_dict_changes(previous_PB_modes, self.PB_modes)
        self._log_mode_changes(res, previous_PB_modes)

    async def _warmup_new_forager_normal_symbols(
        self, symbols: Iterable[str]
    ) -> set[str]:
        """Synchronously warm newly selected forager symbols before normal planning."""
        try:
            forager_enabled = any(
                self.is_forager_mode(pside) for pside in ("long", "short")
            )
        except Exception:
            forager_enabled = False
        if not forager_enabled:
            return set()
        pending_all = set(
            getattr(self, "_forager_new_normal_warmup_symbols", set()) or set()
        )
        if not pending_all:
            return set()
        symbol_set = {str(symbol) for symbol in symbols if symbol}
        pending = sorted(pending_all & symbol_set)
        if not pending:
            return set()
        attempts = getattr(self, "_forager_normal_warmup_attempt_ms", None)
        if not isinstance(attempts, dict):
            attempts = {}
        now_ms = utc_ms()
        retry_ms = 5 * 60 * 1000
        due = [
            symbol
            for symbol in pending
            if now_ms - int(attempts.get(symbol, 0) or 0) >= retry_ms
        ]
        if not due:
            return set()
        for symbol in due:
            attempts[symbol] = now_ms
        self._forager_normal_warmup_attempt_ms = attempts
        logging.debug(
            "[warmup] forager-selected normal warmup: %d symbols=%s",
            len(due),
            Passivbot._log_symbols(due, limit=8),
        )
        await self.warmup_candles_staggered(
            symbols_override=due,
            ttl_ms=0,
            skip_jitter=True,
            context="forager-selected warmup",
        )
        return set(due)

    def _orchestrator_mode_override(self, pside: str, symbol: str) -> Optional[str]:

        runtime_forced = (
            getattr(self, "_runtime_forced_modes", {}).get(pside, {}).get(symbol)
        )
        if runtime_forced:
            return self._apply_entry_eligibility_mode(
                pside, symbol, str(runtime_forced)
            )

        forced_mode = self.config_get(["live", "modes", pside], symbol)
        if forced_mode:
            return self._apply_entry_eligibility_mode(
                pside, symbol, expand_PB_mode(forced_mode)
            )
        if not self.markets_dict.get(symbol, {}).get("active", True):
            return "tp_only"
        ineligible_reason = getattr(self, "ineligible_symbols", {}).get(symbol)
        if ineligible_reason is not None:
            # Sizing a different instrument or settlement currency is unsafe.
            if ineligible_reason in {"not swap", "not linear", "wrong quote"}:
                return "manual"
            if ineligible_reason == "not active" or self.has_position(pside, symbol):
                return "tp_only"
            return "manual"
        from config.universe import always_include_matches

        if always_include_matches(
            self.config, pside, symbol,
            exchange=getattr(self, "exchange", None), market_symbol=symbol,
        ):
            return self._apply_entry_eligibility_mode(pside, symbol, "normal")
        return self._apply_entry_eligibility_mode(pside, symbol)

    def _build_orchestrator_mode_overrides(
        self, symbols: Iterable[str]
    ) -> dict[str, dict[str, Optional[str]]]:
        overrides: dict[str, dict[str, Optional[str]]] = {"long": {}, "short": {}}
        for pside in ("long", "short"):
            for symbol in symbols:
                overrides[pside][symbol] = self._orchestrator_mode_override(
                    pside, symbol
                )
        return overrides

    def _build_orchestrator_mode_overrides_fallback(
        self, symbols: Iterable[str]
    ) -> dict[str, dict[str, Optional[str]]]:
        overrides: dict[str, dict[str, Optional[str]]] = {"long": {}, "short": {}}
        pb_modes = getattr(self, "PB_modes", {})
        for pside in ("long", "short"):
            pside_modes = pb_modes.get(pside, {}) if isinstance(pb_modes, dict) else {}
            for symbol in symbols:
                mode = pside_modes.get(symbol)
                overrides[pside][symbol] = (
                    Passivbot._pb_mode_to_orchestrator_mode(self, mode)
                    if mode
                    else None
                )
        return overrides

    def _apply_entry_eligibility_mode(
        self, pside: str, symbol: str, mode: Optional[str] = None
    ) -> Optional[str]:
        """Block initials for managed symbols outside the current entry universe."""
        if self.is_approved(pside, symbol):
            return mode
        if str(mode or "").strip().lower() in {
            "manual",
            "panic",
            "graceful_stop",
            "tp_only",
            "tp_only_with_active_entry_cancellation",
        }:
            return mode
        return self.PB_mode_stop[pside]

    def _auto_unstuck_configured_live(self) -> bool:
        """Whether configured Rust unstuck logic consumes validated PnL inputs."""
        return self._pnls_manager is not None and self._unstuck_uses_realized_pnl()

    async def _load_orchestrator_ema_bundle(
        self, symbols: list[str], modes: dict[str, dict[str, str]]
    ) -> tuple[
        dict[str, dict[float, float]],
        dict[str, dict[float, float]],
        dict[str, dict[float, float]],
        dict[str, dict[float, float]],
        dict[str, float],
        dict[str, float],
    ]:
        """Fetch the EMA values required by the Rust orchestrator for the given symbols.

        Returns:
        - m1_close_emas[symbol][span] = ema_close
        - m1_volume_emas[symbol][span] = ema_quote_volume
        - m1_log_range_emas[symbol][span] = ema_log_range (1m)
        - h1_log_range_emas[symbol][span] = ema_log_range (1h)
        - volumes_long[symbol], log_ranges_long[symbol] (for convenience)
        """
        # All candle reads in the bundle, including RMS directionality after
        # the symbol EMA pass, share one remote acquisition deadline.
        self._orchestrator_schedule_forager_refresh = False
        budget = getattr(self.cm, "remote_fetch_budget", None)
        with budget(10.0) if callable(budget) else nullcontext():
            bundle = await Passivbot._collect_orchestrator_ema_bundle(
                self, symbols, modes
            )
        # Schedule background candidate refresh AFTER leaving the hot-path
        # remote_fetch_budget context so the worker does not inherit the
        # bundle's 10s deadline ContextVar.
        if (
            getattr(self, "_orchestrator_schedule_forager_refresh", False)
            and not Passivbot._shutdown_requested(self)
        ):
            self._orchestrator_schedule_forager_refresh = False
            schedule_forager_refresh = getattr(
                self, "_schedule_forager_candidate_candle_refresh", None
            )
            if callable(schedule_forager_refresh):
                schedule_forager_refresh()
        return bundle

    def _orchestrator_forager_score_weight(self, pside: str, key: str) -> float:
        """Return one validated forager score weight for orchestrator EMA gating."""
        weights = self.bot_value(pside, "forager_score_weights")
        if not isinstance(weights, dict):
            raise TypeError(
                f"bot.{pside}.forager_score_weights must be a dict; "
                f"got {type(weights).__name__}"
            )
        if key not in weights:
            raise KeyError(f"missing bot.{pside}.forager_score_weights.{key}")
        return Passivbot._positive_finite_warmup_value(
            weights[key],
            context=f"forager {pside}.score_weights.{key}",
            symbol="",
        )

    def _orchestrator_ema_span_requirements(
        self,
        symbols: list[str],
        modes: dict[str, dict[str, str]],
        strategy_kind: str,
    ) -> _OrchestratorEmaSpanRequirements:
        """Compute the EMA spans one orchestrator bundle must request.

        Synchronous helper: reads strategy, unstuck and forager configuration
        and current positions, performs no candle I/O and does not mutate
        ``self``. Invalid required spans raise (formatting the diagnostic label
        may consult the symbol-map cache via ``_log_symbol``).
        """
        need_close_spans: dict[str, set[float]] = {s: set() for s in symbols}
        need_unstuck_close_spans: dict[str, set[float]] = {s: set() for s in symbols}
        need_m1_lr_spans: dict[str, set[float]] = {s: set() for s in symbols}
        need_h1_lr_spans: dict[str, set[float]] = {s: set() for s in symbols}

        def _legacy_bp_warmup_value(pside: str, key: str, symbol: str) -> float:
            return Passivbot._legacy_bp_warmup_value(self, pside, key, symbol)

        for pside in ["long", "short"]:
            for symbol in symbols:
                strategy_getter = getattr(self, "_strategy_params_to_rust_dict", None)
                if callable(strategy_getter):
                    strategy_params = strategy_getter(pside, symbol)
                    price_ema_params = (
                        strategy_params["entry"]
                        if strategy_kind == "trailing_martingale"
                        else strategy_params
                    )
                    span0 = Passivbot._positive_finite_warmup_value(
                        price_ema_params["ema_span_0_minutes"],
                        context=f"strategy {pside}.ema_span_0_minutes",
                        symbol=symbol,
                    )
                    span1 = Passivbot._positive_finite_warmup_value(
                        price_ema_params["ema_span_1_minutes"],
                        context=f"strategy {pside}.ema_span_1_minutes",
                        symbol=symbol,
                    )
                else:
                    span0 = _legacy_bp_warmup_value(pside, "ema_span_0_minutes", symbol)
                    span1 = _legacy_bp_warmup_value(pside, "ema_span_1_minutes", symbol)
                    m1_span = _legacy_bp_warmup_value(
                        pside, "entry_log_range_ema_span_minutes", symbol
                    )
                    h1_span_legacy = _legacy_bp_warmup_value(
                        pside, "entry_log_range_ema_span_1h_candles", symbol
                    )
                    if h1_span_legacy <= 0.0:
                        h1_span_legacy = _legacy_bp_warmup_value(
                            pside, "entry_volatility_ema_span_hours", symbol
                        )
                    m1_weight = _legacy_bp_warmup_value(
                        pside, "entry_log_range_1m_slope", symbol
                    )
                    h1_weight = _legacy_bp_warmup_value(
                        pside, "entry_log_range_1h_slope", symbol
                    )
                    close_m1_weight = _legacy_bp_warmup_value(
                        pside, "close_log_range_1m_slope", symbol
                    )
                    close_h1_weight = _legacy_bp_warmup_value(
                        pside, "close_log_range_1h_slope", symbol
                    )
                    strategy_params = Passivbot._legacy_strategy_params(
                        span0=span0,
                        span1=span1,
                        m1_span=m1_span,
                        h1_span=h1_span_legacy,
                        entry_m1_weight=m1_weight,
                        entry_h1_weight=h1_weight,
                        close_m1_weight=close_m1_weight,
                        close_h1_weight=close_h1_weight,
                    )
                span2 = (
                    float((span0 * span1) ** 0.5)
                    if span0 > 0.0 and span1 > 0.0
                    else 0.0
                )
                for sp in (span0, span1, span2):
                    if sp > 0.0 and math.isfinite(sp):
                        need_close_spans[symbol].add(sp)
                if Passivbot._unstuck_ema_required(
                    self, pside, symbol, modes.get(pside, {}).get(symbol)
                ):
                    unstuck_spans = [
                        float(self.bp(pside, f"unstuck_ema_span_{i}_minutes", symbol))
                        for i in (0, 1)
                    ]
                    if any(
                        not math.isfinite(span) or span <= 0.0 for span in unstuck_spans
                    ):
                        raise ValueError(
                            f"invalid unstuck EMA spans for {symbol} {pside}: {unstuck_spans}"
                        )
                    need_unstuck_close_spans[symbol].update(
                        (*unstuck_spans, (unstuck_spans[0] * unstuck_spans[1]) ** 0.5)
                    )
                requirements = strategy_warmup_requirements(
                    strategy_params,
                    pside=pside,
                    symbol=symbol,
                    error_label="live warmup",
                )
                m1_lr_span = Passivbot._required_log_range_span(
                    strategy_params, requirements.max_m1_log_range_span_minutes, "1m", pside, symbol,
                )
                if m1_lr_span > 0.0:
                    need_m1_lr_spans[symbol].add(m1_lr_span)
                h1_span = Passivbot._required_h1_log_range_span_for_strategy(
                    strategy_params,
                    pside=pside,
                    symbol=symbol,
                )
                if h1_span > 0.0 and math.isfinite(h1_span):
                    need_h1_lr_spans[symbol].add(h1_span)

        # Forager metrics use global spans (per side); include them for all symbols.
        vol_span_long = float(
            Passivbot._live_forager_warmup_value(
                self, "long", "forager_volume_ema_span_minutes", ""
            )
            or 0.0
        )
        lr_span_long = float(
            Passivbot._live_forager_warmup_value(
                self, "long", "forager_log_range_ema_span_minutes", ""
            )
            or 0.0
        )
        vol_span_short = float(
            Passivbot._live_forager_warmup_value(
                self, "short", "forager_volume_ema_span_minutes", ""
            )
            or 0.0
        )
        lr_span_short = float(
            Passivbot._live_forager_warmup_value(
                self, "short", "forager_log_range_ema_span_minutes", ""
            )
            or 0.0
        )
        m1_volume_spans = sorted(
            {s for s in (vol_span_long, vol_span_short) if s > 0.0 and math.isfinite(s)}
        )
        m1_lr_spans = sorted(
            {s for s in (lr_span_long, lr_span_short) if s > 0.0 and math.isfinite(s)}
        )
        is_forager_mode = getattr(
            self, "is_forager_mode", lambda *args, **kwargs: False
        )

        def _forager_score_weight(pside: str, key: str) -> float:
            return Passivbot._orchestrator_forager_score_weight(self, pside, key)

        required_forager_volume_spans: set[float] = set()
        required_forager_m1_lr_spans: set[float] = set()
        if bool(is_forager_mode("long")):
            if vol_span_long > 0.0 and (
                _forager_score_weight("long", "volume") != 0.0
            ):
                required_forager_volume_spans.add(vol_span_long)
            if (
                lr_span_long > 0.0
                and _forager_score_weight("long", "log_range") != 0.0
            ):
                required_forager_m1_lr_spans.add(lr_span_long)
        if bool(is_forager_mode("short")):
            if vol_span_short > 0.0 and (
                _forager_score_weight("short", "volume") != 0.0
            ):
                required_forager_volume_spans.add(vol_span_short)
            if (
                lr_span_short > 0.0
                and _forager_score_weight("short", "log_range") != 0.0
            ):
                required_forager_m1_lr_spans.add(lr_span_short)
        return _OrchestratorEmaSpanRequirements(
            need_close_spans=need_close_spans,
            need_unstuck_close_spans=need_unstuck_close_spans,
            need_m1_lr_spans=need_m1_lr_spans,
            need_h1_lr_spans=need_h1_lr_spans,
            vol_span_long=vol_span_long,
            lr_span_long=lr_span_long,
            vol_span_short=vol_span_short,
            lr_span_short=lr_span_short,
            m1_volume_spans=m1_volume_spans,
            m1_lr_spans=m1_lr_spans,
            required_forager_volume_spans=required_forager_volume_spans,
            required_forager_m1_lr_spans=required_forager_m1_lr_spans,
        )

    async def _collect_orchestrator_ema_bundle(
        self, symbols: list[str], modes: dict[str, dict[str, str]]
    ):
        # Gather full EMA context for the live symbol universe.
        # Python should provide the market-state bundle; Rust decides which branches use it.
        self._forager_rank_feature_unavailable_by_side = {
            "long": set(),
            "short": set(),
        }
        self._orchestrator_ema_bundle_completed = False
        self._orchestrator_ema_bundle_allows_quote_retry = False
        self._orchestrator_ema_bundle_symbols = set()
        self._orchestrator_forager_m1_log_range_emas = {}
        self._monitor_runtime_forager_hints = {}
        self._orchestrator_signed_rms_directionality = {}
        self._orchestrator_forager_signed_rms_directionality = {}
        self._orchestrator_rms_directionality_unavailable = {}
        self._orchestrator_ema_unavailable_symbols = set()
        self._orchestrator_allow_missing_strategy_inputs_symbols = set()
        self._orchestrator_candidate_ema_unavailable_symbols = set()
        self._orchestrator_ema_unavailable_reasons = {}
        previous_ema_entry_cancellation_order_keys = set(
            getattr(self, "_orchestrator_ema_entry_cancellation_order_keys", set())
            or set()
        )
        previous_dynamic_forager_eligibility = {
            str(symbol): {
                str(pside) for pside in psides if str(pside) in {"long", "short"}
            }
            for symbol, psides in (
                getattr(
                    self,
                    "_orchestrator_dynamic_forager_eligibility_psides_by_symbol",
                    {},
                )
                or {}
            ).items()
        }
        self._orchestrator_dynamic_forager_eligibility_psides_by_symbol = {}
        bot_managed_orchestrator_modes = {"graceful_stop", "panic"}

        def is_bot_managed_entry_override(mode: object) -> bool:
            """Preserve ownership semantics erased by orchestrator normalization."""
            raw_mode = str(mode or "").strip().lower()
            if raw_mode == "tp_only_with_active_entry_cancellation":
                return True
            try:
                normalized_mode = Passivbot._mode_override_to_orchestrator_mode(
                    self, raw_mode
                )
            except Exception:
                return False
            return normalized_mode in bot_managed_orchestrator_modes

        retained_ema_entry_cancellation_order_keys = set()
        for order_key in previous_ema_entry_cancellation_order_keys:
            if not isinstance(order_key, tuple) or len(order_key) != 4:
                continue
            symbol, pside, _identity_kind, _identity = order_key
            raw_mode = (modes.get(str(pside), {}) or {}).get(str(symbol))
            if raw_mode is not None and not is_bot_managed_entry_override(raw_mode):
                continue
            for order in (getattr(self, "open_orders", {}) or {}).get(str(symbol), []):
                current_order_keys = reconciler.ema_entry_cancellation_order_keys(order)
                if order_key in current_order_keys:
                    retained_ema_entry_cancellation_order_keys.update(
                        current_order_keys
                    )
                    break
        self._orchestrator_ema_entry_cancellation_order_keys = (
            retained_ema_entry_cancellation_order_keys
        )
        ema_timings = EmaBundleTimings()
        Passivbot._emit_ema_bundle_started_event(self, symbols=symbols, modes=modes)
        strategy_kind = normalize_strategy_kind(
            get_optional_config_value(self.config, 'bot.portfolio.strategy_kind')
        )
        span_requirements = Passivbot._orchestrator_ema_span_requirements(
            self, symbols, modes, strategy_kind
        )
        need_close_spans = span_requirements.need_close_spans
        need_unstuck_close_spans = span_requirements.need_unstuck_close_spans
        need_m1_lr_spans = span_requirements.need_m1_lr_spans
        need_h1_lr_spans = span_requirements.need_h1_lr_spans
        vol_span_long = span_requirements.vol_span_long
        lr_span_long = span_requirements.lr_span_long
        vol_span_short = span_requirements.vol_span_short
        lr_span_short = span_requirements.lr_span_short
        m1_volume_spans = span_requirements.m1_volume_spans
        m1_lr_spans = span_requirements.m1_lr_spans
        required_forager_volume_spans = span_requirements.required_forager_volume_spans
        required_forager_m1_lr_spans = span_requirements.required_forager_m1_lr_spans
        is_forager_mode = getattr(
            self, "is_forager_mode", lambda *args, **kwargs: False
        )
        if not hasattr(self, "_orchestrator_prev_close_ema"):
            self._orchestrator_prev_close_ema = {}
        if not hasattr(self, "_orchestrator_close_ema_fallback_counts"):
            self._orchestrator_close_ema_fallback_counts = {}
        if not hasattr(self, "_orchestrator_ema_issue_last_log_ms"):
            self._orchestrator_ema_issue_last_log_ms = {}
        if not hasattr(self, "_orchestrator_forager_provisional_gap_inputs_active"):
            self._orchestrator_forager_provisional_gap_inputs_active = set()
        m1_max_age_by_symbol = {s: 60_000 for s in symbols}
        h1_max_age_by_symbol = {s: 600_000 for s in symbols}
        cache_only_symbols: set[str] = set()
        ema_unavailable_symbols: set[str] = set()
        ema_unavailable_reasons: dict[str, list[str]] = {}
        candidate_ema_unavailable_details: dict[
            str, list[tuple[str, str, tuple[str, ...], tuple[float, ...]]]
        ] = {}
        held_missing_input_details: dict[
            str, list[tuple[str, str, tuple[str, ...], tuple[float, ...]]]
        ] = {}
        held_missing_input_logs: list[tuple[str, str, str]] = []
        held_missing_input_symbols: set[str] = set()
        optional_ema_drops: dict[tuple[str, str, str], list[tuple[str, float]]] = {}
        close_ema_recoveries: dict[str, list[tuple[float, int]]] = {}
        close_ema_fallbacks: dict[str, list[tuple[float, int, int, str, str]]] = {}
        forager_gap_inputs_evaluated: set[tuple[str, str]] = set()
        forager_gap_inputs_consumed: set[tuple[str, str]] = set()

        def log_ema_issue(
            key: tuple,
            level: int,
            message: str,
            *args,
            interval_ms: int = 15 * 60 * 1000,
        ) -> None:
            """Throttle repeated EMA diagnostics without hiding first occurrence."""
            now = int(utc_ms())
            last = int(self._orchestrator_ema_issue_last_log_ms.get(key, 0) or 0)
            if now - last >= interval_ms:
                self._orchestrator_ema_issue_last_log_ms[key] = now
                logging.log(level, message, *args)
            else:
                logging.debug(message, *args)

        def record_optional_ema_drop(
            ema_type: str,
            symbol: str,
            span: float,
            reason_code: str,
            error_type: str,
        ) -> None:
            optional_ema_drops.setdefault(
                (ema_type, reason_code, error_type), []
            ).append((symbol, span))

        def record_forager_gap_consumption(
            symbol: str,
            ema_type: str,
            primary_spans: set[float],
            *,
            end_ts: Optional[int] = None,
        ) -> None:
            if (
                not primary_spans
                or not bool(is_forager_mode())
                or ema_type not in {"m1_volume", "forager_m1_log_range"}
            ):
                return
            metric = "quote_volume" if ema_type == "m1_volume" else "log_range"
            key = (symbol, metric)
            getter = getattr(
                self.cm,
                "ema_spans_use_provisional_internal_gap",
                None,
            )
            if not callable(getter):
                return
            forager_gap_inputs_evaluated.add(key)
            try:
                used = (
                    getter(symbol, primary_spans, timeframe="1m", end_ts=end_ts)
                    if end_ts is not None
                    else getter(symbol, primary_spans, timeframe="1m")
                )
            except TypeError as exc:
                if "end_ts" not in str(exc):
                    raise
                used = getter(symbol, primary_spans, timeframe="1m")
            if used:
                forager_gap_inputs_consumed.add(key)

        def ema_error_type(exc: Exception) -> str:
            name = type(exc).__name__
            return (
                name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name) else "Error"
            )

        def mark_ema_unavailable(symbol: str, reason: str) -> None:
            ema_unavailable_symbols.add(symbol)
            ema_unavailable_reasons.setdefault(str(reason), []).append(symbol)

        def has_position(symbol: str) -> bool:
            try:
                return bool(self.has_position(symbol=symbol))
            except Exception:
                return True

        def has_position_or_open_order(symbol: str) -> bool:
            if has_position(symbol):
                return True
            try:
                if bool(getattr(self, "open_orders", {}).get(symbol)):
                    return True
            except Exception:
                return True
            return False

        def candidate_only_forager_symbol(symbol: str) -> bool:
            if not bool(is_forager_mode()):
                return False
            if has_normal_planning_mode(symbol):
                return False
            if has_position_or_open_order(symbol):
                return False
            return True

        def required_ema_can_mark_nontradable(symbol: str) -> bool:
            if flat_forager_default_normal_symbol(symbol):
                return True
            if has_normal_planning_mode(symbol):
                return False
            if symbol in cache_only_symbols or candidate_only_forager_symbol(symbol):
                return True
            return False

        def required_ema_log_level(symbol: str) -> int:
            return (
                logging.DEBUG
                if required_ema_can_mark_nontradable(symbol)
                else logging.WARNING
            )

        def ema_candle_health_context(symbol: str) -> str:
            try:
                last_refresh_ms = int(self.cm.get_last_refresh_ms(symbol) or 0)
            except Exception:
                last_refresh_ms = 0
            try:
                staleness_ms = int(Passivbot._candle_staleness_ms(self, symbol))
            except Exception:
                staleness_ms = -1
            parts = [
                f"last_refresh_ms={last_refresh_ms}",
                f"staleness_ms={staleness_ms}",
            ]
            try:
                health = self.cm.get_completed_candle_health(
                    symbol, {"1m": 2}, now_ms=utc_ms()
                )
                tf = (health.get("timeframes", {}) or {}).get("1m", {})
                parts.extend(
                    [
                        f"latest_expected={tf.get('latest_expected_ts')}",
                        f"last_cached={tf.get('last_cached_ts')}",
                        f"missing={tf.get('missing_candles')}",
                        f"tail={tf.get('open_tail_gap')}",
                    ]
                )
            except Exception as exc:
                parts.append(f"health_error={type(exc).__name__}")
            return " ".join(parts)

        def ema_window_health_context(
            symbol: str, ema_type: str, spans: Iterable[float]
        ) -> str:
            span_values = []
            for raw_span in spans:
                try:
                    span = float(raw_span)
                except Exception:
                    continue
                if math.isfinite(span) and span > 0.0:
                    span_values.append(span)
            if not span_values:
                return ema_candle_health_context(symbol)
            max_span = max(span_values)
            if ema_type == "h1_log_range":
                timeframe = "1h"
                window = max(1, int(math.ceil(max_span)))
            else:
                timeframe = "1m"
                window = max(1, int(math.ceil(max_span)))
            parts = [
                f"ema_type={ema_type}",
                f"timeframe={timeframe}",
                f"window={window}",
            ]
            try:
                health = self.cm.get_completed_candle_health(
                    symbol, {timeframe: window}, now_ms=utc_ms()
                )
                tf = (health.get("timeframes", {}) or {}).get(timeframe, {})
                parts.extend(
                    [
                        f"latest_expected={tf.get('latest_expected_ts')}",
                        f"last_cached={tf.get('last_cached_ts')}",
                        f"last_disk={tf.get('last_disk_ts')}",
                        f"last_runtime={tf.get('last_runtime_ts')}",
                        f"missing={tf.get('missing_candles')}",
                        f"tail={tf.get('open_tail_gap')}",
                        f"tail_candles={tf.get('tail_gap_candles')}",
                        f"tail_age_ms={tf.get('tail_gap_age_ms')}",
                    ]
                )
                spans_report = tf.get("missing_spans_preview") or []
                if not spans_report:
                    spans_report = tf.get("missing_spans") or []
                if spans_report:
                    first = spans_report[0]
                    if isinstance(first, dict):
                        first_start = first.get("start_ts")
                        first_end = first.get("end_ts")
                        first_candles = first.get("candles")
                    else:
                        try:
                            first_start = int(first[0])
                            first_end = int(first[1])
                            period_ms = int(tf.get("period_ms") or ONE_MIN_MS)
                            first_candles = int(
                                (first_end - first_start) // period_ms + 1
                            )
                        except Exception:
                            first_start = first_end = first_candles = None
                    parts.extend(
                        [
                            f"first_missing_start={first_start}",
                            f"first_missing_end={first_end}",
                            f"first_missing_candles={first_candles}",
                        ]
                    )
            except Exception as exc:
                parts.append(f"health_error={type(exc).__name__}")
            try:
                projection_ctx = projection_contexts.get(symbol)
            except Exception:
                projection_ctx = None
            if projection_ctx is not None:
                parts.extend(
                    [
                        "projection_ctx=yes",
                        f"projection_last_cached={projection_ctx.get('last_cached_ts')}",
                        f"projection_latest_expected={projection_ctx.get('latest_expected_ts')}",
                        f"projection_tail_age_ms={projection_ctx.get('tail_gap_age_ms')}",
                    ]
                )
            else:
                parts.append("projection_ctx=no")
            return " ".join(parts)

        def has_default_entry_capacity(pside: str) -> bool:
            """Exclude disabled sides from implicit active-symbol normal mode."""
            try:
                return int(self.get_max_n_positions(pside)) > 0
            except Exception:
                # Minimal test/fallback bots may not expose the live helper.
                return True

        def normal_planning_psides(symbol: str) -> set[str]:
            """Return sides whose current Rust payload may place entries for symbol."""
            normal_psides: set[str] = set()
            pb_modes = getattr(self, "PB_modes", {})

            for pside in ("long", "short"):
                from config.activation import side_enabled
                if not side_enabled(self.config, pside):
                    continue
                explicit_mode = (modes.get(pside, {}) or {}).get(symbol)
                if explicit_mode is not None:
                    if (
                        Passivbot._mode_override_to_orchestrator_mode(
                            self, explicit_mode
                        )
                        == "normal"
                    ):
                        normal_psides.add(pside)
                    continue
                pside_modes = (
                    pb_modes.get(pside, {}) if isinstance(pb_modes, dict) else {}
                )
                if not isinstance(pside_modes, dict):
                    continue
                if symbol in pside_modes:
                    if (
                        has_default_entry_capacity(pside)
                        and Passivbot._pb_mode_to_orchestrator_mode(
                            self, pside_modes.get(symbol)
                        )
                        == "normal"
                    ):
                        normal_psides.add(pside)
                    continue
                try:
                    entries_blocked = Passivbot._pside_blocks_new_entries(self, pside)
                except Exception:
                    entries_blocked = False
                if (
                    has_default_entry_capacity(pside)
                    and not entries_blocked
                    and symbol in set(getattr(self, "active_symbols", []) or [])
                ):
                    normal_psides.add(pside)
            return normal_psides

        def has_normal_planning_mode(symbol: str) -> bool:
            return bool(normal_planning_psides(symbol))

        def has_resting_entry(symbol: str, pside: str) -> bool:
            for order in (getattr(self, "open_orders", {}) or {}).get(symbol, []):
                if str(order.get("position_side") or "") == pside and not bool(
                    order.get("reduce_only", order.get("reduceOnly", False))
                ):
                    return True
            return False

        def ema_entry_cancellation_order_keys(order: dict) -> set[tuple]:
            return reconciler.ema_entry_cancellation_order_keys(order)

        def has_previously_authorized_resting_entry(symbol: str, pside: str) -> bool:
            for order in (getattr(self, "open_orders", {}) or {}).get(symbol, []):
                if str(order.get("position_side") or "") != pside or bool(
                    order.get("reduce_only", order.get("reduceOnly", False))
                ):
                    continue
                order_keys = ema_entry_cancellation_order_keys(order)
                if order_keys & previous_ema_entry_cancellation_order_keys:
                    return True
            return False

        def dynamic_forager_normal_psides(symbol: str) -> set[str]:
            """Return currently or previously proven dynamic forager sides."""
            dynamic_psides: set[str] = set()
            current_normal_psides = normal_planning_psides(symbol)
            for pside in ("long", "short"):
                explicit_mode = (modes.get(pside, {}) or {}).get(symbol)
                retained_previous = pside in previous_dynamic_forager_eligibility.get(
                    symbol, set()
                ) and (
                    explicit_mode is None
                    or is_bot_managed_entry_override(explicit_mode)
                )
                if explicit_mode is not None and not retained_previous:
                    continue
                try:
                    if (
                        has_default_entry_capacity(pside)
                        and bool(is_forager_mode(pside))
                        and (
                            pside in current_normal_psides
                            or retained_previous
                            or (
                                has_resting_entry(symbol, pside)
                                and has_previously_authorized_resting_entry(
                                    symbol, pside
                                )
                            )
                        )
                    ):
                        dynamic_psides.add(pside)
                except Exception:
                    continue
            return dynamic_psides

        def dynamic_forager_managed_entry_psides(symbol: str) -> set[str]:
            """Return forager sides where Passivbot still owns entry cancellation.

            Temporary safety overrides such as HSL graceful-stop may replace
            ``normal`` during startup while a bot-created entry is still resting.
            Those modes do not transfer entry ownership to the operator.
            """
            managed_psides = dynamic_forager_normal_psides(symbol)
            for pside in ("long", "short"):
                explicit_mode = (modes.get(pside, {}) or {}).get(symbol)
                if explicit_mode is None:
                    continue
                try:
                    if bool(is_forager_mode(pside)) and (
                        is_bot_managed_entry_override(explicit_mode)
                    ):
                        managed_psides.add(pside)
                except Exception:
                    continue
            return managed_psides

        def has_explicit_normal_planning_mode(symbol: str) -> bool:
            """Return True when any normal side is not dynamically forager-selected."""
            normal_psides = normal_planning_psides(symbol)
            return bool(normal_psides - dynamic_forager_normal_psides(symbol))

        def flat_forager_default_normal_symbol(symbol: str) -> bool:
            # A resting order must not promote a flat, forager-selected symbol
            # into the account-fatal required-input path. Marking it
            # nontradable lets Rust emit no ideal order, so normal
            # reconciliation retires the stale resting order while candle
            # health recovers. Held positions remain on the strict path.
            if has_position(symbol):
                return False
            if has_explicit_normal_planning_mode(symbol):
                return False
            # Forager evaluates the full eligible universe before a candidate
            # becomes selected/active. A flat dynamically managed candidate
            # therefore remains symbol-scoped even when it is not yet present
            # in ``active_symbols``.
            return bool(dynamic_forager_managed_entry_psides(symbol))

        def is_approved_for_side(pside: str, symbol: str) -> bool:
            approved_map = getattr(self, "approved_coins_minus_ignored_coins", None)
            if isinstance(approved_map, dict) and pside in approved_map:
                return symbol in (approved_map.get(pside) or set())
            is_approved_fn = getattr(self, "is_approved", None)
            if callable(is_approved_fn):
                try:
                    return bool(is_approved_fn(pside, symbol))
                except Exception:
                    return False
            return True

        def has_priority_normal_planning_mode(symbol: str) -> bool:
            """Return True for explicit, fixed-side, or already-selected normal modes.

            Unselected flat forager candidates that are only present in
            ``active_symbols`` (before ``PB_modes`` selects them) stay
            cache-only on the hot planning path and are populated by the
            background forager refresher. A non-forager side only promotes a
            symbol when it has an explicit/PB_modes normal mode or belongs to
            that side's approved set.
            """
            pb_modes = getattr(self, "PB_modes", {})
            active_set = set(getattr(self, "active_symbols", []) or [])
            for pside in ("long", "short"):
                from config.activation import side_enabled
                if not side_enabled(self.config, pside):
                    continue
                explicit_mode = (modes.get(pside, {}) or {}).get(symbol)
                if explicit_mode is not None:
                    if (
                        Passivbot._mode_override_to_orchestrator_mode(
                            self, explicit_mode
                        )
                        == "normal"
                    ):
                        return True
                    continue
                pside_modes = (
                    pb_modes.get(pside, {}) if isinstance(pb_modes, dict) else {}
                )
                if isinstance(pside_modes, dict) and symbol in pside_modes:
                    if (
                        has_default_entry_capacity(pside)
                        and Passivbot._pb_mode_to_orchestrator_mode(
                            self, pside_modes.get(symbol)
                        )
                        == "normal"
                    ):
                        return True
                    continue
                if bool(is_forager_mode(pside)):
                    continue
                try:
                    entries_blocked = Passivbot._pside_blocks_new_entries(self, pside)
                except Exception:
                    entries_blocked = False
                if (
                    has_default_entry_capacity(pside)
                    and not entries_blocked
                    and symbol in active_set
                    and is_approved_for_side(pside, symbol)
                ):
                    return True
            return False

        forager_cached_metric_max_age_by_symbol: dict[str, int] = {}
        forager_projection_max_age_by_symbol: dict[str, int] = {}
        max_calls_i = 0
        cache_only_stale: set[str] = set()
        if is_forager_mode():
            priority_symbols = []
            secondary_symbols = []
            for sym in symbols:
                has_pos = self.has_position(symbol=sym)
                has_oo = (
                    bool(self.open_orders.get(sym))
                    if hasattr(self, "open_orders")
                    else False
                )
                if has_pos or has_oo or has_priority_normal_planning_mode(sym):
                    priority_symbols.append(sym)
                else:
                    secondary_symbols.append(sym)
            cache_only_ttl = 365 * 24 * 3600 * 1000
            max_calls = get_optional_live_value(
                self.config, "max_ohlcv_fetches_per_minute", 0
            )
            try:
                max_calls_i = int(max_calls) if max_calls is not None else 0
            except Exception:
                max_calls_i = 0
            priority_max_age_ms = int(
                Passivbot._forager_target_staleness_ms(
                    self,
                    max(1, len(priority_symbols) + len(secondary_symbols)),
                    max_calls_i,
                )
            )
            for sym in priority_symbols:
                forager_cached_metric_max_age_by_symbol[sym] = priority_max_age_ms
            if secondary_symbols:
                secondary_surface_count = sum(
                    1 + int(bool(need_h1_lr_spans.get(sym)))
                    for sym in secondary_symbols
                )
                secondary_max_age_ms = int(
                    Passivbot._forager_target_staleness_ms(
                        self, secondary_surface_count, max_calls_i
                    )
                )
                now_ms = Passivbot._completed_candle_health_now_ms(self)
                cache_only_never_fetched = set()
                stale_unavailable = set()
                for sym in secondary_symbols:
                    cache_only_symbols.add(sym)
                    forager_cached_metric_max_age_by_symbol[sym] = int(
                        secondary_max_age_ms
                    )
                    forager_projection_max_age_by_symbol[sym] = int(
                        secondary_max_age_ms
                    )
                    m1_max_age_by_symbol[sym] = cache_only_ttl
                    h1_max_age_by_symbol[sym] = cache_only_ttl
                    try:
                        never_fetched = (
                            int(self.cm.get_last_refresh_ms(sym) or 0) <= 0
                            and int(self.cm.get_last_final_ts(sym) or 0) <= 0
                        )
                    except Exception:
                        never_fetched = True
                    if never_fetched:
                        cache_only_never_fetched.add(sym)
                        continue
                    staleness_ms = self._candle_staleness_ms(sym, now_ms=now_ms)
                    if staleness_ms > secondary_max_age_ms:
                        stale_unavailable.add(sym)
                    elif staleness_ms > ONE_MIN_MS:
                        cache_only_stale.add(sym)
                cache_only_never_fetched.update(stale_unavailable)
                logging.debug(
                    "[candle] orchestrator forager EMA cache-only priority=%d secondary=%d budget=0 max_staleness=%ds unavailable=%d max_ohlcv_fetches_per_minute=%d",
                    len(priority_symbols),
                    len(secondary_symbols),
                    int(secondary_max_age_ms / 1000),
                    len(cache_only_never_fetched),
                    int(max_calls_i),
                )
            else:
                cache_only_never_fetched = set()
        else:
            cache_only_never_fetched = set()

        projection_contexts: dict[str, dict] = {}
        for sym in symbols:
            try:
                ctx = Passivbot._active_tail_gap_projection_context(self, sym)
            except Exception as exc:
                logging.debug(
                    "[candle] open-tail EMA projection context failed %s | error_type=%s",
                    Passivbot._log_symbol(sym),
                    type(exc).__name__,
                )
                ctx = None
            if ctx is None and sym in forager_projection_max_age_by_symbol:
                try:
                    now_ms = Passivbot._completed_candle_health_now_ms(self)
                    latest_expected = (now_ms // ONE_MIN_MS) * ONE_MIN_MS - ONE_MIN_MS
                    last_cached = int(self.cm.get_last_final_ts(sym) or 0)
                    max_tail_gap_ms = int(forager_projection_max_age_by_symbol[sym])
                    tail_gap_age_ms = max(0, int(latest_expected) - int(last_cached))
                    if last_cached > 0 and tail_gap_age_ms <= max_tail_gap_ms:
                        ctx = {
                            "symbol": str(sym),
                            "latest_expected_ts": int(latest_expected),
                            "last_cached_ts": int(last_cached),
                            "tail_gap_age_ms": int(tail_gap_age_ms),
                            "tail_gap_candles": int(tail_gap_age_ms // ONE_MIN_MS),
                            "max_tail_gap_ms": int(max_tail_gap_ms),
                            "reason": "forager_stale_tail_projection",
                        }
                except Exception as exc:
                    logging.debug(
                        "[candle] forager tail projection context failed %s | error_type=%s",
                        Passivbot._log_symbol(sym),
                        type(exc).__name__,
                    )
            if ctx is not None:
                projection_contexts[sym] = ctx
        if projection_contexts:
            examples = []
            for sym, ctx in sorted(projection_contexts.items())[:8]:
                try:
                    tail_age_ms = int(ctx.get("tail_gap_age_ms") or 0)
                    tail_candles = int(ctx.get("tail_gap_candles") or 0)
                    latest_expected = ctx.get("latest_expected_ts")
                    last_cached = ctx.get("last_cached_ts")
                    reason = ctx.get("reason") or "open_tail_gap_projection"
                    examples.append(
                        f"{Passivbot._log_symbol(sym)} tail={tail_candles}"
                        f" age_ms={tail_age_ms} last_cached={last_cached}"
                        f" latest_expected={latest_expected} reason={reason}"
                    )
                except Exception:
                    examples.append(Passivbot._log_symbol(sym))
            log_ema_issue(
                ("open_tail_projection_context_summary",),
                logging.DEBUG,
                "[candle] open-tail EMA projection contexts | symbols=%d | %s",
                len(projection_contexts),
                "; ".join(examples),
                interval_ms=15 * 60 * 1000,
            )
        self._orchestrator_ema_projection_symbols = set()
        self._orchestrator_ema_projection_details = {}
        forager_cached_ema_fallbacks: dict[str, list[tuple[str, float, int]]] = {}

        async def fetch_cached_forager_metrics(
            symbol: str,
            spans: list[float],
            metric_key: str,
            *,
            timeframe: str = "1m",
            diagnostic_key: Optional[str] = None,
        ) -> dict[float, float]:
            if not spans:
                return {}
            max_staleness_ms = forager_cached_metric_max_age_by_symbol.get(symbol)
            if max_staleness_ms is None:
                return {}
            cached_age_ms: Optional[int] = None
            if timeframe == "1h":
                # A newly finalized hourly bucket is one full candle interval
                # ahead of the prior cached bucket. Enforce the configured
                # budget against the candle manager's replay-aware clock since
                # that bucket became due, then include the expected interval for
                # the cache reader's timestamp-gap bound.
                period_ms = 60 * ONE_MIN_MS
                try:
                    last_cached = int(
                        self.cm.get_last_final_ts(symbol, timeframe=timeframe) or 0
                    )
                    now_ms = int(self.cm._now_ms())
                except Exception:
                    return {}
                latest_expected = (now_ms // period_ms) * period_ms - period_ms
                if last_cached <= 0:
                    return {}
                if last_cached < latest_expected:
                    first_missing_finalized_at = last_cached + 2 * period_ms
                    cached_age_ms = max(0, now_ms - first_missing_finalized_at)
                    if cached_age_ms > int(max_staleness_ms):
                        return {}
                max_staleness_ms = int(max_staleness_ms) + 60 * ONE_MIN_MS
            cached = await Passivbot._get_forager_cached_ema_metric_spans(
                self,
                symbol,
                {metric_key: [float(span) for span in spans]},
                max_staleness_ms=int(max_staleness_ms),
                window_candles=max(
                    1, int(math.ceil(max(float(span) for span in spans)))
                ),
                timeframe=timeframe,
            )
            metric_values = cached.get(metric_key, {})
            if cached_age_ms is None:
                try:
                    cached_age_ms = int(Passivbot._candle_staleness_ms(self, symbol))
                except Exception:
                    cached_age_ms = -1
            out: dict[float, float] = {}
            for span in spans:
                val = metric_values.get(float(span))
                if val is None or not math.isfinite(float(val)):
                    continue
                out[float(span)] = float(val)
                forager_cached_ema_fallbacks.setdefault(symbol, []).append(
                    (
                        diagnostic_key or metric_key,
                        float(span),
                        int(cached_age_ms),
                    )
                )
            return out

        async def fetch_cached_forager_metric(
            symbol: str,
            span: float,
            metric_key: str,
            *,
            timeframe: str = "1m",
            diagnostic_key: Optional[str] = None,
        ) -> Optional[float]:
            values = await fetch_cached_forager_metrics(
                symbol,
                [float(span)],
                metric_key,
                timeframe=timeframe,
                diagnostic_key=diagnostic_key,
            )
            return values.get(float(span))

        async def fetch_map(symbol: str, spans: list[float], fn, ema_type: str):
            """Return the values and whether one primary batch covered every span."""
            out: dict[float, float] = {}
            primary_spans: set[float] = set()
            cached_fallback_spans: set[float] = set()
            if not spans:
                return out, False
            metric_key = {
                "m1_volume": "qv",
                "m1_log_range": "forager_log_range",
                "forager_m1_log_range": "forager_log_range",
            }.get(ema_type)
            batched_values: Optional[dict[float, float]] = None
            try:
                batched_values = await fetch_batched_ema_values(
                    symbol,
                    spans,
                    ema_type,
                    forager_log_range=(ema_type in ("m1_log_range", "forager_m1_log_range")),
                )
            except Exception:
                # A widest-window batch failure does not prove that each
                # narrower span is unavailable. Retry spans independently
                # before considering bounded cached fallback.
                batched_values = None
            cached_fallbacks: dict[float, float] = {}
            if metric_key is not None and batched_values is not None:
                fallback_spans = [
                    float(span)
                    for span in spans
                    if float(span) not in batched_values
                    or not math.isfinite(
                        float(batched_values.get(float(span), float("nan")))
                    )
                ]
                cached_fallbacks = await fetch_cached_forager_metrics(
                    symbol, fallback_spans, metric_key
                )
            for sp in spans:
                Passivbot._raise_if_shutdown_requested(self, f"ema_{ema_type}")
                span = float(sp)
                try:
                    val = float(
                        batched_values[span]
                        if batched_values is not None
                        else await fn(symbol, span)
                    )
                except Exception as e:
                    if metric_key is not None:
                        fallback = cached_fallbacks.get(span)
                        if fallback is None and batched_values is None:
                            fallback = await fetch_cached_forager_metric(
                                symbol, span, metric_key
                            )
                        if fallback is not None:
                            out[span] = fallback
                            cached_fallback_spans.add(span)
                            continue
                    record_optional_ema_drop(
                        ema_type, symbol, span, "exception", ema_error_type(e)
                    )
                    continue
                if math.isinf(val):
                    raise RuntimeError(
                        f"[ema] non-finite {ema_type} value {val} "
                        f"for {symbol} span={span:.8g}"
                    )
                if math.isfinite(val):
                    out[span] = val
                    primary_spans.add(span)
                else:
                    if metric_key is not None:
                        fallback = cached_fallbacks.get(span)
                        if fallback is None and batched_values is None:
                            fallback = await fetch_cached_forager_metric(
                                symbol, span, metric_key
                            )
                        if fallback is not None:
                            out[span] = fallback
                            cached_fallback_spans.add(span)
                            continue
                    record_optional_ema_drop(
                        ema_type, symbol, span, "non_finite_value", "NonFiniteValue"
                    )
            record_forager_gap_consumption(symbol, ema_type, primary_spans)
            if cached_fallback_spans:
                last_final_fn = getattr(self.cm, "get_last_final_ts", None)
                cached_end_ts = (
                    int(last_final_fn(symbol) or 0)
                    if callable(last_final_fn)
                    else 0
                )
                record_forager_gap_consumption(
                    symbol,
                    ema_type,
                    cached_fallback_spans,
                    end_ts=cached_end_ts if cached_end_ts > 0 else None,
                )
            return out, batched_values is not None and len(primary_spans) == len(spans)

        async def fetch_required_map(
            symbol: str,
            spans: list[float],
            fn,
            ema_type: str,
            *,
            log_on_missing: bool = True,
        ):
            out: dict[float, float] = {}
            if not spans:
                return out
            missing: list[tuple[float, str]] = []
            metric_key = {"m1_volume": "qv", "m1_log_range": "log_range"}.get(ema_type)
            metric_timeframe = "1m"
            if ema_type == "h1_log_range" and symbol in cache_only_symbols:
                metric_key = "log_range"
                metric_timeframe = "1h"
            batched_values: Optional[dict[float, float]] = None
            try:
                batched_values = await fetch_batched_ema_values(
                    symbol,
                    spans,
                    ema_type,
                )
            except Exception:
                # Retry each span through the primary reader. A failed batch
                # may only mean its widest window was incomplete.
                batched_values = None
            cached_fallbacks: dict[float, float] = {}
            if metric_key is not None and batched_values is not None:
                fallback_spans = [
                    float(span)
                    for span in spans
                    if float(span) not in batched_values
                    or not math.isfinite(
                        float(batched_values.get(float(span), float("nan")))
                    )
                ]
                cached_fallbacks = await fetch_cached_forager_metrics(
                    symbol,
                    fallback_spans,
                    metric_key,
                    timeframe=metric_timeframe,
                    diagnostic_key=ema_type,
                )
            for sp in spans:
                Passivbot._raise_if_shutdown_requested(self, f"required_ema_{ema_type}")
                span = float(sp)
                try:
                    val = float(
                        batched_values[span]
                        if batched_values is not None
                        else await fn(symbol, span)
                    )
                except Exception as e:
                    reason = f"{type(e).__name__}: {e}"
                else:
                    if math.isfinite(val):
                        out[span] = val
                        continue
                    if math.isinf(val):
                        raise RuntimeError(
                            f"[ema] non-finite {ema_type} value {val} "
                            f"for {symbol} span={span:.8g}"
                        )
                    reason = f"non-finite {ema_type} value {val}"
                if metric_key is not None:
                    fallback = cached_fallbacks.get(span)
                    if fallback is None and batched_values is None:
                        fallback = await fetch_cached_forager_metric(
                            symbol,
                            span,
                            metric_key,
                            timeframe=metric_timeframe,
                            diagnostic_key=ema_type,
                        )
                    if fallback is not None:
                        out[span] = fallback
                        continue
                missing.append((span, reason))
            if missing:
                detail = "; ".join(
                    [f"span={sp:.8g} reason={why}" for sp, why in missing]
                )
                if log_on_missing:
                    log_ema_issue(
                        ("required_missing", symbol, ema_type),
                        required_ema_log_level(symbol),
                        "[ema] missing required %s EMA %s spans=%s | %s",
                        ema_type,
                        Passivbot._log_symbol(symbol),
                        ",".join(f"{sp:.8g}" for sp, _why in missing),
                        ema_window_health_context(
                            symbol, ema_type, [sp for sp, _why in missing]
                        ),
                    )
                raise MissingRequiredEma(symbol, ema_type, missing, detail)
            return out

        class MissingRequiredEma(RuntimeError):
            def __init__(
                self,
                symbol: str,
                ema_type: str,
                missing: list[tuple[float, str]],
                detail: str,
            ):
                super().__init__(
                    f"[ema] missing required {ema_type} EMA for {symbol}: {detail}"
                )
                self.symbol = symbol
                self.ema_type = ema_type
                self.missing = list(missing)
                self.detail = detail

        class MissingCloseEma(RuntimeError):
            def __init__(
                self,
                symbol: str,
                missing: list[tuple[float, str]],
                detail: str,
            ):
                super().__init__(
                    f"[ema] missing required close EMA for {symbol}; "
                    f"no previous EMA fallback available: {detail}"
                )
                self.symbol = symbol
                self.missing = list(missing)
                self.detail = detail

        def close_ema_reason_detail(reason: str) -> tuple[str, str]:
            if str(reason).startswith("non-finite close EMA value"):
                return "non_finite_value", "NonFiniteValue"
            error_type = str(reason).split(":", 1)[0].strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", error_type):
                return "exception", error_type
            return "unknown_failure", "Error"

        def candidate_ema_detail(
            exc: Exception,
        ) -> tuple[str, tuple[str, ...], tuple[float, ...]]:
            if isinstance(exc, MissingCloseEma):
                return (
                    ema_error_type(exc),
                    ("m1_close",),
                    tuple(float(span) for span, _reason in exc.missing),
                )
            if isinstance(exc, MissingRequiredEma):
                return (
                    ema_error_type(exc),
                    (exc.ema_type,),
                    tuple(float(span) for span, _reason in exc.missing),
                )
            return ema_error_type(exc), (), ()

        def log_missing_close_ema(
            symbol: str, missing: list[tuple[float, str]]
        ) -> None:
            max_fallback_age_ms = int(Passivbot._close_ema_fallback_max_age_ms(self))
            stale = [
                (sp, why)
                for sp, why in missing
                if "previous close EMA stale" in str(why)
            ]
            if stale:
                log_ema_issue(
                    ("close_fallback_stale", symbol),
                    required_ema_log_level(symbol),
                    "[ema] close EMA fallback stale %s spans=%s max_age_ms=%d action=block_until_fresh reason=previous_close_ema_stale error_type=%s | %s",
                    Passivbot._log_symbol(symbol),
                    ",".join(f"{sp:.8g}" for sp, _why in stale[:8]),
                    max_fallback_age_ms,
                    close_ema_reason_detail(stale[0][1])[1],
                    ema_candle_health_context(symbol),
                    interval_ms=60 * 60 * 1000,
                )
            else:
                log_ema_issue(
                    ("close_missing", symbol),
                    required_ema_log_level(symbol),
                    "[ema] missing required close EMA %s spans=%s action=block_until_fresh | %s",
                    Passivbot._log_symbol(symbol),
                    ",".join(f"{sp:.8g}" for sp, _why in missing[:8]),
                    ema_candle_health_context(symbol),
                    interval_ms=60 * 60 * 1000,
                )

        async def fetch_close_map(
            symbol: str, spans: list[float], *, log_on_missing: bool = True
        ) -> dict[float, float]:
            out: dict[float, float] = {}
            if not spans:
                return out
            now_ms = int(utc_ms())
            max_fallback_age_ms = int(Passivbot._close_ema_fallback_max_age_ms(self))
            prev_by_span = self._orchestrator_prev_close_ema.setdefault(symbol, {})
            primary_missing: list[tuple[float, str]] = []
            batched_values: Optional[dict[float, float]] = None
            try:
                batched_values = await fetch_batched_ema_values(
                    symbol, spans, "m1_close"
                )
            except Exception:
                # Preserve usable shorter spans when the combined request's
                # widest window cannot be loaded.
                batched_values = None
            for sp in spans:
                Passivbot._raise_if_shutdown_requested(self, "close_ema")
                span = float(sp)
                key = (symbol, span)
                reason = None
                try:
                    val = float(
                        batched_values[span]
                        if batched_values is not None
                        else await ema_close(symbol, span)
                    )
                except Exception as e:
                    reason = f"{type(e).__name__}: {e}"
                else:
                    if math.isfinite(val):
                        out[span] = val
                        prev_by_span[span] = (val, now_ms)
                        prev_fallback_count = int(
                            self._orchestrator_close_ema_fallback_counts.get(key, 0)
                        )
                        if prev_fallback_count > 0:
                            close_ema_recoveries.setdefault(symbol, []).append(
                                (span, prev_fallback_count)
                            )
                            logging.debug(
                                "[ema] close EMA recovered %s span=%.8g after %d fallback(s)",
                                Passivbot._log_symbol(symbol),
                                span,
                                prev_fallback_count,
                            )
                        self._orchestrator_close_ema_fallback_counts[key] = 0
                    else:
                        if math.isinf(val):
                            raise RuntimeError(
                                f"[ema] non-finite close EMA value {val} "
                                f"for {symbol} span={span:.8g}"
                            )
                        reason = f"non-finite close EMA value {val}"
                if reason is None:
                    continue
                primary_missing.append((span, reason))
            if not primary_missing:
                return out

            # A minute may finalize between the cycle's initial health snapshot
            # and the EMA read. Recheck open-tail eligibility before carrying a
            # previous EMA forward so live behavior uses the current projected
            # completed-candle surface whenever that projection is valid.
            if refresh_open_tail_projection_context(symbol) is not None:
                detail = "; ".join(
                    [f"span={sp:.8g} reason={why}" for sp, why in primary_missing]
                )
                raise MissingCloseEma(symbol, primary_missing, detail)

            missing: list[tuple[float, str]] = []
            for span, reason in primary_missing:
                key = (symbol, span)
                prev = prev_by_span.get(span)
                if prev is not None:
                    prev_val = float(prev[0])
                    prev_ts = int(prev[1])
                    age_ms = max(0, now_ms - prev_ts)
                    if age_ms > max_fallback_age_ms:
                        missing.append(
                            (
                                span,
                                f"{reason}; previous close EMA stale age_ms={age_ms} max_age_ms={max_fallback_age_ms}",
                            )
                        )
                        continue
                    if math.isfinite(prev_val):
                        out[span] = prev_val
                        n_fallbacks = (
                            int(
                                self._orchestrator_close_ema_fallback_counts.get(key, 0)
                            )
                            + 1
                        )
                        self._orchestrator_close_ema_fallback_counts[key] = n_fallbacks
                        reason_code, error_type = close_ema_reason_detail(reason)
                        close_ema_fallbacks.setdefault(symbol, []).append(
                            (span, age_ms, n_fallbacks, reason_code, error_type)
                        )
                        log_ema_issue(
                            ("close_fallback", symbol, span),
                            logging.DEBUG,
                            "[ema] close EMA fallback %s span=%.8g ema=%.12g age_ms=%d"
                            " n_fallbacks=%d reason=%s error_type=%s",
                            Passivbot._log_symbol(symbol),
                            span,
                            prev_val,
                            age_ms,
                            n_fallbacks,
                            reason_code,
                            error_type,
                        )
                        continue
                missing.append((span, reason))
            if missing:
                detail = "; ".join(
                    [f"span={sp:.8g} reason={why}" for sp, why in missing]
                )
                if log_on_missing:
                    log_missing_close_ema(symbol, missing)
                raise MissingCloseEma(symbol, missing, detail)
            return out

        def projected_optional_map(
            symbol: str,
            projected: dict,
            metric_key: str,
            spans: list[float],
            ema_type: str,
        ) -> dict[float, float]:
            out: dict[float, float] = {}
            metric_values = projected.get(metric_key, {}) or {}
            for sp in spans:
                span = float(sp)
                if span not in metric_values:
                    record_optional_ema_drop(
                        ema_type,
                        symbol,
                        span,
                        "projected_metric_missing",
                        "MissingProjectedMetric",
                    )
                    continue
                val = float(metric_values[span])
                if math.isfinite(val):
                    out[span] = val
                else:
                    record_optional_ema_drop(
                        ema_type,
                        symbol,
                        span,
                        "projected_metric_non_finite",
                        "NonFiniteValue",
                    )
            return out

        async def ema_close(symbol: str, span: float) -> float:
            # 1m candles finalize once/min; 60s TTL avoids redundant network fetches.
            return float(
                await self.cm.get_latest_ema_close(
                    symbol,
                    span=span,
                    max_age_ms=m1_max_age_by_symbol.get(symbol, 60_000),
                    allow_remote_fetch=symbol not in cache_only_symbols,
                    allow_provisional_internal_gaps=True,
                )
            )

        async def ema_qv(symbol: str, span: float) -> float:
            return float(
                await self.cm.get_latest_ema_quote_volume(
                    symbol,
                    span=span,
                    max_age_ms=m1_max_age_by_symbol.get(symbol, 60_000),
                    allow_remote_fetch=symbol not in cache_only_symbols,
                    allow_provisional_internal_gaps=True,
                )
            )

        async def ema_lr_1m(symbol: str, span: float) -> float:
            return float(
                await self.cm.get_latest_ema_log_range(
                    symbol,
                    span=span,
                    max_age_ms=m1_max_age_by_symbol.get(symbol, 60_000),
                    allow_remote_fetch=symbol not in cache_only_symbols,
                )
            )

        async def ema_forager_lr_1m_strict(symbol: str, span: float) -> float:
            forager_fn = getattr(self.cm, "get_latest_ema_forager_log_range", None)
            reader = forager_fn if callable(forager_fn) else self.cm.get_latest_ema_log_range
            return float(
                await reader(
                    symbol,
                    span=span,
                    max_age_ms=m1_max_age_by_symbol.get(symbol, 60_000),
                    allow_remote_fetch=symbol not in cache_only_symbols,
                )
            )

        async def ema_forager_lr_1m(symbol: str, span: float) -> float:
            forager_fn = getattr(self.cm, "get_latest_ema_forager_log_range", None)
            reader = forager_fn if callable(forager_fn) else self.cm.get_latest_ema_log_range
            return float(
                await reader(
                    symbol,
                    span=span,
                    max_age_ms=m1_max_age_by_symbol.get(symbol, 60_000),
                    allow_remote_fetch=symbol not in cache_only_symbols,
                    allow_provisional_internal_gaps=True,
                )
            )

        async def ema_lr_1h(symbol: str, span: float) -> float:
            return float(
                await self.cm.get_latest_ema_log_range(
                    symbol,
                    span=span,
                    tf="1h",
                    max_age_ms=h1_max_age_by_symbol.get(symbol, 600_000),
                    allow_remote_fetch=symbol not in cache_only_symbols,
                )
            )

        async def fetch_batched_ema_values(
            symbol: str,
            spans: list[float],
            ema_type: str,
            *,
            forager_log_range: bool = False,
        ) -> Optional[dict[float, float]]:
            """Use one candle load for compatible EMA spans when supported."""
            method_on_type = getattr(type(self.cm), "get_latest_ema_metric_spans", None)
            method = getattr(self.cm, "get_latest_ema_metric_spans", None)
            if not callable(method_on_type) or not callable(method):
                return None
            metric_key = {
                "m1_close": "close",
                "m1_volume": "qv",
                "m1_log_range": "forager_log_range" if forager_log_range else "log_range",
                "forager_m1_log_range": "forager_log_range",
                "h1_log_range": "log_range",
            }.get(ema_type)
            if metric_key is None:
                return None
            timeframe = "1h" if ema_type == "h1_log_range" else "1m"
            call_kwargs = dict(
                max_age_ms=(
                    h1_max_age_by_symbol.get(symbol, 600_000)
                    if timeframe == "1h"
                    else m1_max_age_by_symbol.get(symbol, 60_000)
                ),
                timeframe=timeframe,
                allow_remote_fetch=symbol not in cache_only_symbols,
            )
            values = await method(
                symbol,
                {metric_key: [float(span) for span in spans]},
                **call_kwargs,
                allow_provisional_internal_gaps=True,
            )
            return {
                float(span): float(value)
                for span, value in values.get(metric_key, {}).items()
            }

        async def load_projected_open_tail_bundle(
            sym: str,
            projection_ctx: dict,
            required_m1_lr_for_symbol: list[float],
            requested_m1_lr_spans: list[float],
        ) -> tuple[
            dict[float, float],
            dict[float, float] | None,
            dict[float, float] | None,
        ]:
            project_strategy_log_range = bool(
                required_m1_lr_for_symbol and sym not in cache_only_symbols
            )
            projection_metrics = {
                "close": sorted(need_close_spans[sym]),
            }
            if not is_forager_mode():
                projection_metrics.update(
                    {
                        "qv": m1_volume_spans,
                        "log_range": requested_m1_lr_spans,
                    }
                )
            elif project_strategy_log_range:
                projection_metrics["log_range"] = required_m1_lr_for_symbol
            try:
                projected = await self.cm.get_projected_open_tail_ema_metrics(
                    sym,
                    projection_metrics,
                    latest_expected_ts=int(projection_ctx["latest_expected_ts"]),
                    last_cached_ts=int(projection_ctx["last_cached_ts"]),
                    max_tail_gap_ms=int(projection_ctx["max_tail_gap_ms"]),
                )
            except Exception as exc:
                log_ema_issue(
                    ("open_tail_projection_failed", sym),
                    logging.WARNING,
                    "[candle] open-tail EMA projection failed %s tail_gap_age_ms=%s latest_expected_ts=%s last_cached_ts=%s error_type=%s",
                    Passivbot._log_symbol(sym),
                    projection_ctx.get("tail_gap_age_ms"),
                    projection_ctx.get("latest_expected_ts"),
                    projection_ctx.get("last_cached_ts"),
                    type(exc).__name__,
                    interval_ms=15 * 60 * 1000,
                )
                if isinstance(exc, (TimeoutError, RuntimeError)):
                    missing = [
                        (float(span), f"{type(exc).__name__}: projection unavailable")
                        for span in sorted(need_close_spans[sym])
                    ]
                    detail = "; ".join(
                        [f"span={span:.8g} reason={reason}" for span, reason in missing]
                    )
                    raise MissingCloseEma(sym, missing, detail) from exc
                raise
            close = dict(projected.get("close", {}))
            if is_forager_mode() and not project_strategy_log_range:
                vol = None
                lr1m = None
            else:
                vol = (
                    None
                    if is_forager_mode()
                    else projected_optional_map(
                        sym, projected, "qv", m1_volume_spans, "m1_volume"
                    )
                )
                lr1m = projected_optional_map(
                    sym,
                    projected,
                    "log_range",
                    (
                        required_m1_lr_for_symbol
                        if is_forager_mode()
                        else requested_m1_lr_spans
                    ),
                    "m1_log_range",
                )
            infinite_close = [
                span
                for span in sorted(need_close_spans[sym])
                if span in close and math.isinf(float(close[span]))
            ]
            if infinite_close:
                raise RuntimeError(
                    "[ema] non-finite projected open-tail close EMA for "
                    f"{sym}: spans={','.join(f'{span:.8g}' for span in infinite_close)}"
                )
            missing = []
            for span in sorted(need_close_spans[sym]):
                if span not in close:
                    missing.append((float(span), "projected close EMA missing"))
                elif math.isnan(float(close[span])):
                    missing.append(
                        (
                            float(span),
                            "non-finite projected open-tail close EMA value nan",
                        )
                    )
            if missing:
                detail = "; ".join(
                    [f"span={span:.8g} reason={reason}" for span, reason in missing]
                )
                raise MissingCloseEma(sym, missing, detail)
            if not is_forager_mode() or project_strategy_log_range:
                projected_lr1m = projected.get("log_range", {}) or {}
                infinite_required_lr1m = [
                    span
                    for span in required_m1_lr_for_symbol
                    if span in projected_lr1m
                    and math.isinf(float(projected_lr1m[span]))
                ]
                if infinite_required_lr1m:
                    raise RuntimeError(
                        "[ema] non-finite projected open-tail m1 log-range EMA for "
                        f"{sym}: spans={','.join(f'{span:.8g}' for span in infinite_required_lr1m)}"
                    )
                missing = []
                for span in required_m1_lr_for_symbol:
                    if span not in projected_lr1m:
                        missing.append(
                            (float(span), "projected m1 log-range EMA missing")
                        )
                    elif math.isnan(float(projected_lr1m[span])):
                        missing.append(
                            (
                                float(span),
                                "non-finite projected open-tail m1_log_range value nan",
                            )
                        )
                if missing:
                    detail = "; ".join(
                        [f"span={span:.8g} reason={reason}" for span, reason in missing]
                    )
                    raise MissingRequiredEma(sym, "m1_log_range", missing, detail)
            self._orchestrator_ema_projection_symbols.add(sym)
            self._orchestrator_ema_projection_details[sym] = dict(projection_ctx)
            return close, vol, lr1m

        def refresh_open_tail_projection_context(sym: str) -> dict | None:
            try:
                ctx = Passivbot._active_tail_gap_projection_context(self, sym)
            except Exception as exc:
                logging.debug(
                    "[candle] late open-tail EMA projection context failed %s | error_type=%s",
                    Passivbot._log_symbol(sym),
                    type(exc).__name__,
                )
                return None
            if ctx is not None:
                projection_contexts[sym] = ctx
                Passivbot._emit_candle_tail_projected_event(
                    self,
                    symbol=sym,
                    context=ctx,
                    reason_code="late_open_tail_projection",
                )
                log_ema_issue(
                    ("late_open_tail_projection", sym),
                    logging.DEBUG,
                    "[candle] late open-tail EMA projection context %s tail_gap_age_ms=%s latest_expected_ts=%s last_cached_ts=%s reason=%s",
                    Passivbot._log_symbol(sym),
                    ctx.get("tail_gap_age_ms"),
                    ctx.get("latest_expected_ts"),
                    ctx.get("last_cached_ts"),
                    ctx.get("reason"),
                    interval_ms=5 * 60 * 1000,
                )
            return ctx

        async def load_unstuck_close_map(sym: str, close: dict[float, float]) -> None:
            # Keep each successful span, even if another unstuck horizon is unavailable.
            # Only held sides consume this family; Rust scopes absent spans at lookup.
            for span in sorted(need_unstuck_close_spans[sym] - close.keys()):
                projection_ctx = projection_contexts.get(sym)
                if projection_ctx is None:
                    try:
                        close.update(
                            await fetch_close_map(sym, [span], log_on_missing=False)
                        )
                        continue
                    except MissingCloseEma:
                        projection_ctx = projection_contexts.get(
                            sym
                        ) or refresh_open_tail_projection_context(sym)
                if projection_ctx is not None:
                    try:
                        projected = await self.cm.get_projected_open_tail_ema_metrics(
                            sym,
                            {"close": [span]},
                            latest_expected_ts=int(
                                projection_ctx["latest_expected_ts"]
                            ),
                            last_cached_ts=int(projection_ctx["last_cached_ts"]),
                            max_tail_gap_ms=int(projection_ctx["max_tail_gap_ms"]),
                        )
                    except (TimeoutError, RuntimeError):
                        projected = (
                            None  # Explicit bounded input absence, scoped below.
                        )
                    if projected is not None:
                        value = projected.get("close", {}).get(span)
                        if value is not None and math.isinf(float(value)):
                            raise RuntimeError(
                                f"[ema] non-finite projected unstuck EMA for {sym} span={span}"
                            )
                        if value is not None and math.isfinite(float(value)):
                            close[span] = float(value)
                            self._orchestrator_ema_projection_symbols.add(sym)
                            self._orchestrator_ema_projection_details[sym] = dict(
                                projection_ctx
                            )
                            continue
                self._orchestrator_allow_missing_strategy_inputs_symbols.add(sym)
                log_ema_issue(
                    ("unstuck_ema_unavailable", sym, span),
                    logging.WARNING,
                    "[ema] unstuck EMA unavailable %s span=%.8g action=scope_unstuck_in_rust | %s",
                    Passivbot._log_symbol(sym),
                    span,
                    ema_candle_health_context(sym),
                )

        async def load_symbol_bundle(sym: str):
            Passivbot._raise_if_shutdown_requested(self, "orchestrator_ema_bundle")
            if sym in cache_only_never_fetched:
                mark_ema_unavailable(sym, "never_fetched_cache_only")
                return {}, {}, {}, {}, {}
            required_m1_lr_for_symbol = sorted(need_m1_lr_spans[sym])
            requested_m1_lr_spans = sorted(
                set(m1_lr_spans) | set(required_m1_lr_for_symbol)
            )
            close: dict[float, float] = {}
            vol: Optional[dict[float, float]] = None
            lr1m: Optional[dict[float, float]] = None
            h1: dict[float, float] = {}
            forager_lr1m: Optional[dict[float, float]] = None
            input_unavailability: list[Exception] = []

            def collect_input_unavailability(exc: Exception) -> bool:
                if not isinstance(exc, (MissingCloseEma, MissingRequiredEma)):
                    return False
                input_unavailability.append(exc)
                return True

            try:
                projection_ctx = projection_contexts.get(sym)
                if projection_ctx is not None:
                    try:
                        close, vol, lr1m = await load_projected_open_tail_bundle(
                            sym,
                            projection_ctx,
                            required_m1_lr_for_symbol,
                            requested_m1_lr_spans,
                        )
                    except Exception as exc:
                        if not collect_input_unavailability(exc):
                            raise
                else:
                    try:
                        close = await fetch_close_map(
                            sym, sorted(need_close_spans[sym]), log_on_missing=False
                        )
                    except MissingCloseEma as exc:
                        late_projection_ctx = projection_contexts.get(
                            sym
                        ) or refresh_open_tail_projection_context(sym)
                        if late_projection_ctx is None:
                            log_missing_close_ema(sym, exc.missing)
                            if not collect_input_unavailability(exc):
                                raise
                        else:
                            try:
                                close, vol, lr1m = (
                                    await load_projected_open_tail_bundle(
                                        sym,
                                        late_projection_ctx,
                                        required_m1_lr_for_symbol,
                                        requested_m1_lr_spans,
                                    )
                                )
                            except Exception as projection_exc:
                                if not collect_input_unavailability(projection_exc):
                                    raise
                    else:
                        vol = None
                        lr1m = None
                Passivbot._raise_if_shutdown_requested(self, "orchestrator_ema_bundle")
                try:
                    h1 = await fetch_required_map(
                        sym,
                        sorted(need_h1_lr_spans[sym]),
                        ema_lr_1h,
                        "h1_log_range",
                    )
                except Exception as exc:
                    if not collect_input_unavailability(exc):
                        raise
                Passivbot._raise_if_shutdown_requested(self, "orchestrator_ema_bundle")
                if vol is None:
                    vol, _ = await fetch_map(sym, m1_volume_spans, ema_qv, "m1_volume")
                Passivbot._raise_if_shutdown_requested(self, "orchestrator_ema_bundle")
                if lr1m is None:
                    try:
                        required_lr1m = await fetch_required_map(
                            sym,
                            required_m1_lr_for_symbol,
                            ema_lr_1m,
                            "m1_log_range",
                            log_on_missing=False,
                        )
                    except Exception as exc:
                        if not isinstance(exc, MissingRequiredEma):
                            raise
                        late_projection_ctx = refresh_open_tail_projection_context(sym)
                        if late_projection_ctx is None:
                            log_ema_issue(
                                ("required_missing", sym, "m1_log_range"),
                                required_ema_log_level(sym),
                                "[ema] missing required %s EMA %s spans=%s | %s",
                                "m1_log_range",
                                Passivbot._log_symbol(sym),
                                ",".join(
                                    f"{sp:.8g}" for sp in required_m1_lr_for_symbol
                                ),
                                ema_window_health_context(
                                    sym, "m1_log_range", required_m1_lr_for_symbol
                                ),
                            )
                            collect_input_unavailability(exc)
                            lr1m = {}
                        else:
                            try:
                                projected_close, projected_vol, projected_lr1m = (
                                    await load_projected_open_tail_bundle(
                                        sym,
                                        late_projection_ctx,
                                        required_m1_lr_for_symbol,
                                        requested_m1_lr_spans,
                                    )
                                )
                            except Exception as projection_exc:
                                if not collect_input_unavailability(projection_exc):
                                    raise
                                lr1m = {}
                            else:
                                close = projected_close
                                if projected_vol is not None:
                                    vol = projected_vol
                                if projected_lr1m is not None:
                                    lr1m = projected_lr1m
                                else:
                                    lr1m = {}
                    else:
                        optional_spans = [
                            span for span in m1_lr_spans if span not in required_lr1m
                        ]
                        optional_lr1m, complete_primary_batch = await fetch_map(
                            sym,
                            optional_spans,
                            ema_forager_lr_1m_strict,
                            "m1_log_range",
                        )
                        lr1m = {**optional_lr1m, **required_lr1m}
                        # Both consumers request the same cache-only finalized
                        # window with unified bounded internal-gap tolerance.
                        # The forager keeps its own path for projections,
                        # overlapping strategy spans and fallbacks.
                        if (
                            sym in cache_only_symbols
                            and optional_spans == m1_lr_spans
                            and complete_primary_batch
                        ):
                            forager_lr1m = dict(optional_lr1m)
                            record_forager_gap_consumption(
                                sym,
                                "forager_m1_log_range",
                                {
                                    float(span)
                                    for span, val in forager_lr1m.items()
                                    if math.isfinite(float(val))
                                },
                            )
                if is_forager_mode():
                    if forager_lr1m is None:
                        forager_lr1m, _ = await fetch_map(
                            sym,
                            m1_lr_spans,
                            ema_forager_lr_1m,
                            "forager_m1_log_range",
                        )
                elif forager_lr1m is None:
                    forager_lr1m = {
                        span: lr1m[span] for span in m1_lr_spans if span in lr1m
                    }
                if forager_lr1m is None:
                    forager_lr1m = {}
                await load_unstuck_close_map(sym, close)
                if input_unavailability:
                    raise input_unavailability[0]
            except Exception as exc:
                if not required_ema_can_mark_nontradable(sym):
                    if isinstance(exc, (MissingCloseEma, MissingRequiredEma)):
                        self._orchestrator_allow_missing_strategy_inputs_symbols.add(
                            sym
                        )
                        error_type, ema_types, spans = candidate_ema_detail(exc)
                        held_missing_input_details.setdefault(
                            "required_missing", []
                        ).append((sym, error_type, ema_types, spans))
                        held_missing_input_symbols.add(sym)
                        held_missing_input_logs.append(
                            (sym, ema_error_type(exc), ema_candle_health_context(sym))
                        )
                        return (
                            close,
                            vol or {},
                            lr1m or {},
                            h1,
                            forager_lr1m or {},
                        )
                    raise
                if sym in cache_only_symbols:
                    reason = "cache_only_fetch_failed"
                elif candidate_only_forager_symbol(sym):
                    reason = "candidate_required_ema_unavailable"
                else:
                    reason = "flat_active_required_ema_unavailable"
                mark_ema_unavailable(sym, reason)
                error_type, ema_types, spans = candidate_ema_detail(exc)
                candidate_ema_unavailable_details.setdefault(reason, []).append(
                    (sym, error_type, ema_types, spans)
                )
                log_ema_issue(
                    ("required_ema_unavailable", sym),
                    required_ema_log_level(sym),
                    "[ema] required EMA unavailable %s action=mark_nontradable_until_fresh reason=%s error_type=%s | %s",
                    Passivbot._log_symbol(sym),
                    reason,
                    error_type,
                    ema_candle_health_context(sym),
                    interval_ms=15 * 60 * 1000,
                )
                return {}, {}, {}, {}, {}
            missing_required_volume = [
                span
                for span in sorted(required_forager_volume_spans)
                if span not in vol
            ]
            missing_required_forager_lr1m = [
                span
                for span in sorted(required_forager_m1_lr_spans)
                if span not in forager_lr1m
            ]
            if missing_required_volume or missing_required_forager_lr1m:
                reasons = []
                if missing_required_volume:
                    reasons.append("missing_required_forager_volume")
                if missing_required_forager_lr1m:
                    reasons.append("missing_required_forager_log_range")
                reason = "+".join(reasons)
                detail = (
                    f"volume_spans={','.join(f'{span:.8g}' for span in missing_required_volume)} "
                    f"log_range_spans={','.join(f'{span:.8g}' for span in missing_required_forager_lr1m)}"
                )
                # Ranking inputs are side- and selection-scope data. Keep the
                # symbol tradable and let Rust decide whether the remaining
                # candidate set actually requires ranking. If it does, the
                # explicit missing-input flag makes only that candidate/side
                # unavailable instead of disabling the whole symbol.
                self._orchestrator_allow_missing_strategy_inputs_symbols.add(sym)
                log_ema_issue(
                    ("required_forager_missing", sym),
                    (
                        logging.DEBUG
                        if required_ema_can_mark_nontradable(sym)
                        else logging.WARNING
                    ),
                    "[ema] missing required forager EMA %s volume_spans=%s log_range_spans=%s action=scope_forager_selection_in_rust | %s",
                    Passivbot._log_symbol(sym),
                    ",".join(f"{span:.8g}" for span in missing_required_volume),
                    ",".join(f"{span:.8g}" for span in missing_required_forager_lr1m),
                    ema_candle_health_context(sym),
                    interval_ms=15 * 60 * 1000,
                )
            if sym in cache_only_symbols and not (
                missing_required_volume or missing_required_forager_lr1m
            ):
                missing_volume = [span for span in m1_volume_spans if span not in vol]
                missing_lr1m = [
                    span for span in m1_lr_spans if span not in forager_lr1m
                ]
                if missing_volume or missing_lr1m:
                    missing_bits = []
                    if missing_volume:
                        missing_bits.append("missing_volume")
                    if missing_lr1m:
                        missing_bits.append("missing_log_range")
                    mark_ema_unavailable(sym, "+".join(missing_bits) or "incomplete")
                    if not (missing_required_volume or missing_required_forager_lr1m):
                        return {}, {}, {}, {}, {}
            return close, vol, lr1m, h1, forager_lr1m

        # Ordering and phased execution:
        # 1. Held positions and symbols with open orders run FIRST to completion
        #    so closes, unstuck, DCA, and order management are never starved by
        #    flat symbols (even when fetch_delay_s == 0 runs symbols concurrently).
        # 2. Remaining remote-enabled flat targets (explicit/fixed normal or
        #    already-selected initial-entry targets) run SECOND, shuffled to
        #    avoid alphabetic starvation.
        # 3. Cache-only flat forager candidates run THIRD with
        #    allow_remote_fetch=False, never consuming the hot-path remote budget.
        symbols_with_pos = [s for s in symbols if has_position(s)]
        symbols_with_pos_set = set(symbols_with_pos)
        symbols_with_oo_only = [
            s
            for s in symbols
            if s not in symbols_with_pos_set and has_position_or_open_order(s)
        ]
        managed_priority_symbols = symbols_with_pos + symbols_with_oo_only
        managed_priority_set = set(managed_priority_symbols)
        flat_priority_symbols = [
            s
            for s in symbols
            if s not in managed_priority_set and s not in cache_only_symbols
        ]
        cache_only_ordered_symbols = [
            s
            for s in symbols
            if s not in managed_priority_set and s in cache_only_symbols
        ]
        random.shuffle(flat_priority_symbols)
        random.shuffle(cache_only_ordered_symbols)
        ordered_symbols = (
            managed_priority_symbols
            + flat_priority_symbols
            + cache_only_ordered_symbols
        )

        get_fetch_delay_seconds = getattr(self, "_get_fetch_delay_seconds", None)
        if callable(get_fetch_delay_seconds):
            fetch_delay_s = float(get_fetch_delay_seconds())
        elif hasattr(self, "config") or hasattr(self, "exchange"):
            fetch_delay_s = float(Passivbot._get_fetch_delay_seconds(self))
        else:
            fetch_delay_s = 0.0

        async def run_symbol_phase(phase_symbols: list[str]) -> list:
            if not phase_symbols:
                return []
            Passivbot._raise_if_shutdown_requested(self, "orchestrator_ema_bundle")
            if fetch_delay_s > 0:
                # Preserve serial preparation on paced exchanges. The candle manager
                # spaces actual remote requests; cached symbols need no extra pause.
                phase_results = []
                for sym in phase_symbols:
                    Passivbot._raise_if_shutdown_requested(
                        self, "orchestrator_ema_bundle"
                    )
                    try:
                        res = await ema_timings.run_symbol(sym, load_symbol_bundle)
                    except Exception as e:
                        res = e
                    phase_results.append(res)
                    # Cached async calls may never suspend; let data maintainers run.
                    await asyncio.sleep(0)
                    Passivbot._raise_if_shutdown_requested(
                        self, "orchestrator_ema_bundle"
                    )
                return phase_results
            symbol_tasks = [
                asyncio.create_task(ema_timings.run_symbol(sym, load_symbol_bundle))
                for sym in phase_symbols
            ]
            return await asyncio.gather(*symbol_tasks, return_exceptions=True)

        symbol_results = []
        for phase_symbols in (
            managed_priority_symbols,
            flat_priority_symbols,
            cache_only_ordered_symbols,
        ):
            if not phase_symbols:
                continue
            symbol_results.extend(await run_symbol_phase(phase_symbols))

        m1_close_emas: dict[str, dict[float, float]] = {}
        m1_volume_emas: dict[str, dict[float, float]] = {}
        m1_log_range_emas: dict[str, dict[float, float]] = {}
        forager_m1_log_range_emas: dict[str, dict[float, float]] = {}
        h1_log_range_emas: dict[str, dict[float, float]] = {}
        errors: list[tuple[str, BaseException]] = []
        for sym, res in zip(ordered_symbols, symbol_results):
            if isinstance(res, BaseException):
                errors.append((sym, res))
                continue
            close, vol, lr1m, h1, forager_lr1m = res
            m1_close_emas[sym] = close
            m1_volume_emas[sym] = vol
            m1_log_range_emas[sym] = lr1m
            forager_m1_log_range_emas[sym] = forager_lr1m
            h1_log_range_emas[sym] = h1
        if optional_ema_drops:
            parts = []
            total = 0
            for (ema_type, reason_code, error_type), items in sorted(
                optional_ema_drops.items()
            ):
                total += len(items)
                symbols_for_reason = sorted({symbol for symbol, _span in items})
                spans_for_reason = sorted({float(span) for _symbol, span in items})
                parts.append(
                    "%s:n=%d symbols=%s spans=%s reason=%s error_type=%s"
                    % (
                        ema_type,
                        len(items),
                        Passivbot._log_symbols(symbols_for_reason, limit=8),
                        ",".join(f"{span:.8g}" for span in spans_for_reason[:6]),
                        reason_code,
                        error_type,
                    )
                )
            logging.debug(
                "[ema] optional EMA drops | dropped=%d groups=%d | %s",
                total,
                len(optional_ema_drops),
                "; ".join(parts[:4]),
            )
        if close_ema_recoveries:
            recovered_count = sum(len(items) for items in close_ema_recoveries.values())
            max_fallbacks = max(
                count
                for items in close_ema_recoveries.values()
                for _span, count in items
            )
            examples = []
            for symbol, items in sorted(close_ema_recoveries.items())[:8]:
                spans = ",".join(f"{span:.8g}" for span, _count in sorted(items)[:6])
                symbol_max_fallbacks = max(count for _span, count in items)
                examples.append(
                    f"{Passivbot._log_symbol(symbol)} spans={spans} "
                    f"max_fallbacks={symbol_max_fallbacks}"
                )
            logging.debug(
                "[ema] close EMA recoveries | recovered=%d symbols=%d max_fallbacks=%d | %s",
                recovered_count,
                len(close_ema_recoveries),
                max_fallbacks,
                "; ".join(examples),
            )
        ema_fallback_event_emitted = bool(
            Passivbot._emit_ema_fallback_used_event(
                self,
                close_ema_recoveries=close_ema_recoveries,
                close_ema_fallbacks=close_ema_fallbacks,
                forager_cached_ema_fallbacks=forager_cached_ema_fallbacks,
            )
        )
        close_fallback_structured_console = bool(
            close_ema_fallbacks
            and ema_fallback_event_emitted
            and Passivbot._ema_fallback_structured_console_available(self)
        )
        if close_ema_fallbacks and not close_fallback_structured_console:
            fallback_count = sum(len(items) for items in close_ema_fallbacks.values())
            max_fallbacks = max(
                count
                for items in close_ema_fallbacks.values()
                for _span, _age_ms, count, _reason_code, _error_type in items
            )
            max_age_ms = max(
                age_ms
                for items in close_ema_fallbacks.values()
                for _span, age_ms, _count, _reason_code, _error_type in items
            )
            examples = []
            for symbol, items in sorted(close_ema_fallbacks.items())[:8]:
                spans = ",".join(
                    f"{span:.8g}"
                    for span, _age, _count, _reason_code, _error_type in sorted(items)[
                        :6
                    ]
                )
                symbol_max_age_ms = max(
                    age for _span, age, _count, _reason_code, _error_type in items
                )
                symbol_max_fallbacks = max(
                    count for _span, _age, count, _reason_code, _error_type in items
                )
                reason_code, error_type = next(
                    (
                        (code, error)
                        for _span, _age, _count, code, error in items
                        if code or error
                    ),
                    ("-", "-"),
                )
                examples.append(
                    f"{Passivbot._log_symbol(symbol)} spans={spans} "
                    f"max_age_ms={symbol_max_age_ms} max_fallbacks={symbol_max_fallbacks} "
                    f"reason={reason_code} error_type={error_type}"
                )
            log_ema_issue(
                ("close_ema_fallback_summary",),
                logging.WARNING,
                "[ema] close EMA fallback summary | fallbacks=%d symbols=%d max_age_ms=%d max_fallbacks=%d | %s",
                fallback_count,
                len(close_ema_fallbacks),
                max_age_ms,
                max_fallbacks,
                "; ".join(examples),
                interval_ms=15 * 60 * 1000,
            )
        if forager_cached_ema_fallbacks:
            total = sum(len(items) for items in forager_cached_ema_fallbacks.values())
            examples = []
            for symbol, items in sorted(forager_cached_ema_fallbacks.items())[:8]:
                max_age_ms = max(age for _metric, _span, age in items)
                bits = ",".join(
                    f"{metric}:{span:.8g}" for metric, span, _age in sorted(items)[:6]
                )
                examples.append(
                    f"{Passivbot._log_symbol(symbol)}={bits} max_age_ms={max_age_ms}"
                )
            log_ema_issue(
                ("forager_cached_ema_fallback_summary",),
                logging.DEBUG,
                "[ema] forager cached EMA carry-forward summary | fallbacks=%d symbols=%d | %s",
                total,
                len(forager_cached_ema_fallbacks),
                "; ".join(examples),
                interval_ms=15 * 60 * 1000,
            )
        alerting_optional_ema_drops: dict[
            tuple[str, str, str], list[tuple[str, float]]
        ] = {}
        for key, items in optional_ema_drops.items():
            ema_type, _reason_code, _error_type = key
            conditional_spans = (
                required_forager_volume_spans
                if ema_type == "m1_volume"
                else (
                    required_forager_m1_lr_spans
                    if ema_type == "forager_m1_log_range"
                    else set()
                )
            )
            alerting_items = [
                (symbol, span)
                for symbol, span in items
                if float(span) not in conditional_spans
            ]
            if alerting_items:
                alerting_optional_ema_drops[key] = alerting_items
        flat_candidate_symbols = {
            s
            for s in symbols
            if s not in managed_priority_set
            and (s in cache_only_symbols or candidate_only_forager_symbol(s))
        }
        errored_symbols = {sym for sym, _err in errors}
        evaluated_flat_symbols = {
            s
            for s in flat_candidate_symbols
            if s not in cache_only_never_fetched
            and s not in errored_symbols
            and s not in self._orchestrator_allow_missing_strategy_inputs_symbols
        }
        if held_missing_input_details:
            plan_candidate_details = {
                reason: list(items)
                for reason, items in candidate_ema_unavailable_details.items()
            }
            plan_unavailable_reasons = {
                reason: list(syms)
                for reason, syms in ema_unavailable_reasons.items()
            }
            for reason, items in held_missing_input_details.items():
                plan_candidate_details.setdefault(reason, []).extend(items)
                plan_unavailable_reasons.setdefault(reason, []).extend(
                    sym for sym, *_rest in items
                )
        else:
            plan_candidate_details = candidate_ema_unavailable_details
            plan_unavailable_reasons = ema_unavailable_reasons
        non_flat_diagnostic_symbols = {
            s for s in symbols if s not in flat_candidate_symbols
        }
        ema_unavailable_plan = live_event_emitters.plan_ema_unavailable_emission(
            self,
            optional_ema_drops=alerting_optional_ema_drops,
            candidate_ema_unavailable_details=plan_candidate_details,
            ema_unavailable_reasons=plan_unavailable_reasons,
            flat_candidate_symbols=flat_candidate_symbols,
            managed_symbols=non_flat_diagnostic_symbols,
            evaluated_symbols=evaluated_flat_symbols,
        )
        structured_pipeline = getattr(self, "_live_event_pipeline", None)
        if structured_pipeline is None:
            structured_pipeline = getattr(self, "live_event_pipeline", None)
        structured_pipeline_configured = bool(
            structured_pipeline is not None
            and callable(getattr(structured_pipeline, "emit", None))
        )
        structured_console_available = (
            Passivbot._ema_unavailable_structured_console_available(self)
        )
        flat_state_committed = True
        flat_item_attempted = False
        flat_admitted_symbols: set[str] = set()
        managed_required_rejected = False
        managed_structured_console_delivered = False
        managed_unavail_symbols_in_plan: set[str] = set()
        managed_unavail_symbols_admitted: set[str] = set()
        carried_pending_flat: set[str] = set()
        prev_flat_state_raw = getattr(
            self, "_flat_candidate_ema_unavailable_state", None
        )
        prev_flat_tracked_syms: set[str] = set()
        if isinstance(prev_flat_state_raw, dict):
            prev_flat_tracked_syms.update(
                prev_flat_state_raw.get("candidate_symbols") or ()
            )
            prev_flat_tracked_syms.update(
                prev_flat_state_raw.get("outstanding_symbols") or ()
            )
            prev_flat_tracked_syms.update(
                prev_flat_state_raw.get("published_unavailable_symbols") or ()
            )
        symbols_set = set(symbols)
        for emission_item in ema_unavailable_plan.emissions:
            if (
                emission_item.is_flat_candidate
                and managed_required_rejected
                and (
                    emission_item.transition == "retired"
                    or bool(prev_flat_tracked_syms & managed_unavail_symbols_in_plan)
                )
            ):
                flat_state_committed = False
                continue
            if emission_item.is_flat_candidate:
                flat_item_attempted = True
            item_candidate_details = emission_item.candidate_ema_unavailable_details
            item_unavailable_reasons = emission_item.ema_unavailable_reasons
            is_managed_required_unavail = bool(
                not emission_item.is_flat_candidate
                and (
                    any(item_candidate_details.values())
                    or any(item_unavailable_reasons.values())
                )
            )
            effective_managed_syms: set[str] = set()
            prev_managed_tracked: set[str] = set()
            if is_managed_required_unavail:
                managed_item_syms = {
                    sym
                    for items in item_candidate_details.values()
                    for sym, *_rest in items
                } | {
                    sym
                    for syms in item_unavailable_reasons.values()
                    for sym in syms
                }
                prev_managed_active = set(
                    getattr(self, "_managed_ema_unavailable_symbols", set()) or set()
                )
                raw_prev_managed_pub = getattr(
                    self, "_managed_ema_unavailable_published", None
                )
                prev_managed_pub = (
                    set(prev_managed_active)
                    if raw_prev_managed_pub is None
                    else set(raw_prev_managed_pub)
                )
                prev_managed_tracked = prev_managed_active | prev_managed_pub
                carried_managed = sorted(
                    sym
                    for sym in prev_managed_active
                    if sym not in managed_item_syms
                    and not (
                        sym in flat_candidate_symbols
                        and flat_item_attempted
                        and flat_state_committed
                        and sym in flat_admitted_symbols
                    )
                    and (
                        sym in self._orchestrator_allow_missing_strategy_inputs_symbols
                        or sym in ema_unavailable_symbols
                        or (sym not in symbols_set and self.has_position(symbol=sym))
                    )
                )
                if not flat_item_attempted:
                    carried_pending_flat.update(
                        sym for sym in carried_managed if sym in flat_candidate_symbols
                    )
                if carried_managed:
                    item_candidate_details = {
                        reason: list(items)
                        for reason, items in item_candidate_details.items()
                    }
                    item_unavailable_reasons = {
                        reason: list(syms)
                        for reason, syms in item_unavailable_reasons.items()
                    }
                    item_candidate_details.setdefault("required_missing", []).extend(
                        (sym, "MissingRequiredEma", (), ()) for sym in carried_managed
                    )
                    item_unavailable_reasons.setdefault("required_missing", []).extend(
                        carried_managed
                    )
                effective_managed_syms = managed_item_syms | set(carried_managed)
            emit_kwargs: dict[str, Any] = {
                "optional_ema_drops": emission_item.optional_ema_drops,
                "candidate_ema_unavailable_details": item_candidate_details,
                "ema_unavailable_reasons": item_unavailable_reasons,
                "scope": (
                    "flat_candidates"
                    if emission_item.is_flat_candidate
                    else "managed"
                ),
            }
            if (
                is_managed_required_unavail
                and effective_managed_syms
                and effective_managed_syms
                <= self._orchestrator_allow_missing_strategy_inputs_symbols
            ):
                emit_kwargs["action"] = "scope_consumers_in_rust"
            managed_needs_entered = False
            if is_managed_required_unavail:
                prev_managed_pending_entered = bool(
                    getattr(self, "_managed_ema_unavailable_pending_entered", False)
                )
                managed_needs_entered = bool(
                    not prev_managed_active
                    or not prev_managed_pub
                    or prev_managed_pending_entered
                )
                if managed_needs_entered:
                    if emission_item.transition is None:
                        emit_kwargs["transition"] = "entered"
                else:
                    newly_affected_managed = sorted(
                        effective_managed_syms - prev_managed_pub
                    )
                    if newly_affected_managed:
                        emit_kwargs["priority_symbols"] = newly_affected_managed
                    if (
                        emission_item.transition is None
                        and effective_managed_syms != prev_managed_pub
                    ):
                        emit_kwargs["transition"] = "changed"
            if emission_item.transition is not None:
                emit_kwargs["transition"] = emission_item.transition
            if emission_item.cleared_symbols:
                emit_kwargs["cleared_symbols"] = emission_item.cleared_symbols
            if emission_item.suppressed_cycles > 0:
                emit_kwargs["suppressed_cycles"] = emission_item.suppressed_cycles
            try:
                self._last_ema_unavailable_delivery = None
            except Exception:
                pass
            item_event_emitted = bool(
                Passivbot._emit_ema_unavailable_event(self, **emit_kwargs)
            )
            delivery = getattr(self, "_last_ema_unavailable_delivery", None)
            if isinstance(delivery, tuple) and len(delivery) == 2:
                structured_enqueued = bool(delivery[0])
                console_delivered_ok = bool(delivery[1])
            else:
                structured_enqueued = item_event_emitted
                console_delivered_ok = item_event_emitted
            if is_managed_required_unavail:
                managed_unavail_symbols_in_plan.update(effective_managed_syms)
                if structured_enqueued or not structured_pipeline_configured:
                    managed_unavail_symbols_admitted.update(effective_managed_syms)
                if (
                    console_delivered_ok
                    and structured_console_available
                    and emit_kwargs.get("action") == "scope_consumers_in_rust"
                ):
                    managed_structured_console_delivered = True
                if structured_enqueued:
                    self._managed_ema_unavailable_symbols = set(effective_managed_syms)
                    self._managed_ema_unavailable_published = set(effective_managed_syms)
                    self._managed_ema_unavailable_pending_entered = False
                elif structured_pipeline_configured:
                    managed_required_rejected = True
                    self._managed_ema_unavailable_symbols = set(effective_managed_syms)
                    self._managed_ema_unavailable_pending_entered = bool(
                        managed_needs_entered
                    )
                    if getattr(self, "_managed_ema_unavailable_published", None) is None:
                        self._managed_ema_unavailable_published = set()
            if emission_item.is_flat_candidate:
                if structured_pipeline_configured and not structured_enqueued:
                    flat_state_committed = False
                elif structured_enqueued or not structured_pipeline_configured:
                    flat_admitted_symbols.update(
                        sym
                        for items in item_candidate_details.values()
                        for sym, *_rest in items
                    )
                    flat_admitted_symbols.update(
                        sym
                        for syms in item_unavailable_reasons.values()
                        for sym in syms
                    )
            required_ema_unavailable_structured_console = bool(
                emission_item.candidate_ema_unavailable_details
                and console_delivered_ok
                and structured_console_available
            )
            queue_rejected = bool(
                structured_pipeline_configured and not structured_enqueued
            )
            if (
                emission_item.transition == "cleared"
                and emission_item.cleared_symbols
                and not (console_delivered_ok and structured_console_available)
            ):
                log_ema_issue(
                    ("required_ema_unavailable_cleared",),
                    logging.INFO,
                    "%s",
                    Passivbot._format_ema_unavailable_cleared_legacy_console(
                        emission_item.cleared_symbols,
                        suppressed_cycles=emission_item.suppressed_cycles,
                    ),
                    interval_ms=15 * 60 * 1000 if queue_rejected else 0,
                )
            elif (
                emission_item.candidate_ema_unavailable_details
                and not required_ema_unavailable_structured_console
            ):
                summary_details = (
                    {
                        reason: [
                            item
                            for item in items
                            if item[0] not in held_missing_input_symbols
                        ]
                        for reason, items in emission_item.candidate_ema_unavailable_details.items()
                    }
                    if not emission_item.is_flat_candidate and held_missing_input_symbols
                    else emission_item.candidate_ema_unavailable_details
                )
                summary_details = {
                    reason: items for reason, items in summary_details.items() if items
                }
                if summary_details:
                    parts = []
                    all_symbols: set[str] = set()
                    for reason, items in sorted(summary_details.items()):
                        unique_symbols = sorted(
                            {symbol for symbol, _error_type, _ema_types, _spans in items}
                        )
                        all_symbols.update(unique_symbols)
                        error_types = sorted(
                            {
                                error_type
                                for _symbol, error_type, _ema_types, _spans in items
                            }
                        )
                        ema_types = sorted(
                            {
                                ema_type
                                for _symbol, _error_type, item_ema_types, _spans in items
                                for ema_type in item_ema_types
                            }
                        )
                        parts.append(
                            "%s:n=%d symbols=%s error_types=%s ema_types=%s"
                            % (
                                reason,
                                len(unique_symbols),
                                Passivbot._log_symbols(unique_symbols, limit=10),
                                ",".join(error_types[:4]),
                                ",".join(ema_types[:4]) or "-",
                            )
                        )
                    log_ema_issue(
                        (
                            "required_ema_unavailable_summary",
                            "flat" if emission_item.is_flat_candidate else "managed",
                        ),
                        logging.WARNING,
                        "[ema] required EMA unavailable summary | unavailable=%d groups=%d action=scope_unavailable_inputs | %s",
                        len(all_symbols),
                        len(summary_details),
                        "; ".join(parts[:4]),
                        interval_ms=(
                            0
                            if (
                                emission_item.transition is not None
                                and not queue_rejected
                            )
                            else 15 * 60 * 1000
                        ),
                    )
        if held_missing_input_logs and not managed_structured_console_delivered:
            for sym, err_type, candle_ctx in held_missing_input_logs:
                log_ema_issue(
                    ("strategy_inputs_unavailable", sym),
                    logging.WARNING,
                    "[ema] strategy inputs unavailable %s action=scope_consumers_in_rust error_type=%s | %s",
                    Passivbot._log_symbol(sym),
                    err_type,
                    candle_ctx,
                    interval_ms=15 * 60 * 1000,
                )
        if (
            ema_unavailable_plan.next_state is not None
            and flat_state_committed
            and not (
                managed_required_rejected
                and bool(prev_flat_tracked_syms & managed_unavail_symbols_in_plan)
            )
        ):
            self._flat_candidate_ema_unavailable_state = ema_unavailable_plan.next_state
        if errors:
            fatal = next(
                (err for _sym, err in errors if not isinstance(err, Exception)), None
            )
            if fatal is not None:
                raise fatal
            for sym, err in errors[1:]:
                logging.debug(
                    "[ema] additional symbol EMA bundle failure %s error_type=%s",
                    Passivbot._log_symbol(sym),
                    type(err).__name__,
                )
            raise errors[0][1]
        previous_gap_inputs = {
            (str(symbol), str(metric))
            for symbol, metric in set(
                self._orchestrator_forager_provisional_gap_inputs_active
            )
            if symbol in symbols and bool(is_forager_mode())
        }
        current_gap_inputs = set(forager_gap_inputs_consumed)
        activated_gap_inputs = current_gap_inputs - previous_gap_inputs
        recovered_gap_inputs = (
            previous_gap_inputs & forager_gap_inputs_evaluated
        ) - current_gap_inputs
        for symbol, metric in sorted(activated_gap_inputs):
            logging.warning(
                "[ema] forager ranking input using bounded internal-gap continuity "
                "%s metric=%s source=skipped_internal_gap_continuity",
                Passivbot._log_symbol(symbol),
                metric,
            )
        for symbol, metric in sorted(recovered_gap_inputs):
            logging.info(
                "[ema] forager ranking input resumed authoritative candles "
                "%s metric=%s",
                Passivbot._log_symbol(symbol),
                metric,
            )
        self._orchestrator_forager_provisional_gap_inputs_active = (
            previous_gap_inputs - forager_gap_inputs_evaluated
        ) | current_gap_inputs
        if ema_unavailable_reasons:
            parts = []
            all_unavailable: set[str] = set()
            for reason, reason_symbols in sorted(ema_unavailable_reasons.items()):
                unique_symbols = tuple(sorted(set(reason_symbols)))
                all_unavailable.update(unique_symbols)
                parts.append(
                    f"{reason}:n={len(unique_symbols)} symbols={Passivbot._log_symbols(unique_symbols, limit=8)}"
                )
            logging.debug(
                "[candle] cache-only EMA skipped | unavailable=%d groups=%d | %s",
                len(all_unavailable),
                len(ema_unavailable_reasons),
                "; ".join(parts[:4]),
            )
        # Convenience: compute the single-span values used by legacy forager logging.
        volumes_long = {
            s: m1_volume_emas[s][vol_span_long]
            for s in symbols
            if vol_span_long in m1_volume_emas[s]
        }
        log_ranges_long = {
            s: forager_m1_log_range_emas[s][lr_span_long]
            for s in symbols
            if lr_span_long in forager_m1_log_range_emas[s]
        }
        from live import rms_directionality

        self._orchestrator_ema_unavailable_symbols = set(ema_unavailable_symbols)
        directional_scoring_sides = {
            side for side in ("long", "short")
            if self.is_pside_enabled(side)
            and rms_directionality.scoring_enabled(self, side, symbols)
        }
        directional_enabled = any(
            side in directional_scoring_sides
            or rms_directionality.adverse_enabled(self, side, symbol)
            for side in ("long", "short")
            for symbol in symbols
            if self.is_pside_enabled(side)
        )
        if directional_enabled:
            # The candidate maintainer owns deep RMS repair for these symbols.
            # Ordinary 1m acquisition already owns the latest completed tail.
            unmanaged_ranking_span = max(
                (
                    float(self.bot_value(side, "rms_directionality_ema_span_minutes"))
                    for side in directional_scoring_sides
                    if not is_forager_mode(side)
                ),
                default=0.0,
            )
            history_managed_symbols = {
                symbol
                for side in directional_scoring_sides
                if max_calls_i > 0
                and is_forager_mode(side)
                and float(self.bot_value(side, "rms_directionality_ema_span_minutes"))
                >= unmanaged_ranking_span
                for symbol in self.approved_coins_minus_ignored_coins[side]
            }
            rms_ordered_symbols = (
                managed_priority_symbols
                + [
                    s
                    for s in symbols
                    if s not in managed_priority_set and s not in cache_only_symbols
                ]
                + [
                    s
                    for s in symbols
                    if s not in managed_priority_set and s in cache_only_symbols
                ]
            )
            directional, ranking_directional, missing_directional = await rms_directionality.read_required(
                self, rms_ordered_symbols, cache_only_symbols | history_managed_symbols,
                forager_cached_metric_max_age_by_symbol,
            )
            self._orchestrator_signed_rms_directionality = directional
            self._orchestrator_forager_signed_rms_directionality = ranking_directional
            self._orchestrator_rms_directionality_unavailable = missing_directional
        else:
            directional = {}
            ranking_directional = {}
        rank_feature_unavailable_by_side = {
            "long": set(),
            "short": set(),
        }
        for pside, volume_span, log_range_span in (
            ("long", vol_span_long, lr_span_long),
            ("short", vol_span_short, lr_span_short),
        ):
            if pside in directional_scoring_sides:
                span = float(self.bot_value(pside, "rms_directionality_ema_span_minutes"))
                rank_feature_unavailable_by_side[pside].update(
                    s for s in symbols if span not in ranking_directional.get(s, {})
                )
            if not bool(is_forager_mode(pside)):
                continue
            volume_required = volume_span > 0.0 and (
                Passivbot._orchestrator_forager_score_weight(self, pside, "volume")
                != 0.0
            )
            log_range_required = (
                log_range_span > 0.0
                and Passivbot._orchestrator_forager_score_weight(self, pside, "log_range")
                != 0.0
            )
            for symbol in symbols:
                if (
                    volume_required
                    and volume_span not in m1_volume_emas.get(symbol, {})
                ) or (
                    log_range_required
                    and log_range_span not in forager_m1_log_range_emas.get(symbol, {})
                ):
                    rank_feature_unavailable_by_side[pside].add(symbol)
        self._forager_rank_feature_unavailable_by_side = (
            rank_feature_unavailable_by_side
        )
        cache_only_needs_refresh = bool(
            cache_only_symbols
            and (
                cache_only_never_fetched
                or cache_only_stale
                or (cache_only_symbols & ema_unavailable_symbols)
                or any(
                    cache_only_symbols & unavailable
                    for unavailable in rank_feature_unavailable_by_side.values()
                )
                or (
                    cache_only_symbols
                    & set(self._orchestrator_rms_directionality_unavailable)
                )
                or (cache_only_symbols & set(forager_cached_ema_fallbacks))
                or any(
                    int((projection_contexts[sym] or {}).get("tail_gap_age_ms") or 0) > 0
                    for sym in cache_only_symbols
                    if sym in projection_contexts
                )
            )
        )
        self._orchestrator_schedule_forager_refresh = bool(
            cache_only_needs_refresh
            and max_calls_i > 0
            and bool(is_forager_mode())
            and not Passivbot._shutdown_requested(self)
        )
        candidate_reason_names = {
            reason
            for reason in (
                set(ema_unavailable_reasons) | set(candidate_ema_unavailable_details)
            )
            if reason
            in {
                "cache_only_fetch_failed",
                "candidate_required_ema_unavailable",
                "never_fetched_cache_only",
                "missing_volume",
                "missing_log_range",
                "missing_volume+missing_log_range",
            }
            or str(reason).startswith("missing_required_forager_")
        }
        self._orchestrator_candidate_ema_unavailable_symbols = {
            symbol
            for reason, items in candidate_ema_unavailable_details.items()
            if reason in candidate_reason_names
            for symbol, _error_type, _ema_types, _spans in items
        } | {
            symbol
            for reason in candidate_reason_names
            for symbol in ema_unavailable_reasons.get(reason, [])
        }
        self._orchestrator_ema_unavailable_reasons = {
            str(reason): set(reason_symbols)
            for reason, reason_symbols in ema_unavailable_reasons.items()
        }
        all_dynamic_cancellation_symbols = set(
            self._orchestrator_ema_unavailable_reasons.get(
                "flat_active_required_ema_unavailable", set()
            )
        )
        cancellation_psides_by_symbol: dict[str, set[str]] = {}
        for symbol in all_dynamic_cancellation_symbols:
            cancellation_psides_by_symbol[str(symbol)] = (
                dynamic_forager_managed_entry_psides(symbol)
            )
        ranking_reason_symbols = set().union(
            *(set(symbols) for symbols in rank_feature_unavailable_by_side.values())
        )
        for pside, unavailable_symbols in rank_feature_unavailable_by_side.items():
            for symbol in ranking_reason_symbols & set(unavailable_symbols):
                if pside in dynamic_forager_managed_entry_psides(symbol):
                    cancellation_psides_by_symbol.setdefault(symbol, set()).add(pside)
        for symbol, managed_psides in cancellation_psides_by_symbol.items():
            for order in (getattr(self, "open_orders", {}) or {}).get(symbol, []):
                pside = str(order.get("position_side") or "")
                if pside in managed_psides and not bool(
                    order.get("reduce_only", order.get("reduceOnly", False))
                ):
                    self._orchestrator_ema_entry_cancellation_order_keys.update(
                        ema_entry_cancellation_order_keys(order)
                    )
        self._orchestrator_ema_bundle_symbols = set(symbols)
        self._orchestrator_dynamic_forager_eligibility_psides_by_symbol = {
            str(symbol): set(dynamic_forager_normal_psides(symbol))
            for symbol in symbols
            if dynamic_forager_normal_psides(symbol)
        }
        self._orchestrator_forager_m1_log_range_emas = {
            symbol: dict(values) for symbol, values in forager_m1_log_range_emas.items()
        }
        self._orchestrator_ema_bundle_completed = True
        managed_active = set(
            getattr(self, "_managed_ema_unavailable_symbols", set()) or set()
        )
        raw_managed_published = getattr(self, "_managed_ema_unavailable_published", None)
        managed_published = (
            set(managed_active)
            if raw_managed_published is None
            else set(raw_managed_published)
        )
        tracked_managed = managed_active | managed_published
        if tracked_managed and (
            not managed_unavail_symbols_in_plan
            or (carried_pending_flat and flat_state_committed)
        ):
            if raw_managed_published is None:
                self._managed_ema_unavailable_published = set(managed_published)
            unready_managed = {
                sym
                for sym in managed_active
                if not (
                    sym in flat_candidate_symbols
                    and flat_state_committed
                    and sym in flat_admitted_symbols
                )
                and (
                    sym in self._orchestrator_allow_missing_strategy_inputs_symbols
                    or sym in self._orchestrator_ema_unavailable_symbols
                    or (sym not in symbols_set and self.has_position(symbol=sym))
                )
            }
            self._managed_ema_unavailable_symbols = set(unready_managed)
            if not unready_managed:
                self._managed_ema_unavailable_pending_entered = False
                if managed_published:
                    try:
                        self._last_ema_unavailable_delivery = None
                    except Exception:
                        pass
                    retired_ok = bool(
                        Passivbot._emit_ema_unavailable_event(
                            self,
                            transition="retired",
                            scope="managed",
                        )
                    )
                    retired_delivery = getattr(self, "_last_ema_unavailable_delivery", None)
                    retired_enqueued = (
                        bool(retired_delivery[0])
                        if isinstance(retired_delivery, tuple)
                        and len(retired_delivery) == 2
                        else retired_ok
                    )
                    if retired_enqueued or not structured_pipeline_configured:
                        self._managed_ema_unavailable_published = set()
            elif unready_managed != managed_published or getattr(
                self, "_managed_ema_unavailable_pending_entered", False
            ):
                remaining_sorted = sorted(unready_managed)
                managed_refresh_entered = bool(
                    not managed_published
                    or getattr(self, "_managed_ema_unavailable_pending_entered", False)
                )
                try:
                    self._last_ema_unavailable_delivery = None
                except Exception:
                    pass
                refreshed_ok = bool(
                    Passivbot._emit_ema_unavailable_event(
                        self,
                        candidate_ema_unavailable_details={
                            "required_missing": [
                                (sym, "MissingRequiredEma", (), ())
                                for sym in remaining_sorted
                            ]
                        },
                        ema_unavailable_reasons={
                            "required_missing": remaining_sorted
                        },
                        action="scope_consumers_in_rust",
                        scope="managed",
                        transition="entered" if managed_refresh_entered else "changed",
                    )
                )
                refreshed_delivery = getattr(
                    self, "_last_ema_unavailable_delivery", None
                )
                refreshed_enqueued = (
                    bool(refreshed_delivery[0])
                    if isinstance(refreshed_delivery, tuple)
                    and len(refreshed_delivery) == 2
                    else refreshed_ok
                )
                if refreshed_enqueued or not structured_pipeline_configured:
                    self._managed_ema_unavailable_published = set(unready_managed)
                    self._managed_ema_unavailable_pending_entered = False
        held_active = set(
            getattr(self, "_held_post_prep_ema_unavailable_symbols", set()) or set()
        )
        raw_held_published = getattr(
            self, "_held_post_prep_ema_unavailable_published", None
        )
        held_published = (
            set(held_active)
            if raw_held_published is None
            else set(raw_held_published)
        )
        tracked_held = held_active | held_published
        if tracked_held:
            if raw_held_published is None:
                self._held_post_prep_ema_unavailable_published = set(held_published)
            unready_held = {
                sym
                for sym in held_active
                if not (
                    sym in flat_candidate_symbols
                    and flat_state_committed
                    and sym in flat_admitted_symbols
                )
                and (
                    sym in self._orchestrator_allow_missing_strategy_inputs_symbols
                    or sym in self._orchestrator_ema_unavailable_symbols
                    or (sym not in symbols_set and self.has_position(symbol=sym))
                )
                and sym not in managed_unavail_symbols_admitted
            }
            self._held_post_prep_ema_unavailable_symbols = set(unready_held)
            if not unready_held:
                self._held_post_prep_ema_unavailable_pending_entered = False
                if held_published:
                    try:
                        self._last_ema_unavailable_delivery = None
                    except Exception:
                        pass
                    retired_ok = bool(
                        Passivbot._emit_ema_unavailable_event(
                            self,
                            transition="retired",
                            scope="held_post_prep",
                        )
                    )
                    retired_delivery = getattr(self, "_last_ema_unavailable_delivery", None)
                    retired_enqueued = (
                        bool(retired_delivery[0])
                        if isinstance(retired_delivery, tuple)
                        and len(retired_delivery) == 2
                        else retired_ok
                    )
                    if retired_enqueued or not structured_pipeline_configured:
                        self._held_post_prep_ema_unavailable_published = set()
            elif unready_held != held_published or getattr(
                self, "_held_post_prep_ema_unavailable_pending_entered", False
            ):
                remaining_sorted = sorted(unready_held)
                held_refresh_entered = bool(
                    not held_published
                    or getattr(
                        self, "_held_post_prep_ema_unavailable_pending_entered", False
                    )
                )
                try:
                    self._last_ema_unavailable_delivery = None
                except Exception:
                    pass
                refreshed_ok = bool(
                    Passivbot._emit_ema_unavailable_event(
                        self,
                        candidate_ema_unavailable_details={
                            "position_opened_after_preparation": [
                                (sym, "position_opened_after_preparation", (), ())
                                for sym in remaining_sorted
                            ]
                        },
                        ema_unavailable_reasons={
                            "position_opened_after_preparation": remaining_sorted
                        },
                        action="scope_consumers_in_rust",
                        scope="held_post_prep",
                        transition="entered" if held_refresh_entered else "changed",
                    )
                )
                refreshed_delivery = getattr(
                    self, "_last_ema_unavailable_delivery", None
                )
                refreshed_enqueued = (
                    bool(refreshed_delivery[0])
                    if isinstance(refreshed_delivery, tuple)
                    and len(refreshed_delivery) == 2
                    else refreshed_ok
                )
                if refreshed_enqueued or not structured_pipeline_configured:
                    self._held_post_prep_ema_unavailable_published = set(
                        unready_held
                    )
                    self._held_post_prep_ema_unavailable_pending_entered = False
        # An age-bounded carry-forward may expire before a retained quote retry.
        # Refresh these features through the normal preparation on the next attempt.
        self._orchestrator_ema_bundle_allows_quote_retry = not (
            close_ema_fallbacks
            or forager_cached_ema_fallbacks
            or forager_cached_metric_max_age_by_symbol
        )
        Passivbot._emit_ema_bundle_completed_event(
            self,
            symbols=symbols,
            m1_close_emas=m1_close_emas,
            m1_volume_emas=m1_volume_emas,
            m1_log_range_emas=m1_log_range_emas,
            h1_log_range_emas=h1_log_range_emas,
            cache_only_symbols=cache_only_symbols,
            projection_contexts=projection_contexts,
            timings=ema_timings.summary(),
        )

        return (
            m1_close_emas,
            m1_volume_emas,
            m1_log_range_emas,
            h1_log_range_emas,
            volumes_long,
            log_ranges_long,
        )

    async def calc_ideal_orders_orchestrator(self):
        """Compute desired orders using Rust orchestrator (JSON API)."""
        self._current_planning_snapshot = None
        symbols = sorted(
            set(
                getattr(self, "active_symbols", [])
                or self._build_live_symbol_universe()
            )
        )
        if not symbols:
            hsl = hsl_live.owner(self)
            self._hsl_planning_wave = hsl.capture(
                ordinary_receipts=hsl.ordinary_receipts()
            )
            return {}
        hsl = hsl_live.owner(self)
        hsl_enabled = hsl_live.runtime.enabled(self)
        prepared_account = hsl.account_facts()
        preparation = await Passivbot._prepare_orchestrator_inputs(self, symbols)
        if hsl_enabled:
            await hsl.wait_for_ordinary_fill_refresh()
        market_epoch = self._ensure_freshness_ledger().epoch
        market_snapshots = await Passivbot._get_ordinary_market_snapshots(self, symbols)
        confirmed = await hsl.refresh_ordinary_account(
            prepared_account, allow_new_refresh=hsl_enabled
        )
        renew_quotes = confirmed and (
            not hsl_enabled or self._ensure_freshness_ledger().epoch != market_epoch
        )
        if not confirmed:
            prepared_account = None
        joined_epoch = None
        for attempt in range(2):
            try:
                if joined_epoch is not None:
                    market_snapshots = await Passivbot._get_ordinary_market_snapshots(
                        self, symbols, record_surface=False
                    )
                elif renew_quotes:
                    # Use the canonical provider and retain real quote acquisition times.
                    market_snapshots = await Passivbot._get_ordinary_market_snapshots(self, symbols)
                if prepared_account is not None:
                    hsl.require_ordinary_account(prepared_account, joined_epoch=joined_epoch)
                # Rebuild trailing inputs from the current fill cohort after quote I/O.
                receipts = await hsl.prepare_ordinary_consumption(
                    prepared_account, joined_epoch=joined_epoch,
                    preparation=preparation if joined_epoch is not None else None,
                    quotes=market_snapshots,
                )
                if joined_epoch is not None:
                    self._record_market_snapshot_surface(symbols, market_snapshots)
                break
            except hsl_live.OrdinaryPlanDeferred as exc:
                if attempt or hsl_enabled or exc.reason != "account_refresh_in_progress":
                    raise
                # Another owner read can start while renewing quotes or reading
                # local candles. Join it once and revalidate the same preparation.
                await hsl.refresh_ordinary_account(
                    prepared_account, allow_new_refresh=False,
                    join_timeout_s=self._live_market_snapshot_max_age_ms() / 1000,
                )
                joined_epoch = self._ensure_freshness_ledger().epoch
                hsl.require_ordinary_account(prepared_account, joined_epoch=joined_epoch)
        return Passivbot._calculate_prepared_ideal_orders(
            self, preparation, market_snapshots, receipts
        )

    async def _reconcile_prepared_ordinary(
        self, preparation: _OrchestratorPreparation, market_snapshots, receipts
    ):
        self._current_planning_snapshot = None
        market_prices = {
            symbol: snapshot.last for symbol, snapshot in market_snapshots.items()
        }

        async def calculate():
            if not preparation.symbols:
                self._hsl_planning_wave = hsl_live.owner(self).capture(
                    ordinary_receipts=receipts
                )
                return {}
            ideal_orders = self._calculate_prepared_ideal_orders(
                preparation, market_snapshots, receipts
            )
            return await self._finalize_exchange_ideal_orders(
                ideal_orders, market_prices=market_prices
            )

        return await reconciler.calc_orders_to_cancel_and_create(
            self, calculate_ideal_orders=calculate, sort_prices=market_prices
        )

    def _orchestrator_preparation_inputs(self):
        return (
            getattr(self, "config", None),
            getattr(self, "coin_overrides", None),
            getattr(self, "markets_dict", None),
        )

    def _orchestrator_preparation_is_current(self, preparation):
        symbols = preparation.symbols
        if symbols != self._build_live_symbol_universe() or any(
            before is not after
            for before, after in zip(
                preparation.inputs, self._orchestrator_preparation_inputs()
            )
        ):
            return False
        modes = self._build_orchestrator_mode_overrides(symbols)
        unavailable = self._apply_exchange_symbol_unavailable_planning_policy(
            symbols, modes, now_ms=utc_ms()
        )
        return modes == preparation.mode_overrides and unavailable == preparation.exchange_unavailable_symbols

    def _record_forager_startup_refresh(
        self,
        required_by_side: dict[str, set[tuple[str, str]]],
        attempted_surfaces: set[tuple[str, str]],
    ) -> None:
        """Latch each side once its initial sweep has reached all candidate surfaces."""
        ready = getattr(self, "_forager_startup_ready_sides", set())
        pending_requirements = {
            side: required for side, required in required_by_side.items() if side not in ready
        }
        if not pending_requirements:
            return
        required = set().union(*pending_requirements.values())
        attempted = getattr(self, "_forager_startup_attempted_surfaces", set())
        attempted = (attempted | attempted_surfaces) & required
        ready.update(
            side for side, surfaces in pending_requirements.items() if surfaces <= attempted
        )
        self._forager_startup_ready_sides = ready
        self._forager_startup_attempted_surfaces = attempted

    async def _prepare_orchestrator_inputs(self, symbols: list[str]) -> _OrchestratorPreparation:
        """Load candle and strategy features without acquiring an order permission."""
        inputs = Passivbot._orchestrator_preparation_inputs(self)
        mode_overrides = self._build_orchestrator_mode_overrides(symbols)
        exchange_unavailable_symbols = (
            self._apply_exchange_symbol_unavailable_planning_policy(
                symbols, mode_overrides, now_ms=utc_ms()
            )
        )
        self._assert_staged_planner_preconditions(
            include_market_snapshot=False,
            context="market snapshot refresh",
            symbols=symbols,
        )

        # Complete slow preparatory work before capturing the ticker snapshot
        # used for Rust planning. This keeps the planning snapshot fresh through
        # the create-side safety guard instead of aging it during EMA loading.
        warmed_forager_normal_symbols = await self._warmup_new_forager_normal_symbols(
            symbols
        )

        held_position_sides = Passivbot._held_position_sides(self, symbols)
        (
            m1_close_emas,
            m1_volume_emas,
            m1_log_range_emas,
            h1_log_range_emas,
            _volumes_long,
            _log_ranges_long,
        ) = await self._load_orchestrator_ema_bundle(symbols, mode_overrides)
        if warmed_forager_normal_symbols:
            pending = set(
                getattr(self, "_forager_new_normal_warmup_symbols", set()) or set()
            )
            pending.difference_update(warmed_forager_normal_symbols)
            self._forager_new_normal_warmup_symbols = pending
        ema_unavailable_symbols = set(
            getattr(self, "_orchestrator_ema_unavailable_symbols", set())
        )
        allow_missing_strategy_inputs_symbols = set(
            getattr(
                self,
                "_orchestrator_allow_missing_strategy_inputs_symbols",
                set(),
            )
        )
        forager_m1_log_range_emas = getattr(
            self, "_orchestrator_forager_m1_log_range_emas", {}
        )
        return _OrchestratorPreparation(
            symbols=symbols,
            inputs=inputs,
            allow_quote_retry=bool(
                getattr(self, "_orchestrator_ema_bundle_allows_quote_retry", False)
            ),
            mode_overrides=mode_overrides,
            exchange_unavailable_symbols=exchange_unavailable_symbols,
            m1_close_emas=m1_close_emas,
            m1_volume_emas=m1_volume_emas,
            m1_log_range_emas=m1_log_range_emas,
            h1_log_range_emas=h1_log_range_emas,
            ema_unavailable_symbols=ema_unavailable_symbols,
            allow_missing_strategy_inputs_symbols=allow_missing_strategy_inputs_symbols,
            forager_m1_log_range_emas=forager_m1_log_range_emas,
            signed_rms_directionality=getattr(self, "_orchestrator_signed_rms_directionality", {}),
            forager_signed_rms_directionality=getattr(self, "_orchestrator_forager_signed_rms_directionality", {}),
            rms_directionality_unavailable=getattr(self, "_orchestrator_rms_directionality_unavailable", {}),
            # A disabled background budget leaves the completed local EMA sweep
            # as the startup attempt. No remote work is required in this mode.
            forager_ranking_ready={
                side: (
                    side in getattr(self, "_forager_startup_ready_sides", ())
                    or not self.is_forager_mode(side)
                    or get_optional_live_value(
                        self.config, "max_ohlcv_fetches_per_minute", 0
                    ) <= 0
                )
                for side in ("long", "short")
            },
            held_position_sides=held_position_sides,
        )

    def _held_position_sides(self, symbols) -> frozenset[tuple[str, str]]:
        return frozenset(
            (symbol, pside)
            for symbol in symbols
            for pside in ("long", "short")
            if Passivbot.has_position(self, pside=pside, symbol=symbol)
        )

    def _log_throttled_missing_ema_warning(
        self,
        *,
        key: tuple,
        message: str,
        args: tuple,
        level: int = logging.WARNING,
        cooldown_seconds: float = 60.0,
    ) -> None:
        if level >= logging.ERROR:
            logging.log(level, message, *args)
            return
        state = getattr(self, "_missing_ema_warning_last_log", None)
        if not isinstance(state, dict):
            state = {}
            self._missing_ema_warning_last_log = state
        now = time.monotonic()
        last = state.get(key)
        if last is not None and now - float(last) < cooldown_seconds:
            return
        if len(state) >= 64:
            state.clear()
        state[key] = now
        logging.log(level, message, *args)

    def _calculate_prepared_ideal_orders(
        self,
        preparation: _OrchestratorPreparation,
        market_snapshots: dict[str, MarketSnapshot],
        receipts: hsl_live.OrdinaryReceipts,
    ) -> dict[str, list]:
        """Consume prepared features with the current account and market facts."""
        hsl = hsl_live.owner(self)
        symbols = [symbol for symbol in preparation.symbols if symbol in market_snapshots]
        for symbol in set(preparation.symbols) - set(symbols):
            if self.has_position(symbol=symbol) or self.open_orders.get(symbol):
                raise MarketSnapshotUnavailable("managed symbol absent from ordinary quote cohort")
        mode_overrides = {
            side: dict(modes) for side, modes in preparation.mode_overrides.items()
        }
        exchange_unavailable_symbols = preparation.exchange_unavailable_symbols
        m1_close_emas = preparation.m1_close_emas
        m1_volume_emas = preparation.m1_volume_emas
        m1_log_range_emas = preparation.m1_log_range_emas
        h1_log_range_emas = preparation.h1_log_range_emas
        ema_unavailable_symbols = preparation.ema_unavailable_symbols
        allow_missing_strategy_inputs_symbols = set(
            preparation.allow_missing_strategy_inputs_symbols
        )
        # A position opened after preparation needs held-side EMAs the bundle
        # did not request. Mark them explicitly unavailable so Rust scopes only
        # the consumers that need them; the next preparation loads them.
        newly_held = (
            Passivbot._held_position_sides(self, symbols)
            - preparation.held_position_sides
        )
        newly_held_symbols = sorted(
            {
                symbol
                for symbol, _ in newly_held
                if symbol not in allow_missing_strategy_inputs_symbols
            }
        )
        if newly_held_symbols:
            allow_missing_strategy_inputs_symbols.update(newly_held_symbols)
            prev_held_active = set(
                getattr(self, "_held_post_prep_ema_unavailable_symbols", set()) or set()
            )
            raw_prev_held_published = getattr(
                self, "_held_post_prep_ema_unavailable_published", None
            )
            prev_held_published = (
                set(prev_held_active)
                if raw_prev_held_published is None
                else set(raw_prev_held_published)
            )
            combined_held_symbols = sorted(prev_held_active | set(newly_held_symbols))
            prev_held_pending_entered = bool(
                getattr(self, "_held_post_prep_ema_unavailable_pending_entered", False)
            )
            held_needs_entered = bool(
                not prev_held_active
                or not prev_held_published
                or prev_held_pending_entered
            )
            newly_affected_held = (
                sorted(set(combined_held_symbols) - prev_held_published)
                if (prev_held_published and not held_needs_entered)
                else []
            )
            held_emit_kwargs: dict[str, Any] = {
                "candidate_ema_unavailable_details": {
                    "position_opened_after_preparation": [
                        (symbol, "position_opened_after_preparation", (), ())
                        for symbol in combined_held_symbols
                    ]
                },
                "ema_unavailable_reasons": {
                    "position_opened_after_preparation": combined_held_symbols
                },
                "action": "scope_consumers_in_rust",
                "scope": "held_post_prep",
            }
            if newly_affected_held:
                held_emit_kwargs["priority_symbols"] = newly_affected_held
            if held_needs_entered:
                held_emit_kwargs["transition"] = "entered"
            elif set(combined_held_symbols) != prev_held_published:
                held_emit_kwargs["transition"] = "changed"
            try:
                self._last_ema_unavailable_delivery = None
            except Exception:
                pass
            emitted = Passivbot._emit_ema_unavailable_event(self, **held_emit_kwargs)
            delivery = getattr(self, "_last_ema_unavailable_delivery", None)
            enqueued = (
                bool(delivery[0])
                if isinstance(delivery, tuple) and len(delivery) == 2
                else bool(emitted)
            )
            structured_pipeline = getattr(self, "_live_event_pipeline", None)
            if structured_pipeline is None:
                structured_pipeline = getattr(self, "live_event_pipeline", None)
            pipeline_configured = bool(
                structured_pipeline is not None
                and callable(getattr(structured_pipeline, "emit", None))
            )
            if enqueued or pipeline_configured:
                self._held_post_prep_ema_unavailable_symbols = set(
                    combined_held_symbols
                )
                self._held_post_prep_ema_unavailable_published = (
                    set(combined_held_symbols) if enqueued else prev_held_published
                )
                self._held_post_prep_ema_unavailable_pending_entered = (
                    False if enqueued else bool(held_needs_entered)
                )
            if not emitted:
                Passivbot._log_throttled_missing_ema_warning(
                    self,
                    key=("position_opened_after_preparation", tuple(newly_held_symbols)),
                    message=(
                        "[ema] held-side inputs not prepared %s "
                        "reason=position_opened_after_preparation action=scope_consumers_in_rust"
                    ),
                    args=(
                        ",".join(Passivbot._log_symbol(s) for s in newly_held_symbols[:6]),
                    ),
                )
        forager_m1_log_range_emas = preparation.forager_m1_log_range_emas
        trailing_unavailable_symbols = set(
            getattr(self, "_orchestrator_trailing_unavailable_symbols", set())
        )
        wave = hsl.capture(market_snapshots, ordinary_receipts=receipts)
        self._hsl_planning_wave = wave
        self._hsl_mode_override_reasons = {}
        for side in ("long", "short"):
            for symbol in symbols:
                action, _ = wave.permission(symbol, side)
                if action in {"panic", "halted"}:
                    mode_overrides[side][symbol] = "panic"
                elif action == "unavailable" and mode_overrides[side].get(symbol) != "manual":
                    mode_overrides[side][symbol] = "tp_only_with_active_entry_cancellation"
                    from live.hsl_live import matches
                    reason = next(
                        (item.reason for item in wave.unavailable
                         if matches(item.scope, symbol, side)), "unavailable"
                    )
                    self._hsl_mode_override_reasons[(side, symbol)] = (
                        "hsl_" + re.sub(r"[^a-zA-Z0-9_]", "_", str(reason))[:64]
                    )
        self._assert_staged_planner_preconditions(
            include_market_snapshot=True,
            context="rust order calculation",
            symbols=symbols,
        )
        planning_snapshot = Passivbot._build_staged_planning_snapshot(
            self, symbols, market_snapshots
        )
        self._current_planning_snapshot = planning_snapshot
        last_prices = planning_snapshot.last_prices()
        monitor_source = "orchestrator_live_market_snapshot_staged"
        Passivbot._monitor_record_price_ticks(
            self, last_prices, ts=utc_ms(), source=monitor_source
        )

        # Python only proves the realized-PnL inputs are safe to expose; Rust
        # uses one account memory for both realized-loss policies.
        realized_memory = self._get_realized_loss_memory()
        auto_unstuck_configured = self._auto_unstuck_configured_live()
        auto_unstuck_allowed = realized_memory is not None and auto_unstuck_configured
        now_ms = int(self.get_exchange_time())
        self._restrict_uncovered_entry_cooldowns(symbols, mode_overrides, now_ms)
        fill_increase_timestamps = self._get_last_increase_fill_timestamps(
            symbols, now_ms=now_ms
        )
        delta_increase_timestamps = self._update_entry_cooldown_position_delta_guard(
            symbols, now_ms=now_ms
        )
        last_increase_fill_timestamps = self._merge_entry_cooldown_anchors(
            fill_increase_timestamps, delta_increase_timestamps
        )
        _, loss_gate_enabled, configured_loss_gate_cap = require_loss_realization_policy(
            self.config
        )
        realized_loss_budget_degraded = bool(
            loss_gate_enabled
            and realized_memory is None
            and configured_loss_gate_cap > 0.0
        )
        auto_unstuck_degraded = bool(
            auto_unstuck_configured and realized_memory is None
        )
        loss_gate_cap = (
            0.0
            if (loss_gate_enabled and realized_memory is None)
            else configured_loss_gate_cap
        )

        global_bp = {
            "long": self._bot_params_to_rust_dict("long", None),
            "short": self._bot_params_to_rust_dict("short", None),
        }
        # Effective hedge_mode = config setting AND exchange capability.
        # If either is False, we block same-coin hedging in the orchestrator.
        effective_hedge_mode = self._config_hedge_mode and self.hedge_mode
        config = getattr(self, "config", {})
        strategy_kind = normalize_strategy_kind(
            get_optional_config_value(config, 'bot.portfolio.strategy_kind')
        )
        input_dict = {
            "timestamp_ms": now_ms,
            "forager_ranking_ready": preparation.forager_ranking_ready,
            "balance": self.get_hysteresis_snapped_balance(),
            "balance_raw": self.get_raw_balance(),
            # Deliberately omit backtest.market_order_slippage_fraction in live.
            # Rust defaults it to 0.0 for live loss projections; the backtest
            # value is a simulation knob, not a live slippage cap.
            "global": {
                "side_activation": side_activation(self.config),
                "forager_score_hysteresis": forager_score_hysteresis(self.config),
                "filter_by_min_effective_cost": {
                    side: minimum_cost_filter(self.config, side) for side in ("long", "short")
                },
                "market_orders_allowed": bool(require_config_value(self.config, 'bot.portfolio.execution.market_orders_allowed')),
                "market_order_near_touch_fraction": float(
                    require_config_value(self.config, 'bot.portfolio.execution.market_order_near_touch_fraction')
                ),
                "panic_close_market": False,
                "auto_unstuck_allowed": auto_unstuck_allowed,
                "loss_gate_enabled": loss_gate_enabled,
                "loss_gate_max_drawdown_fraction": loss_gate_cap,
                "realized_pnl_drawdown": (
                    float(realized_memory["drawdown"]) if realized_memory is not None else 0.0
                ),
                "limit_orders_post_only": self._limit_orders_are_post_only(),
                "sort_global": True,
                "global_bot_params": global_bp,
                "hedge_mode": effective_hedge_mode,
                "strategy_kind": strategy_kind,
            },
            "symbols": [],
        }

        symbol_to_idx: dict[str, int] = {s: i for i, s in enumerate(symbols)}
        idx_to_symbol: dict[int, str] = {i: s for s, i in symbol_to_idx.items()}
        input_dict.update(
            Passivbot._build_orchestrator_runtime_hints(self, symbol_to_idx)
        )

        for symbol in symbols:
            idx = symbol_to_idx[symbol]
            snap = market_snapshots.get(symbol)
            mprice = float(last_prices.get(symbol, 0.0))
            if not math.isfinite(mprice) or mprice <= 0.0:
                raise Exception(f"invalid market price for {symbol}: {mprice}")
            bid = float(snap.bid) if snap is not None and snap.is_valid() else mprice
            ask = float(snap.ask) if snap is not None and snap.is_valid() else mprice

            active = bool(self.markets_dict.get(symbol, {}).get("active", True))
            exchange_cooldown_blocks_symbol = (
                self._exchange_symbol_cooldown_blocks_tradability(
                    symbol, exchange_unavailable_symbols
                )
            )
            tradable = bool(
                active
                and symbol not in ema_unavailable_symbols
                and not exchange_cooldown_blocks_symbol
            )
            effective_min_cost = self._calc_effective_min_cost_at_price(symbol, mprice)

            degraded_quote = (
                snap is not None
                and snap.source in market_data.DEGRADED_QUOTE_SOURCES
            )

            def side_input(pside: str) -> dict:
                mode = self._mode_override_to_orchestrator_mode(
                    mode_overrides[pside].get(symbol)
                )
                pos = self.positions.get(symbol, {}).get(
                    pside, {"size": 0.0, "price": 0.0}
                )
                # Fresh initial entries on flat sides always require a primary quote;
                # degraded candle fallback quotes are strictly for held-position management.
                if degraded_quote and float(pos["size"]) == 0.0 and mode in (None, "normal"):
                    mode = "graceful_stop"
                trailing, trailing_available = _orchestrator_trailing_input(
                    self, symbol, pside
                )
                return {
                    "minimum_coin_age_days": minimum_coin_age_days(self.config, pside),
                    "mode": mode,
                    "position": {
                        "size": float(pos["size"]),
                        "price": float(pos["price"]),
                    },
                    "trailing": trailing,
                    "trailing_available": trailing_available,
                    "last_increase_fill_timestamp_ms": last_increase_fill_timestamps.get(
                        symbol, {}
                    ).get(
                        pside
                    ),
                    "bot_params": self._bot_params_to_rust_dict(pside, symbol),
                    "strategy_params": self._strategy_params_to_rust_dict(
                        pside, symbol
                    ),
                }

            # Build EMA bundle for this symbol.
            m1_close_pairs = [
                [float(k), float(v)] for k, v in sorted(m1_close_emas[symbol].items())
            ]
            m1_volume_pairs = [
                [float(k), float(v)] for k, v in sorted(m1_volume_emas[symbol].items())
            ]
            m1_lr_pairs = [
                [float(k), float(v)]
                for k, v in sorted(m1_log_range_emas[symbol].items())
            ]
            forager_m1_lr_pairs = [
                [float(k), float(v)]
                for k, v in sorted(forager_m1_log_range_emas.get(symbol, {}).items())
            ]
            h1_lr_pairs = [
                [float(k), float(v)]
                for k, v in sorted(h1_log_range_emas[symbol].items())
            ]

            input_dict["symbols"].append(
                {
                    "symbol_idx": int(idx),
                    "symbol": symbol,
                    "inception_timestamp_ms": inception_timestamp_ms(getattr(self, "first_timestamps", {}).get(symbol)),
                    "order_book": {"bid": bid, "ask": ask},
                    "exchange": Passivbot._orchestrator_exchange_params(self, symbol),
                    "tradable": tradable,
                    "allow_missing_strategy_inputs": (
                        symbol in allow_missing_strategy_inputs_symbols
                    ),
                    "rms_directionality_unavailable": (
                        preparation.rms_directionality_unavailable.get(symbol, {})
                    ),
                    "next_candle": None,
                    "effective_min_cost": float(effective_min_cost),
                    "emas": {
                        "m1": {
                            "signed_rms_directionality": sorted(
                                preparation.signed_rms_directionality.get(symbol, {}).items()
                            ),
                            "close": m1_close_pairs,
                            "log_range": m1_lr_pairs,
                            "volume": m1_volume_pairs,
                        },
                        "h1": {"close": [], "log_range": h1_lr_pairs, "volume": []},
                    },
                    "forager_m1": {
                        "signed_rms_directionality": sorted(
                            preparation.forager_signed_rms_directionality.get(symbol, {}).items()
                        ),
                        "close": [],
                        "log_range": forager_m1_lr_pairs,
                        "volume": m1_volume_pairs,
                    },
                    "long": side_input("long"),
                    "short": side_input("short"),
                }
            )

        balance_validation.validate_balances(
            input_dict["balance_raw"], input_dict["balance"]
        )
        input_json = json.dumps(input_dict)
        rust_call_id = self._next_live_event_remote_call_id("rust")
        orchestrator_started_ms = int(utc_ms())
        input_hash = payload_hash_raw(input_json)
        tradable_count = sum(
            1 for item in input_dict["symbols"] if bool(item.get("tradable", False))
        )
        self._emit_rust_orchestrator_called_event(
            rust_call_id=rust_call_id,
            input_hash=input_hash,
            symbol_count=len(input_dict["symbols"]),
            tradable_count=int(tradable_count),
            ema_unavailable_count=len(
                ema_unavailable_symbols | allow_missing_strategy_inputs_symbols
            ),
            trailing_unavailable_count=len(trailing_unavailable_symbols),
            hedge_mode=bool(effective_hedge_mode),
            strategy_kind=strategy_kind,
            input_symbols=input_dict.get("symbols"),
            idx_to_symbol=idx_to_symbol,
        )
        try:
            out_json = pbr.compute_ideal_orders_json(input_json)
            active_entry_cooldowns: set[tuple[int, str]] = set()
            out, orders = reconciler.parse_and_validate_rust_orchestrator_output(
                out_json, idx_to_symbol, input_dict,
                active_entry_cooldowns=active_entry_cooldowns,
            )
            diagnostics = out["diagnostics"]
            self._order_churn_risk_active_pairs = (
                reconciler.order_churn_risk_active_pairs_from_rust_output(
                    out, idx_to_symbol
                )
            )
            reconciler.observe_close_availability(self, out, idx_to_symbol)
            reconciler.observe_degraded_loss_gate_blocked_closes(
                self,
                out,
                idx_to_symbol,
                realized_loss_budget_degraded=realized_loss_budget_degraded,
            )
            reconciler.observe_degraded_unstuck_psides(
                self,
                out,
                idx_to_symbol,
                auto_unstuck_degraded=auto_unstuck_degraded,
            )
            self._consecutive_missing_ema_defers = 0
        except Exception as e:
            elapsed_ms = max(0, int(utc_ms()) - orchestrator_started_ms)
            missing_ema = isinstance(e, getattr(pbr, "MissingEmaError", ()))
            missing_ema_symbol = None
            missing_ema_action = None
            defer_missing_ema = False
            if missing_ema:
                idx = e.args[1] if len(e.args) > 1 else None
                missing_ema_symbol = idx_to_symbol.get(idx)
                streak = int(getattr(self, "_consecutive_missing_ema_defers", 0)) + 1
                self._consecutive_missing_ema_defers = streak
                defer_missing_ema = streak == 1
                missing_ema_action = (
                    "defer_ordinary_plan" if defer_missing_ema else "escalate"
                )
            returned_kwargs = dict(
                rust_call_id=rust_call_id,
                status="failed",
                input_hash=input_hash,
                elapsed_ms=int(elapsed_ms),
                error=e,
            )
            if missing_ema:
                returned_kwargs["missing_ema_symbol"] = missing_ema_symbol
                returned_kwargs["missing_ema_action"] = missing_ema_action
            self._emit_rust_orchestrator_returned_event(**returned_kwargs)
            if missing_ema and getattr(
                getattr(self, "_live_event_pipeline", None), "console_sink", None
            ) is None:
                Passivbot._log_throttled_missing_ema_warning(
                    self,
                    key=("missing_ema_error", missing_ema_symbol, missing_ema_action),
                    message="[ema] Missing EMA for %s (symbol_idx=%s) action=%s",
                    args=(
                        Passivbot._log_symbol(missing_ema_symbol)
                        if missing_ema_symbol
                        else "unknown",
                        idx,
                        missing_ema_action,
                    ),
                    level=logging.WARNING if defer_missing_ema else logging.ERROR,
                )
            if defer_missing_ema:
                # First missing-EMA occurrence is treated as transient unavailable
                # input: discard this plan and re-prepare instead of restarting.
                # A repeat on the immediately following fresh preparation escalates.
                raise hsl_live.OrdinaryPlanDeferred(
                    "prepared_strategy_inputs_unavailable"
                ) from e
            raise
        run_diagnostic_step(
            "observe planned close availability",
            lambda: pb_monitor.observe_planned_close_availability(
                self, out, idx_to_symbol,
                realized_loss_budget_degraded=realized_loss_budget_degraded,
            ),
        )
        elapsed_ms = max(0, int(utc_ms()) - orchestrator_started_ms)
        output_hash = payload_hash_raw(out_json)
        self._emit_rust_orchestrator_returned_event(
            rust_call_id=rust_call_id,
            status="succeeded",
            input_hash=input_hash,
            output_hash=output_hash,
            elapsed_ms=int(elapsed_ms),
            order_count=len(orders),
            diagnostics=diagnostics,
            orders=orders,
            idx_to_symbol=idx_to_symbol,
        )
        Passivbot._emit_action_planned_event(
            self,
            orders=orders,
            idx_to_symbol=idx_to_symbol,
            output_hash=output_hash,
            remote_call_id=rust_call_id,
        )
        run_diagnostic_step(
            "observe native unstuck decision",
            lambda: unstuck_diagnostics.observe(self, diagnostics, idx_to_symbol),
        )
        run_diagnostic_step(
            "observe held entry availability",
            lambda: held_entry_availability.observe(self, out, input_dict, idx_to_symbol),
        )
        self._log_realized_loss_gate_blocks(out, idx_to_symbol)
        if hasattr(self, "_log_min_effective_cost_blocks"):
            self._log_min_effective_cost_blocks(out, idx_to_symbol)
        else:
            Passivbot._log_min_effective_cost_blocks(self, out, idx_to_symbol)
        Passivbot._log_forager_selection_diagnostics(
            self,
            out,
            idx_to_symbol,
            active_entry_cooldowns=active_entry_cooldowns,
            orchestrator_input=input_dict,
        )
        if hasattr(self, "_apply_orchestrator_symbol_states"):
            self._apply_orchestrator_symbol_states(
                diagnostics,
                idx_to_symbol,
                mode_overrides,
            )
        if hasattr(self, "_update_monitor_runtime_hints"):
            self._update_monitor_runtime_hints(
                symbols=symbols,
                last_prices=last_prices,
                m1_close_emas=m1_close_emas,
                m1_log_range_emas=m1_log_range_emas,
                h1_log_range_emas=h1_log_range_emas,
                idx_to_symbol=idx_to_symbol,
                orders=orders,
                diagnostics=diagnostics,
            )

        ideal_orders: dict[str, list] = {}
        for o in orders:
            symbol = idx_to_symbol[int(o["symbol_idx"])]
            order_type = str(o["order_type"])
            order_type_id = int(pbr.order_type_snake_to_id(order_type))
            if "execution_type" not in o:
                raise ValueError(
                    f"Rust orchestrator order missing execution_type: {o!r}"
                )
            execution_type = str(o["execution_type"])
            execution_priority = str(o.get("execution_priority") or "")
            if execution_priority not in {"ordinary", "risk_critical"}:
                raise ValueError(
                    f"Rust orchestrator order missing valid execution_priority: {o!r}"
                )
            tup = (
                float(o["qty"]),
                float(o["price"]),
                order_type,
                order_type_id,
                execution_type,
                execution_priority,
            )
            ideal_orders.setdefault(symbol, []).append(tup)

        # Log EMA gating for symbols in normal mode with no position and no initial entry
        self._log_ema_gating(ideal_orders, m1_close_emas, last_prices, symbols)

        ideal_orders_f, _wel_blocked = self._to_executable_orders(
            ideal_orders, last_prices
        )
        ideal_orders_f = self._finalize_reduce_only_orders(ideal_orders_f, last_prices)
        # Bind after reduce-only sizing. The reservation uses the price exchange
        # finalization will submit, without rewriting the order. That later step
        # is the only rounding pass, so the loss and the admission key match it.
        from live import realized_close_admission

        close_allocations = realized_close_admission.allocations_for_executable_orders(
            self, input_dict, diagnostics["close_allocations"], ideal_orders_f
        )
        realized_close_admission.bind(
            self, input_dict, close_allocations, self._current_planning_snapshot
        )

        return ideal_orders_f

    async def _get_orchestrator_last_prices(
        self, symbols: list[str]
    ) -> dict[str, float]:
        snapshots = await self._get_orchestrator_market_snapshots(symbols)
        return {symbol: snap.last for symbol, snap in snapshots.items()}

    async def _get_live_market_snapshots(
        self,
        symbols: Iterable[str],
        *,
        max_age_ms: int = 10_000,
        context: str = "live",
        allow_completed_candle_fallback: bool = False,
        allow_managed_candle_fallback: bool = False,
        managed_candle_fallback_symbols: Iterable[str] | None = None,
        prefer_symbols: bool = False,
    ) -> dict[str, MarketSnapshot]:
        """Return live market snapshots without using in-progress candles.

        Ticker/market APIs are the source of current bid/ask/last.  Completed
        candle fallback is explicit and should only be used for non-critical
        display/sorting paths.  Bounded managed-symbol fallback uses fresh live
        WS or recent completed 1m closes only during transient REST ticker
        outages.
        """
        return await market_data.get_live_market_snapshots(
            self,
            symbols,
            max_age_ms=max_age_ms,
            context=context,
            allow_completed_candle_fallback=allow_completed_candle_fallback,
            allow_managed_candle_fallback=allow_managed_candle_fallback,
            managed_candle_fallback_symbols=managed_candle_fallback_symbols,
            prefer_symbols=prefer_symbols,
        )

    async def _get_live_last_prices(
        self,
        symbols: Iterable[str],
        *,
        max_age_ms: int = 10_000,
        context: str = "live",
        allow_completed_candle_fallback: bool = False,
        allow_managed_candle_fallback: bool = False,
        prefer_symbols: bool = False,
    ) -> dict[str, float]:
        snapshots = await self._get_live_market_snapshots(
            symbols,
            max_age_ms=max_age_ms,
            context=context,
            allow_completed_candle_fallback=allow_completed_candle_fallback,
            allow_managed_candle_fallback=allow_managed_candle_fallback,
            prefer_symbols=prefer_symbols,
        )
        return {symbol: float(snap.last) for symbol, snap in snapshots.items()}

    async def _get_ordinary_market_snapshots(self, symbols, *, refresh=False, record_surface=True):
        split_read = False
        deferred_telemetry_meta: dict = {}

        async def read(group):
            nonlocal split_read
            split_read |= group != symbols
            options = {}
            if refresh:
                options["refresh"] = True
            if not record_surface or group != symbols:
                options["record_surface"] = False
            if group != symbols and market_data._accepts_kwarg(
                self._get_orchestrator_market_snapshots, "prefer_symbols"
            ):
                options["prefer_symbols"] = True
            if market_data._accepts_kwarg(
                self._get_orchestrator_market_snapshots, "defer_quote_telemetry"
            ):
                options["defer_quote_telemetry"] = True
                options["telemetry_meta_out"] = deferred_telemetry_meta
            return await self._get_orchestrator_market_snapshots(group, **options)

        max_age = self._live_market_snapshot_max_age_ms()
        managed = {
            symbol for symbol, sides in self.positions.items()
            if any(position["size"] != 0 for position in sides.values())
        }
        managed.update(symbol for symbol, orders in self.open_orders.items() if orders)
        partial_meta_out: dict = {}
        quotes = await market_data.partition_market_quotes(
            symbols,
            read,
            max_age_ms=max_age,
            priority_symbols=managed,
            partial_value=lambda snap: snap,
            partial_meta_out=partial_meta_out,
            on_retired_task=getattr(
                getattr(self, "market_snapshot_provider", None),
                "_register_retired_connector_task",
                None,
            ),
        )
        now = utc_ms()
        quotes = {
            symbol: row for symbol, row in quotes.items()
            if row.is_valid()
            and row.is_fresh(
                now, market_data.effective_snapshot_max_age_ms(row.source, max_age)
            )
        }
        missing = set(symbols) - quotes.keys()
        if missing and (not quotes or missing.intersection(managed)):
            if record_surface and not split_read:
                # Preserve the recorded rejection and its quote age if the
                # cohort expired after acquisition, before Rust capture.
                self._assert_staged_planner_preconditions(
                    include_market_snapshot=True, symbols=symbols,
                    context="rust order calculation",
                )
            raise MarketSnapshotUnavailable("missing ordinary market quotes")
        partial_symbols = set(partial_meta_out.get("symbols") or ())
        deferred_symbols = set(deferred_telemetry_meta.get("symbols") or ())
        telemetry_symbols = (partial_symbols | deferred_symbols) & set(quotes)
        if telemetry_symbols:
            deferred_err_types = deferred_telemetry_meta.get("error_types") or {}
            partial_err_type = partial_meta_out.get("error_type")
            degraded_by_err: dict[str | None, dict[str, MarketSnapshot]] = {}
            for symbol in telemetry_symbols:
                snap = quotes[symbol]
                if snap.source in market_data.DEGRADED_QUOTE_SOURCES:
                    err_type = deferred_err_types.get(symbol, partial_err_type)
                    degraded_by_err.setdefault(err_type, {})[symbol] = snap
            for err_type, degraded_group in degraded_by_err.items():
                fallback_meta = {
                    symbol: {
                        "age_ms": max(0, now - int(snap.fetched_ms)),
                        "max_age_ms": market_data.effective_snapshot_max_age_ms(
                            snap.source, max_age
                        ),
                    }
                    for symbol, snap in degraded_group.items()
                }
                market_data._record_degraded_quote_fallback_usage(
                    self,
                    degraded_group,
                    fallback_meta,
                    context="orchestrator",
                    error_type=err_type,
                )
            admitted_primary = [
                symbol
                for symbol in telemetry_symbols
                if quotes[symbol].source not in market_data.DEGRADED_QUOTE_SOURCES
                and quotes[symbol].source != "completed_candle_fallback"
            ]
            if admitted_primary:
                market_data._record_primary_quote_recovery(
                    self, admitted_primary, context="orchestrator"
                )
        Passivbot._report_missing_quotes(self, "flat_symbol_quote_unavailable", missing)
        if record_surface and (split_read or missing):
            self._record_market_snapshot_surface(sorted(quotes), quotes)
        return quotes

    async def _get_orchestrator_market_snapshots(
        self,
        symbols: list[str],
        *,
        record_surface: bool = True,
        refresh: bool = False,
        prefer_symbols: bool = False,
        defer_quote_telemetry: bool = False,
        telemetry_meta_out: dict | None = None,
    ) -> dict[str, MarketSnapshot]:
        """Acquire quotes and publish the cohort when it belongs to planning."""
        snapshots = await market_data.get_orchestrator_market_snapshots(
            self,
            symbols,
            refresh=refresh,
            prefer_symbols=prefer_symbols,
            defer_quote_telemetry=defer_quote_telemetry,
            telemetry_meta_out=telemetry_meta_out,
        )
        if record_surface:
            self._record_market_snapshot_surface(symbols, snapshots)
        return snapshots

    def _live_market_snapshot_max_age_ms(self) -> int:
        return market_data.live_market_snapshot_max_age_ms(self)

    def _live_market_snapshot_fetch_max_age_ms(self) -> int:
        """Use a stricter fetch TTL than the hard safety TTL to leave planning headroom."""
        return market_data.live_market_snapshot_fetch_max_age_ms(self)

    def _close_ema_fallback_max_age_ms(self) -> int:
        """Maximum age for required close-EMA carry-forward fallback."""
        default_minutes = get_optional_live_value(
            getattr(self, "config", {}) or {}, "inactive_coin_candle_ttl_minutes", 10
        )
        raw_minutes = get_optional_live_value(
            getattr(self, "config", {}) or {},
            "max_forager_candle_staleness_minutes",
            default_minutes,
        )
        try:
            minutes = float(raw_minutes)
        except (TypeError, ValueError):
            minutes = 10.0
        if not math.isfinite(minutes) or minutes <= 0.0:
            minutes = 10.0
        return max(60_000, int(minutes * 60_000))

    async def _get_forager_cached_ema_metrics(
        self,
        symbol: str,
        spans_by_metric: dict[str, float],
        *,
        max_staleness_ms: Optional[int],
        window_candles: Optional[int] = None,
        timeframe: str = "1m",
    ) -> dict[str, float]:
        """Read bounded cache-derived qv/log-range EMAs for stale forager ranking."""
        fn = getattr(self.cm, "get_latest_cached_ema_metrics", None)
        if not callable(fn):
            return {}
        try:
            out = await fn(
                symbol,
                spans_by_metric,
                max_staleness_ms=max_staleness_ms,
                window_candles=window_candles,
                timeframe=timeframe,
            )
        except Exception as exc:
            logging.debug(
                "[ema] forager cached EMA unavailable %s metrics=%s error_type=%s",
                Passivbot._log_symbol(symbol),
                ",".join(sorted(str(k) for k in spans_by_metric)),
                type(exc).__name__,
            )
            return {}
        if not isinstance(out, dict):
            return {}
        clean: dict[str, float] = {}
        for key, val in out.items():
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fval):
                clean[str(key)] = fval
        return clean

    async def _get_forager_cached_ema_metric_spans(
        self,
        symbol: str,
        spans_by_metric: dict[str, list[float]],
        *,
        max_staleness_ms: Optional[int],
        window_candles: Optional[int] = None,
        timeframe: str = "1m",
    ) -> dict[str, dict[float, float]]:
        """Read multiple bounded cache-derived EMA spans with one candle load."""
        method_on_type = getattr(
            type(self.cm), "get_latest_cached_ema_metric_spans", None
        )
        fn = getattr(self.cm, "get_latest_cached_ema_metric_spans", None)
        if callable(method_on_type) and callable(fn):
            try:
                out = await fn(
                    symbol,
                    spans_by_metric,
                    max_staleness_ms=max_staleness_ms,
                    window_candles=window_candles,
                    timeframe=timeframe,
                )
            except Exception as exc:
                logging.debug(
                    "[ema] batched forager cached EMA unavailable %s metrics=%s error_type=%s",
                    Passivbot._log_symbol(symbol),
                    ",".join(sorted(str(k) for k in spans_by_metric)),
                    type(exc).__name__,
                )
                return {}
            if not isinstance(out, dict):
                return {}
            clean: dict[str, dict[float, float]] = {}
            for metric_key, metric_values in out.items():
                if not isinstance(metric_values, dict):
                    continue
                for span, val in metric_values.items():
                    try:
                        fspan = float(span)
                        fval = float(val)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fspan) and math.isfinite(fval):
                        clean.setdefault(str(metric_key), {})[fspan] = fval
            return clean

        # Preserve compatibility with lightweight/custom candle manager
        # implementations which only provide the legacy scalar-per-metric API.
        clean: dict[str, dict[float, float]] = {}
        for metric_key, spans in spans_by_metric.items():
            for span in spans:
                scalar = await Passivbot._get_forager_cached_ema_metrics(
                    self,
                    symbol,
                    {str(metric_key): float(span)},
                    max_staleness_ms=max_staleness_ms,
                    window_candles=max(1, int(math.ceil(float(span)))),
                    timeframe=timeframe,
                )
                if str(metric_key) in scalar:
                    clean.setdefault(str(metric_key), {})[float(span)] = float(
                        scalar[str(metric_key)]
                    )
        return clean

    def _market_snapshot_signature(
        self, symbols: Iterable[str], snapshots: dict[str, MarketSnapshot]
    ) -> tuple:
        return market_data.market_snapshot_signature(self, symbols, snapshots)

    def _record_market_snapshot_surface(
        self, symbols: Iterable[str], snapshots: dict[str, MarketSnapshot]
    ) -> None:
        return market_data.record_market_snapshot_surface(self, symbols, snapshots)

    def _market_snapshot_signature_invalid(self, symbols: Iterable[str]) -> list[dict]:
        return market_data.market_snapshot_signature_invalid(self, symbols)

    def _to_executable_orders(
        self, ideal_orders: dict, last_prices: Dict[str, float]
    ) -> tuple[Dict[str, list], set[str]]:
        """Convert raw order tuples into api-ready dicts and find WEL-restricted symbols."""
        return reconciler.to_executable_orders(self, ideal_orders, last_prices)

    def _finalize_reduce_only_orders(
        self, orders_by_symbol: Dict[str, list], last_prices: Dict[str, float]
    ) -> Dict[str, list]:
        """Bound reduce-only quantities so they never exceed the current position size (per order and in sum)."""
        return reconciler.finalize_reduce_only_orders(
            self, orders_by_symbol, last_prices
        )

    async def calc_orders_to_cancel_and_create(self):
        """Determine which existing orders to cancel and which new ones to place."""
        return await reconciler.calc_orders_to_cancel_and_create(self)

    async def calc_protective_panic_orders_to_cancel_and_create(
        self,
        *,
        target_psides_by_symbol=None,
        market_snapshots=None,
        execution_types=None,
    ):
        """Determine protective cancels/reduce-only creates for RED panic supervision."""
        ideal_orders = await self.calc_protective_panic_ideal_orders_orchestrator(
            **(
                {"target_psides_by_symbol": target_psides_by_symbol}
                if target_psides_by_symbol is not None
                else {}
            ),
            **(
                {
                    "market_snapshots": market_snapshots,
                    "execution_types": execution_types,
                }
                if market_snapshots is not None
                else {}
            ),
        )
        protective_snapshot = getattr(self, "_current_planning_snapshot", None)
        actual_symbols = sorted(
            set(getattr(self, "_protective_panic_reconcile_symbols", []) or [])
            | set(ideal_orders)
        )
        actual_psides_by_symbol = getattr(
            self, "_protective_panic_reconcile_psides_by_symbol", None
        )
        plan = await reconciler.calc_orders_to_cancel_and_create_from_ideal(
            self,
            ideal_orders,
            actual_symbols=actual_symbols,
            actual_psides_by_symbol=actual_psides_by_symbol,
            apply_mode_filters=False,
            collect_fresh_entry_eligibility=False,
        )
        self._current_planning_snapshot = protective_snapshot
        return plan

    def _snapshot_actual_orders(
        self,
        symbols: Optional[Iterable[str]] = None,
        *,
        psides_by_symbol: Optional[dict[str, Iterable[str]]] = None,
        close_unavailable: Optional[dict[str, set[str]]] = None,
    ) -> dict[str, list[dict]]:
        """Return a normalized snapshot of currently open orders keyed by symbol."""
        return reconciler.snapshot_actual_orders(
            self, symbols, psides_by_symbol=psides_by_symbol, close_unavailable=close_unavailable
        )

    def _canonical_open_order_reduce_only(self, order: dict) -> Optional[bool]:
        """Return authoritative venue-native close-only effect for one open order."""
        return reconciler.extract_order_reduce_only(order)

    def _reconcile_symbol_orders(
        self,
        symbol: str,
        actual_orders: list[dict],
        ideal_orders: list,
        keys: tuple[str, ...],
        *,
        apply_mode_filters: bool = True,
        return_unfiltered_create: bool = False,
        close_unavailable_psides: Iterable[str] = (),
        degraded_loss_gate_blocked_closes: Iterable[dict] = (),
        degraded_unstuck_psides: Iterable[str] = (),
    ) -> tuple[list[dict], list[dict]] | tuple[list[dict], list[dict], list[dict]]:
        """Return cancel/create lists for a single symbol after mode filtering."""
        return reconciler.reconcile_symbol_orders(
            self,
            symbol,
            actual_orders,
            ideal_orders,
            keys,
            apply_mode_filters=apply_mode_filters,
            return_unfiltered_create=return_unfiltered_create,
            close_unavailable_psides=close_unavailable_psides,
            degraded_loss_gate_blocked_closes=degraded_loss_gate_blocked_closes,
            degraded_unstuck_psides=degraded_unstuck_psides,
        )

    def _annotate_order_deltas(
        self, to_cancel: list[dict], to_create: list[dict]
    ) -> tuple[list[dict], list[dict]]:
        """
        Attach best-effort delta info between existing and desired orders to aid logging.

        Matches orders by symbol/side/position_side and closest price distance.
        """
        return reconciler.annotate_order_deltas(self, to_cancel, to_create)

    def _apply_order_match_tolerance(
        self,
        to_cancel: list[dict],
        to_create: list[dict],
        *,
        remaining_close_budgets=None,
    ) -> tuple[list[dict], list[dict], int]:
        """Drop cancel/create pairs that are within tolerance to avoid churn.

        Returns (remaining_cancel, remaining_create, skipped_pairs)
        """
        return reconciler.apply_order_match_tolerance(
            self,
            to_cancel,
            to_create,
            remaining_close_budgets=remaining_close_budgets,
        )

    def _apply_mode_filters(
        self,
        symbol: str,
        to_cancel: list[dict],
        to_create: list[dict],
    ) -> tuple[list[dict], list[dict]]:
        """Apply mode-specific cancel/create filtering rules."""
        return reconciler.apply_mode_filters(self, symbol, to_cancel, to_create)

    async def _sort_orders_by_market_diff(
        self, orders: list[dict], log_label: str
    ) -> list[dict]:
        """Return orders sorted by market diff, fetching prices concurrently."""
        if not orders:
            return []
        market_prices = await self._fetch_market_prices(
            {order["symbol"] for order in orders}
        )
        return self._sort_orders_at_market_prices(orders, log_label, market_prices)

    def _sort_orders_at_market_prices(
        self, orders: list[dict], log_label: str, market_prices: dict[str, float | None]
    ) -> list[dict]:
        missing_symbols = sorted(
            {
                order["symbol"]
                for order in orders
                if market_prices.get(order["symbol"]) is None
            }
        )
        if missing_symbols:
            logging.warning(
                "[order] preserving %s order because market prices are unavailable | missing=%s",
                log_label,
                Passivbot._log_symbols(missing_symbols, limit=8),
            )
            return list(orders)
        entries = []
        for order in orders:
            market_price = market_prices.get(order["symbol"])
            diff = order_market_diff(order["side"], order["price"], market_price)
            entries.append((diff, order))
        entries.sort(key=lambda item: item[0])
        return [order for _, order in entries]

    async def _fetch_market_prices(self, symbols: set[str]) -> dict[str, float | None]:
        """Fetch current market prices for the supplied symbols."""
        results: dict[str, float | None] = {}
        if not symbols:
            return results
        try:
            prices = await self._get_live_last_prices(
                symbols,
                max_age_ms=10_000,
                context="order_sort",
                allow_completed_candle_fallback=True,
            )
        except Exception as exc:
            logging.warning(
                "[order] market price lookup failed for order sorting | "
                "symbols=%s error_type=%s action=preserve_original_order",
                Passivbot._log_symbols(tuple(sorted(symbols)), limit=8),
                bounded_exception_type(exc),
            )
            prices = {}
        for symbol in symbols:
            results[symbol] = prices.get(symbol)
        return results

    async def restart_bot_on_too_many_errors(self):
        """Restart the bot if the hourly execution error budget is exhausted."""
        if not hasattr(self, "error_counts"):
            self.error_counts = []
        now = utc_ms()
        self.error_counts = [
            x for x in self.error_counts if x > now - 1000 * 60 * 60
        ] + [now]
        max_n_errors_per_hour = 10
        action = (
            "restart_at_limit"
            if len(self.error_counts) >= max_n_errors_per_hour
            else "continue"
        )
        logging.info(
            "[health] error_budget count=%d limit=%d window=1h action=%s",
            len(self.error_counts),
            max_n_errors_per_hour,
            action,
        )
        if len(self.error_counts) >= max_n_errors_per_hour:
            await self.restart_bot()
            raise Exception("too many errors... restarting bot.")

    def format_custom_id_single(self, order_type_id: int) -> str:
        """Build a custom id embedding the order type marker and a UUID suffix."""
        token = type_token(order_type_id, with_marker=True)  # "0xABCD"
        return (token + uuid4().hex)[: self.custom_id_max_length]

    # Legacy EMA maintenance (init_EMAs_single/update_EMAs) removed in favor of CandlestickManager

    def get_symbols_with_pos(self, pside=None):
        """Return the set of symbols with open positions for the given side."""
        if pside is None:
            return self.get_symbols_with_pos("long") | self.get_symbols_with_pos(
                "short"
            )
        return set(
            [s for s in self.positions if self.positions[s][pside]["size"] != 0.0]
        )

    def get_symbols_approved_or_has_pos(self, pside=None) -> set:
        """Return symbols that are approved for trading or currently have a position."""
        if pside is None:
            return self.get_symbols_approved_or_has_pos(
                "long"
            ) | self.get_symbols_approved_or_has_pos("short")
        return (
            self.approved_coins_minus_ignored_coins[pside]
            | self.get_symbols_with_pos(pside)
            | {
                s
                for s in self.coin_overrides
                if self.is_pside_enabled(pside) and self.get_forced_PB_mode(pside, s) == "normal"
            }
        )

    # Legacy get_ohlcvs_1m_file_mods removed

    async def restart_bot(self):
        """Request replacement by the outer lifecycle loop."""
        logging.info("Initiating bot restart...")
        # Note: Do NOT set stop_signal_received=True here - that would cause
        # the main loop to exit instead of restart. The flag is only for
        # user-initiated stops (SIGINT/SIGTERM).
        # The outer lifecycle finally block owns maintainer cancellation and
        # awaits owner-managed teardown exactly once before closing clients.
        # Cancelling here as well can inject a second CancelledError while the
        # WebSocket owner is already retiring its child watchers.
        raise RestartBotException("Bot will restart.")

    def _forager_refresh_budget(
        self,
        max_calls_per_minute: int,
        *,
        max_cycle_budget: Optional[int] = None,
        initial_tokens: Optional[float] = None,
        consume: bool = True,
    ) -> int:
        """Token bucket budget for forager candle refreshes."""
        if initial_tokens is None:
            initial_tokens = max_calls_per_minute
        return self._token_bucket_budget(
            "_forager_refresh_state",
            max_calls_per_minute,
            max_cycle_budget=max_cycle_budget,
            initial_tokens=initial_tokens,
            consume=consume,
        )

    def _token_bucket_budget(
        self,
        state_attr: str,
        max_calls_per_minute: int,
        *,
        max_cycle_budget: Optional[int] = None,
        initial_tokens: Optional[float] = None,
        consume: bool = True,
    ) -> int:
        """Return available token budget, optionally consuming the returned amount."""
        try:
            max_calls = int(max_calls_per_minute)
        except Exception:
            max_calls = 0
        if max_calls <= 0:
            return 0
        now = utc_ms()
        state = getattr(self, state_attr, None)
        if not isinstance(state, dict):
            if initial_tokens is None:
                initial_tokens = float(max_calls)
            state = {
                "tokens": min(float(max_calls), max(0.0, float(initial_tokens))),
                "last_ms": now,
            }
        last_ms = int(state.get("last_ms", now) or now)
        tokens = float(state.get("tokens", max_calls))
        elapsed = max(0.0, (now - last_ms) / 60_000.0)
        tokens = min(float(max_calls), tokens + float(max_calls) * elapsed)
        budget = int(tokens)
        if max_cycle_budget is not None:
            budget = min(budget, max(0, int(max_cycle_budget)))
        state["tokens"] = float(tokens - budget if consume else tokens)
        state["last_ms"] = int(now)
        setattr(self, state_attr, state)
        return max(0, budget)

    def _split_forager_budget_by_side(
        self, total_budget: int, sides: Iterable[str]
    ) -> Dict[str, int]:
        """Split a cycle budget fairly across sides with round-robin remainder."""
        side_list = [s for s in sides if s in ("long", "short")]
        out = {s: 0 for s in side_list}
        try:
            total = int(total_budget)
        except Exception:
            total = 0
        if total <= 0 or not side_list:
            return out
        n = len(side_list)
        base = total // n
        rem = total % n
        for s in side_list:
            out[s] = base
        start = int(getattr(self, "_forager_budget_rr", 0) or 0) % n
        for i in range(rem):
            out[side_list[(start + i) % n]] += 1
        self._forager_budget_rr = (start + 1) % n
        return out

    def _forager_target_staleness_ms(
        self, n_symbols: int, max_calls_per_minute: int
    ) -> int:
        """Compute max acceptable staleness for forager candidates.

        The refresh-budget cadence may lengthen this window, but must not shorten the
        default active-tail grace period.  An explicit forager staleness cap remains an
        operator override and may intentionally select a shorter window.
        """
        try:
            n_syms = int(n_symbols)
        except Exception:
            n_syms = 0
        try:
            max_calls = int(max_calls_per_minute)
        except Exception:
            max_calls = 0
        configured_floor = get_optional_live_value(
            self.config, "max_active_candle_tail_gap_minutes", 10.0
        )
        try:
            floor_minutes = float(configured_floor)
        except Exception:
            floor_minutes = 10.0
        if not math.isfinite(floor_minutes) or floor_minutes <= 0.0:
            floor_minutes = 10.0
        floor_ms = max(60_000, int(floor_minutes * 60_000))
        if n_syms <= 0 or max_calls <= 0:
            target_ms = max(
                floor_ms,
                int(getattr(self, "inactive_coin_candle_ttl_ms", floor_ms)),
            )
        else:
            minutes = max(1.0, float(n_syms) / float(max_calls))
            target_ms = max(floor_ms, int(minutes * 60_000))
        configured_cap = get_optional_live_value(
            self.config, "max_forager_candle_staleness_minutes", None
        )
        try:
            cap_minutes = float(configured_cap) if configured_cap is not None else 0.0
        except Exception:
            cap_minutes = 0.0
        if cap_minutes > 0.0:
            target_ms = min(target_ms, int(cap_minutes * 60_000))
        return max(60_000, int(target_ms))

    def _maybe_log_candle_refresh(
        self,
        context: str,
        symbols: Iterable[str],
        *,
        target_age_ms: Optional[int] = None,
        refreshed: Optional[int] = None,
        throttle_ms: int = 60_000,
    ) -> None:
        """Log a throttled summary of candle staleness for the given symbols."""
        try:
            now = utc_ms()
            boot_delay_ms = int(
                getattr(self, "candle_refresh_log_boot_delay_ms", 300_000) or 0
            )
            boot_elapsed = int(now - getattr(self, "start_time_ms", now))
            if boot_elapsed < boot_delay_ms:
                return
            last = int(getattr(self, "_candle_refresh_log_last_ms", 0) or 0)
            if (now - last) < int(throttle_ms):
                return
            sym_list = list(symbols)
            if not sym_list:
                return
            ages = []
            for sym in sym_list:
                try:
                    last_final = self.cm.get_last_final_ts(sym)
                except Exception:
                    last_final = 0
                if last_final:
                    ages.append(max(0, now - int(last_final)))
            if not ages:
                return
            ages.sort()
            median_ms = ages[len(ages) // 2]
            max_ms = ages[-1]
            target_s = f"{int(target_age_ms/1000)}s" if target_age_ms else "n/a"
            refreshed_str = f", refreshed={refreshed}" if refreshed is not None else ""
            logging.debug(
                "[candle] %s symbols=%d%s max_stale=%ds median_stale=%ds target=%s",
                context,
                len(sym_list),
                refreshed_str,
                int(max_ms / 1000),
                int(median_ms / 1000),
                target_s,
            )
            self._candle_refresh_log_last_ms = int(now)
        except Exception:
            return

    def _log_forager_refresh_wall_time_cap(
        self,
        *,
        symbol: str,
        max_refresh_ms: int,
        stale_age_ms: int,
        target_age_ms: int,
        refreshed_count: int,
        total_count: int,
    ) -> None:
        """Aggregate broad forager refresh cap hits instead of warning per symbol."""
        try:
            now_ms = utc_ms()
            state = getattr(self, "_forager_refresh_cap_summary", None)
            if not isinstance(state, dict):
                state = {
                    "window_start_ms": now_ms,
                    "last_info_ms": 0,
                    "last_warning_ms": 0,
                    "count": 0,
                    "symbols": {},
                    "max_stale_age_ms": 0,
                }
            symbol_counts = state.get("symbols")
            if not isinstance(symbol_counts, dict):
                symbol_counts = {}
            coin = Passivbot._log_symbol(symbol)
            symbol_counts[coin] = int(symbol_counts.get(coin, 0) or 0) + 1
            state["symbols"] = symbol_counts
            state["count"] = int(state.get("count", 0) or 0) + 1
            state["max_stale_age_ms"] = max(
                int(state.get("max_stale_age_ms", 0) or 0), int(stale_age_ms)
            )
            self._forager_refresh_cap_summary = state

            last_info_ms = int(state.get("last_info_ms", 0) or 0)
            last_warning_ms = int(state.get("last_warning_ms", 0) or 0)
            severe = stale_age_ms >= max(30 * 60_000, int(target_age_ms) * 3)
            if severe and now_ms - last_warning_ms >= 30 * 60_000:
                state["last_warning_ms"] = now_ms
                level = logging.WARNING
            elif now_ms - last_info_ms >= 15 * 60_000:
                state["last_info_ms"] = now_ms
                level = logging.INFO
            else:
                logging.debug(
                    "[candle] forager refresh wall-time cap hit | symbol=%s stale=%ds target=%ds cap=%ds refreshed=%d/%d action=retry_later",
                    coin,
                    int(stale_age_ms / 1000),
                    int(target_age_ms / 1000),
                    int(max_refresh_ms / 1000),
                    int(refreshed_count),
                    int(total_count),
                )
                return
            top = sorted(
                symbol_counts.items(), key=lambda item: (-int(item[1]), item[0])
            )[:6]
            top_s = ",".join(f"{sym}:{count}" for sym, count in top) or "-"
            window_start_ms = int(state.get("window_start_ms", now_ms) or now_ms)
            logging.log(
                level,
                "[candle] forager refresh paused by wall-time cap | count=%d window=%ds top=%s max_stale=%ds target=%ds cap=%ds refreshed=%d/%d action=retry_later",
                int(state.get("count", 0) or 0),
                max(1, int((now_ms - window_start_ms) / 1000)),
                top_s,
                int(int(state.get("max_stale_age_ms", 0) or 0) / 1000),
                int(target_age_ms / 1000),
                int(max_refresh_ms / 1000),
                int(refreshed_count),
                int(total_count),
            )
        except Exception as exc:
            logging.debug(
                "[candle] forager refresh cap log failed | error_type=%s",
                bounded_exception_type(exc),
            )

    async def _refresh_forager_candidate_candles(self) -> None:
        """Best-effort refresh for required forager candidate candle surfaces."""
        if not self.is_forager_mode():
            return
        max_calls = get_optional_live_value(
            self.config, "max_ohlcv_fetches_per_minute", 0
        )
        try:
            max_calls = int(max_calls) if max_calls is not None else 0
        except Exception:
            max_calls = 0
        if max_calls <= 0:
            return

        candidates_by_side: Dict[str, set] = {}
        slots_open_any = False
        for pside in ("long", "short"):
            if not self.is_forager_mode(pside):
                continue
            syms = set(self.approved_coins_minus_ignored_coins.get(pside, set()))
            if not syms:
                continue
            candidates_by_side[pside] = syms
            try:
                max_n = int(self.get_max_n_positions(pside))
            except Exception:
                max_n = 0
            try:
                current_n = int(self.get_current_n_positions(pside))
            except Exception:
                current_n = len(self.get_symbols_with_pos(pside))
            if max_n > current_n:
                slots_open_any = True

        if not candidates_by_side:
            return

        all_candidates = set().union(*candidates_by_side.values())
        if not all_candidates:
            return

        # Skip only the urgent per-cycle candle universe. The staged orchestrator
        # managed universe may include flat graceful-stop symbols; those still
        # need budgeted candidate refreshes for future forager readiness.
        urgent = set(Passivbot._urgent_active_candle_symbols(self))
        refreshable_by_side = {
            pside: set(symbols) - urgent
            for pside, symbols in candidates_by_side.items()
            if set(symbols) - urgent
        }
        candidates = sorted(set().union(*refreshable_by_side.values()))
        cycle_cap = (
            max(1, int(math.ceil(float(max_calls) / 4.0))) if max_calls > 0 else 0
        )
        # Respect the configured rate limit with or without open slots; do not
        # spend a full accumulated minute budget in one cleanup phase.
        budget = self._forager_refresh_budget(
            max_calls,
            max_cycle_budget=cycle_cap,
            initial_tokens=cycle_cap,
            consume=False,
        )
        if budget <= 0:
            return

        try:
            activation_span_fraction = float(
                get_optional_config_value(self.config, 'bot.portfolio.warmup.activation_span_fraction', 0.0) or 0.0
            )
        except Exception:
            activation_span_fraction = 0.0
        max_warmup_minutes = live_warmup_cap_minutes(self.config)
        per_symbol_win, per_symbol_h1_hours, _ = compute_live_warmup_windows(
            refreshable_by_side,
            lambda pside, key, sym: self.bp(pside, key, sym),
            unstuck_eligible_lookup=lambda pside, sym: Passivbot._unstuck_ema_required(
                self,
                pside,
                sym,
                (getattr(self, "PB_modes", {}).get(pside, {}) or {}).get(sym),
            ),
            forager_enabled={pside: True for pside in refreshable_by_side},
            strategy_lookup=Passivbot._live_strategy_warmup_lookup(self),
            forager_lookup=lambda pside, key, sym: Passivbot._live_forager_warmup_value(
                self, pside, key, sym
            ),
            activation_span_fraction=activation_span_fraction,
            max_warmup_minutes=max_warmup_minutes,
        )
        try:
            default_win = int(getattr(self.cm, "default_window_candles", 120) or 120)
        except Exception:
            default_win = 120
        # A positive cap limits acquisition; it must not become a minimum.
        minimum_1m_window = 1 if max_warmup_minutes > 0 else default_win
        for sym in per_symbol_win:
            per_symbol_win[sym] = max(minimum_1m_window, int(per_symbol_win[sym]))
        now = utc_ms()
        history_now = Passivbot._completed_candle_health_now_ms(self)
        max_refresh_s_raw = get_optional_live_value(
            self.config, "max_forager_candle_refresh_seconds", 45
        )
        try:
            max_refresh_s = float(max_refresh_s_raw)
        except Exception:
            max_refresh_s = 45.0
        max_refresh_ms = int(max(0.0, max_refresh_s) * 1000.0)
        refresh_started_ms = utc_ms()

        surface_attempts = getattr(self, "_forager_surface_attempt_ms", None)
        if not isinstance(surface_attempts, dict):
            surface_attempts = {}
        surface_successes = getattr(self, "_forager_surface_success_ms", None)
        if not isinstance(surface_successes, dict):
            surface_successes = {}
        surface_checks = getattr(self, "_forager_surface_check_ms", None)
        if not isinstance(surface_checks, dict):
            surface_checks = {}
        surface_failure_retry_after = getattr(
            self, "_forager_surface_failure_retry_after_ms", None
        )
        if not isinstance(surface_failure_retry_after, dict):
            surface_failure_retry_after = {}

        required_h1_symbols: set[str] = set()
        for pside, symbols in refreshable_by_side.items():
            for sym in symbols:
                if int(per_symbol_h1_hours.get(sym, 0) or 0) <= 0:
                    continue
                if Passivbot._live_required_h1_log_range_span(self, pside, sym) > 0.0:
                    required_h1_symbols.add(sym)

        surface_specs: List[Tuple[str, str, int]] = []
        for sym in candidates:
            surface_specs.append(
                ("1m", sym, max(1, int(per_symbol_win.get(sym, default_win))))
            )
            h1_hours = int(per_symbol_h1_hours.get(sym, 0) or 0)
            if h1_hours > 0 and sym in required_h1_symbols:
                surface_specs.append(("1h", sym, h1_hours))
        # Planning derives its age limit from the fresh candle surfaces.
        # Historical repair shares the fetch budget without delaying tail refreshes.
        target_age_ms = self._forager_target_staleness_ms(len(surface_specs), max_calls)

        # Historical repair uses 1m rows; coarse supplementation warms native
        # 15m/1h shards for cache-only planning when 1m history is incomplete or
        # venue-bounded. Both have independent scheduling keys and share the
        # fetch budget without changing the tail-age allowance.
        history_job = "1m_history"
        rms_coarse_job = "rms_coarse"
        rms_spans: dict[str, float] = {}
        required_by_side = {
            side: {
                (symbol, timeframe)
                for timeframe, symbol, _ in surface_specs
                if symbol in refreshable_by_side.get(side, ())
            }
            for side in candidates_by_side
        }
        for side, symbols in candidates_by_side.items():
            weight = get_optional_config_value(
                self.config, f"bot.{side}.forager.score_weights.rms_directionality"
            )
            if not weight:
                continue
            span = float(self.bot_value(side, "rms_directionality_ema_span_minutes"))
            for symbol in symbols:
                rms_spans[symbol] = max(rms_spans.get(symbol, span), span)
                required_by_side[side].add((symbol, history_job))
        if rms_spans:
            from live.rms_directionality import adverse_enabled

            adverse_side_spans = {
                side: float(self.bot_value(side, "rms_directionality_ema_span_minutes"))
                for side in ("long", "short")
                if self.is_pside_enabled(side)
            }
            for symbol, span in rms_spans.items():
                # Planning reads these symbols cache-only. The same history
                # job therefore covers a longer cooldown span on either side.
                rms_spans[symbol] = max(
                    [span]
                    + [
                        current_span
                        for side, current_span in adverse_side_spans.items()
                        if current_span > span and adverse_enabled(self, side, symbol)
                    ]
                )
        surface_specs.extend(
            (history_job, symbol, self.cm.rms_history_candle_count(span))
            for symbol, span in rms_spans.items()
        )
        optional_coarse_specs: List[Tuple[str, str, int]] = [
            (rms_coarse_job, symbol, self.cm.rms_history_candle_count(span))
            for symbol, span in rms_spans.items()
        ]
        attempted_surfaces: set[tuple[str, str]] = set()
        Passivbot._record_forager_startup_refresh(self, required_by_side, attempted_surfaces)
        if not surface_specs:
            return
        required_surface_count = len(surface_specs)
        eligible_surface_keys = {
            (sym, timeframe) for timeframe, sym, _ in surface_specs
        } | {(sym, timeframe) for timeframe, sym, _ in optional_coarse_specs}
        surface_attempts = {
            key: int(value)
            for key, value in surface_attempts.items()
            if key in eligible_surface_keys
        }
        surface_successes = {
            key: int(value)
            for key, value in surface_successes.items()
            if isinstance(key, tuple)
            and len(key) == 3
            and (key[0], key[1]) in eligible_surface_keys
        }
        surface_checks = {
            key: int(value)
            for key, value in surface_checks.items()
            if key in eligible_surface_keys
        }
        surface_failure_retry_after = {
            key: int(value)
            for key, value in surface_failure_retry_after.items()
            if key in eligible_surface_keys and int(value) > now
        }
        surface_specs.sort(
            key=lambda item: (
                int(surface_checks.get((item[1], item[0]), 0) or 0),
                str(item[1]),
                0 if item[0] == "1m" else 1 if item[0] == "1h" else 2,
            )
        )
        health_scan_budget = min(len(surface_specs), max(8, int(budget) * 4))
        stale: List[
            Tuple[Tuple[int, int, int, int, str], str, str, int, Dict[str, Any]]
        ] = []
        for scan_idx, (job_kind, sym, required_candles) in enumerate(
            surface_specs[:health_scan_budget]
        ):
            if (
                max_refresh_ms > 0
                and scan_idx > 0
                and utc_ms() - refresh_started_ms >= max_refresh_ms
            ):
                break
            surface_key = (sym, job_kind)
            retry_after_ms = int(surface_failure_retry_after.get(surface_key, 0) or 0)
            if retry_after_ms > now:
                surface_checks[surface_key] = int(utc_ms())
                attempted_surfaces.add(surface_key)
                continue
            if job_kind == history_job:
                page = self.cm.plan_rms_history_repair(
                    sym, rms_spans[sym], now_ms=history_now,
                )
                surface_checks[surface_key] = int(utc_ms())
                if page is None:
                    attempted_surfaces.add(surface_key)
                else:
                    priority = (
                        int(surface_attempts.get(surface_key, 0)), 1, 2, 0, f"{sym}:{job_kind}"
                    )
                    stale.append((priority, sym, job_kind, required_candles, {"repair_page": page}))
                continue
            timeframe = job_kind
            surface_health = Passivbot._candidate_candle_surface_health(
                self,
                sym,
                timeframe,
                required_candles,
                now_ms=now,
            )
            checked_ms = int(utc_ms())
            age_ms = int(surface_health.get("age_ms", 0) or 0)
            no_basis = bool(surface_health.get("no_basis"))
            tail_only = bool(surface_health.get("tail_only")) and not no_basis
            ws_rest_audit_due = Passivbot._forager_ws_rest_audit_due(
                self,
                timeframe,
                surface_health,
                now_ms=now,
            )
            refresh_needed = bool(
                surface_health.get(
                    "refresh_needed",
                    not bool(surface_health.get("coverage_ok")),
                )
            )
            if not refresh_needed and not ws_rest_audit_due:
                surface_checks[surface_key] = checked_ms
                attempted_surfaces.add(surface_key)
                continue
            if (
                age_ms <= target_age_ms
                and (bool(surface_health.get("coverage_ok")) or tail_only)
                and not ws_rest_audit_due
            ):
                surface_checks[surface_key] = checked_ms
                attempted_surfaces.add(surface_key)
                continue
            last_attempt_ms = int(surface_attempts.get(surface_key, 0) or 0)
            surface_success_key = (sym, timeframe, int(required_candles))
            last_success_ms = int(surface_successes.get(surface_success_key, 0) or 0)
            if (
                timeframe == "1h"
                and bool(surface_health.get("leading_gap_only"))
                and last_success_ms > 0
                and now - last_success_ms < 24 * 60 * 60_000
            ):
                # A fresh native-1h tail with only a missing requested prefix is
                # consistent with exchange history beginning after our warmup
                # window. Keep the candidate unavailable, but do not spend REST
                # budget retrying that unchanged prefix every refresh cycle.
                surface_checks[surface_key] = checked_ms
                attempted_surfaces.add(surface_key)
                continue
            priority = (
                last_attempt_ms,
                0 if no_basis else 1,
                0 if timeframe == "1m" else 1,
                -age_ms,
                f"{sym}:{timeframe}",
            )
            stale.append((priority, sym, timeframe, required_candles, surface_health))
        Passivbot._record_forager_startup_refresh(self, required_by_side, attempted_surfaces)
        stale.sort(key=lambda item: item[0])
        max_cycle_tokens = min(int(budget), int(cycle_cap))
        ready_sides = getattr(self, "_forager_startup_ready_sides", set())
        startup_ready = all(
            side in ready_sides for side, req in required_by_side.items() if req
        )
        self._forager_surface_attempt_ms = surface_attempts
        self._forager_surface_success_ms = surface_successes
        self._forager_surface_check_ms = surface_checks
        self._forager_surface_failure_retry_after_ms = surface_failure_retry_after
        if not stale and not (optional_coarse_specs and startup_ready and max_cycle_tokens > 0):
            return

        if max_refresh_ms > 0 and utc_ms() - refresh_started_ms >= max_refresh_ms:
            return
        # The earlier non-consuming peek bounds this cycle. Consume one token
        # immediately before each actual REST attempt below. Reserving the
        # whole selected batch here lets one slow surface exhaust the wall-time
        # cap while charging unattempted surfaces against the account budget.
        required_to_refresh = stale[: min(max_cycle_tokens, len(stale))]
        stale_by_surface = {
            (sym, timeframe): int(surface_health.get("age_ms", 0) or 0)
            for _priority, sym, timeframe, _required, surface_health in stale
        }

        if required_to_refresh:
            # Throttled visibility into forager refresh behavior (debug only).
            try:
                now = utc_ms()
                boot_delay_ms = int(
                    getattr(self, "candle_refresh_log_boot_delay_ms", 300_000) or 0
                )
                boot_elapsed = int(now - getattr(self, "start_time_ms", now))
                if boot_elapsed >= boot_delay_ms:
                    last_log = int(getattr(self, "_forager_refresh_log_last_ms", 0) or 0)
                    if (now - last_log) >= 90_000:
                        oldest_ms = max(stale_by_surface.values(), default=0)
                        logging.debug(
                            "[candle] forager refresh slots_open=%s surfaces=%d stale=%d budget=%d oldest=%ds target=%ds",
                            "yes" if slots_open_any else "no",
                            required_surface_count,
                            len(stale),
                            len(required_to_refresh),
                            int(oldest_ms / 1000),
                            int(target_age_ms / 1000),
                        )
                        self._forager_refresh_log_last_ms = int(now)
            except Exception:
                pass

        end_ts_by_timeframe = {
            "1m": (now // ONE_MIN_MS) * ONE_MIN_MS - ONE_MIN_MS,
            "1h": (now // (60 * ONE_MIN_MS)) * (60 * ONE_MIN_MS) - 60 * ONE_MIN_MS,
        }

        fetch_delay_s = self._get_fetch_delay_seconds()
        last_progress_ms = refresh_started_ms
        refreshed_count = 0
        attempted_tokens = 0
        total_selected = len(required_to_refresh)
        paused_by_cap = False
        if required_to_refresh:
            try:
                last_start_log = int(
                    getattr(self, "_forager_refresh_start_log_last_ms", 0) or 0
                )
                if refresh_started_ms - last_start_log >= 60_000:
                    oldest_ms = max(stale_by_surface.values(), default=0)
                    logging.debug(
                        "[candle] forager refresh starting slots_open=%s surfaces=%d stale=%d refreshing=%d oldest=%ds target=%ds",
                        "yes" if slots_open_any else "no",
                        required_surface_count,
                        len(stale),
                        len(required_to_refresh),
                        int(oldest_ms / 1000),
                        int(target_age_ms / 1000),
                    )
                    self._forager_refresh_start_log_last_ms = int(refresh_started_ms)
            except Exception:
                pass

        async def _run_refresh_batch(batch) -> bool:
            nonlocal last_progress_ms, refreshed_count, attempted_tokens, paused_by_cap
            for idx, (_priority, sym, job_kind, required_candles, pre_health) in enumerate(
                batch, start=1
            ):
                surface_time_slice_expired = False
                repair_history = job_kind == history_job
                supplement_coarse = job_kind == rms_coarse_job
                timeframe = (
                    pre_health["coarse_supplement"][0]
                    if supplement_coarse
                    else ("1m" if repair_history else job_kind)
                )
                surface_key = (sym, job_kind)
                if Passivbot._shutdown_requested(self):
                    logging.debug("[shutdown] aborting forager candle refresh")
                    return True
                elapsed_ms = int(max(0, utc_ms() - refresh_started_ms))
                if max_refresh_ms > 0 and elapsed_ms >= max_refresh_ms:
                    paused_by_cap = True
                    Passivbot._log_forager_refresh_wall_time_cap(
                        self,
                        symbol=sym,
                        max_refresh_ms=int(max_refresh_ms),
                        stale_age_ms=int(stale_by_surface.get(surface_key, 0)),
                        target_age_ms=int(target_age_ms),
                        refreshed_count=int(refreshed_count),
                        total_count=total_selected,
                    )
                    break
                attempt_budget = self._forager_refresh_budget(
                    max_calls,
                    max_cycle_budget=1,
                    initial_tokens=cycle_cap,
                    consume=True,
                )
                if attempt_budget <= 0:
                    break
                attempted_tokens += 1
                try:
                    if supplement_coarse:
                        timeframe, start_ts, end_ts = pre_health["coarse_supplement"]
                    elif repair_history:
                        start_ts, end_ts = pre_health["repair_page"]
                    else:
                        period_ms = ONE_MIN_MS if timeframe != "1h" else 60 * ONE_MIN_MS
                        end_ts = int(end_ts_by_timeframe[timeframe])
                        start_ts = end_ts - period_ms * max(1, int(required_candles))
                    surface_checks[surface_key] = int(utc_ms())
                    self._forager_surface_check_ms = surface_checks
                    surface_attempts[surface_key] = int(utc_ms())
                    self._forager_surface_attempt_ms = surface_attempts
                    attempted_surfaces.add(surface_key)
                    Passivbot._record_forager_startup_refresh(self, required_by_side, attempted_surfaces)
                    if supplement_coarse:
                        candle_task = self.cm.supplement_rms_coarse_history(
                            sym, timeframe, start_ts, end_ts
                        )
                    elif repair_history:
                        candle_task = self.cm.repair_completed_minute_page(sym, start_ts, end_ts)
                    elif Passivbot._forager_ws_rest_audit_due(
                        self,
                        timeframe,
                        pre_health,
                        now_ms=now,
                    ):
                        # A canonical WS tail is already fresh, so the ordinary
                        # get_candles/refresh path would skip network I/O. Force a
                        # bounded overlap specifically for the REST integrity audit.
                        candle_task = self.cm.refresh(
                            sym,
                            through_ts=end_ts,
                            force_overlap=True,
                        )
                    else:
                        candle_task = self.cm.get_candles(
                            sym,
                            start_ts=start_ts,
                            end_ts=end_ts,
                            # Background candidate refresh is best-effort. A 1ms TTL
                            # still forces an ordinary stale read while allowing a
                            # successful partial sparse response to reach gap repair
                            # instead of aborting at a terminal empty page.
                            max_age_ms=1,
                            timeframe=timeframe,
                            strict=False,
                            max_lookback_candles=int(required_candles),
                        )
                    if max_refresh_ms > 0:
                        # Share the remaining cycle time across the remaining
                        # selected surfaces in this phase. A sparse market may
                        # paginate or repair gaps for much longer than a normal
                        # refresh; allowing it to consume the whole remainder
                        # starves every later candidate. Fast surfaces return
                        # early, so their unused share naturally remains available
                        # to later work.
                        elapsed_before_fetch_ms = int(max(0, utc_ms() - refresh_started_ms))
                        remaining_surface_count = max(1, len(batch) - idx + 1)
                        remaining_s = max(
                            0.001,
                            float(max_refresh_ms - elapsed_before_fetch_ms)
                            / float(remaining_surface_count)
                            / 1000.0,
                        )
                        candle_fetch_task = asyncio.create_task(candle_task)
                        try:
                            completed_tasks, _pending_tasks = await asyncio.wait(
                                {candle_fetch_task}, timeout=remaining_s
                            )
                        except asyncio.CancelledError:
                            candle_fetch_task.cancel()
                            await asyncio.gather(candle_fetch_task, return_exceptions=True)
                            raise
                        if not completed_tasks:
                            surface_time_slice_expired = True
                            candle_fetch_task.cancel()
                            await asyncio.gather(candle_fetch_task, return_exceptions=True)
                            raise TimeoutError("forager surface time slice expired")
                        refreshed = candle_fetch_task.result()
                    else:
                        refreshed = await candle_task
                    if supplement_coarse:
                        if not refreshed:
                            surface_failure_retry_after[surface_key] = (
                                int(utc_ms()) + _FORAGER_TERMINAL_EMPTY_RETRY_MS
                            )
                        else:
                            surface_failure_retry_after.pop(surface_key, None)
                        self._forager_surface_failure_retry_after_ms = surface_failure_retry_after
                        logging.debug(
                            "[candle] RMS coarse supplement | symbol=%s tf=%s start=%d end=%d rows=%d required=%d",
                            Passivbot._log_symbol(sym), timeframe, start_ts, end_ts, refreshed, required_candles,
                        )
                    elif repair_history:
                        if not refreshed:
                            surface_failure_retry_after[surface_key] = (
                                int(utc_ms()) + _FORAGER_TERMINAL_EMPTY_RETRY_MS
                            )
                        else:
                            surface_failure_retry_after.pop(surface_key, None)
                        self._forager_surface_failure_retry_after_ms = surface_failure_retry_after
                        logging.debug(
                            "[candle] RMS history repair | symbol=%s start=%d end=%d rows=%d required=%d",
                            Passivbot._log_symbol(sym), start_ts, end_ts, refreshed, required_candles,
                        )
                    else:
                        post_health = Passivbot._candidate_candle_surface_health(
                            self,
                            sym,
                            timeframe,
                            required_candles,
                            now_ms=utc_ms(),
                        )
                        pre_last = pre_health.get("last_cached_ts")
                        post_last = post_health.get("last_cached_ts")
                        no_progress = post_last is None or (
                            pre_last is not None and int(post_last) <= int(pre_last)
                        )
                        empty_or_unchanged_tail = bool(
                            not post_health.get("coverage_ok")
                            and no_progress
                            and (post_health.get("no_basis") or post_health.get("tail_only"))
                        )
                        if empty_or_unchanged_tail:
                            surface_failure_retry_after[surface_key] = int(
                                utc_ms() + _FORAGER_TERMINAL_EMPTY_RETRY_MS
                            )
                            logging.debug(
                                "[candle] forager refresh made no tail progress | "
                                "symbol=%s timeframe=%s action=defer_surface_retry",
                                Passivbot._log_symbol(sym),
                                timeframe,
                            )
                        else:
                            surface_failure_retry_after.pop(surface_key, None)
                        self._forager_surface_failure_retry_after_ms = (
                            surface_failure_retry_after
                        )
                        if timeframe == "1h":
                            try:
                                refreshed_rows = int(refreshed.size)
                            except (AttributeError, TypeError, ValueError):
                                try:
                                    refreshed_rows = len(refreshed)
                                except (TypeError, ValueError):
                                    refreshed_rows = 0
                            success_key = (sym, timeframe, int(required_candles))
                            if refreshed_rows > 0 and bool(post_health.get("leading_gap_only")):
                                surface_successes[success_key] = int(utc_ms())
                            else:
                                surface_successes.pop(success_key, None)
                        self._forager_surface_success_ms = surface_successes
                    refreshed_count += 1
                    if fetch_delay_s > 0:
                        sleep_s = fetch_delay_s
                        if max_refresh_ms > 0:
                            elapsed_after_fetch_ms = int(
                                max(0, utc_ms() - refresh_started_ms)
                            )
                            remaining_s = max(
                                0.0,
                                float(max_refresh_ms - elapsed_after_fetch_ms) / 1000.0,
                            )
                            if remaining_s <= 0.0:
                                paused_by_cap = True
                                break
                            sleep_s = min(float(fetch_delay_s), remaining_s)
                        await Passivbot._sleep_unless_shutdown(
                            self, sleep_s, stage="forager_candidate_candle_refresh"
                        )
                    now_ms = utc_ms()
                    if len(batch) > 1 and now_ms - last_progress_ms >= 30_000:
                        elapsed_s = int(max(0, now_ms - refresh_started_ms) / 1000)
                        logging.debug(
                            "[candle] forager refresh progress %d/%d last=%s elapsed=%ds",
                            idx,
                            len(batch),
                            f"{Passivbot._log_symbol(sym)}:{timeframe}",
                            elapsed_s,
                        )
                        last_progress_ms = now_ms
                except TimeoutError as exc:
                    surface_failure_retry_after[surface_key] = int(
                        utc_ms() + _FORAGER_TRANSIENT_FAILURE_RETRY_MS
                    )
                    self._forager_surface_failure_retry_after_ms = (
                        surface_failure_retry_after
                    )
                    paused_by_cap = bool(
                        max_refresh_ms > 0
                        and utc_ms() - refresh_started_ms >= max_refresh_ms
                    )
                    if paused_by_cap:
                        Passivbot._log_forager_refresh_wall_time_cap(
                            self,
                            symbol=sym,
                            max_refresh_ms=int(max_refresh_ms),
                            stale_age_ms=int(stale_by_surface.get(surface_key, 0)),
                            target_age_ms=int(target_age_ms),
                            refreshed_count=int(refreshed_count),
                            total_count=total_selected,
                        )
                        break
                    if surface_time_slice_expired:
                        logging.debug(
                            "[candle] forager surface yielded after its fair time share | "
                            "symbol=%s timeframe=%s action=defer_surface_retry",
                            Passivbot._log_symbol(sym),
                            timeframe,
                        )
                    else:
                        logging.warning(
                            "Timed out refreshing candles for %s; forager refresh will retry "
                            "| error_type=%s",
                            Passivbot._log_symbol(sym),
                            bounded_exception_type(exc),
                        )
                except Exception as exc:
                    error_type = bounded_exception_type(exc)
                    if isinstance(exc, OhlcvFetchError):
                        if isinstance(exc, OhlcvTerminalEmptyPage):
                            delay_ms = _FORAGER_TERMINAL_EMPTY_RETRY_MS
                            state = "reached terminal empty page"
                        else:
                            delay_ms = _FORAGER_TRANSIENT_FAILURE_RETRY_MS
                            state = "deferred after fetch failure"
                        surface_failure_retry_after[surface_key] = int(utc_ms() + delay_ms)
                        self._forager_surface_failure_retry_after_ms = surface_failure_retry_after
                        logging.debug(
                            "[candle] forager refresh %s | "
                            "symbol=%s timeframe=%s action=defer_surface_retry "
                            "error_type=%s",
                            state,
                            Passivbot._log_symbol(sym),
                            timeframe,
                            error_type,
                        )
                    else:
                        logging.error(
                            "error refreshing forager candles for %s | error_type=%s",
                            Passivbot._log_symbol(sym),
                            error_type,
                        )
            return False

        if required_to_refresh:
            if await _run_refresh_batch(required_to_refresh):
                return

        # Plan and run optional RMS coarse pages only after required surfaces
        # finish, and only while spare cycle tokens and wall-time remain.
        remaining_cycle_tokens = max(0, max_cycle_tokens - attempted_tokens)
        if (
            not paused_by_cap
            and not Passivbot._shutdown_requested(self)
            and optional_coarse_specs
            and startup_ready
            and remaining_cycle_tokens > 0
            and (max_refresh_ms <= 0 or utc_ms() - refresh_started_ms < max_refresh_ms)
        ):
            optional_budget = int(
                self._forager_refresh_budget(
                    max_calls,
                    max_cycle_budget=remaining_cycle_tokens,
                    initial_tokens=cycle_cap,
                    consume=False,
                )
            )
            if optional_budget > 0:
                optional_coarse_specs.sort(
                    key=lambda item: (
                        int(surface_checks.get((item[1], item[0]), 0) or 0),
                        str(item[1]),
                    )
                )
                optional_scan_budget = min(
                    len(optional_coarse_specs), max(8, optional_budget * 4)
                )
                stale_optional: List[
                    Tuple[Tuple[int, int, int, int, str], str, str, int, Dict[str, Any]]
                ] = []
                optional_now = int(utc_ms())
                optional_history_now = Passivbot._completed_candle_health_now_ms(self)
                for job_kind, sym, required_candles in optional_coarse_specs[
                    :optional_scan_budget
                ]:
                    if (
                        max_refresh_ms > 0
                        and utc_ms() - refresh_started_ms >= max_refresh_ms
                    ):
                        break
                    surface_key = (sym, job_kind)
                    retry_after_ms = int(
                        surface_failure_retry_after.get(surface_key, 0) or 0
                    )
                    if retry_after_ms > optional_now:
                        surface_checks[surface_key] = int(utc_ms())
                        continue
                    supplement = self.cm.plan_rms_coarse_supplement(
                        sym, rms_spans[sym], now_ms=optional_history_now,
                    )
                    surface_checks[surface_key] = int(utc_ms())
                    if supplement is not None:
                        priority = (
                            int(surface_attempts.get(surface_key, 0)),
                            1,
                            3,
                            0,
                            f"{sym}:{job_kind}",
                        )
                        stale_optional.append(
                            (
                                priority,
                                sym,
                                job_kind,
                                required_candles,
                                {"coarse_supplement": supplement},
                            )
                        )
                self._forager_surface_check_ms = surface_checks
                stale_optional.sort(key=lambda item: item[0])
                optional_to_refresh = stale_optional[: min(optional_budget, len(stale_optional))]
                if optional_to_refresh and (
                    max_refresh_ms <= 0 or utc_ms() - refresh_started_ms < max_refresh_ms
                ):
                    total_selected += len(optional_to_refresh)
                    if await _run_refresh_batch(optional_to_refresh):
                        return

        if total_selected <= 0:
            return
        try:
            elapsed_s = int(max(0, utc_ms() - refresh_started_ms) / 1000)
            if paused_by_cap:
                logging.debug(
                    "[candle] forager refresh cap exit refreshed=%d/%d elapsed=%ds cap=%ds remaining=%d",
                    refreshed_count,
                    total_selected,
                    elapsed_s,
                    int(max_refresh_ms / 1000),
                    max(0, total_selected - refreshed_count),
                )
            elif total_selected > 1 and elapsed_s >= 30:
                logging.debug(
                    "[candle] forager refresh complete refreshed=%d elapsed=%ds",
                    refreshed_count,
                    elapsed_s,
                )
        except Exception:
            pass

    async def _forager_candidate_candle_refresh_task(self) -> None:
        """Run broad forager candle refresh outside the critical execution path."""
        try:
            await self._refresh_forager_candidate_candles()
        except asyncio.CancelledError:
            logging.debug("[shutdown] forager candidate candle refresh cancelled")
            raise
        except Exception as exc:
            logging.error(
                "[candle] forager candidate refresh failed | error_type=%s",
                bounded_exception_type(exc),
            )

    def _schedule_forager_candidate_candle_refresh(self) -> None:
        """Schedule one broad forager refresh if none is already running."""
        if Passivbot._shutdown_requested(self) or not self.is_forager_mode():
            return
        if not hasattr(self, "maintainers") or not isinstance(self.maintainers, dict):
            self.maintainers = {}
        key = "forager_candidate_candle_refresh"
        existing = self.maintainers.get(key)
        if existing is not None and not existing.done():
            return
        # Copy context with any caller remote_fetch_budget cleared so the
        # background refresher always runs under its own refresh allowance.
        ctx = contextvars.copy_context()
        cm = getattr(self, "cm", None)
        deadline_var = getattr(cm, "_remote_fetch_deadline", None)
        if deadline_var is not None:
            ctx.run(deadline_var.set, None)
        self.maintainers[key] = asyncio.create_task(
            self._forager_candidate_candle_refresh_task(),
            context=ctx,
        )

    async def maintain_forager_candidate_candles(self) -> None:
        """Repair candidate inputs independently of ordinary write admission."""
        registry = self.maintainers
        try:
            while not Passivbot._shutdown_requested(self):
                max_calls = int(get_optional_live_value(
                    self.config, "max_ohlcv_fetches_per_minute", 0
                ) or 0)
                if max_calls > 0 and self.is_forager_mode():
                    cycle_cap = max(1, int(math.ceil(float(max_calls) / 4.0)))
                    # Do not create workers merely to discover an empty bucket.
                    # The worker consumes tokens only at actual fetch attempts.
                    available = self._forager_refresh_budget(
                        max_calls, max_cycle_budget=cycle_cap,
                        initial_tokens=cycle_cap, consume=False,
                    )
                    if available > 0:
                        self._schedule_forager_candidate_candle_refresh()
                await self._sleep_unless_shutdown(
                    15.0, stage="forager_candidate_refresh_interval"
                )
        finally:
            task = registry.get("forager_candidate_candle_refresh")
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def update_ohlcvs_1m_for_actives(self) -> bool:
        """Refresh active symbols through the latest finalized 1m candle."""
        max_age_ms = 60_000
        try:
            now = Passivbot._completed_candle_health_now_ms(self)
            end_ts = (now // ONE_MIN_MS) * ONE_MIN_MS - ONE_MIN_MS
            # Use manager default window if available, otherwise a reasonable fallback
            try:
                window = int(getattr(self.cm, "default_window_candles", 120))
            except Exception:
                window = 120
            start_ts = end_ts - ONE_MIN_MS * window

            fetch_delay_s = self._get_fetch_delay_seconds()

            ordered_symbols = Passivbot._urgent_active_candle_symbols(self)
            self._maybe_log_candle_refresh(
                "active refresh",
                ordered_symbols,
                target_age_ms=max_age_ms,
                refreshed=len(ordered_symbols),
                throttle_ms=60_000,
            )
            for sym in ordered_symbols:
                if Passivbot._shutdown_requested(self):
                    logging.debug("[shutdown] aborting active candle refresh")
                    return False
                # If a 429 triggered a global backoff in the CandlestickManager,
                # stop the loop early; remaining symbols would all hit the same
                # backoff.  They will be picked up on the next cycle; the
                # position-first + shuffle ordering prevents systematic starvation.
                if self.cm.is_rate_limited():
                    logging.debug(
                        "[candle] active refresh breaking early: rate limit backoff active"
                    )
                    break
                try:
                    ws_audit_due = False
                    if callable(getattr(self.cm, "refresh", None)) and callable(
                        getattr(self.cm, "get_completed_candle_health", None)
                    ):
                        surface_health = Passivbot._candidate_candle_surface_health(
                            self,
                            sym,
                            "1m",
                            window,
                            now_ms=now,
                        )
                        ws_audit_due = bool(
                            surface_health.get("coverage_ok")
                        ) and Passivbot._forager_ws_rest_audit_due(
                            self,
                            "1m",
                            surface_health,
                            now_ms=now,
                        )
                    if ws_audit_due:
                        await self.cm.refresh(
                            sym,
                            through_ts=end_ts,
                            force_overlap=True,
                        )
                    else:
                        await self.cm.get_candles(
                            sym,
                            start_ts=start_ts,
                            end_ts=end_ts,
                            max_age_ms=max_age_ms,
                            strict=False,
                            max_lookback_candles=window,
                        )
                    if fetch_delay_s > 0:
                        await Passivbot._sleep_unless_shutdown(
                            self, fetch_delay_s, stage="active_candle_refresh"
                        )
                except TimeoutError as exc:
                    logging.warning(
                        "Timed out acquiring candle lock for %s; will retry next cycle "
                        "| error_type=%s",
                        sym,
                        bounded_exception_type(exc),
                    )
                except Exception as exc:
                    logging.error(
                        "error refreshing candles for %s | error_type=%s",
                        sym,
                        bounded_exception_type(exc),
                    )
            signature, missing = Passivbot._completed_candle_freshness_signature(
                self, ordered_symbols, now_ms=now
            )
            if missing:
                Passivbot._log_active_candle_refresh_incomplete(
                    self, ordered_symbols, missing
                )
                return True
            self._ensure_freshness_ledger().stamp(
                "completed_candles",
                signature,
                now_ms=now,
            )
            return True
        except Exception as e:
            if Passivbot._shutdown_requested(self):
                logging.debug(
                    "[shutdown] stopped candle refresh during shutdown | error_type=%s",
                    bounded_exception_type(e),
                )
                return False
            logging.error(
                "[candle] active refresh failed | action=return_false error_type=%s",
                bounded_exception_type(e),
            )
            return False

    async def maintain_hourly_cycle(self):
        """Periodically refresh market metadata while the bot is running."""
        # Random jitter (0–120s) so multiple bots on the same VPS don't fire
        # init_markets simultaneously and blow through IP-based rate limits.
        jitter_s = random.uniform(0, 120)
        logging.debug("[hourly] starting maintenance cycle (jitter=%.1fs)", jitter_s)
        while not self.stop_signal_received:
            try:
                now = utc_ms()
                mem_prev = getattr(self, "_mem_log_prev", None)
                last_mem_log_ts = None
                if isinstance(mem_prev, dict):
                    last_mem_log_ts = mem_prev.get("timestamp")
                interval = getattr(self, "memory_snapshot_interval_ms", 3_600_000)
                if last_mem_log_ts is None or now - last_mem_log_ts >= interval:
                    self._log_memory_snapshot(now_ms=now)
                candle_check_interval = int(
                    getattr(self, "candle_disk_check_interval_ms", 0) or 0
                )
                last_candle_check = int(
                    getattr(self, "_candle_disk_check_last_ms", 0) or 0
                )
                boot_delay_ms = int(
                    getattr(self, "candle_disk_check_boot_delay_ms", 300_000) or 0
                )
                boot_elapsed = int(now - getattr(self, "start_time_ms", now))
                if (
                    candle_check_interval > 0
                    and boot_elapsed >= boot_delay_ms
                    and (
                        last_candle_check == 0
                        or now - last_candle_check >= candle_check_interval
                    )
                ):
                    self._candle_disk_check_last_ms = now
                    try:
                        await self.audit_required_candle_disk_coverage()
                    except Exception as exc:
                        logging.error(
                            "[candle] disk coverage audit failed | action=continue error_type=%s",
                            bounded_exception_type(exc),
                        )
                # update markets dict once every hour, with per-instance jitter
                hourly_interval_ms = 1000 * 60 * 60 + int(jitter_s * 1000)
                last_markets_update_ms = getattr(
                    self, "init_markets_last_update_ms", None
                )
                if last_markets_update_ms is None:
                    last_markets_update_ms = 0
                    self.init_markets_last_update_ms = 0
                if now - int(last_markets_update_ms) > hourly_interval_ms:
                    try:
                        await self._refresh_markets_for_maintenance()
                    except RateLimitExceeded:
                        self._health_rate_limits += 1
                        logging.warning(
                            "[rate] hourly init_markets hit rate limit; will retry next cycle"
                        )
                        await asyncio.sleep(10)
                await asyncio.sleep(1)
            except Exception as e:
                logging.error(
                    "[hourly] maintenance cycle failed | "
                    "action=check_error_budget_then_retry error_type=%s",
                    bounded_exception_type(e),
                )
                await self.restart_bot_on_too_many_errors()
                await asyncio.sleep(5)

    async def maintain_monitor_snapshot(self):
        """Refresh diagnostics independently of successful planning cycles."""
        publisher = getattr(self, "monitor_publisher", None)
        if publisher is None:
            return
        interval_seconds = max(
            5.0,
            float(getattr(publisher, "snapshot_interval_ms", 1_000) or 1_000) / 1_000.0,
        )
        while not self.stop_signal_received:
            await self._monitor_flush_snapshot()
            await self._sleep_unless_shutdown(
                interval_seconds, stage="monitor_snapshot_interval"
            )

    def _emit_maintenance_exchange_config_refresh_event(self, **kwargs):
        try:
            self._emit_exchange_config_refresh_event(**kwargs)
        except Exception as exc:
            logging.debug(
                "[event] failed to emit maintenance exchange config-refresh event | "
                "action=preserve_result error_type=%s",
                bounded_exception_type(exc),
            )

    async def _refresh_markets_for_maintenance(self):
        started_ms = utc_ms()
        try:
            result = await self.init_markets(verbose=False)
        except Exception as exc:
            self._emit_maintenance_exchange_config_refresh_event(
                context="maintain_hourly_cycle",
                operation="init_markets",
                status="failed",
                started_ms=started_ms,
                elapsed_ms=max(0, utc_ms() - started_ms),
                error=exc,
            )
            raise
        self._emit_maintenance_exchange_config_refresh_event(
            context="maintain_hourly_cycle",
            operation="init_markets",
            status="succeeded",
            started_ms=started_ms,
            elapsed_ms=max(0, utc_ms() - started_ms),
        )
        return result

    async def start_data_maintainers(self):
        """Spawn background tasks responsible for market metadata and order watching."""
        inception_task = getattr(self, "maintainers", {}).get("first_timestamp_refresh")
        if hasattr(self, "maintainers"):
            self.stop_data_maintainers()
        maintainer_names = ["maintain_hourly_cycle"]
        if int(get_optional_live_value(
            getattr(self, "config", {}), "max_ohlcv_fetches_per_minute", 0
        ) or 0) > 0:
            maintainer_names.append("maintain_forager_candidate_candles")
        if getattr(self, "monitor_publisher", None) is not None:
            maintainer_names.append("maintain_monitor_snapshot")
        if self.ws_enabled:
            maintainer_names.append("watch_orders")
            if candle_ws.forager_ws_candles_enabled(self):
                maintainer_names.append("maintain_forager_ws_candles")
        else:
            logging.info(
                "Websocket maintainers skipped (ws disabled via custom endpoints)."
            )
        self.maintainers = {
            name: asyncio.create_task(getattr(self, name)())
            for name in maintainer_names
        }
        if inception_task is not None:
            # Keep ownership until cancellation actually finishes; never overlap
            # a resistant startup request with a replacement worker.
            self.maintainers["first_timestamp_refresh"] = inception_task
        self._schedule_first_timestamp_refresh()

    async def maintain_forager_ws_candles(self):
        """Maintain persistent finalized 1m WS ingestion for flat forager candidates."""
        return await candle_ws.maintain_forager_ws_candles(self)

    async def execute_multiple(self, orders: [dict], type_: str):
        """Execute a list of order operations sequentially while tracking failures."""
        if not orders:
            return []
        executions = []
        failures: list[tuple[str, Any, BaseException]] = []
        action = "cancel" if "cancel" in type_ else "create"
        for order in orders:  # sorted by PA dist
            try:
                task = asyncio.create_task(getattr(self, type_)(order))
                executions.append((order, task))
            except Exception as e:
                failures.append((action, order, e))
                executions.append((order, e))
        results = []
        for order, execution in executions:
            if isinstance(execution, Exception):
                # Already failed at task creation time
                results.append(execution)
                continue
            result = None
            try:
                result = await execution
                results.append(result)
            except Exception as e:
                failures.append((action, order, e))
                results.append(e)
        await self._handle_order_write_failures(failures)
        return results

    # Legacy maintain_ohlcvs_1m_REST removed; CandlestickManager handles caching and TTL

    # Legacy update_ohlcvs_1m_single_from_exchange removed

    # Legacy update_ohlcvs_1m_single_from_disk removed

    # Legacy update_ohlcvs_1m_single removed

    # Legacy file lock helpers removed

    async def close(self):
        """Finish bounded quote cleanup and attempt all clients, preserving the first failure."""
        self.stop_data_maintainers()
        first_error = None

        def record_failure(exc):
            nonlocal first_error
            if first_error is None:
                first_error = exc
            elif exc is not first_error:
                logging.warning(
                    "[shutdown] additional close failure | error_type=%s action=preserve_first_failure",
                    bounded_exception_type(exc),
                )

        snapshots = getattr(self, "market_snapshot_provider", None)
        if snapshots is not None:
            try:
                snapshots.begin_shutdown()
                # One bounded owner keeps its original deadline through repeated caller cancellation.
                quote_cleanup = asyncio.create_task(snapshots.wait_pending())
                while not quote_cleanup.done():
                    try:
                        await asyncio.wait({quote_cleanup})
                    except (Exception, asyncio.CancelledError) as exc:
                        record_failure(exc)
                # Also retrieve an outcome completed concurrently with caller cancellation.
                quote_cleanup.result()
            except (Exception, asyncio.CancelledError) as exc:
                record_failure(exc)
        # Reserve two seconds for the synchronous pipeline flush. Run independent
        # client closes together so one hung client cannot starve the other.
        client_tasks = [
            asyncio.create_task(client.close())
            for client in (self.cca, self.ccp)
            if client is not None
        ]
        deadline = asyncio.get_running_loop().time() + 1.0
        pending = set(client_tasks)
        while pending and asyncio.get_running_loop().time() < deadline:
            try:
                _, pending = await asyncio.wait(
                    pending,
                    timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
                )
            except asyncio.CancelledError as exc:
                record_failure(exc)
        for task in client_tasks:
            if task.done():
                try:
                    task.result()
                except (Exception, asyncio.CancelledError) as exc:
                    record_failure(exc)
            else:
                record_failure(asyncio.TimeoutError("client close deadline expired"))
                task.cancel()

                def finished(done):
                    if not done.cancelled():
                        failure = done.exception()
                        if failure is not None:
                            logging.warning(
                                "[shutdown] abandoned client close failed | error_type=%s action=report_cleanup_failure",
                                bounded_exception_type(failure),
                            )

                task.add_done_callback(finished)
        try:
            self._close_live_event_pipeline(timeout=2.0)
        except (Exception, asyncio.CancelledError) as exc:
            record_failure(exc)
        if first_error is not None:
            raise first_error

    def add_to_coins_lists(self, content, k_coins, log_psides=None):
        """Update approved/ignored coin sets from configuration content."""
        if log_psides is None:
            log_psides = set(content.keys())
        symbols = None
        resolved_identifier_symbols = None
        resolution_error_identifiers = None
        identifier_symbol_cache = getattr(self, "_coin_list_identifier_symbols", None)
        if not isinstance(identifier_symbol_cache, dict):
            identifier_symbol_cache = {}
            self._coin_list_identifier_symbols = identifier_symbol_cache
        list_identifier_symbol_cache = identifier_symbol_cache.setdefault(k_coins, {})
        result = {"added": {}, "removed": {}}
        psides_equal = (set(content) == {"long", "short"}
                        and content["long"] == content["short"])
        for pside in content:
            symbols_already = getattr(self, k_coins)[pside]
            if not psides_equal or symbols is None:
                coins = content[pside]
                if k_coins == "approved_coins" and _coins_source_side_is_all(coins):
                    symbols = set(getattr(self, "eligible_symbols", set()))
                    resolved_identifier_symbols = {}
                    resolution_error_identifiers = set()
                else:
                    # Check if coins is a single string that needs to be split
                    if isinstance(coins, str):
                        coins = coins.split(",")
                    # Handle case where list contains comma-separated values in its elements
                    elif isinstance(coins, (list, tuple)):
                        expanded_coins = []
                        for item in coins:
                            if isinstance(item, str) and "," in item:
                                expanded_coins.extend(item.split(","))
                            else:
                                expanded_coins.append(item)
                        coins = expanded_coins

                    symbols = []
                    resolved_identifier_symbols = {}
                    resolution_error_identifiers = set()
                    for coin in coins:
                        if not coin:
                            continue
                        identifier = str(coin).strip()
                        try:
                            symbol = self.coin_to_symbol(coin, verbose=False)
                        except MarketIdentifierResolutionError as e:
                            resolution_error_identifiers.add(identifier)
                            logging.error(
                                "[forager] market identifier unavailable | "
                                "list_kind=%s pside=%s error_type=%s "
                                "action=skip_identifier",
                                k_coins,
                                pside,
                                bounded_exception_type(e),
                            )
                            continue
                        if symbol:
                            symbols.append(symbol)
                            resolved_identifier_symbols[identifier] = symbol
                    symbols = {s for s in symbols if s}
                    eligible = getattr(self, "eligible_symbols", None)
                    if eligible is not None:
                        skipped = [sym for sym in symbols if sym not in eligible]
                        if skipped:
                            coin_list = ", ".join(
                                sorted(
                                    symbol_to_coin(sym, verbose=False) or sym
                                    for sym in skipped
                                )
                            )
                            symbol_list = ", ".join(sorted(skipped))
                            warned = getattr(self, "_unsupported_coin_warnings", None)
                            if warned is None:
                                warned = set()
                                setattr(self, "_unsupported_coin_warnings", warned)
                            warn_key = (self.exchange, coin_list, symbol_list, k_coins)
                            if warn_key not in warned:
                                logging.info(
                                    "[config] skipping unsupported markets for %s: coins=%s exchange=%s",
                                    k_coins,
                                    coin_list,
                                    getattr(self, "exchange", "?"),
                                )
                                logging.debug(
                                    "[config] unsupported market symbols for %s: %s",
                                    k_coins,
                                    symbol_list,
                                )
                                warned.add(warn_key)
                            event_keys = getattr(
                                self,
                                "_market_compatibility_event_keys",
                                None,
                            )
                            if event_keys is None:
                                event_keys = set()
                                setattr(
                                    self,
                                    "_market_compatibility_event_keys",
                                    event_keys,
                                )
                            affected_psides = (
                                ("long", "short") if psides_equal else (pside,)
                            )
                            for affected_pside in affected_psides:
                                event_key = (*warn_key, affected_pside)
                                if event_key not in event_keys:
                                    emitted = (
                                        self._emit_config_market_compatibility_event(
                                            list_kind=k_coins,
                                            pside=affected_pside,
                                            skipped_symbols=set(skipped),
                                        )
                                    )
                                    if emitted:
                                        event_keys.add(event_key)
                            symbols = symbols - set(skipped)
            symbols_for_pside = set(symbols)
            identifier_symbols_for_pside = dict(resolved_identifier_symbols or {})
            if k_coins == "ignored_coins":
                previous_identifier_symbols = list_identifier_symbol_cache.get(
                    pside, {}
                )
                for identifier in resolution_error_identifiers or ():
                    previous_symbol = previous_identifier_symbols.get(identifier)
                    if previous_symbol in symbols_already:
                        symbols_for_pside.add(previous_symbol)
                        identifier_symbols_for_pside[identifier] = previous_symbol
            list_identifier_symbol_cache[pside] = {
                identifier: symbol
                for identifier, symbol in identifier_symbols_for_pside.items()
                if symbol in symbols_for_pside
            }
            if symbols_already != symbols_for_pside:
                added = symbols_for_pside - symbols_already
                removed = symbols_already - symbols_for_pside
                if added and pside in log_psides:
                    result["added"][pside] = added
                if removed and pside in log_psides:
                    result["removed"][pside] = removed
                getattr(self, k_coins)[pside] = symbols_for_pside
        return result

    def refresh_approved_ignored_coins_lists(self):
        """Reload approved and ignored coin lists from config sources."""
        try:
            added_summary = {}
            removed_summary = {}
            source_by_list_kind = {}
            for k in ("approved_coins", "ignored_coins"):
                if not hasattr(self, k):
                    setattr(self, k, {"long": set(), "short": set()})
                from config.universe import resolve_universe_sources
                parsed, unavailable = resolve_universe_sources(self.config, k, allow_partial=True)
                source_by_list_kind[k] = (
                    "config_sources" if k in self.config.get("_coins_sources", {}) else "live_value"
                )
                for pside, error in unavailable.items():
                    self.approved_coins[pside] = set()
                    logging.error(
                        "[forager] coin source unavailable | pside=%s list=%s error_type=%s action=clear_approved_eligibility",
                        pside, k, bounded_exception_type(error),
                    )
                if k == "approved_coins":
                    log_psides = {ps for ps in parsed if self.is_pside_enabled(ps)}
                else:
                    log_psides = set(parsed.keys())
                add_res = self.add_to_coins_lists(parsed, k, log_psides=log_psides)
                if add_res:
                    added_summary.setdefault(k, {}).update(add_res.get("added", {}))
                    removed_summary.setdefault(k, {}).update(add_res.get("removed", {}))
            self.approved_coins_minus_ignored_coins = {}
            for pside in self.approved_coins:
                # Activation and numeric capacity govern increases, not source
                # approval. Retain membership so a held approved position does
                # not acquire the disapproved-position operational mode.
                if not self.is_pside_enabled(pside):
                    if pside not in self._disabled_psides_logged:
                        logging.info("%s side entries disabled; retaining authored coin approval.", pside)
                        self._disabled_psides_logged.add(pside)
                elif pside in self._disabled_psides_logged:
                    logging.info("%s side entries re-enabled.", pside)
                    self._disabled_psides_logged.discard(pside)
                self.approved_coins_minus_ignored_coins[pside] = (
                    self._filter_approved_symbols(
                        pside, self.approved_coins[pside] - self.ignored_coins[pside]
                    )
                )
            structured_console_available = (
                self._forager_eligibility_structured_console_available()
            )
            for list_kind in ("approved_coins", "ignored_coins"):
                for operation, summary in (
                    ("added", added_summary.get(list_kind, {})),
                    ("removed", removed_summary.get(list_kind, {})),
                ):
                    if summary:
                        if not structured_console_available:
                            logging.info(
                                "%s",
                                Passivbot._format_forager_eligibility_legacy_console_summary(
                                    list_kind=list_kind,
                                    operation=operation,
                                    changes=summary,
                                ),
                            )
                        self._emit_forager_eligibility_changed_event(
                            source=source_by_list_kind[list_kind],
                            list_kind=list_kind,
                            operation=operation,
                            changes=summary,
                        )
            try:
                if not getattr(self, "_stock_perps_warning_logged", False):
                    stock_syms = set()
                    for syms in self.approved_coins_minus_ignored_coins.values():
                        for sym in syms:
                            base = sym.split("/")[0] if "/" in sym else sym
                            if base.startswith(
                                ("xyz:", "XYZ-", "XYZ:")
                            ) or sym.startswith(("xyz:", "XYZ-", "XYZ:")):
                                stock_syms.add(sym)
                    if stock_syms:
                        coins = sorted(
                            {
                                symbol_to_coin(s)
                                or (s.split("/")[0] if "/" in s else s)
                                for s in stock_syms
                            }
                        )
                        if str(
                            getattr(self, "exchange", "")
                        ).lower() == "hyperliquid" and not bool(
                            getattr(self, "_hl_unified_enabled", False)
                        ):
                            logging.error(
                                "HIP-3 symbols detected in approved_coins (%s) on a non-unified "
                                "Hyperliquid account. Passivbot will fail until the account is "
                                "upgraded to unifiedAccount or the HIP-3 symbols are removed.",
                                ",".join(coins),
                            )
                        elif (
                            str(getattr(self, "exchange", "")).lower() != "hyperliquid"
                        ):
                            logging.warning(
                                "Stock perps detected in approved_coins (%s). HIP-3 isolated margin is currently unsupported; isolated-only symbols will be skipped and existing isolated live state will fail loudly.",
                                ",".join(coins),
                            )
                        self._stock_perps_warning_logged = True
            except Exception:
                pass
            self._log_coin_symbol_fallback_summary()
        except MarketIdentifierResolutionError as e:
            psides = set(getattr(self, "approved_coins", {})) | {"long", "short"}
            self.approved_coins = {pside: set() for pside in psides}
            self.approved_coins_minus_ignored_coins = {pside: set() for pside in psides}
            logging.error(
                "[forager] approved/ignored coin refresh failed closed | "
                "error_type=%s action=clear_approved_eligibility",
                bounded_exception_type(e),
            )
        except Exception as e:
            logging.error(
                "[forager] approved/ignored coin refresh failed | "
                "error_type=%s action=return_from_coin_list_refresh",
                bounded_exception_type(e),
            )

    def _log_coin_symbol_fallback_summary(self):
        """Emit a brief summary of symbol/coin mapping fallbacks (once per change)."""
        counts = coin_symbol_warning_counts()
        if counts != self._last_coin_symbol_warning_counts:
            if counts["symbol_to_coin_fallbacks"] or counts["coin_to_symbol_fallbacks"]:
                logging.debug(
                    "[mapping] fallbacks: symbol->coin=%d | coin->symbol=%d (unique)",
                    counts["symbol_to_coin_fallbacks"],
                    counts["coin_to_symbol_fallbacks"],
                )
            self._last_coin_symbol_warning_counts = dict(counts)

    def _build_order_params(self, order: dict) -> dict:
        """Hook: Build execution parameters for order placement.

        Override in subclass with exchange-specific logic.
        """
        return {}

    @hsl_live.connector_write("create")
    async def execute_order(self, order: dict) -> dict | executor.DeferredOrderCreation:
        """Place a single order via the exchange client."""
        params = {
            "symbol": order["symbol"],
            "type": order.get("type", "limit"),
            "side": order["side"],
            "amount": abs(order["qty"]),
            "price": order["price"],
            "params": self._build_order_params(order),
        }
        planned_generation = order.get("_planned_account_invalidation_generation")
        if (
            planned_generation is not None
            and planned_generation
            != int(getattr(self, "_account_invalidation_generation", 0) or 0)
            and not order.get("_dedicated_protective_market_panic", False)
        ):
            return executor.DeferredOrderCreation()
        # No await between this per-order admission and entering the connector.
        executor.record_create_connector_admission(self, order)
        self._emit_execution_connector_call_started_event(
            order=order,
            action="create",
            connector_route="base",
        )
        guard = getattr(self, "_create_failure_guard", None)
        try:
            executed = await self.cca.create_order(**params)
        except Exception as exc:
            normalize_rejection = getattr(self, "_normalize_scoped_create_rejection", None)
            if normalize_rejection is not None:
                rejection = normalize_rejection(order, exc)
                if rejection is not None:
                    return rejection
            if guard is not None:
                guard.completed(self, order, error=exc)
            raise
        else:
            if guard is not None:
                guard.completed(
                    self, order, **hsl_live.create_guard_outcome(self, order, executed)
                )
            return executed
        finally:
            if guard is not None:
                guard.cancelled(order)

    async def execute_orders(self, orders: [dict]) -> [dict]:
        """Execute a batch of order creations using the helper pipeline."""
        return await self.execute_multiple(orders, "execute_order")

    @hsl_live.connector_write("cancel")
    async def execute_cancellation(self, order: dict) -> dict:
        """Cancel a single order via the exchange client."""
        executed = None
        try:
            self._emit_execution_connector_call_started_event(
                order=order,
                action="cancel",
                connector_route="base",
            )
            executed = await self.cca.cancel_order(order["id"], symbol=order["symbol"])
            return executed
        except Exception as e:
            err_str = str(e).lower()
            # Detect "order already filled/cancelled" errors - not harmful, just a race condition
            already_gone_indicators = [
                "100004",  # KuCoin: "The order cannot be canceled"
                "110001",  # Bybit: "order not exists or too late to cancel"
                "order not exists",
                "order does not exist",
                "order not found",
                "too late to cancel",
                "already filled",
                "already cancelled",
                "already canceled",
                "-2011",  # Binance: "Unknown order"
                "51400",  # OKX: "Order does not exist"
                "order_not_found",
            ]
            if any(ind in err_str for ind in already_gone_indicators):
                logging.info(
                    "[order] cancel skipped: %s %s - order likely already filled or cancelled",
                    Passivbot._log_symbol(order.get("symbol", "?")),
                    order.get("id", "?")[:12],
                )
                return self._ambiguous_cancel_success_result(order)
            raise

    async def execute_cancellations(self, orders: [dict]) -> [dict]:
        """Execute a batch of cancellations using the helper pipeline."""
        return await self.execute_multiple(orders, "execute_cancellation")


def setup_bot(config):
    """Instantiate the correct exchange bot implementation based on configuration."""
    user_info = load_user_info(require_live_value(config, "user"))
    if user_info["exchange"] in {"defx", "paradex"}:
        raise ValueError(f"Exchange {user_info['exchange']!r} was retired in v9")
    if user_info["exchange"] == "bybit":
        from exchanges.bybit import BybitBot

        bot = BybitBot(config)
    elif user_info["exchange"] == "bitget":
        from exchanges.bitget import BitgetBot

        bot = BitgetBot(config)
    elif user_info["exchange"] == "bitunix":
        from exchanges.bitunix import BitunixBot

        bot = BitunixBot(config)
    elif user_info["exchange"] == "binance":
        if str(user_info.get("account_type", "")).lower() in ("portfolio_margin", "pm"):
            from exchanges.binance_portfolio import BinancePortfolioBot

            bot = BinancePortfolioBot(config)
        else:
            from exchanges.binance import BinanceBot

            bot = BinanceBot(config)
    elif user_info["exchange"] == "okx":
        from exchanges.okx import OKXBot

        bot = OKXBot(config)
    elif user_info["exchange"] == "hyperliquid":
        from exchanges.hyperliquid import HyperliquidBot

        bot = HyperliquidBot(config)
    elif user_info["exchange"] == "gateio":
        from exchanges.gateio import GateIOBot

        bot = GateIOBot(config)
    elif user_info["exchange"] == "kucoin":
        from exchanges.kucoin import KucoinBot

        bot = KucoinBot(config)
    elif user_info["exchange"] == "lighter":
        from exchanges.lighter import LighterBot

        bot = LighterBot(config)
    elif user_info["exchange"] == "weex":
        from exchanges.weex import WeexBot

        bot = WeexBot(config)
    elif user_info["exchange"] == "fake":
        from exchanges.fake import FakeBot

        bot = FakeBot(config)
    else:
        # Generic CCXTBot for any CCXT-supported exchange
        from exchanges.ccxt_bot import CCXTBot

        bot = CCXTBot(config)
        logging.info(
            f"Using generic CCXTBot for '{user_info['exchange']}' (no custom implementation)"
        )
    bot._order_churn_gate_enabled_for_connector = (
        user_info["exchange"] in ORDER_CHURN_GATE_SUPPORTED_EXCHANGES
    )
    return bot


async def shutdown_bot(bot):
    """Stop background tasks and close the exchange clients gracefully."""
    print("Shutting down bot...")
    try:
        await asyncio.wait_for(bot.close(), timeout=BOT_CLOSE_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        print(
            f"Shutdown timed out after {BOT_CLOSE_TIMEOUT_SECONDS:g} seconds. Forcing exit."
        )
    except Exception as e:
        print(f"Error during shutdown ({bounded_exception_type(e)}).")


async def main():
    """Keep failures before bot construction inside the bounded diagnostic boundary."""
    global bot
    bot = None
    context = {"stage": "cli", "incident_id": f"process-{int(utc_ms())}"}
    loop = asyncio.get_running_loop()
    live_task = asyncio.current_task()
    shutdown_requested = False

    def request_shutdown(sig):
        if bot is None:
            live_task.cancel()
        else:
            signal_handler(sig, None)

    def schedule_shutdown(sig, frame):
        nonlocal shutdown_requested
        if shutdown_requested:
            _force_exit_after_repeated_signal(sig)
        shutdown_requested = True
        loop.call_soon_threadsafe(request_shutdown, sig)

    previous_handlers = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.signal(sig, schedule_shutdown)
        await _run_live(context)
    except asyncio.CancelledError:
        if not shutdown_requested:
            raise
        logging.info("[shutdown] stopped during %s", context["stage"])
    except Exception as exc:
        # Avoid a second, raw interpreter traceback for startup failures.
        _log_process_failure(
            "passivbot startup error", exc, action="stop", context=context
        )
        raise SystemExit(1) from None
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


async def _run_live(startup_context: dict):
    """Entry point: parse CLI args, load config, and launch the bot lifecycle."""
    global bot
    raw_argv = sys.argv[1:]
    help_all = help_all_requested(raw_argv)
    parser = build_command_parser(
        prog=get_cli_prog("passivbot"),
        description="run passivbot",
        usage="%(prog)s [config_path] [options]",
        epilog=(
            "Examples:\n"
            "  passivbot live configs/live/my_account.json\n"
            "  passivbot live configs/live/my_account.json -s BTC,ETH --log-level info\n"
            "\n"
            "Use --help-all to show every config override flag."
        ),
    )
    parser.add_argument(
        "config_path",
        type=str,
        nargs="?",
        default=None,
        help=(
            f"path to JSON/HJSON config (omit to use the starter for {STARTER_LIVE_USER}; "
            "an explicitly selected different account uses schema defaults)"
        ),
    )
    add_help_all_argument(
        parser,
        help_all=help_all,
        help_text="Show all live-trading override flags, including advanced config overrides.",
    )

    logging_group = parser.add_argument_group("Logging")
    logging_group.add_argument(
        "--log-level",
        dest="log_level",
        default=None,
        help="Logging verbosity (warning, info, debug, trace or 0-3).",
    )
    logging_group.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose (debug) logging. Equivalent to --log-level debug.",
    )

    runtime_group = parser.add_argument_group("Runtime")
    runtime_group.add_argument(
        "--custom-endpoints",
        dest="custom_endpoints",
        default=None,
        help=(
            "Path to custom endpoints JSON for this run. "
            "Use 'none' to disable overrides even if a default file exists."
        ),
    )

    group_map = {
        "Coin Selection": parser.add_argument_group("Coin Selection"),
        "Behavior": parser.add_argument_group("Behavior"),
        "Runtime": runtime_group,
        "Logging": logging_group,
        "Advanced Overrides": parser.add_argument_group("Advanced Overrides"),
    }

    template_config = get_template_config()
    del template_config["optimize"]
    del template_config["backtest"]
    if "logging" in template_config and isinstance(template_config["logging"], dict):
        template_config["logging"].pop("level", None)
    allowed_config_keys = add_config_arguments(
        parser,
        template_config,
        command="live",
        help_all=help_all,
        group_map=group_map,
    )
    raw_args = merge_negative_cli_values(expand_help_all_argv(raw_argv))
    args = parser.parse_args(raw_args)
    # --verbose flag overrides --log-level to debug (level 2)
    cli_log_level = "debug" if args.verbose else args.log_level
    initial_log_level = resolve_log_level(cli_log_level, None, fallback=1)
    configure_logging(debug=initial_log_level)
    startup_context["stage"] = "load_config"
    cli_user = getattr(args, "live.account.user", None)
    use_starter = not args.config_path and cli_user in (None, STARTER_LIVE_USER)
    source_config, base_config_path, raw_snapshot = load_input_config(
        args.config_path, use_starter=use_starter,
    )
    update_config_with_args(
        source_config, args, verbose=True, allowed_keys=allowed_config_keys
    )
    config = prepare_config(
        source_config,
        base_config_path=base_config_path,
        live_only=True,
        verbose=True,
        target="live",
        raw_snapshot=raw_snapshot,
    )
    from config.hsl import require_runtime_support

    require_runtime_support(config, supported_modes=("coin", "position_side", "portfolio"))
    config_logging_value = get_optional_config_value(config, "logging.level", None)
    effective_log_level = resolve_log_level(
        cli_log_level, config_logging_value, fallback=1
    )
    logging_section = config.get("logging")
    if not isinstance(logging_section, dict):
        logging_section = {}
    config["logging"] = logging_section
    logging_section["level"] = effective_log_level
    live_user = require_live_value(config, "user")
    log_file_settings = resolve_live_log_file_settings(
        config,
        user=live_user,
        command_args=[sys.argv[0], *raw_argv],
    )
    if effective_log_level != initial_log_level or log_file_settings["log_file"]:
        configure_logging(debug=effective_log_level, **log_file_settings)

    startup_context["stage"] = "custom_endpoints"
    custom_endpoints_cli = args.custom_endpoints
    custom_endpoints_cfg = get_optional_live_value(config, "custom_endpoints_path", None)

    override_path = None
    autodiscover = True
    preloaded_override = None

    def _sanitize(value):
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return "none"
            return stripped
        return str(value)

    cli_value = (
        _sanitize(custom_endpoints_cli) if custom_endpoints_cli is not None else None
    )
    cfg_value = (
        _sanitize(custom_endpoints_cfg) if custom_endpoints_cfg is not None else None
    )

    if cli_value is not None:
        if cli_value.lower() in {"none", "off", "disable"}:
            override_path = None
            autodiscover = False
            logging.info("Custom endpoints disabled via CLI argument.")
        else:
            override_path = cli_value
            autodiscover = False
            preloaded_override = load_custom_endpoint_config(override_path)
            logging.info("Using custom endpoints from CLI path: %s", override_path)
    elif cfg_value:
        if cfg_value.lower() in {"none", "off", "disable"}:
            override_path = None
            autodiscover = False
            logging.info(
                "Custom endpoints disabled via config live.api.custom_endpoints_path."
            )
        else:
            override_path = cfg_value
            autodiscover = False
            preloaded_override = load_custom_endpoint_config(override_path)
            logging.info(
                "Using custom endpoints from config live.api.custom_endpoints_path: %s",
                override_path,
            )
    else:
        logging.debug("Custom endpoints not specified; falling back to auto-discovery.")

    configure_custom_endpoint_loader(
        override_path,
        autodiscover=autodiscover,
        preloaded=preloaded_override,
    )

    startup_context["stage"] = "load_user_info"
    try:
        user_info = load_user_info(live_user)
    except Exception:
        if use_starter:
            logging.error(
                "[config] Configure account %s in local api-keys.json to use the live starter.",
                STARTER_LIVE_USER,
            )
        raise
    # Reconfigure logging with exchange prefix now that we know the exchange
    exchange_prefix = token(user_info["exchange"] + ":" + live_user, 32)
    configure_logging(
        debug=effective_log_level, prefix=exchange_prefix, **log_file_settings
    )
    startup_context["stage"] = "load_markets"
    await load_markets(user_info["exchange"], verbose=True)

    startup_context["stage"] = "compile_config"
    config = parse_overrides(config, verbose=True)
    config = compile_runtime_config(config, runtime="live")
    cooldown_secs = 60
    restarts = []
    failure_state = {}
    current_io_retry = hsl_live.CurrentIoRetry()
    create_failure_guard = CreateFailureGuard()
    while True:

        startup_context["stage"] = "setup_bot"
        bot = None
        bot = setup_bot(config)
        globals()["bot"] = bot
        bot._process_failure_state = failure_state
        bot._current_io_retry_state = current_io_retry
        bot._create_failure_guard = create_failure_guard
        startup_context["stage"] = "bot_lifecycle"
        fatal_error = None
        try:
            retry_delay = current_io_retry.retry_at - time.monotonic()
            if retry_delay > 0.0:
                await bot._sleep_unless_shutdown(retry_delay, stage="current_io_retry")
            await bot.start_bot()
        except FatalBotException as e:
            fatal_error = e
            _log_process_failure(
                "passivbot fatal error", e, action="stop", failure_state=failure_state
            )
        except asyncio.CancelledError as e:
            if bot.stop_signal_received or getattr(bot, "_shutdown_in_progress", False):
                logging.info("passivbot cancellation received during shutdown")
            else:
                _log_process_failure(
                    "passivbot cancelled unexpectedly", e, failure_state=failure_state
                )
        except Exception as e:
            _log_process_failure("passivbot error", e, failure_state=failure_state)
        finally:
            try:
                if bot.stop_signal_received or getattr(
                    bot, "_shutdown_in_progress", False
                ):
                    shutdown_task = getattr(bot, "_shutdown_task", None)
                    if shutdown_task is not None:
                        await shutdown_task
                    else:
                        await bot.shutdown_gracefully()
                else:
                    await bot.cleanup_for_restart()
            except Exception as exc:
                _log_process_failure("passivbot cleanup error", exc, action="cleanup")
            if bot is not None and getattr(bot, "_shutdown_in_progress", False):
                logging.info(
                    "[%s] [shutdown] cleanup complete", getattr(bot, "exchange", "?")
                )
        if bot.stop_signal_received:
            logging.info("Bot stopped via signal; exiting main loop.")
            break
        if fatal_error is not None:
            raise SystemExit(1)

        startup_context["stage"] = "restart_budget"
        now_ms = utc_ms()
        restarts = [x for x in restarts if x > now_ms - 1000 * 60 * 60 * 24]
        max_restarts = int(require_live_value(bot.config, "max_n_restarts_per_day"))
        if len(restarts) >= max_restarts:
            _log_restart_budget_exhausted([*restarts, now_ms], max_restarts, failure_state)
            raise SystemExit(1)

        startup_context["stage"] = "restart_cooldown"
        # The old bot is already closed. A stop during this wait cancels the
        # lifecycle task without starting a second shutdown on that instance.
        # ``bot`` is the module global here. Release it and collect the retired
        # instance's reference cycles now, so its heap is reusable before the
        # replacement is constructed instead of whenever a full GC next runs.
        bot = None
        gc.collect()
        logging.info("[restart] waiting %ds before constructing a replacement", cooldown_secs)
        await asyncio.sleep(cooldown_secs)
        # Collect again in case any cancelled background task finished unwinding
        # during the cooldown wait.
        gc.collect()
        restarts.append(utc_ms())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBot shutdown complete.")
    except RuntimeError as e:
        if "Event loop stopped before Future completed" in str(e):
            bot = globals().get("bot")
            if bot is not None and getattr(bot, "stop_signal_received", False):
                print("\nBot shutdown complete.")
            else:
                raise
        else:
            raise
