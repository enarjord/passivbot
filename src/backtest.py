import time

_BACKTEST_IMPORT_STARTED = time.perf_counter()

from simulation_data import (
    OfflineDataError,
    is_offline,
    has_current_offline_proof,
    simulation_data_scope,
    data_manifest,
)
import os
from datetime import datetime, timezone
import sys
import argparse
from cli_utils import help_requested
from rust_utils import check_and_maybe_compile, verify_loaded_runtime_extension

# Perform Rust compilation check before importing any modules that may load the extension
_rust_parser = argparse.ArgumentParser(add_help=False)
_rust_parser.add_argument(
    "--skip-rust-compile", action="store_true", help="Skip Rust build check."
)
_rust_parser.add_argument(
    "--force-rust-compile", action="store_true", help="Force rebuild of Rust extension."
)
_rust_parser.add_argument(
    "--fail-on-stale-rust",
    action="store_true",
    help="Abort if Rust extension appears stale instead of attempting rebuild.",
)
_rust_known, _rust_remaining = _rust_parser.parse_known_args()
_help_only = help_requested(_rust_remaining)
try:
    check_and_maybe_compile(
        skip=_help_only
        or _rust_known.skip_rust_compile
        or os.environ.get("SKIP_RUST_COMPILE", "").lower() in ("1", "true", "yes"),
        force=_rust_known.force_rust_compile,
        fail_on_stale=_rust_known.fail_on_stale_rust,
    )
except Exception as exc:
    print(f"Rust extension check failed: {exc}")
    sys.exit(1)
# rebuild argv for the real parser without rust flags
sys.argv = [sys.argv[0]] + _rust_remaining

import numpy as np
import math
import pandas as pd
import portalocker
import json
from passivbot_exceptions import SimulationConfigError
import asyncio
import numbers
import time
from dataclasses import dataclass
from typing import Any, Iterable, Sequence
from cli_utils import (
    add_help_all_argument,
    build_command_parser,
    expand_help_all_argv,
    get_cli_prog,
    help_all_requested,
)
from config import (
    compile_runtime_config,
    get_template_config,
    load_input_config,
    load_prepared_config,
    prepare_config,
)
from config.access import (
    get_optional_config_value,
    get_optional_live_value,
    require_config_value,
    require_live_value,
)
from config.age_policy import minimum_coin_age_days, inception_timestamp_ms
from asset_inception import (
    ASSET_INCEPTION_POLICY_VERSION,
    market_inception_identity,
    resolve_asset_inception,
)
from config.risk_memory import require_loss_realization_policy
from metrics_schema import build_standalone_metrics
from config.result_records import build_result_record
from config.coerce import normalize_hsl_signal_mode
from config.overrides import parse_overrides
from config.shared_bot import flatten_shared_bot_side
from config.strategy import (
    build_runtime_strategy_side,
    get_active_strategy_config,
    merge_runtime_bot_side,
    normalize_strategy_kind,
)
from config_utils import (
    dump_config,
    add_config_arguments,
    project_template_config_for_cli,
    update_config_with_args,
    recursive_config_update,
    format_config,
    sanitize_prepared_config_for_dump,
)
from backtest_dataset import dump_backtest_dataset_metadata
from utils import (
    MarketIdentifierResolutionError,
    MarketIdentifierExchangeMismatch,
    UnknownMarketIdentifier,
    coin_to_symbol,
    create_coin_symbol_map_cache,
    heuristic_symbol_to_coin,
    looks_like_exact_market_identifier,
    utc_ms,
    make_get_filepath,
    load_markets,
    format_end_date,
    format_approved_ignored_coins,
    date_to_ts,
    to_standard_exchange_name,
    to_ccxt_exchange_id,
)
from pure_funcs import (
    ts_to_date,
    calc_hash,
    str2bool,
)
from backtest_display import format_backtest_metrics
from copy import deepcopy
from hlcv_preparation import (
    HLCV_PREPARATION_ALGORITHM_VERSION,
    _filter_forced_sources_for_coins,
    _forced_hyperliquid_stock_perp_alias,
    _load_and_reconcile_combined_sources,
    prepare_hlcvs,
    prepare_hlcvs_combined,
    try_prepare_hlcvs_v2_local,
)
from hlcvs_manifest import (
    HlcvsManifestError,
    build_hlcvs_manifest,
    hash_json_value,
    load_hlcvs_manifest,
    manifest_has_required_schema,
    save_numpy_artifact_with_hash,
    verify_hlcvs_manifest,
    verify_hlcvs_btc_artifacts,
    verify_hlcvs_manifest_metadata,
    write_hlcvs_manifest,
)
from hlcvs_override import load_hlcvs_data_override
from ohlcv_utils import aggregate_hlcvs, align_and_aggregate_hlcvs
from external_ohlcv_source import ExternalSourceChangedError, external_source_revision
from warmup_utils import (
    compute_backtest_warmup_minutes,
    compute_per_coin_warmup_minutes,
)
from backtest_universe import (
    POSITION_SIDES,
    effective_backtest_approved_coins_by_side,
    effective_backtest_data_coins,
    normalize_backtest_coin,
    prepared_override_aliases,
    backtest_side_enabled,
    reconcile_backtest_coin_identifiers,
)
from pathlib import Path
import re
from collections import defaultdict
import logging
import gzip
import shutil
import traceback
import uuid
from logging_setup import configure_logging, resolve_log_level
from backtest_cancellation import raise_if_backtest_cancel_requested
from materialized_cache import release_materialized_payload
from suite_runner import (
    extract_suite_config,
    filter_scenarios_by_label,
    load_suite_override_config,
    run_backtest_suite_async,
)
import passivbot_rust as pbr  # noqa: E402

verify_loaded_runtime_extension()
from tools.event_loop_policy import set_windows_event_loop_policy

PLOT_GROUP_SUMMARY = {"balance", "twe", "pnl", "hard_stop"}
PLOT_GROUP_ALL = PLOT_GROUP_SUMMARY | {"coin_fills"}
HLCVS_CACHE_ROOT = Path("caches") / "hlcvs_data"
HLCVS_CACHE_HASH_LEN = 16
HLCVS_CACHE_DIR_SEP = "__"


@dataclass(frozen=True)
class BacktestPlotContext:
    hlcvs: np.ndarray | None = None
    timestamps: np.ndarray | None = None
    hard_stop_plot_data: Any = None
    native_profile: Any = None

    @classmethod
    def from_payload(cls, payload) -> "BacktestPlotContext":
        return cls(
            hlcvs=np.asarray(payload.bundle.hlcvs),
            timestamps=np.asarray(payload.bundle.timestamps),
            hard_stop_plot_data=payload.hard_stop_plot_data,
            native_profile=getattr(payload, "rust_profile", None),
        )


def parse_disabled_plot_groups(value) -> set[str]:
    if value in (None, False, "", [], ()):
        return set()
    if value is True:
        return set(PLOT_GROUP_ALL)
    if isinstance(value, str):
        raw = value.strip()
        if not raw or raw.lower() in {"false", "none", "n", "no", "0"}:
            return set()
        tokens = [token.strip().lower() for token in raw.split(",") if token.strip()]
    elif isinstance(value, (list, tuple, set)):
        tokens = [str(token).strip().lower() for token in value if str(token).strip()]
    else:
        raise ValueError(f"invalid disable_plotting value type: {type(value).__name__}")

    disabled = set()
    for token in tokens:
        if token in {"true", "all", "y", "yes", "1"}:
            disabled.update(PLOT_GROUP_ALL)
        elif token == "summary":
            disabled.update(PLOT_GROUP_SUMMARY)
        elif token in PLOT_GROUP_ALL:
            disabled.add(token)
        else:
            raise ValueError(
                "disable_plotting must be one of all, summary, balance, twe, pnl, hard_stop, coin_fills"
            )
    return disabled


# Fallback stubs for test environments without full extension symbols
if not hasattr(pbr, "HlcvsBundle"):  # pragma: no cover

    class HlcvsBundle:
        pass

    pbr.HlcvsBundle = HlcvsBundle  # type: ignore

# on Windows this will pick the SelectorEventLoopPolicy
set_windows_event_loop_policy()


def aggregate_candles(candles_1m: np.ndarray, interval: int) -> np.ndarray:
    return aggregate_hlcvs(candles_1m, interval)


def _looks_like_bool_token(value: str) -> bool:
    if value is None:
        return False
    lowered = value.lower()
    return lowered in {"1", "0", "true", "false", "t", "f", "yes", "no", "y", "n"}


def _resolve_backtest_hsl(config, coin_policies):
    """Transport canonical v9 HSL policies without retired restart choices."""
    from config.hsl import native_hsl_policy

    mode = _resolve_backtest_hsl_signal_mode(config)
    return {
        "engine": "hsl",
        "mode": mode,
        "sides": [native_hsl_policy(config["bot"][side]["risk"]["hsl"]) for side in POSITION_SIDES],
        "portfolio": native_hsl_policy({key: deepcopy(value) for key, value in config["bot"]["portfolio"]["risk"]["hsl"].items()
                      if key != "scope"}) if mode == "portfolio" else None,
        "coins": {coin: [native_hsl_policy(policy) for policy in policies]
                  for coin, policies in coin_policies.items()} if mode == "coin" else {},
    }


def _resolve_backtest_hsl_signal_mode(config: dict) -> str:
    from config.hsl import native_hsl_mode

    return native_hsl_mode(require_config_value(config, "bot.portfolio.risk.hsl.scope"))


def _normalize_optional_bool_flag(argv: list[str], flag: str) -> list[str]:
    result: list[str] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == flag:
            next_token = argv[i + 1] if i + 1 < len(argv) else None
            if (
                next_token
                and not next_token.startswith("-")
                and not _looks_like_bool_token(next_token)
            ):
                result.append(f"{flag}=true")
                i += 1
                continue
        result.append(token)
        i += 1
    return result


def oj(*x):
    return os.path.join(*x)


def _split_symbol_parts(symbol: str):
    symbol = str(symbol or "")
    if not symbol:
        return "", "USD"
    if "/" in symbol:
        base, rest = symbol.split("/", 1)
    else:
        base, rest = symbol, ""
    if ":" in rest:
        quote = rest.split(":", 1)[0]
    elif rest:
        quote = rest
    elif ":" in symbol:
        base, quote = symbol.split(":", 1)
    else:
        quote = "USD"
    return base or symbol, quote or "USD"


def _float_or(value, default=0.0):
    try:
        if value is None:
            raise TypeError
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _int_or(value, default=0):
    try:
        if value is None:
            raise TypeError
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _backtest_market_settings_overrides(config: dict) -> dict:
    market_settings = config.get("backtest", {}).get("market_settings") or {}
    if not isinstance(market_settings, dict):
        raise TypeError("backtest.market_settings must be a dict")
    overrides = market_settings.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise TypeError("backtest.market_settings.overrides must be a dict")
    overrides_by_exchange = market_settings.get("overrides_by_exchange") or {}
    if not isinstance(overrides_by_exchange, dict):
        raise TypeError("backtest.market_settings.overrides_by_exchange must be a dict")
    normalized = {"global": {}, "by_exchange": {}}
    for coin, values in overrides.items():
        coin_key = normalize_backtest_coin(coin)
        if not coin_key:
            continue
        if not isinstance(values, dict):
            raise TypeError(f"backtest.market_settings.overrides.{coin} must be a dict")
        normalized["global"][coin_key] = deepcopy(values)
    for exchange, exchange_overrides in overrides_by_exchange.items():
        if not isinstance(exchange_overrides, dict):
            raise TypeError(
                f"backtest.market_settings.overrides_by_exchange.{exchange} must be a dict"
            )
        exchange_key = str(exchange)
        exchange_normalized = normalized["by_exchange"].setdefault(exchange_key, {})
        for coin, values in exchange_overrides.items():
            coin_key = normalize_backtest_coin(coin)
            if not coin_key:
                continue
            if not isinstance(values, dict):
                raise TypeError(
                    "backtest.market_settings.overrides_by_exchange."
                    f"{exchange}.{coin} must be a dict"
                )
            exchange_normalized[coin_key] = deepcopy(values)
    return normalized


def _apply_market_settings_override(
    coin: str,
    exchange: str,
    market_settings: dict,
    overrides: dict,
) -> dict:
    def find_override(mapping: dict, venue: str, field_name: str):
        direct_override = mapping.get(coin_key)
        if venue == "combined" or not (
            looks_like_exact_market_identifier(coin_key)
            or any(looks_like_exact_market_identifier(key) for key in mapping)
        ):
            return direct_override
        try:
            target_symbol = coin_to_symbol(coin_key, venue, verbose=False)
        except (MarketIdentifierExchangeMismatch, UnknownMarketIdentifier):
            return direct_override
        matches = [(coin_key, direct_override)] if direct_override is not None else []
        for identifier, override in mapping.items():
            if identifier == coin_key:
                continue
            try:
                override_symbol = coin_to_symbol(identifier, venue, verbose=False)
            except (MarketIdentifierExchangeMismatch, UnknownMarketIdentifier):
                continue
            if override_symbol == target_symbol:
                matches.append((identifier, override))
        if len(matches) > 1:
            first_override = matches[0][1]
            if any(override != first_override for _, override in matches[1:]):
                raise ValueError(
                    f"conflicting {field_name} keys resolve to {coin!r} on {venue}: "
                    f"{sorted(identifier for identifier, _ in matches)}"
                )
            return first_override
        return matches[0][1] if matches else None

    result = dict(market_settings)
    coin_key = normalize_backtest_coin(coin)
    entry_exchange = str(result.get("exchange") or exchange)
    global_override = find_override(
        overrides.get("global", {}),
        entry_exchange,
        "backtest.market_settings.overrides",
    )
    if global_override:
        result.update(deepcopy(global_override))
    exchange_override = find_override(
        overrides.get("by_exchange", {}).get(entry_exchange, {}),
        entry_exchange,
        f"backtest.market_settings.overrides_by_exchange.{entry_exchange}",
    )
    if exchange_override is None and str(exchange) != entry_exchange:
        exchange_override = find_override(
            overrides.get("by_exchange", {}).get(str(exchange), {}),
            str(exchange),
            f"backtest.market_settings.overrides_by_exchange.{exchange}",
        )
    if exchange_override:
        result.update(deepcopy(exchange_override))
    return result


def _effective_backtest_market_settings(
    config: dict,
    mss: dict,
    exchange: str,
    coins: list[str],
) -> dict[str, dict]:
    market_settings_overrides = _backtest_market_settings_overrides(config)
    return {
        coin: _apply_market_settings_override(
            coin,
            exchange,
            mss[coin],
            market_settings_overrides,
        )
        for coin in coins
    }


def _required_float(value, *, path: str) -> float:
    try:
        if value is None:
            raise TypeError
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{path} must be numeric, got {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{path} must be finite, got {value!r}")
    return result


def _market_settings_exchange(
    coin: str, payload_exchange: str, market_settings: dict
) -> str:
    return str(market_settings.get("exchange") or payload_exchange)


def _required_backtest_c_mult(
    value,
    *,
    coin: str,
    payload_exchange: str,
    market_settings: dict,
    warned: set[tuple[str, str, str]] | None = None,
) -> float:
    path = f"market settings {coin}.c_mult"
    if value is None:
        source_exchange = _market_settings_exchange(
            coin, payload_exchange, market_settings
        )
        coin_key = normalize_backtest_coin(coin)
        warning_key = (str(payload_exchange), source_exchange, coin_key)
        if warned is None or warning_key not in warned:
            if warned is not None:
                warned.add(warning_key)
            logging.warning(
                "[backtest] %s missing for exchange=%s payload_exchange=%s; "
                "defaulting to c_mult=1.0 for this backtest only. Wrong c_mult can distort "
                "notional, PnL, fees, min-cost sizing, wallet exposure, and forager volume "
                "selection. To set the historical value, configure "
                "backtest.market_settings.overrides.%s.c_mult or "
                "backtest.market_settings.overrides_by_exchange.%s.%s.c_mult.",
                path,
                source_exchange,
                payload_exchange,
                coin_key,
                source_exchange,
                coin_key,
            )
        return 1.0
    return _required_float(value, path=path)


def _build_coin_metadata_entries(
    coins_order,
    exchange,
    mss,
    first_valid_indices,
    last_valid_indices,
    warmup_minutes,
    trade_start_indices,
    coin_column_indices=None,
):
    entries = []
    for idx, coin in enumerate(coins_order):
        entry = mss.get(coin, {}) if isinstance(mss, dict) else {}
        symbol = str(entry.get("symbol", coin))
        base_from_symbol, quote_from_symbol = _split_symbol_parts(symbol)
        coin_shorthand = entry.get("coin") or entry.get("base") or base_from_symbol
        entry_exchange = entry.get("exchange") or exchange
        maker_fee_fraction = entry.get("maker_fee")
        if maker_fee_fraction is None:
            maker_fee_fraction = entry.get("maker")
        taker_fee_fraction = entry.get("taker_fee")
        if taker_fee_fraction is None:
            taker_fee_fraction = entry.get("taker")
        entries.append(
            {
                "index": (
                    int(coin_column_indices[idx])
                    if coin_column_indices is not None
                    else idx
                ),
                "symbol": symbol,
                "coin": coin_shorthand,
                "exchange": entry_exchange,
                "quote": entry.get("quote") or quote_from_symbol,
                "base": entry.get("base") or base_from_symbol,
                "qty_step": _float_or(entry.get("qty_step")),
                "price_step": _float_or(entry.get("price_step")),
                "min_qty": _float_or(entry.get("min_qty")),
                "min_cost": _float_or(entry.get("min_cost")),
                "c_mult": _float_or(entry.get("c_mult"), 1.0),
                "maker_fee_fraction": _float_or(maker_fee_fraction),
                "taker_fee_fraction": _float_or(taker_fee_fraction),
                "first_valid_index": _int_or(first_valid_indices[idx]),
                "last_valid_index": _int_or(last_valid_indices[idx]),
                "warmup_minutes": _int_or(warmup_minutes[idx]),
                "trade_start_index": _int_or(trade_start_indices[idx]),
            }
        )
    return entries


def _market_fee_fraction_for_backtest(mss: dict, coin: str, fee_kind: str) -> float:
    """Adapt existing exchange/cache fee keys without changing their precedence."""
    entry = mss.get(coin, {}) if isinstance(mss, dict) else {}
    if fee_kind == "maker":
        raw_fee = entry.get("maker_fee", entry.get("maker"))
    elif fee_kind == "taker":
        raw_fee = entry.get("taker_fee", entry.get("taker"))
    else:
        raise ValueError(f"unsupported backtest fee kind {fee_kind!r}")
    if raw_fee is None:
        raise ValueError(f"missing {fee_kind} fee for backtest coin {coin}")
    fee = float(raw_fee)
    if not math.isfinite(fee):
        raise ValueError(
            f"non-finite {fee_kind} fee for backtest coin {coin}: {raw_fee}"
        )
    return fee


def _resolve_backtest_fee_fractions(
    *,
    coins: Sequence[str],
    mss: dict,
    fee_kind: str,
    override_value: Any,
) -> tuple[float, dict[str, float]]:
    if override_value is not None:
        fee = float(override_value)
        if not math.isfinite(fee):
            raise ValueError(
                f"backtest.{fee_kind}_fee_override_fraction must be finite, got {override_value}"
            )
        return fee, {coin: fee for coin in coins}
    fees = {coin: _market_fee_fraction_for_backtest(mss, coin, fee_kind) for coin in coins}
    if not fees:
        raise ValueError(f"cannot resolve {fee_kind} fee without backtest coins")
    return max(fees.values()), fees


def _as_c_contiguous_native_array(arr, dtype):
    dtype = np.dtype(dtype)
    out = np.asarray(arr)
    if out.dtype == dtype and out.flags.c_contiguous:
        return out
    return np.ascontiguousarray(out, dtype=dtype)


def _build_hlcvs_bundle(
    hlcvs,
    btc_usd_prices,
    timestamps,
    exchange,
    mss,
    coins_order,
    first_valid_indices,
    last_valid_indices,
    warmup_minutes,
    trade_start_indices,
    bundle_meta_base: dict,
    *,
    coin_indices: list[int] | None = None,
    selection=None,
) -> pbr.HlcvsBundle:
    active_coin_indices = None
    if coin_indices is not None:
        if len(coin_indices) != len(coins_order):
            raise ValueError(
                f"coin_indices length ({len(coin_indices)}) does not match coins ({len(coins_order)})"
            )
        n_coins = int(hlcvs.shape[1])
        active_coin_indices = [int(idx) for idx in coin_indices]
        if len(set(active_coin_indices)) != len(active_coin_indices):
            raise ValueError("coin_indices must not contain duplicates")
        for idx in active_coin_indices:
            if idx < 0 or idx >= n_coins:
                raise ValueError(
                    f"coin index {idx} outside hlcvs coin dimension {n_coins}"
                )

    def _rss_mb() -> float | None:
        try:
            import resource as _resource
        except Exception:
            return None
        try:
            rss_kb = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
            # Linux reports in KB, macOS in bytes.
            if sys.platform == "darwin":
                return rss_kb / (1024**2)
            return rss_kb / 1024
        except Exception:
            return None

    rss_before = _rss_mb()
    logger = logging.getLogger(__name__)
    if hasattr(logger, "trace"):
        logger.trace(
            "Build bundle | pid=%s hlcvs_shape=%s coins=%d subset=%s rss_mb=%s",
            os.getpid(),
            getattr(hlcvs, "shape", None),
            len(coins_order),
            active_coin_indices is not None,
            f"{rss_before:.1f}" if rss_before is not None else "na",
        )
    hlcvs_arr = _as_c_contiguous_native_array(hlcvs, np.float64)
    btc_arr = _as_c_contiguous_native_array(btc_usd_prices, np.float64)
    if timestamps is None:
        timestamps_arr = np.arange(hlcvs_arr.shape[0], dtype=np.int64)
    else:
        timestamps_arr = _as_c_contiguous_native_array(timestamps, np.int64)
    coin_meta_entries = _build_coin_metadata_entries(
        coins_order,
        exchange,
        mss,
        first_valid_indices,
        last_valid_indices,
        warmup_minutes,
        trade_start_indices,
        coin_column_indices=active_coin_indices,
    )
    bundle_meta = {**bundle_meta_base, "coins": coin_meta_entries}
    if active_coin_indices is not None:
        bundle_meta["active_coin_indices"] = active_coin_indices
    rss_after = _rss_mb()
    if hasattr(logger, "trace"):
        logger.trace(
            "Build bundle done | pid=%s rss_mb=%s",
            os.getpid(),
            f"{rss_after:.1f}" if rss_after is not None else "na",
        )
    if selection is not None:
        values = selection.values
        if active_coin_indices is not None:
            values = np.zeros((len(values), hlcvs_arr.shape[1]), dtype=np.uint8)
            values[:, active_coin_indices] = selection.values
        return pbr.HlcvsBundle(hlcvs_arr, btc_arr, timestamps_arr, bundle_meta,
                               values, selection.rows)
    return pbr.HlcvsBundle(hlcvs_arr, btc_arr, timestamps_arr, bundle_meta)


_HLCVS_VALIDATION_TARGET_CHUNK_BYTES = 64 * 1024 * 1024


def _aligned_interval_tail_geometry(
    end: int,
    n_rows: int,
    *,
    prepared_interval: int = 1,
    data_interval: int = 1,
    first_ts_ms: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(offset_bars, total_bars, last_bar)`` matching ``align_and_aggregate_hlcvs``."""
    interval = max(1, int(prepared_interval))
    if int(data_interval) == interval or interval <= 1:
        total_bars = int(n_rows)
        last_bar = min(int(end), total_bars - 1) if total_bars > 0 else -1
        return 0, total_bars, last_bar
    offset_bars = 0
    if first_ts_ms is not None:
        interval_ms = interval * 60_000
        remainder = int(first_ts_ms) % interval_ms
        if remainder != 0:
            offset_bars = int((interval_ms - remainder) // 60_000)
    aligned_rows = max(0, int(n_rows) - offset_bars)
    total_bars = aligned_rows // interval
    if total_bars <= 0:
        return offset_bars, 0, -1
    last_idx_1m = int(end) - offset_bars
    if last_idx_1m < 0:
        return offset_bars, total_bars, -1
    last_idx_1m = min(last_idx_1m, aligned_rows - 1)
    last_bar = min(((last_idx_1m + 1) // interval) - 1, total_bars - 1)
    return offset_bars, total_bars, last_bar


def _validate_hlcvs_valid_windows(
    hlcvs,
    timestamps,
    coins_order,
    first_valid_indices,
    last_valid_indices,
    *,
    coin_indices: list[int] | None = None,
    target_chunk_bytes: int = _HLCVS_VALIDATION_TARGET_CHUNK_BYTES,
    allow_internal_nan_gaps: bool = False,
    candle_interval_minutes: int = 1,
) -> None:
    hlcvs_arr = np.asarray(hlcvs)
    if hlcvs_arr.ndim != 3 or hlcvs_arr.shape[2] < 4:
        raise ValueError(
            "invalid HLCV payload shape for backtest validation: "
            f"expected (rows, coins, >=4), got {hlcvs_arr.shape}"
        )
    n_rows, n_cols = hlcvs_arr.shape[:2]
    timestamps_arr = np.asarray(timestamps) if timestamps is not None else None
    hlcv_fields = ("high", "low", "close", "volume")
    active_columns = (
        [int(idx) for idx in coin_indices]
        if coin_indices is not None
        else list(range(len(coins_order)))
    )
    if len(active_columns) != len(coins_order):
        raise ValueError(
            f"coin_indices length ({len(active_columns)}) does not match coins ({len(coins_order)})"
        )

    valid_windows: list[tuple[int, int, int]] = []
    for payload_idx, coin in enumerate(coins_order):
        if payload_idx >= len(first_valid_indices) or payload_idx >= len(
            last_valid_indices
        ):
            raise ValueError(
                f"missing valid-window metadata for backtest coin {coin} index {payload_idx}"
            )
        col = int(active_columns[payload_idx])
        if col < 0 or col >= n_cols:
            raise ValueError(f"coin index {col} outside hlcvs coin dimension {n_cols}")
        start = int(first_valid_indices[payload_idx])
        end = int(last_valid_indices[payload_idx])
        if start > end:
            valid_windows.append((col, 1, 0))
            continue
        start = max(0, start)
        end = min(n_rows - 1, end)
        valid_windows.append((col, start, end))

    if allow_internal_nan_gaps:
        prepared_interval_float = float(candle_interval_minutes)
        if not prepared_interval_float.is_integer() or prepared_interval_float < 1.0:
            raise ValueError(
                "candle_interval_minutes must be a positive integer before "
                f"GPU gap validation, got {candle_interval_minutes!r}"
            )
        prepared_interval = int(prepared_interval_float)
        data_interval = 1
        first_ts_ms = (
            int(timestamps_arr[0])
            if timestamps_arr is not None and len(timestamps_arr) > 0
            else None
        )
        if timestamps_arr is not None and len(timestamps_arr) >= 2:
            if int(timestamps_arr[1]) - int(timestamps_arr[0]) == prepared_interval * 60_000:
                data_interval = prepared_interval
        one_day_bars = (24 * 60) // max(1, prepared_interval)
        for payload_idx, (col, start, end) in enumerate(valid_windows):
            if start <= end and bool(np.isnan(hlcvs_arr[start, col, :3]).all()):
                raise ValueError(
                    "all-NaN H/L/C is not allowed at a first-valid boundary: "
                    f"coin={coins_order[payload_idx]} payload_index={payload_idx} "
                    f"source_column={col} first_valid_index={start} rows={n_rows}"
                )
            if start <= end:
                offset_bars, total_bars, last_bar = _aligned_interval_tail_geometry(
                    end,
                    n_rows,
                    prepared_interval=prepared_interval,
                    data_interval=data_interval,
                    first_ts_ms=first_ts_ms,
                )
                if last_bar >= 0 and (total_bars - 1 - last_bar) > one_day_bars:
                    if data_interval == prepared_interval or prepared_interval <= 1:
                        endpoint_invalid = bool(np.isnan(hlcvs_arr[end, col, :3]).all())
                    else:
                        bar_start = offset_bars + last_bar * prepared_interval
                        bucket_hlc = hlcvs_arr[bar_start : min(n_rows, bar_start + prepared_interval), col, :3]
                        gap_rows = np.isnan(bucket_hlc).all(axis=1)
                        float32_max = float(np.finfo(np.float32).max)
                        zero_floor = (
                            float(np.nextafter(np.float32(0.0), np.float32(1.0), dtype=np.float32)) / 2.0
                        )
                        malformed_rows = (
                            ~np.isfinite(bucket_hlc)
                            | (bucket_hlc <= zero_floor)
                            | (bucket_hlc > float32_max)
                        ).any(axis=1) & ~gap_rows
                        endpoint_invalid = bool(gap_rows.all() or malformed_rows.any())
                    if endpoint_invalid:
                        raise ValueError(
                            "all-NaN H/L/C is not allowed at a forced-delist endpoint: "
                            f"coin={coins_order[payload_idx]} payload_index={payload_idx} "
                            f"source_column={col} last_valid_index={end} rows={n_rows} "
                            f"candle_interval_minutes={prepared_interval}"
                        )

    column_events: dict[int, dict[int, int]] = {}
    for col, start, end in valid_windows:
        if start > end:
            continue
        for row, delta in ((start, 1), (end + 1, -1)):
            row_events = column_events.setdefault(row, {})
            row_events[col] = row_events.get(col, 0) + delta

    scan_segments: list[tuple[int, int, tuple[int, ...]]] = []
    active_column_counts: dict[int, int] = {}
    event_rows = sorted(column_events)
    for event_idx, segment_start in enumerate(event_rows[:-1]):
        for col, delta in column_events[segment_start].items():
            next_count = active_column_counts.get(col, 0) + delta
            if next_count:
                active_column_counts[col] = next_count
            else:
                active_column_counts.pop(col, None)
        segment_end = event_rows[event_idx + 1]
        if active_column_counts and segment_start < segment_end:
            scan_segments.append(
                (segment_start, segment_end, tuple(sorted(active_column_counts)))
            )

    itemsize = int(hlcvs_arr.dtype.itemsize)
    planned_scan_bytes = sum(
        (segment_end - segment_start) * len(segment_columns) * 4 * itemsize
        for segment_start, segment_end, segment_columns in scan_segments
    )
    chunk_count = 0
    first_bad_rows: list[int | None] = [None] * len(coins_order)
    validation_t0 = time.perf_counter()
    logging.info(
        "[hlcvs] valid-window validation start rows=%d coins=%d segments=%d "
        "scan_bytes=%d target_chunk_bytes=%d",
        n_rows,
        len(coins_order),
        len(scan_segments),
        planned_scan_bytes,
        int(target_chunk_bytes),
    )
    for segment_start, segment_end, segment_columns in scan_segments:
        row_bytes = max(1, int(len(segment_columns) * 4 * itemsize))
        chunk_rows = max(1, int(target_chunk_bytes) // row_bytes)
        first_column = segment_columns[0]
        last_column = segment_columns[-1]
        columns_are_contiguous = len(segment_columns) == last_column - first_column + 1
        column_offsets = (
            {col: col - first_column for col in segment_columns}
            if columns_are_contiguous
            else {col: offset for offset, col in enumerate(segment_columns)}
        )
        column_indices = (
            None
            if columns_are_contiguous
            else np.asarray(segment_columns, dtype=np.intp)
        )
        for chunk_start in range(segment_start, segment_end, chunk_rows):
            chunk_end = min(segment_end, chunk_start + chunk_rows)
            if columns_are_contiguous:
                chunk_values = hlcvs_arr[
                    chunk_start:chunk_end, first_column : last_column + 1, :4
                ]
            else:
                chunk_values = hlcvs_arr[chunk_start:chunk_end, :, :4][
                    :, column_indices, :
                ]
            finite_fields = np.isfinite(chunk_values)
            finite_hlc = finite_fields[:, :, :3]
            # Exact Rust treats a declared-range row whose complete H/L/C
            # triple is NaN as non-tradable portfolio time. Preserve that
            # intentional gap, while continuing to reject infinities,
            # partially invalid prices, and non-finite volume on otherwise
            # valid rows.
            finite_by_row_coin = finite_hlc.all(axis=2) & finite_fields[:, :, 3]
            if allow_internal_nan_gaps:
                finite_by_row_coin |= np.isnan(chunk_values[:, :, :3]).all(axis=2)
            chunk_count += 1
            for payload_idx, (col, start, end) in enumerate(valid_windows):
                if first_bad_rows[payload_idx] is not None or start > end:
                    continue
                overlap_start = max(start, chunk_start)
                overlap_end = min(end + 1, chunk_end)
                if overlap_start >= overlap_end:
                    continue
                finite = finite_by_row_coin[
                    overlap_start - chunk_start : overlap_end - chunk_start,
                    column_offsets[col],
                ]
                if finite.all():
                    continue
                first_bad_rows[payload_idx] = overlap_start + int(
                    np.flatnonzero(~finite)[0]
                )

    for payload_idx, coin in enumerate(coins_order):
        bad_row = first_bad_rows[payload_idx]
        if bad_row is None:
            continue
        col, start, end = valid_windows[payload_idx]
        bad_fields = np.flatnonzero(~np.isfinite(hlcvs_arr[bad_row, col, :4]))
        bad_field = int(bad_fields[0])
        bad_value = float(hlcvs_arr[bad_row, col, int(bad_field)])
        if timestamps_arr is not None and bad_row < len(timestamps_arr):
            ts_context = f" timestamp_ms={int(timestamps_arr[bad_row])}"
        else:
            ts_context = ""
        raise ValueError(
            "non-finite HLCV value inside valid backtest window: "
            f"coin={coin} payload_index={payload_idx} source_column={col} "
            f"k={bad_row}{ts_context} field={hlcv_fields[int(bad_field)]} value={bad_value} "
            f"valid_window={start}..{end}"
        )

    validation_elapsed = time.perf_counter() - validation_t0
    logging.info(
        "[hlcvs] valid-window validation done rows=%d coins=%d segments=%d chunks=%d "
        "scan_bytes=%d elapsed_s=%.1f "
        "throughput_mib_s=%.1f",
        n_rows,
        len(coins_order),
        len(scan_segments),
        chunk_count,
        planned_scan_bytes,
        validation_elapsed,
        float(planned_scan_bytes) / (1024.0**2) / max(validation_elapsed, 1e-9),
    )


def _validate_hlcvs_valid_windows_from_mss(
    hlcvs,
    timestamps,
    coins,
    mss,
    *,
    allow_internal_nan_gaps: bool = False,
    candle_interval_minutes: int = 1,
) -> None:
    first_valid_indices = []
    last_valid_indices = []
    for coin in coins:
        meta = mss.get(coin, {}) if isinstance(mss, dict) else {}
        first_valid_indices.append(int(meta["first_valid_index"]))
        last_valid_indices.append(int(meta["last_valid_index"]))
    _validate_hlcvs_valid_windows(
        hlcvs,
        timestamps,
        coins,
        first_valid_indices,
        last_valid_indices,
        allow_internal_nan_gaps=allow_internal_nan_gaps,
        candle_interval_minutes=candle_interval_minutes,
    )


@dataclass
class BacktestExecutionSettings:
    market_orders_allowed: bool
    market_order_near_touch_fraction: float
    market_order_slippage_fraction: float
    limit_order_fill_buffer_fraction: float
    realized_loss_memory_ema_span_minutes: float
    loss_gate_enabled: bool
    loss_gate_max_drawdown_fraction: float | None


@dataclass
class BacktestPayload:
    """Container for everything needed to run a backtest via the Rust engine."""

    bundle: Any
    bot_params_list: list
    strategy_params_list: list
    exchange_params: list
    backtest_params: dict
    execution_settings: BacktestExecutionSettings | None = None
    hard_stop_plot_data: dict | None = None
    rust_profile: dict | None = None


def build_backtest_payload(
    hlcvs,
    mss,
    config: dict,
    exchange: str,
    btc_usd_prices,
    timestamps=None,
    *,
    coin_indices: list[int] | None = None,
    metrics_only: bool = False,
    metric_requests: Sequence[str] | None = None,
    runtime_config: dict | None = None,
    execution_settings: BacktestExecutionSettings | None = None,
    selection=None,
) -> BacktestPayload:
    """
    Assemble the bundle, bot params, and metadata needed to execute a backtest.
    """

    from config.hsl import require_runtime_support

    require_runtime_support(config, supported_modes=("coin", "position_side", "portfolio"))
    if runtime_config is not None:
        require_runtime_support(
            runtime_config, supported_modes=("coin", "position_side", "portfolio")
        )
    if runtime_config is None:
        runtime_config = compile_runtime_config(
            config, runtime="backtest", record_step=False
        )
    if execution_settings is None:
        execution_settings = get_backtest_execution_settings(
            runtime_config, is_runtime_compiled=True
        )
    (
        bot_params_list,
        strategy_params_list,
        exchange_params,
        backtest_params,
    ) = prep_backtest_args(
        runtime_config,
        mss,
        exchange,
        execution_settings=execution_settings,
        is_runtime_compiled=True,
        metrics_only=metrics_only,
    )
    backtest_params = dict(backtest_params)
    if metric_requests is None and metrics_only:
        from config.scoring import extract_objective_specs
        from config.limits import normalize_limit_entries
        metric_requests = [spec.metric for spec in extract_objective_specs(config)]
        metric_requests.extend(entry["metric"] for entry in normalize_limit_entries(
            config.get("optimize", {}).get("limits", [])) if entry.get("enabled", True))
    if metric_requests is not None:
        from config.metrics import metric_base_name, validate_core_metric_requests
        requests = sorted({metric_base_name(name) for name in metric_requests})
        validate_core_metric_requests(config, requests)
        backtest_params["metric_requests"] = requests
    coins_order = backtest_params.get("coins", [])
    effective_mss = _effective_backtest_market_settings(
        runtime_config,
        mss,
        exchange,
        coins_order,
    )

    # Read candle interval from config (default to 1m)
    candle_interval = config.get("backtest", {}).get("candle_interval_minutes", 1)
    if isinstance(candle_interval, numbers.Real):
        candle_interval_float = float(candle_interval)
        if not candle_interval_float.is_integer():
            raise ValueError(
                "candle_interval_minutes must be an integer number of minutes, "
                f"got {candle_interval!r}"
            )
        candle_interval = int(candle_interval_float)
    else:
        raise TypeError(
            "candle_interval_minutes must be an integer number of minutes, "
            f"got {type(candle_interval).__name__}"
        )
    if candle_interval < 1:
        raise ValueError(f"candle_interval_minutes must be >= 1, got {candle_interval}")
    backtest_params["candle_interval_minutes"] = candle_interval
    meta = mss.get("__meta__", {}) if isinstance(mss, dict) else {}
    data_interval = int(meta.get("data_interval_minutes", 1) or 1)
    offset_bars = int(meta.get("candle_interval_offset_bars", 0) or 0)
    if data_interval < 1:
        data_interval = 1
    if candle_interval == 1 and data_interval != 1:
        raise ValueError(
            f"Input data is already aggregated at {data_interval}m but candle_interval_minutes=1"
        )
    if data_interval != 1 and data_interval != candle_interval:
        raise ValueError(
            f"Input data interval {data_interval} does not match candle_interval_minutes={candle_interval}"
        )

    # Aggregate candles if using coarser interval and data is still 1m
    if candle_interval > 1 and data_interval == 1:
        n_before = hlcvs.shape[0]
        hlcvs, timestamps, btc_usd_prices, offset_bars = align_and_aggregate_hlcvs(
            hlcvs,
            timestamps,
            btc_usd_prices,
            candle_interval,
        )
        logging.debug(
            "[backtest] aggregated %dm candles: %d bars -> %d bars (trimmed %d for alignment)",
            candle_interval,
            n_before,
            hlcvs.shape[0],
            offset_bars,
        )

    # Inject first timestamp (ms) into backtest params; default to 0 if unknown
    try:
        first_ts_ms = (
            int(timestamps[0])
            if (timestamps is not None and len(timestamps) > 0)
            else 0
        )
    except Exception:
        first_ts_ms = 0

    # Ensure timestamp alignment for aggregated data
    if candle_interval > 1 and first_ts_ms > 0:
        interval_ms = candle_interval * 60_000
        remainder = first_ts_ms % interval_ms
        if remainder != 0:
            raise ValueError(
                f"First timestamp {first_ts_ms} is not aligned to {candle_interval}m interval"
            )
    backtest_params["first_timestamp_ms"] = first_ts_ms

    total_steps = hlcvs.shape[0]
    source_steps_1m = total_steps * (candle_interval if candle_interval > 1 else 1)
    bundle_meta = mss.get("__meta__", {}) if isinstance(mss, dict) else {}
    candidate_start = bundle_meta.get(
        "effective_requested_start_ts",
        bundle_meta.get(
            "requested_start_ts", require_config_value(config, "backtest.start_date")
        ),
    )
    try:
        if isinstance(candidate_start, str):
            requested_start_ts = int(date_to_ts(candidate_start))
        else:
            requested_start_ts = int(candidate_start)
    except Exception:
        requested_start_ts = int(
            date_to_ts(require_config_value(config, "backtest.start_date"))
        )
    backtest_params["requested_start_timestamp_ms"] = requested_start_ts
    requested_start_idx = 0
    if timestamps is not None and len(timestamps) > 0:
        try:
            requested_start_idx = int(
                np.searchsorted(np.asarray(timestamps), requested_start_ts, side="left")
            )
        except Exception:
            interval_ms = max(1, candle_interval) * 60_000
            requested_start_idx = int(
                math.ceil((requested_start_ts - first_ts_ms) / interval_ms)
            )
        requested_start_idx = max(0, min(total_steps, requested_start_idx))

    warmup_map = compute_per_coin_warmup_minutes(
        config, for_trade_activation=True, include_rms=False
    )
    default_warm = int(warmup_map.get("__default__", 0))
    global_warmup_minutes = compute_backtest_warmup_minutes(
        config, for_trade_activation=True, include_rms=False
    )
    # RMS readiness belongs to each consuming Rust side/order branch; it must
    # not delay other sides or coins through shared activation metadata.
    partial_initial_universe = False
    if selection is not None and config["backtest"].get("organillo_csv") is None:
        raise ValueError("Organillo prepared eligibility requires backtest.organillo_csv")
    if config["backtest"].get("organillo_csv") is not None:
        if selection is None:
            from organillo import prepare_selection
            selection = prepare_selection(config, coins_order, timestamps)
        from organillo import validate_buffers
        validate_buffers(selection.values, selection.rows, len(timestamps), len(coins_order))
        expected_hash = config["backtest"].get("organillo_sha256")
        if expected_hash is not None and selection.sha256 != expected_hash:
            raise ValueError("Organillo prepared eligibility SHA-256 differs from the configured input; prepare again")
        first_operational = min(requested_start_idx, len(timestamps) - 1)
        initial_members = selection.values[selection.rows[first_operational]]
        # Keep the established all-ones path exact. Only a partial historical
        # universe needs its future-only warmup contributions removed.
        partial_initial_universe = not np.all(initial_members)
        if partial_initial_universe:
            global_warmup_minutes = max((int(warmup_map.get(coin, default_warm))
                for i, coin in enumerate(coins_order) if initial_members[i]), default=1)
    first_valid_indices = []
    last_valid_indices = []
    warmup_minutes = []
    trade_start_indices = []
    for idx, coin in enumerate(coins_order):
        coin_meta = mss.get(coin, {}) if isinstance(mss, dict) else {}
        # Metadata indices are based on 1m candles; adjust for aggregated interval
        first_idx_1m = int(coin_meta.get("first_valid_index", 0)) - offset_bars
        last_idx_1m = (
            int(coin_meta.get("last_valid_index", source_steps_1m - 1)) - offset_bars
        )
        if first_idx_1m < 0:
            first_idx_1m = 0
        if last_idx_1m < 0:
            last_idx_1m = 0
        if first_idx_1m >= source_steps_1m:
            first_idx_1m = source_steps_1m
        if last_idx_1m >= source_steps_1m:
            last_idx_1m = source_steps_1m - 1
        if candle_interval > 1:
            first_idx = int(math.ceil(first_idx_1m / candle_interval))
            last_idx = int(((last_idx_1m + 1) // candle_interval) - 1)
        else:
            first_idx = int(first_idx_1m)
            last_idx = int(last_idx_1m)
        if first_idx >= total_steps:
            first_idx = total_steps
        if last_idx >= total_steps:
            last_idx = total_steps - 1
        if last_idx < 0:
            first_idx = total_steps
            last_idx = 0
        first_valid_indices.append(first_idx)
        last_valid_indices.append(last_idx)
        # Only producer-tagged history budgets may be replaced with a local
        # activation budget. Optimizer activation stamps and untyped external
        # metadata remain authoritative, independent of candidate RMS settings.
        coin_global_warm = global_warmup_minutes
        if partial_initial_universe:
            coin_global_warm = int(warmup_map.get(coin, default_warm))
        activation_warm = max(int(warmup_map.get(coin, default_warm)), coin_global_warm)
        metadata_warm = int(coin_meta.get("warmup_minutes", warmup_map.get(coin, default_warm)))
        if coin_meta.get("warmup_minutes_source") == "history":
            metadata_warm = activation_warm
        warm = max(metadata_warm, int(coin_global_warm))
        warmup_minutes.append(warm)
        # trade_start_idx is in candle units, adjust warm from minutes to candle periods
        warm_bars = (
            int(math.ceil(warm / candle_interval)) if candle_interval > 1 else int(warm)
        )
        if first_idx > last_idx:
            trade_idx = max(first_idx, requested_start_idx)
        elif requested_start_idx > last_idx:
            trade_idx = requested_start_idx
        else:
            trade_idx = min(last_idx, max(first_idx + warm_bars, requested_start_idx))
        trade_start_indices.append(trade_idx)
    backtest_params["first_valid_indices"] = first_valid_indices
    backtest_params["last_valid_indices"] = last_valid_indices
    backtest_params["warmup_minutes"] = warmup_minutes
    backtest_params["trade_start_indices"] = trade_start_indices
    if candle_interval > 1:
        global_warmup_bars = int(math.ceil(global_warmup_minutes / candle_interval))
    else:
        global_warmup_bars = int(global_warmup_minutes)
    # Set only for the zero-budget adverse-RMS adjustment. A positive budget
    # that itself equals one bar does not set the marker.
    from config.entry_cooldown import ADVERSE_RMS_WARMUP_FLOOR_KEY

    adverse_rms_warmup_floor = False
    if global_warmup_bars == 0:
        from config.entry_cooldown import uses_adverse_rms
        if any(
            p["entry_eligible"] and p["n_positions"] > 0
            and p["total_wallet_exposure_limit_ratio"] > 0 and uses_adverse_rms(p)
            for pair in bot_params_list for p in pair.values()
        ):
            # Python has explicitly calculated a zero non-RMS activation budget.
            # Send Rust's minimum active budget rather than its automatic sentinel.
            global_warmup_bars = 1
            adverse_rms_warmup_floor = True
    backtest_params["global_warmup_bars"] = global_warmup_bars
    backtest_params.pop(ADVERSE_RMS_WARMUP_FLOOR_KEY, None)
    if adverse_rms_warmup_floor:
        backtest_params[ADVERSE_RMS_WARMUP_FLOOR_KEY] = True

    warmup_requested = int(
        bundle_meta.get(
            "warmup_minutes_requested", compute_backtest_warmup_minutes(config)
        )
    )
    if "warmup_minutes_provided" in bundle_meta:
        warmup_provided = int(bundle_meta["warmup_minutes_provided"])
    elif timestamps is not None and len(timestamps) > 0:
        warmup_provided = max(0, (requested_start_ts - int(timestamps[0])) // 60_000)
    else:
        warmup_provided = warmup_requested

    if timestamps is not None and len(timestamps) > 0:
        effective_start_ts = int(timestamps[0])
    else:
        effective_start_ts = 0

    bundle_meta_base = {
        "requested_start_timestamp_ms": requested_start_ts,
        "effective_start_timestamp_ms": effective_start_ts,
        "warmup_minutes_requested": warmup_requested,
        "warmup_minutes_provided": warmup_provided,
    }

    bundle = _build_hlcvs_bundle(
        hlcvs,
        btc_usd_prices,
        timestamps,
        exchange,
        effective_mss,
        coins_order,
        first_valid_indices,
        last_valid_indices,
        warmup_minutes,
        trade_start_indices,
        bundle_meta_base,
        coin_indices=coin_indices,
        selection=selection,
    )

    if coin_indices is not None:
        backtest_params["active_coin_indices"] = [int(idx) for idx in coin_indices]

    return BacktestPayload(
        bundle=bundle,
        bot_params_list=bot_params_list,
        strategy_params_list=strategy_params_list,
        exchange_params=exchange_params,
        backtest_params=backtest_params,
        execution_settings=execution_settings,
    )


def execute_backtest(payload: BacktestPayload, config: dict):
    """
    Execute a prepared backtest payload and expand the resulting analysis.
    """

    from config.entry_cooldown import ADVERSE_RMS_WARMUP_FLOOR_KEY

    execution_params = dict(payload.backtest_params)
    execution_params.pop(ADVERSE_RMS_WARMUP_FLOOR_KEY, None)
    execution_params["profile"] = not execution_params.get("metrics_only", False)
    backtest_result = pbr.run_backtest_bundle(
        payload.bundle,
        payload.bot_params_list,
        payload.strategy_params_list,
        payload.exchange_params,
        execution_params,
    )
    if len(backtest_result) != 4:
        raise ValueError("run_backtest_bundle must return the versioned four-value core result")
    fills, equities_array, analysis_core, hard_stop_plot_data = backtest_result
    analysis = decode_core_analysis(analysis_core)

    rust_profile = {}
    if isinstance(hard_stop_plot_data, dict):
        profile_value = hard_stop_plot_data.get("_rust_profile")
        if isinstance(profile_value, dict):
            rust_profile = dict(profile_value)
    payload.rust_profile = rust_profile

    payload.hard_stop_plot_data = dict(hard_stop_plot_data or {})
    payload.hard_stop_plot_data.pop("_rust_profile", None)
    if payload.backtest_params.get("metrics_only", False):
        payload.hard_stop_plot_data = {}
        return None, None, analysis

    equities_array = np.asarray(equities_array)
    if bool(analysis.get("liquidated", False)):
        final_equity_usd = (
            float(equities_array[-1, 1]) if equities_array.size else float("nan")
        )
        logging.debug(
            "Backtest liquidated early | final_equity_usd=%.6f | equity_floor_fraction=%.6f",
            final_equity_usd,
            float(
                get_optional_config_value(
                    config, "backtest.equity_floor_fraction", 0.05
                )
                or 0.0
            ),
        )
    return fills, equities_array, analysis


def subset_backtest_payload(
    payload: BacktestPayload,
    *,
    coin_indices: Sequence[int] | None = None,
    coin_symbols: Iterable[str] | None = None,
) -> BacktestPayload:
    """
    Return a new payload sliced down to a subset of coins.

    Args:
        payload: Source payload produced by build_backtest_payload.
        coin_indices: Ordered iterable of integer positions to keep.
        coin_symbols: Optional iterable of symbol strings (either full symbol or shorthand coin).
    """

    if coin_indices is None and coin_symbols is None:
        raise ValueError("Provide either coin_indices or coin_symbols when subsetting.")

    bundle_meta = payload.bundle.meta
    coins_meta = bundle_meta["coins"]

    if coin_symbols is not None:
        requested = {str(sym) for sym in coin_symbols}
        lookup = {}
        for pos, coin in enumerate(coins_meta):
            lookup.setdefault(coin["symbol"], pos)
            lookup.setdefault(coin.get("coin"), pos)
        selected_positions = []
        for sym in requested:
            if sym not in lookup:
                raise ValueError(f"Coin symbol '{sym}' not present in payload.")
            selected_positions.append(lookup[sym])
        selected_positions.sort()
    else:
        selected_positions = [int(idx) for idx in coin_indices]
        for idx in selected_positions:
            if idx < 0 or idx >= len(coins_meta):
                raise ValueError(f"Coin index {idx} outside valid range.")

    source_columns = [
        int(coins_meta[pos].get("index", pos)) for pos in selected_positions
    ]
    hlcvs_np = np.asarray(payload.bundle.hlcvs)
    subset_hlcvs = np.ascontiguousarray(
        hlcvs_np[:, source_columns, :], dtype=np.float64
    )
    btc_np = _as_c_contiguous_native_array(payload.bundle.btc_usd, np.float64)
    ts_np = _as_c_contiguous_native_array(payload.bundle.timestamps, np.int64)

    new_meta = deepcopy(bundle_meta)
    new_meta["coins"] = []
    new_meta.pop("active_coin_indices", None)
    for new_idx, pos in enumerate(selected_positions):
        coin_entry = deepcopy(coins_meta[pos])
        coin_entry["index"] = new_idx
        new_meta["coins"].append(coin_entry)

    if getattr(payload.bundle, "eligibility", None) is not None:
        values = np.ascontiguousarray(np.asarray(payload.bundle.eligibility)[:, source_columns])
        new_bundle = pbr.HlcvsBundle(subset_hlcvs, btc_np, ts_np, new_meta,
                                   values, payload.bundle.eligibility_rows)
    else:
        new_bundle = pbr.HlcvsBundle(subset_hlcvs, btc_np, ts_np, new_meta)

    def _select(seq):
        return [seq[pos] for pos in selected_positions]

    new_bot = _select(payload.bot_params_list)
    new_strategy = _select(payload.strategy_params_list)
    new_exchange_params = _select(payload.exchange_params)
    new_backtest_params = deepcopy(payload.backtest_params)
    for key in [
        "coins",
        "first_valid_indices",
        "last_valid_indices",
        "warmup_minutes",
        "trade_start_indices",
    ]:
        if key in new_backtest_params and isinstance(new_backtest_params[key], list):
            new_backtest_params[key] = _select(new_backtest_params[key])
    # Absent, None and empty sequences mean that no inception facts are supplied.
    if "inception_timestamps_ms" in new_backtest_params:
        inception_facts = new_backtest_params["inception_timestamps_ms"]
        if inception_facts is not None:
            if isinstance(inception_facts, np.ndarray):
                if inception_facts.ndim != 1:
                    raise ValueError(
                        "inception_timestamps_ms numpy array must be 1D, "
                        f"got ndim={inception_facts.ndim}"
                    )
                if inception_facts.dtype.kind in ("i", "u"):
                    inception_seq = inception_facts.tolist()
                elif inception_facts.dtype.kind == "O":
                    inception_seq = list(inception_facts)
                else:
                    raise TypeError(
                        "inception_timestamps_ms numpy array has unsupported dtype "
                        f"{inception_facts.dtype}"
                    )
            elif isinstance(inception_facts, Sequence) and not isinstance(
                inception_facts, (str, bytes, bytearray)
            ):
                inception_seq = list(inception_facts)
            else:
                raise TypeError(
                    "inception_timestamps_ms must be a sequence or 1D numpy array, "
                    f"got {type(inception_facts).__name__}"
                )
            if len(inception_seq) > 0:
                if len(inception_seq) != len(coins_meta):
                    raise ValueError(
                        f"inception_timestamps_ms length ({len(inception_seq)}) does not match "
                        f"payload coin count ({len(coins_meta)})"
                    )
                new_backtest_params["inception_timestamps_ms"] = _select(inception_seq)
    new_backtest_params.pop("active_coin_indices", None)
    hsl = new_backtest_params.get("equity_hard_stop_loss")
    if hsl is not None and hsl.get("engine") == "hsl" and hsl["mode"] == "coin":
        selected_coins = set(new_backtest_params["coins"])
        hsl["coins"] = {
            coin: policy
            for coin, policy in hsl["coins"].items()
            if coin in selected_coins
        }

    return BacktestPayload(
        bundle=new_bundle,
        bot_params_list=new_bot,
        strategy_params_list=new_strategy,
        exchange_params=new_exchange_params,
        backtest_params=new_backtest_params,
        execution_settings=payload.execution_settings,
    )


def build_backtest_frames(fills, equities_array):
    """Build factual exports; display downsampling never changes saved equity."""
    columns = [
        "index", "timestamp", "coin", "pnl", "fee_paid", "usd_total_balance",
        "btc_cash_wallet", "usd_cash_wallet", "btc_price", "qty", "price",
        "psize", "pprice", "type", "liquidity", "wallet_exposure",
        "twe_long", "twe_short", "twe_net",
    ]
    fdf = pd.DataFrame(fills, columns=columns)
    fdf["timestamp"] = pd.to_datetime(fdf["timestamp"].astype(np.int64), unit="ms")
    fdf["index"] = fdf["index"].astype(int)
    fdf["minute"] = fdf["index"]
    numeric = [name for name in columns if name not in {"index", "timestamp", "coin", "type", "liquidity"}]
    fdf[numeric] = fdf[numeric].apply(pd.to_numeric, errors="raise")
    fdf["btc_total_balance"] = np.where(
        fdf["btc_price"] > 0.0, fdf["usd_total_balance"] / fdf["btc_price"], np.nan
    )
    equities = np.asarray(equities_array, dtype=np.float64)
    if equities.ndim != 2 or equities.shape[1] != 4:
        raise ValueError("Native equity export must contain timestamp, USD, BTC and strategy equity")
    index = pd.to_datetime(equities[:, 0].astype(np.int64), unit="ms")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Native equity clocks must be unique and increasing")
    frame = pd.DataFrame(
        equities[:, 1:], index=index,
        columns=["usd_total_equity", "btc_total_equity", "strategy_equity"],
    )
    cash_columns = ["usd_cash_wallet", "usd_total_balance", "btc_cash_wallet", "btc_total_balance"]
    if fdf.empty:
        for name in cash_columns:
            frame[name] = np.nan
    else:
        # Carry only observed fill balances forward, never a future fill backwards.
        cash = fdf.set_index("timestamp")[cash_columns]
        cash = cash.loc[~cash.index.duplicated(keep="last")].sort_index()
        cash = cash.reindex(cash.index.union(index)).ffill().reindex(index)
        frame = frame.join(cash)
    return fdf, frame


def compare_dicts(dict1, dict2, path=""):
    for key in sorted(set(dict1.keys()) | set(dict2.keys())):
        if key not in dict1:
            print(
                f"{path}{key}: Missing in first dict. Value in second dict: {dict2[key]}"
            )
        elif key not in dict2:
            print(
                f"{path}{key}: Missing in second dict. Value in first dict: {dict1[key]}"
            )
        elif isinstance(dict1[key], dict) and isinstance(dict2[key], dict):
            compare_dicts(dict1[key], dict2[key], f"{path}{key}.")
        elif dict1[key] != dict2[key]:
            print(
                f"{path}{key}: Values differ. First dict:  {dict1[key]} Second dict: {dict2[key]}"
            )


def compare_dict_keys(dict1, dict2):
    def get_all_keys(d):
        keys = set(d.keys())
        for value in d.values():
            if isinstance(value, dict):
                keys.update(get_all_keys(value))
        return keys

    return get_all_keys(dict1) == get_all_keys(dict2)


def check_keys(dict0, dict1):
    def check_nested(d0, d1):
        for key, value in d0.items():
            if key not in d1:
                return False
            if isinstance(value, dict):
                if not isinstance(d1[key], dict):
                    return False
                if not check_nested(value, d1[key]):
                    return False
        return True

    return check_nested(dict0, dict1)


def _prime_external_source_symbol_maps(venues):
    """Derive missing symbol maps from local metadata before fingerprinting candles."""
    for venue in sorted(venues):
        cache_dir = Path("caches") / venue
        if (cache_dir / "coin_to_symbol_map.json").is_file():
            continue
        markets_path = cache_dir / "markets.json"
        try:
            with markets_path.open(encoding="utf-8") as stream:
                markets = json.load(stream)
        except FileNotFoundError:
            continue  # In particular, an unused Binance fallback need not have metadata.
        except (OSError, ValueError) as exc:
            logging.debug("Cannot initialize external source symbol map for %s: %s", venue, type(exc).__name__)
            continue  # The normal loader owns validation when the venue is actually needed.
        if isinstance(markets, dict) and markets and all(
            isinstance(market, dict) and market.get("symbol") for market in markets.values()
        ):
            create_coin_symbol_map_cache(venue, markets, verbose=False)


def _cache_market_identities(config, exchange, coins=None):
    """Resolve the same source identities for cache keys and source revision checks."""
    exchanges_cfg = require_config_value(config, "backtest.exchanges")
    data_coins = effective_backtest_data_coins(config) if coins is None else coins
    coin_sources = config.get("backtest", {}).get("coin_sources") or {}
    market_settings_sources = config.get("backtest", {}).get("market_settings_sources") or {}
    identity_exchanges = (
        [
            *exchanges_cfg,
            *coin_sources.values(),
            *market_settings_sources.values(),
        ]
        if exchange == "combined"
        else [exchange]
    )
    identity_exchanges = sorted(
        {
            to_standard_exchange_name(str(venue))
            for venue in identity_exchanges
            if str(venue).strip()
        }
    )
    has_external_source = bool(config.get("backtest", {}).get("ohlcv_source_dir"))
    if has_external_source:
        _prime_external_source_symbol_maps(set(identity_exchanges) | {"binance"})
    forced_stock_perp_aliases = set()
    stock_perp_candidate_venues = {"hyperliquid"}
    if has_external_source and exchange == "combined" and "hyperliquid" in identity_exchanges:
        forced_sources = _filter_forced_sources_for_coins(
            coin_sources, data_coins, defer_unavailable=True
        )
        forced_stock_perp_aliases = {
            alias for coin in data_coins
            if (alias := _forced_hyperliquid_stock_perp_alias(coin, forced_sources))
        }
        if config["backtest"].get("volume_normalization", True):
            # Combined preparation also reads overlap candidates on other venues.
            stock_perp_candidate_venues.update(
                to_standard_exchange_name(venue)
                for venue in [*exchanges_cfg, *forced_sources.values()]
            )
    resolved_market_identities = []
    for venue in identity_exchanges:
        venue_coins = (
            sorted(set(data_coins) | forced_stock_perp_aliases)
            if venue in stock_perp_candidate_venues and forced_stock_perp_aliases else data_coins
        )
        for coin in venue_coins:
            try:
                symbol = coin_to_symbol(coin, venue, verbose=False)
            except MarketIdentifierResolutionError:
                symbol = None
            resolved_market_identities.append((venue, str(coin), symbol))
    return resolved_market_identities


def _external_source_revision(config, exchange, identities=None):
    """Include selected coin directories and every eligible external BTC source."""
    source = config.get("backtest", {}).get("ohlcv_source_dir")
    if not source:
        return None
    identities = list(_cache_market_identities(config, exchange) if identities is None else identities)
    venues = {venue for venue, _coin, _symbol in identities} | {"binance"}
    for venue in sorted(venues):
        try:
            symbol = coin_to_symbol("BTC", venue, verbose=False)
        except MarketIdentifierResolutionError:
            symbol = None
        identities.append((venue, "BTC", symbol))
    return external_source_revision(source, identities)


def _assert_external_source_unchanged(config, exchange, expected):
    """Never publish or return prepared arrays under a newer raw-source identity."""
    if expected is not None and _external_source_revision(config, exchange) != expected:
        raise ExternalSourceChangedError("External OHLCV source changed during preparation; retry")


def get_cache_hash(config, exchange, *, source_revision=None):
    from preparation_identity import CACHE_REQUEST_SCHEMA_VERSION, gap_tolerance_minutes

    exchanges_cfg = require_config_value(config, "backtest.exchanges")
    data_coins = effective_backtest_data_coins(config)
    minimum_coin_age = {side: minimum_coin_age_days(config, side) for side in POSITION_SIDES}
    coin_sources = config.get("backtest", {}).get("coin_sources") or {}
    coin_sources_sorted = sorted((str(k), str(v)) for k, v in coin_sources.items())
    market_settings_sources = (
        config.get("backtest", {}).get("market_settings_sources") or {}
    )
    market_settings_sources_sorted = sorted(
        (str(k), str(v)) for k, v in market_settings_sources.items()
    )
    resolved_market_identities = _cache_market_identities(config, exchange, data_coins)
    to_hash = {
        "cache_request_schema_version": CACHE_REQUEST_SCHEMA_VERSION,
        "coins": data_coins,
        "end_date": format_end_date(require_config_value(config, "backtest.end_date")),
        "start_date": require_config_value(config, "backtest.start_date"),
        "exchange": exchanges_cfg if exchange == "combined" else exchange,
        "minimum_coin_age_days": minimum_coin_age,
        "age_admission_contract": 1,
        "gap_tolerance_ohlcvs_minutes": gap_tolerance_minutes(config),
        "ohlcv_source_dir": config.get("backtest", {}).get("ohlcv_source_dir"),
        "coin_sources": coin_sources_sorted,
        "market_settings_sources": market_settings_sources_sorted,
        "resolved_market_identities": resolved_market_identities,
        "hlcv_preparation_algorithm_version": HLCV_PREPARATION_ALGORITHM_VERSION,
    }
    if source_revision is None:
        source_revision = _external_source_revision(config, exchange, resolved_market_identities)
    if source_revision is not None:
        to_hash["external_source_revision"] = source_revision
    if exchange == "combined":
        to_hash["volume_normalization"] = bool(
            config.get("backtest", {}).get("volume_normalization", True)
        )
    return calc_hash(to_hash)


def _extract_hlcvs_cache_hash_prefix(cache_hash) -> str:
    return str(cache_hash)[:HLCVS_CACHE_HASH_LEN]


def _sanitize_hlcvs_cache_label(value) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9]+", "_", str(value or "").strip())
    sanitized = re.sub(r"_+", "_", sanitized).strip("_")
    return sanitized or "na"


def _normalize_hlcvs_cache_coin_label(coin) -> str:
    coin_str = str(coin or "").strip()
    if "/" in coin_str:
        coin_str = coin_str.split("/", 1)[0]
    return _sanitize_hlcvs_cache_label(coin_str).upper()


def _format_hlcvs_cache_coins_label(coins) -> str:
    normalized = []
    seen = set()
    for coin in coins or []:
        label = _normalize_hlcvs_cache_coin_label(coin)
        if label in seen:
            continue
        seen.add(label)
        normalized.append(label)
    if not normalized:
        return "0_coins"
    if len(normalized) > 5:
        return f"{len(normalized)}_coins"
    joined = "_".join(normalized)
    if len(joined) > 80:
        return f"{len(normalized)}_coins"
    return joined


def _format_hlcvs_cache_date_label(config, timestamps=None) -> str:
    try:
        if timestamps is not None and len(timestamps) > 0:
            start_ts = int(timestamps[0])
            end_ts = int(timestamps[-1])
            return f"{ts_to_date(start_ts)[:10]}_to_{ts_to_date(end_ts)[:10]}"
    except Exception:
        pass
    start_date = _sanitize_hlcvs_cache_label(
        require_config_value(config, "backtest.start_date")
    )
    end_date = _sanitize_hlcvs_cache_label(
        format_end_date(require_config_value(config, "backtest.end_date"))
    )
    return f"{start_date}_to_{end_date}"


def _build_hlcvs_cache_dir_name(
    config, exchange, coins, cache_hash, timestamps=None
) -> str:
    exchange_label = _sanitize_hlcvs_cache_label(str(exchange).lower())
    coins_label = _format_hlcvs_cache_coins_label(coins)
    date_label = _format_hlcvs_cache_date_label(config, timestamps=timestamps)
    hash_prefix = _extract_hlcvs_cache_hash_prefix(cache_hash)
    return (
        f"{exchange_label}{HLCVS_CACHE_DIR_SEP}"
        f"{coins_label}{HLCVS_CACHE_DIR_SEP}"
        f"{date_label}{HLCVS_CACHE_DIR_SEP}"
        f"{hash_prefix}"
    )


def _resolve_hlcvs_cache_dir(cache_hash):
    hash_prefix = _extract_hlcvs_cache_hash_prefix(cache_hash)
    legacy_dir = HLCVS_CACHE_ROOT / hash_prefix
    if legacy_dir.is_dir():
        return legacy_dir
    if not HLCVS_CACHE_ROOT.exists():
        return None
    suffix = f"{HLCVS_CACHE_DIR_SEP}{hash_prefix}"
    candidates = sorted(
        path
        for path in HLCVS_CACHE_ROOT.iterdir()
        if path.is_dir() and path.name.endswith(suffix)
    )
    if not candidates:
        return None
    if len(candidates) > 1:
        raise RuntimeError(
            f"multiple HLCV cache directories found for hash {hash_prefix}: "
            + ", ".join(str(path) for path in candidates)
        )
    return candidates[0]


def _get_hlcvs_cache_dir_for_save(config, exchange, coins, cache_hash, timestamps=None):
    existing_dir = _resolve_hlcvs_cache_dir(cache_hash)
    if existing_dir is not None:
        return existing_dir
    dir_name = _build_hlcvs_cache_dir_name(
        config,
        exchange,
        coins,
        cache_hash,
        timestamps=timestamps,
    )
    return HLCVS_CACHE_ROOT / dir_name


def _required_inception_coins(config, coins, mss, *, inception_fact_coins=None):
    """Find enabled positive-age prepared memberships.

    Optimizer acquisition supplies its reachable-side sizing view, so sides that
    candidates can activate are included without querying permanently disabled
    sides. Suite acquisition supplies the exact assigned-context coin union.
    This transient requirement changes neither age policy nor cache identity.
    Explicit dataset overrides are immutable inputs and do not use this retry gate.
    """
    exchanges = require_config_value(config, "backtest.exchanges")
    # A combined cache can contain different venues. A qualified permission must
    # resolve against each column's factual venue, not any configured exchange.
    venues = {coin: mss[coin]["exchange"] for coin in coins if mss[coin].get("exchange")}
    def reconcile(identifiers):
        return reconcile_backtest_coin_identifiers(
            identifiers, set(coins), exchanges, coin_exchanges=venues,
        )
    if inception_fact_coins is None:
        from config.universe import require_side_universe_sources
        required = set()
        for side in POSITION_SIDES:
            if minimum_coin_age_days(config, side) <= 0 or not backtest_side_enabled(config, side):
                continue
            approved = require_side_universe_sources(config, "approved_coins")[side]
            ignored = require_side_universe_sources(config, "ignored_coins")[side]
            if not isinstance(approved, list) or not isinstance(ignored, list):
                raise TypeError("inception acquisition requires prepared side coin memberships")
            allowed = reconcile(approved)
            excluded = reconcile(ignored)
            required.update(set(allowed) - set(excluded))
    else:
        if not isinstance(inception_fact_coins, frozenset) or any(not isinstance(c, str) for c in inception_fact_coins):
            raise TypeError("inception_fact_coins must be a frozenset of coin identifiers or None")
        required = set(reconcile(inception_fact_coins))
    return [coin for coin in coins if coin in required]


def _has_current_inception_policy(settings):
    version = settings.get("asset_inception_policy_version")
    return type(version) is int and version == ASSET_INCEPTION_POLICY_VERSION


def _current_inception_timestamp(settings):
    if _has_current_inception_policy(settings):
        return inception_timestamp_ms(settings.get("inception_timestamp_ms"))
    return None


def _automatic_cache_unresolved_inception_coins(config, coins, mss, *, inception_fact_coins=None):
    required = _required_inception_coins(config, coins, mss, inception_fact_coins=inception_fact_coins)
    return [coin for coin in required if _current_inception_timestamp(mss[coin]) is None]


def _discard_legacy_inception(mss, coins):
    """Strip old age facts from a runtime view without changing the input dataset."""
    legacy = [
        coin for coin in coins
        if not _has_current_inception_policy(mss[coin])
        and mss[coin].get("inception_timestamp_ms") is not None
    ]
    if not legacy:
        return mss
    updated = dict(mss)
    for coin in legacy:
        updated[coin] = {**mss[coin], "inception_timestamp_ms": None}
    return updated


async def _resolve_prepared_inception(config, exchange, coins, mss, *, inception_fact_coins=None):
    required = _required_inception_coins(config, coins, mss, inception_fact_coins=inception_fact_coins)
    updated = _discard_legacy_inception(mss, coins)
    pending = [
        coin for coin in required
        if _current_inception_timestamp(mss[coin]) is None
        or mss[coin].get("asset_inception_provisional")
    ]
    if not pending:
        return updated
    markets = {
        coin: [(mss[coin].get("exchange") or exchange, mss[coin])]
        for coin in pending
        if mss[coin].get("symbol") and (mss[coin].get("exchange") or exchange != "combined")
    }
    facts = await resolve_asset_inception(markets, allow_remote=not is_offline()) if markets else {}
    updated = dict(updated)
    for coin in pending:
        settings = updated[coin]
        evidence = facts.get(coin)
        if evidence is None and _has_current_inception_policy(settings):
            continue
        previous = _current_inception_timestamp(settings)
        if (
            evidence is not None and previous is not None
            and evidence.asset_id == settings.get("asset_inception_asset_id")
            and evidence.timestamp_ms > previous
        ):
            continue  # The verified earlier observation is still evidence.
        updated[coin] = {
            **settings,
            "asset_inception_policy_version": ASSET_INCEPTION_POLICY_VERSION,
            "inception_timestamp_ms": evidence.timestamp_ms if evidence else None,
            "asset_inception_source": evidence.source if evidence else None,
            "asset_inception_asset_id": evidence.asset_id if evidence else None,
            "asset_inception_provisional": evidence.is_provisional if evidence else False,
        }
    unresolved = sum(_current_inception_timestamp(updated[coin]) is None for coin in pending)
    if unresolved:
        logging.warning("[age] asset inception remains unknown | symbols=%d action=gate_initial_entries", unresolved)
    return updated


def _inception_market_identity_matches(previous, current):
    return (
        bool(current.get("exchange"))
        and previous.get("exchange") == current.get("exchange")
        and previous.get("ohlcv_source") == current.get("ohlcv_source")
        and market_inception_identity(previous) == market_inception_identity(current)
    )


def _preserve_cached_inception_facts(config, exchange, mss, *, cache_hash=None, source_revision=None):
    """Carry matching, verified facts through independent candle-cache rebuilds.

    A transient lookup cannot erase a known fact. New positive facts win; only
    unknown values on the same coin, venue and source identity may be repaired.
    Read JSON independently of candle warmup/array validity and never mutate the
    acquisition result or a caller-owned metadata dictionary.
    """
    unresolved = [coin for coin, settings in mss.items() if not coin.startswith("__")
                  and _current_inception_timestamp(settings) is None]
    if not unresolved:
        return mss
    if cache_hash is None:
        cache_hash = get_cache_hash(config, exchange, source_revision=source_revision)
    cache_dir = _resolve_hlcvs_cache_dir(cache_hash)
    if cache_dir is None:
        return mss
    try:
        cached = verify_hlcvs_manifest_metadata(
            cache_dir, expected_cache_hash=cache_hash, expected_exchange=exchange,
        )
        old_mss = cached["market_specific_settings"]
        old_coins = set(cached["coins"])
        retained = {}
        for coin in unresolved:
            old = old_mss.get(coin, {})
            new = mss[coin]
            if coin not in old_coins or not _inception_market_identity_matches(old, new):
                continue
            if _current_inception_timestamp(old) is not None:
                retained[coin] = {
                    key: value for key, value in old.items()
                    if key.startswith("asset_inception_") or key == "inception_timestamp_ms"
                }
    except (HlcvsManifestError, OSError, TypeError, ValueError) as exc:
        logging.info("[hlcvs] cannot retain unverified inception facts from %s: %s", cache_dir, exc)
        return mss
    if not retained:
        return mss
    preserved = deepcopy(mss)
    for coin, fact in retained.items():
        preserved[coin].update(fact)
    return preserved


def load_coins_hlcvs_from_cache(
    config, exchange, warmup_minutes=0, *, inception_fact_coins=None, allow_unresolved_inception=False,
    source_revision=None,
):
    if source_revision is None:
        source_revision = _external_source_revision(config, exchange)
    cache_hash = get_cache_hash(config, exchange, source_revision=source_revision)
    cache_dir = _resolve_hlcvs_cache_dir(cache_hash)
    if cache_dir and os.path.exists(cache_dir):
        manifest = load_hlcvs_manifest(cache_dir)
        if manifest is None:
            logging.info(
                "[hlcvs] cache %s missing manifest; rebuilding",
                cache_dir,
            )
            return None
        elif not manifest_has_required_schema(manifest):
            logging.info(
                "[hlcvs] cache %s has unsupported manifest schema; rebuilding",
                cache_dir,
            )
            return None
        metadata = verify_hlcvs_manifest_metadata(
            cache_dir, manifest, expected_cache_hash=cache_hash, expected_exchange=exchange,
        )
        # Check warmup sufficiency: cached data must cover at least the needed warmup
        meta_path = cache_dir / "cache_meta.json"
        if meta_path.exists():
            try:
                cache_meta = json.load(open(meta_path))
                cached_warmup = int(cache_meta.get("warmup_minutes", 0))
            except Exception:
                cached_warmup = 0
        else:
            cached_warmup = 0
        if cached_warmup < warmup_minutes:
            logging.info(
                f"{exchange} cache warmup insufficient: cached={cached_warmup} min, "
                f"needed={warmup_minutes} min. Will re-fetch."
            )
            return None
        coins = metadata["coins"]
        mss = metadata["market_specific_settings"]
        if not allow_unresolved_inception:
            unresolved = _automatic_cache_unresolved_inception_coins(
                config, coins, mss, inception_fact_coins=inception_fact_coins,
            )
            if unresolved:
                logging.info("[hlcvs] cache has unresolved inception for %s", unresolved)
                return None
        # Only reusable caches materialize arrays. Full integrity validation is
        # still required, and its arrays are reused instead of decompressed twice.
        verified_arrays: dict = {}
        verify_hlcvs_manifest(cache_dir, manifest, out_arrays=verified_arrays)
        # verify_hlcvs_manifest hard-fails unless all three array artifacts
        # exist and match their recorded hashes, so the verified arrays are
        # authoritative here — no re-read needed.
        hlcvs = verified_arrays["hlcvs"]
        timestamps = verified_arrays["timestamps"]
        btc_usd_prices = verified_arrays["btc_usd_prices"]
        try:
            if (
                source_revision is not None
                and _external_source_revision(config, exchange) != source_revision
            ):
                raise ExternalSourceChangedError(
                    "External OHLCV source changed while loading cache; retry"
                )
        except BaseException:
            release_materialized_payload(hlcvs)
            raise
        if np.isnan(btc_usd_prices).all() and (
            config["backtest"].get("btc_collateral_target_ratio", 0.0) > 0.0
            or not is_offline()
        ):
            release_materialized_payload(hlcvs)
            logging.info(
                "[hlcvs] refreshing cache without BTC benchmark: exchange=%s btc_funded=%s offline=%s",
                exchange, config["backtest"].get("btc_collateral_target_ratio", 0.0) > 0.0,
                is_offline(),
            )
            return None
        logging.info(f"{exchange} Loaded hlcvs data from cache {cache_dir}")
        results_path = oj(
            require_config_value(config, "backtest.base_dir"), exchange, ""
        )
        return cache_dir, coins, hlcvs, mss, results_path, btc_usd_prices, timestamps
    return None


def _complete_cached_btc_benchmark(cache_dir, cache_hash, exchange, incoming_btc):
    """Borrow only verified benchmark/clock evidence when the incoming denomination is wholly absent."""
    incoming = np.asarray(incoming_btc)
    if incoming.ndim != 1 or incoming.size == 0 or not np.isnan(incoming).all():
        return None
    try:
        evidence = verify_hlcvs_btc_artifacts(
            cache_dir, expected_cache_hash=cache_hash, expected_exchange=exchange,
        )
        _, prices, timestamps = evidence
        if (prices.ndim == timestamps.ndim == 1 and prices.size > 0
                and prices.size == timestamps.size and np.isfinite(prices).all()
                and np.all(prices > 0.0) and np.isfinite(timestamps).all()
                and np.all(timestamps[1:] > timestamps[:-1])):
            return evidence
    except (HlcvsManifestError, OSError, EOFError, TypeError, ValueError) as exc:
        logging.info("[hlcvs] cannot retain an unverified BTC benchmark in %s: %s", cache_dir, exc)
    return None


def _cached_btc_for_clock(prices, old_timestamps, timestamps):
    """Reuse factual BTC prices only at exact timestamps; never fill or invent a prefix."""
    requested = np.asarray(timestamps)
    if requested.ndim != 1 or requested.size == 0:
        return None
    indices = np.searchsorted(old_timestamps, requested)
    if np.any(indices >= old_timestamps.size) or not np.array_equal(old_timestamps[indices], requested):
        return None
    return prices[indices]


def _arrays_equal_in_blocks(left, right, *, equal_nan=False):
    """Compare numeric arrays with bounded scratch space, including strided arrays."""
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape:
        return False
    block_size = 65_536
    for start in range(0, left.size, block_size):
        raise_if_backtest_cancel_requested("cache identity comparison")
        if not np.array_equal(
            left.flat[start:start + block_size], right.flat[start:start + block_size],
            equal_nan=equal_nan,
        ):
            return False
    return True


def _cached_arrays_match_run(existing_arrays, hlcvs, btc_usd_prices, timestamps):
    """Return whether a reused cache holds exactly the arrays this run replays."""
    if not _arrays_equal_in_blocks(existing_arrays["btc_usd_prices"], btc_usd_prices, equal_nan=True):
        return False
    if timestamps is not None and not _arrays_equal_in_blocks(existing_arrays["timestamps"], timestamps):
        return False
    return _arrays_equal_in_blocks(existing_arrays["hlcvs"], hlcvs, equal_nan=True)


def _replace_staged_btc_benchmark(cache_dir, config, exchange, cache_hash, coins, hlcvs,
                                  mss, btc_prices, timestamps, warmup_minutes, compressed):
    """Publish fresh candle/fact corrections with an independently verified, clock-aligned benchmark."""
    manifest = load_hlcvs_manifest(cache_dir)
    hashes = {name: manifest["files"][name]["sha256"] for name in ("hlcvs", "timestamps")}
    target = cache_dir / ("btc_usd_prices.npy.gz" if compressed else "btc_usd_prices.npy")
    with (gzip.open(target, "wb", compresslevel=1) if compressed else target.open("wb")) as stream:
        hashes["btc_usd_prices"] = save_numpy_artifact_with_hash(stream, btc_prices)
    with (cache_dir / "market_specific_settings.json").open("w") as stream:
        json.dump(mss, stream)
    manifest = build_hlcvs_manifest(
        config=config, exchange=exchange, cache_hash=cache_hash, coins=list(coins),
        hlcvs=hlcvs, mss=mss, btc_usd_prices=btc_prices, timestamps=timestamps,
        warmup_minutes=warmup_minutes, compressed=compressed, precomputed_array_hashes=hashes,
    )
    offline_snapshot = mss.get("__meta__", {}).get("offline_snapshot")
    if offline_snapshot is not None:
        manifest.setdefault("preparation", {})["offline_snapshot"] = offline_snapshot
    write_hlcvs_manifest(cache_dir, manifest)


def _refreshed_retained_cache_facts(previous, incoming):
    """Keep a retained clock's indexing while applying newer positive facts for matching markets."""
    updated = deepcopy(previous)
    for coin, old in previous.items():
        if coin.startswith("__"):
            continue
        new = incoming.get(coin)
        if (new is None or not _inception_market_identity_matches(old, new)
                or _current_inception_timestamp(new) is None):
            continue
        updated[coin].update({key: value for key, value in new.items()
                             if key.startswith("asset_inception_") or key == "inception_timestamp_ms"})
    return updated


def save_coins_hlcvs_to_cache(
    config,
    coins,
    hlcvs,
    exchange,
    mss,
    btc_usd_prices,
    timestamps=None,
    warmup_minutes=0,
    force_overwrite=False,
    *,
    inception_fact_coins=None,
    source_revision=None,
):
    """Save reusable inputs, returning None when the retained cache differs from this replay."""
    if source_revision is None:
        source_revision = _external_source_revision(config, exchange)
    else:
        _assert_external_source_unchanged(config, exchange, source_revision)
    cache_hash = get_cache_hash(config, exchange, source_revision=source_revision)
    mss = _preserve_cached_inception_facts(config, exchange, mss, cache_hash=cache_hash)
    cache_dir = _get_hlcvs_cache_dir_for_save(
        config,
        exchange,
        coins,
        cache_hash,
        timestamps=timestamps,
    )
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    is_compressed = bool(require_config_value(config, "backtest.compress_cache"))
    warmup_minutes = int(warmup_minutes)
    meta_path = cache_dir / "cache_meta.json"
    if meta_path.exists() and not force_overwrite:
        try:
            existing_meta = json.load(open(meta_path))
            existing_warmup = int(existing_meta.get("warmup_minutes", 0))
            existing_manifest = load_hlcvs_manifest(cache_dir)
            if existing_warmup >= warmup_minutes and manifest_has_required_schema(
                existing_manifest
            ):
                metadata = verify_hlcvs_manifest_metadata(
                    cache_dir, existing_manifest, expected_cache_hash=cache_hash,
                    expected_exchange=exchange,
                )
                existing_coins = metadata["coins"]
                existing_mss = metadata["market_specific_settings"]
                unresolved = _automatic_cache_unresolved_inception_coins(
                    config, existing_coins, existing_mss,
                    inception_fact_coins=inception_fact_coins,
                )
                corrected = []
                for coin in existing_coins:
                    old, new = existing_mss[coin], mss.get(coin)
                    if new is None or not _inception_market_identity_matches(old, new):
                        continue
                    previous = _current_inception_timestamp(old)
                    incoming = _current_inception_timestamp(new)
                    if previous is not None and incoming is not None and previous != incoming:
                        corrected.append(coin)
                if not unresolved and not corrected:
                    existing_arrays = {}
                    try:
                        verify_hlcvs_manifest(cache_dir, existing_manifest, out_arrays=existing_arrays)
                        existing_btc = existing_arrays["btc_usd_prices"]
                        incoming_btc = np.asarray(btc_usd_prices)
                        upgrades_btc = (
                            np.isnan(existing_btc).all()
                            and incoming_btc.size > 0
                            and np.isfinite(incoming_btc).all()
                            and np.all(incoming_btc > 0.0)
                        )
                        _assert_external_source_unchanged(config, exchange, source_revision)
                        if not upgrades_btc:
                            matches_run = _cached_arrays_match_run(
                                existing_arrays, hlcvs, incoming_btc, timestamps,
                            )
                            return cache_dir if matches_run else None
                        logging.info("[hlcvs] upgrading cached BTC benchmark: %s", cache_dir)
                    finally:
                        release_materialized_payload(existing_arrays.get("hlcvs"))
                if unresolved or corrected:
                    logging.info(
                        "[hlcvs] refreshing cache inception: unresolved=%s corrected=%s", unresolved, corrected,
                    )
        except (HlcvsManifestError, OSError, EOFError, TypeError, ValueError) as exc:
            logging.warning(
                "[hlcvs] existing cache %s failed validation; overwriting: %s",
                cache_dir,
                exc,
            )
    raise_if_backtest_cancel_requested("cache save start")
    logging.info(f"Dumping cache...")
    tmp_cache_dir = (
        cache_dir.parent / f".{cache_dir.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    backup_cache_dir = (
        cache_dir.parent
        / f".{cache_dir.name}.backup-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    if tmp_cache_dir.exists():
        shutil.rmtree(tmp_cache_dir)
    if backup_cache_dir.exists():
        shutil.rmtree(backup_cache_dir)
    tmp_cache_dir.mkdir(parents=True)
    published = False
    cache_matches_run = True
    try:
        json.dump(coins, open(tmp_cache_dir / "coins.json", "w"))
        json.dump(mss, open(tmp_cache_dir / "market_specific_settings.json", "w"))
        _save_coins_hlcvs_artifacts_to_cache_dir(
            config=config,
            cache_dir=tmp_cache_dir,
            coins=coins,
            hlcvs=hlcvs,
            exchange=exchange,
            mss=mss,
            btc_usd_prices=btc_usd_prices,
            timestamps=timestamps,
            warmup_minutes=warmup_minutes,
            cache_hash=cache_hash,
            is_compressed=is_compressed,
        )
        raise_if_backtest_cancel_requested("cache publish")
        retained_facts = None
        with _hlcvs_cache_publish_lock(cache_dir):
            benchmark = _complete_cached_btc_benchmark(cache_dir, cache_hash, exchange, btc_usd_prices)
            _assert_external_source_unchanged(config, exchange, source_revision)
            if benchmark is not None:
                cache_matches_run = False
                metadata, previous_btc, previous_clock = benchmark
                preserved_btc = _cached_btc_for_clock(previous_btc, previous_clock, timestamps)
                if preserved_btc is not None:
                    cached_mss = deepcopy(mss)
                    btc_source = (metadata["market_specific_settings"].get("__meta__") or {}).get("btc_source_exchange")
                    cached_mss["__meta__"] = {**(cached_mss.get("__meta__") or {}), "btc_source_exchange": btc_source}
                    # The incoming offline proof covers coin inputs, not the borrowed BTC series.
                    cached_mss["__meta__"].pop("offline_snapshot", None)
                    _replace_staged_btc_benchmark(
                        tmp_cache_dir, config, exchange, cache_hash, coins, hlcvs, cached_mss,
                        preserved_btc, timestamps, warmup_minutes, is_compressed,
                    )
                else:
                    previous_mss = metadata["market_specific_settings"]
                    retained_facts = (previous_mss, _refreshed_retained_cache_facts(previous_mss, mss))
                    logging.info(
                        "[hlcvs] retaining complete BTC cache: incoming clock exceeds verified benchmark; "
                        "current USD replay remains uncached: %s", cache_dir,
                    )
            if retained_facts is None:
                raise_if_backtest_cancel_requested("cache publish")
                _assert_external_source_unchanged(config, exchange, source_revision)
                _replace_hlcvs_cache_directory(cache_dir, tmp_cache_dir, backup_cache_dir)
                published = True
        if retained_facts is not None:
            try:
                _publish_refreshed_inception(cache_dir, *retained_facts)
            except (OSError, HlcvsManifestError, portalocker.exceptions.LockException) as exc:
                logging.warning(
                    "[age] unable to publish retained inception metadata | error_type=%s",
                    type(exc).__name__,
                )
    finally:
        if not published and tmp_cache_dir.exists():
            shutil.rmtree(tmp_cache_dir, ignore_errors=True)
        if backup_cache_dir.exists() and cache_dir.exists():
            shutil.rmtree(backup_cache_dir, ignore_errors=True)
    return cache_dir if cache_matches_run else None


def _hlcvs_cache_publish_lock(cache_dir):
    return portalocker.Lock(cache_dir.with_name(f".{cache_dir.name}.publish.lock"), timeout=10)


def _replace_hlcvs_cache_directory(cache_dir, tmp_cache_dir, backup_cache_dir):
    if cache_dir.exists():
        os.replace(cache_dir, backup_cache_dir)
    try:
        os.replace(tmp_cache_dir, cache_dir)
    except BaseException:
        if backup_cache_dir.exists() and not cache_dir.exists():
            os.replace(backup_cache_dir, cache_dir)
        raise


def _publish_refreshed_inception(cache_dir, previous, updated):
    """Publish a verified metadata refresh alongside the existing array artifacts."""
    previous_hash = hash_json_value(previous)
    updated_hash = hash_json_value(updated)
    if previous_hash == updated_hash:
        return
    with _hlcvs_cache_publish_lock(cache_dir):
        manifest = load_hlcvs_manifest(cache_dir)
        if manifest is None:
            return
        entry = manifest["files"]["market_specific_settings"]
        if entry["sha256"] != previous_hash:
            return
        verify_hlcvs_manifest_metadata(cache_dir, manifest)

        generation = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        tmp_cache_dir = cache_dir.with_name(f".{cache_dir.name}.tmp-age-{generation}")
        backup_cache_dir = cache_dir.with_name(f".{cache_dir.name}.backup-age-{generation}")
        settings_file = Path(entry["path"])
        if settings_file.is_absolute() or ".." in settings_file.parts or settings_file == Path("manifest.json"):
            raise HlcvsManifestError("inception refresh requires a relative settings artifact path")
        try:
            # The staged directory shares immutable arrays with the verified input cache.
            shutil.copytree(
                cache_dir, tmp_cache_dir, ignore=shutil.ignore_patterns("manifest.json"),
                copy_function=lambda src, dst: os.link(Path(src).resolve(), dst),
            )
            settings_path = tmp_cache_dir / settings_file
            settings_path.unlink()
            with settings_path.open("w") as f:
                json.dump(updated, f)
            entry["sha256"] = updated_hash
            write_hlcvs_manifest(tmp_cache_dir, manifest)
            raise_if_backtest_cancel_requested("inception metadata publish")
            _replace_hlcvs_cache_directory(cache_dir, tmp_cache_dir, backup_cache_dir)
        finally:
            shutil.rmtree(tmp_cache_dir, ignore_errors=True)
            if cache_dir.exists():
                shutil.rmtree(backup_cache_dir, ignore_errors=True)


def _save_coins_hlcvs_artifacts_to_cache_dir(
    *,
    config,
    cache_dir: Path,
    coins,
    hlcvs,
    exchange,
    mss,
    btc_usd_prices,
    timestamps,
    warmup_minutes: int,
    cache_hash: str,
    is_compressed: bool,
) -> None:
    uncompressed_size = hlcvs.nbytes
    sts = utc_ms()
    array_hashes: dict[str, str] = {}
    if is_compressed:
        fpath = cache_dir / "hlcvs.npy.gz"
        logging.info(f"Attempting to save hlcvs data to cache {fpath}...")
        with gzip.open(fpath, "wb", compresslevel=1) as f:
            array_hashes["hlcvs"] = save_numpy_artifact_with_hash(f, hlcvs)
        raise_if_backtest_cancel_requested("hlcvs cache artifact")
        if timestamps is not None:
            ts_fpath = cache_dir / "timestamps.npy.gz"
            logging.info(f"Attempting to save timestamps to cache {ts_fpath}...")
            with gzip.open(ts_fpath, "wb", compresslevel=1) as f:
                array_hashes["timestamps"] = save_numpy_artifact_with_hash(
                    f, timestamps
                )
            raise_if_backtest_cancel_requested("timestamps cache artifact")
        btc_fpath = cache_dir / "btc_usd_prices.npy.gz"
        logging.info(f"Attempting to save BTC/USD prices to cache {btc_fpath}...")
        with gzip.open(btc_fpath, "wb", compresslevel=1) as f:
            array_hashes["btc_usd_prices"] = save_numpy_artifact_with_hash(
                f, btc_usd_prices
            )
        raise_if_backtest_cancel_requested("btc cache artifact")
        compressed_size = (cache_dir / "hlcvs.npy.gz").stat().st_size
        btc_compressed_size = (cache_dir / "btc_usd_prices.npy.gz").stat().st_size
        line = (
            f"{compressed_size/(1024**3):.2f} GB compressed HLCVs "
            f"({compressed_size/uncompressed_size*100:.1f}%), "
            f"{btc_compressed_size/(1024**3):.2f} GB compressed BTC/USD prices"
        )
    else:
        fpath = cache_dir / "hlcvs.npy"
        logging.info(f"Attempting to save hlcvs data to cache {fpath}...")
        with fpath.open("wb") as f:
            array_hashes["hlcvs"] = save_numpy_artifact_with_hash(f, hlcvs)
        raise_if_backtest_cancel_requested("hlcvs cache artifact")
        if timestamps is not None:
            ts_fpath = cache_dir / "timestamps.npy"
            logging.info(f"Attempting to save timestamps to cache {ts_fpath}...")
            with ts_fpath.open("wb") as f:
                array_hashes["timestamps"] = save_numpy_artifact_with_hash(
                    f, timestamps
                )
            raise_if_backtest_cancel_requested("timestamps cache artifact")
        btc_fpath = cache_dir / "btc_usd_prices.npy"
        logging.info(f"Attempting to save BTC/USD prices to cache {btc_fpath}...")
        with btc_fpath.open("wb") as f:
            array_hashes["btc_usd_prices"] = save_numpy_artifact_with_hash(
                f, btc_usd_prices
            )
        raise_if_backtest_cancel_requested("btc cache artifact")
        line = ""
    logging.info(
        f"Successfully dumped hlcvs cache {fpath}: "
        f"{uncompressed_size/(1024**3):.2f} GB uncompressed, "
        f"{line}"
    )
    logging.info(f"Seconds to dump cache: {(utc_ms() - sts) / 1000:.4f}")
    candidate_report = (mss.get("__meta__", {}) or {}).get("candidate_report")
    if candidate_report is not None:
        json.dump(
            candidate_report,
            open(cache_dir / "candidate_report.json", "w"),
            indent=2,
            sort_keys=True,
        )
    raise_if_backtest_cancel_requested("cache manifest build")
    manifest = build_hlcvs_manifest(
        config=config,
        exchange=exchange,
        cache_hash=cache_hash,
        coins=list(coins),
        hlcvs=hlcvs,
        mss=mss,
        btc_usd_prices=btc_usd_prices,
        timestamps=timestamps,
        warmup_minutes=warmup_minutes,
        compressed=is_compressed,
        precomputed_array_hashes=array_hashes,
    )
    raise_if_backtest_cancel_requested("cache manifest write")
    offline_snapshot = mss.get("__meta__", {}).get("offline_snapshot")
    if offline_snapshot is not None:
        manifest.setdefault("preparation", {})["offline_snapshot"] = offline_snapshot
    write_hlcvs_manifest(cache_dir, manifest)
    json.dump(
        {
            "warmup_minutes": warmup_minutes,
            "materialization_schema_version": manifest[
                "materialization_schema_version"
            ],
            "manifest_schema_version": manifest["schema_version"],
        },
        open(cache_dir / "cache_meta.json", "w"),
    )


def ensure_valid_index_metadata(mss, hlcvs, coins, warmup_map=None):
    total_steps = hlcvs.shape[0]
    warmup_map = warmup_map or {}
    default_warm = int(warmup_map.get("__default__", 0))
    for idx, coin in enumerate(coins):
        meta = mss.setdefault(coin, {})
        if "first_valid_index" in meta and "last_valid_index" in meta:
            first_idx = int(meta["first_valid_index"])
            last_idx = int(meta["last_valid_index"])
        else:
            close_series = hlcvs[:, idx, 2]
            finite = np.isfinite(close_series)
            if finite.any():
                valid_indices = np.where(finite)[0]
                first_idx = int(valid_indices[0])
                last_idx = int(valid_indices[-1])
            else:
                first_idx = int(total_steps)
                last_idx = int(total_steps)
        meta["first_valid_index"] = first_idx
        meta["last_valid_index"] = last_idx
        if warmup_map:
            # Warmup from current config must override any historical cached metadata.
            warm_minutes = int(warmup_map.get(coin, default_warm))
            meta["warmup_minutes_source"] = "history"
        else:
            warm_minutes = int(meta.get("warmup_minutes", 0))
        meta["warmup_minutes"] = warm_minutes
        if first_idx > last_idx:
            trade_start_idx = first_idx
        else:
            trade_start_idx = min(last_idx, first_idx + warm_minutes)
        meta["trade_start_index"] = trade_start_idx


# Interior gaps split a coin's history; only the longest contiguous run is
# backtested and everything outside it is dropped. Warn when the drop is big
# enough to change results rather than for occasional single missing minutes.
INTERIOR_COVERAGE_LOSS_WARN_MINUTES = 60


def warn_hlcv_valid_range_coverage(config, coins, mss, timestamps):
    if timestamps is None or len(timestamps) == 0:
        return
    requested_start_ts = int(
        date_to_ts(require_config_value(config, "backtest.start_date"))
    )
    requested_end_ts = int(
        date_to_ts(format_end_date(require_config_value(config, "backtest.end_date")))
    )
    if requested_end_ts < requested_start_ts:
        return
    last_ts_index = len(timestamps) - 1
    for coin in coins:
        meta = mss.get(coin, {})
        first_idx = int(meta.get("first_valid_index", len(timestamps)))
        last_idx = int(meta.get("last_valid_index", -1))
        if first_idx > last_idx or first_idx > last_ts_index or last_idx < 0:
            logging.warning(
                "[hlcvs] %s has no valid local data for requested range %s -> %s",
                coin,
                ts_to_date(requested_start_ts),
                ts_to_date(requested_end_ts),
            )
            continue
        first_idx = max(0, min(first_idx, last_ts_index))
        last_idx = max(0, min(last_idx, last_ts_index))
        valid_start_ts = int(timestamps[first_idx])
        valid_end_ts = int(timestamps[last_idx])
        if valid_end_ts < requested_start_ts or valid_start_ts > requested_end_ts:
            logging.warning(
                "[hlcvs] %s valid data range %s -> %s is entirely outside requested range %s -> %s",
                coin,
                ts_to_date(valid_start_ts),
                ts_to_date(valid_end_ts),
                ts_to_date(requested_start_ts),
                ts_to_date(requested_end_ts),
            )
        elif valid_end_ts < requested_end_ts:
            missing_minutes = int((requested_end_ts - valid_end_ts) // 60_000)
            logging.warning(
                "[hlcvs] %s valid data ends before requested end: valid_end=%s requested_end=%s missing_minutes=%d",
                coin,
                ts_to_date(valid_end_ts),
                ts_to_date(requested_end_ts),
                missing_minutes,
            )
        tradable_rows = last_idx - first_idx + 1
        warm_minutes = int(meta.get("warmup_minutes", 0))
        if first_idx + warm_minutes > last_idx:
            logging.warning(
                "[hlcvs] %s has only %d valid candles for %d warmup minutes; no post-warmup trading",
                coin, tradable_rows, warm_minutes,
            )
        synthetic_count = int(meta.get("synthetic_gap_fill_count", 0) or 0)
        if meta.get("synthetic_gap_fill_tradable"):
            if synthetic_count:
                shown = min(synthetic_count, tradable_rows)
                logging.info(
                    "[hlcvs] %s: %d of %d tradable minutes (%.1f%%) are synthetic flat "
                    "candles (source market closed or missing; see docs/stock_perps.md)",
                    coin,
                    shown,
                    tradable_rows,
                    100.0 * shown / max(1, tradable_rows),
                )
        else:
            coverage_valid_rows = meta.get("coverage_valid_rows")
            if coverage_valid_rows is not None:
                excluded_rows = int(coverage_valid_rows) - tradable_rows
                if excluded_rows >= INTERIOR_COVERAGE_LOSS_WARN_MINUTES:
                    logging.warning(
                        "[hlcvs] %s: %d minutes of real data are excluded from the backtest: "
                        "interior gaps split the history (%d gap(s), %d missing minutes) and "
                        "only the longest contiguous run %s -> %s (%d minutes) is used of %d "
                        "valid minutes",
                        coin,
                        excluded_rows,
                        int(meta.get("coverage_internal_gap_count", 0) or 0),
                        int(meta.get("coverage_internal_gap_minutes", 0) or 0),
                        ts_to_date(valid_start_ts),
                        ts_to_date(valid_end_ts),
                        tradable_rows,
                        int(coverage_valid_rows),
                    )


def assert_hlcv_has_tradable_coverage(coins, mss):
    tradable = []
    for coin in coins:
        meta = mss[coin]
        first_idx = int(meta["first_valid_index"])
        last_idx = int(meta["last_valid_index"])
        warm_minutes = int(meta["warmup_minutes"])
        if first_idx <= last_idx and first_idx + warm_minutes <= last_idx:
            tradable.append(coin)
    if not tradable:
        raise ValueError("HLCV data has no tradable candles after warmup")


@simulation_data_scope
async def prepare_hlcvs_mss(
    config,
    exchange,
    *,
    force_refetch_gaps: bool = False,
    allow_internal_nan_gaps: bool = False,
    inception_fact_coins: frozenset[str] | None = None,
):
    """Return coins, candles, settings, results path, optional cache path, BTC prices and clock.

    The cache path is None when no persisted dataset matches the arrays returned for
    this run. Consumers must retain that absence rather than reference a retained
    dataset containing different arrays.
    """
    if config["backtest"].get("organillo_csv") is not None:
        from organillo import freeze_config
        freeze_config(config)
    if is_offline() and force_refetch_gaps:
        raise ValueError("backtest.offline cannot be combined with force_refetch_gaps")
    base_dir = require_config_value(config, "backtest.base_dir")
    results_path = oj(base_dir, exchange, "")
    warmup_map = compute_per_coin_warmup_minutes(config)
    default_warm = int(warmup_map.get("__default__", 0))
    backtest_warmup_minutes = compute_backtest_warmup_minutes(config)
    candle_interval_minutes = (
        config.get("backtest", {}).get("candle_interval_minutes", 1) or 1
    )
    if exchange == "combined":
        backtest_cfg = config.setdefault("backtest", {})
        configured_exchanges = [
            to_ccxt_exchange_id(value)
            for value in require_config_value(config, "backtest.exchanges")
        ]
        forced_sources = {
            str(coin): to_ccxt_exchange_id(source_exchange)
            for coin, source_exchange in (
                backtest_cfg.get("coin_sources") or {}
            ).items()
            if source_exchange
        }
        market_settings_sources = {
            str(coin): to_ccxt_exchange_id(source_exchange)
            for coin, source_exchange in (
                backtest_cfg.get("market_settings_sources") or {}
            ).items()
            if source_exchange
        }
        forced_sources, market_settings_sources = (
            await _load_and_reconcile_combined_sources(
                forced_sources,
                market_settings_sources,
                effective_backtest_data_coins(config),
                configured_exchanges,
            )
        )
        backtest_cfg["coin_sources"] = forced_sources
        backtest_cfg["market_settings_sources"] = market_settings_sources
    override_result = load_hlcvs_data_override(config, exchange)
    if override_result is not None:
        cache_dir, coins, hlcvs, mss, results_path, btc_usd_prices, timestamps = (
            override_result
        )
        if is_offline() and not has_current_offline_proof(
            mss.get("__meta__", {}).get("offline_snapshot")
        ):
            release_materialized_payload(hlcvs)
            raise OfflineDataError(
                "Offline dataset override lacks verified offline coverage provenance "
                "(boundary proof version 3 required). "
                "Prepare it once from raw caches using --offline y without --hlcvs-data-dir."
            )
        legacy = _discard_legacy_inception(mss, coins)
        if legacy is not mss:
            logging.warning("[age] dataset override uses legacy inception metadata; age is unknown for affected assets")
            mss = legacy
        ensure_valid_index_metadata(mss, hlcvs, coins, warmup_map)
        _validate_hlcvs_valid_windows_from_mss(
            hlcvs,
            timestamps,
            coins,
            mss,
            allow_internal_nan_gaps=allow_internal_nan_gaps,
            candle_interval_minutes=candle_interval_minutes,
        )
        warn_hlcv_valid_range_coverage(config, coins, mss, timestamps)
        assert_hlcv_has_tradable_coverage(coins, mss)
        return (
            coins,
            hlcvs,
            mss,
            results_path,
            cache_dir,
            btc_usd_prices,
            timestamps,
        )
    source_revision = _external_source_revision(config, exchange)
    cache_requirements = (
        {} if inception_fact_coins is None
        else {"inception_fact_coins": inception_fact_coins}
    )
    try:
        sts = utc_ms()
        result = (
            None
            if force_refetch_gaps
            else load_coins_hlcvs_from_cache(
                config, exchange, backtest_warmup_minutes, allow_unresolved_inception=True,
                source_revision=source_revision, **cache_requirements,
            )
        )
        if result:
            logging.info(f"Seconds to load cache: {(utc_ms() - sts) / 1000:.4f}")
            cache_dir, coins, hlcvs, mss, results_path, btc_usd_prices, timestamps = (
                result
            )
            if is_offline() and not has_current_offline_proof(
                mss.get("__meta__", {}).get("offline_snapshot")
            ):
                release_materialized_payload(hlcvs)
                raise OfflineDataError(
                    "Prepared cache lacks current offline boundary provenance; verifying raw caches"
                )
            refreshed = await _resolve_prepared_inception(config, exchange, coins, mss, **cache_requirements)
            if refreshed is not mss:
                try:
                    _publish_refreshed_inception(cache_dir, mss, refreshed)
                except (OSError, HlcvsManifestError, portalocker.exceptions.LockException) as exc:
                    logging.warning(
                        "[age] unable to publish prepared inception metadata | error_type=%s",
                        type(exc).__name__,
                    )
                mss = refreshed
            logging.info(f"Successfully loaded hlcvs data from cache")
            ensure_valid_index_metadata(mss, hlcvs, coins, warmup_map)
            _validate_hlcvs_valid_windows_from_mss(
                hlcvs,
                timestamps,
                coins,
                mss,
                allow_internal_nan_gaps=allow_internal_nan_gaps,
                candle_interval_minutes=candle_interval_minutes,
            )
            warn_hlcv_valid_range_coverage(config, coins, mss, timestamps)
            assert_hlcv_has_tradable_coverage(coins, mss)
            try:
                _assert_external_source_unchanged(config, exchange, source_revision)
            except BaseException:
                release_materialized_payload(hlcvs)
                raise
            # Pass through cached timestamps if they were stored; fall back to None otherwise
            return (
                coins,
                hlcvs,
                mss,
                results_path,
                cache_dir,
                btc_usd_prices,
                timestamps,
            )
    except ExternalSourceChangedError:
        raise  # Retry a changed external snapshot rather than silently mixing inputs.
    except MemoryError:
        raise  # Resource admission cannot be repaired by refetching the same history.
    except Exception as e:
        logging.info(f"Unable to load hlcvs data from cache: {e}. Fetching...")
    local_v2 = None
    if exchange != "combined":
        backtest_cfg = config.get("backtest", {}) if isinstance(config, dict) else {}
        has_explicit_source_dir = bool(backtest_cfg.get("ohlcv_source_dir"))
        try:
            if has_explicit_source_dir:
                # Explicit source dirs are caller-managed OHLCV stores. Read them directly
                # instead of importing them into PB7's v2 raw OHLCV store.
                local_v2 = await prepare_hlcvs(
                    config,
                    exchange,
                    force_refetch_gaps=force_refetch_gaps,
                    skip_v2_local=True,
                )
            else:
                local_v2 = await try_prepare_hlcvs_v2_local(
                    config, exchange, force_refetch_gaps=force_refetch_gaps
                )
        except Exception as e:
            raise ValueError(
                f"{exchange} deterministic HLCV materialization failed: {e}"
            ) from e
    if local_v2 is not None:
        mss, timestamps, hlcvs, btc_usd_prices = local_v2
    if exchange == "combined":
        forced_sources = config.get("backtest", {}).get("coin_sources")
        market_settings_sources = config.get("backtest", {}).get(
            "market_settings_sources"
        )
        mss, timestamps, hlcvs, btc_usd_prices = await prepare_hlcvs_combined(
            config,
            forced_sources=forced_sources,
            market_settings_sources=market_settings_sources,
            force_refetch_gaps=force_refetch_gaps,
        )
    elif local_v2 is None:
        raise ValueError(
            f"{exchange} deterministic HLCV materialization could not build usable coverage "
            "for the requested range"
        )
    coins = sorted([coin for coin in mss.keys() if not coin.startswith("__")])
    mss = _preserve_cached_inception_facts(config, exchange, mss, source_revision=source_revision)
    mss = await _resolve_prepared_inception(config, exchange, coins, mss, **cache_requirements)
    ensure_valid_index_metadata(mss, hlcvs, coins, warmup_map)
    _validate_hlcvs_valid_windows_from_mss(
        hlcvs,
        timestamps,
        coins,
        mss,
        allow_internal_nan_gaps=allow_internal_nan_gaps,
        candle_interval_minutes=candle_interval_minutes,
    )
    warn_hlcv_valid_range_coverage(config, coins, mss, timestamps)
    assert_hlcv_has_tradable_coverage(coins, mss)
    if is_offline():
        mss.setdefault("__meta__", {})["offline_snapshot"] = data_manifest()
    logging.info(f"Finished preparing hlcvs data for {exchange}. Shape: {hlcvs.shape}")
    if source_revision is not None:
        cache_requirements["source_revision"] = source_revision
    try:
        cache_dir = save_coins_hlcvs_to_cache(
            config,
            coins,
            hlcvs,
            exchange,
            mss,
            btc_usd_prices,
            timestamps,
            warmup_minutes=backtest_warmup_minutes,
            force_overwrite=force_refetch_gaps or is_offline(),
            **cache_requirements,
        )
    except Exception as e:
        release_materialized_payload(hlcvs)
        logging.error(f"Failed to save hlcvs to cache: {e}")
        traceback.print_exc()
        raise
    except BaseException:
        release_materialized_payload(hlcvs)
        raise
    return coins, hlcvs, mss, results_path, cache_dir, btc_usd_prices, timestamps


def _coerce_config_bool(value, *, field_name):
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off", ""}:
            return False
        raise ValueError(f"{field_name} must be a boolean; got {value!r}")
    return bool(value)


def get_backtest_execution_settings(
    config, *, is_runtime_compiled: bool = False
) -> BacktestExecutionSettings:
    if not is_runtime_compiled:
        config = compile_runtime_config(config, runtime="backtest", record_step=False)
    from config.validate import validate_limit_order_fill_buffer_fraction

    limit_order_fill_buffer_fraction = validate_limit_order_fill_buffer_fraction(
        require_config_value(config, "backtest.limit_order_fill_buffer_fraction")
    )
    market_order_slippage_fraction = float(
        get_optional_config_value(config, "backtest.market_order_slippage_fraction", 0.0005)
        or 0.0
    )
    if market_order_slippage_fraction < 0.0:
        raise ValueError("backtest.market_order_slippage_fraction must be >= 0.0")
    market_orders_allowed_raw = get_optional_config_value(config, 'bot.portfolio.execution.market_orders_allowed', False)
    market_orders_allowed = _coerce_config_bool(
        market_orders_allowed_raw,
        field_name='bot.portfolio.execution.market_orders_allowed',
    )
    market_order_near_touch_fraction_raw = get_optional_config_value(config, 'bot.portfolio.execution.market_order_near_touch_fraction', 0.001)
    market_order_near_touch_fraction = float(
        market_order_near_touch_fraction_raw or 0.0
    )
    if market_order_near_touch_fraction < 0.0:
        raise ValueError("bot.portfolio.execution.market_order_near_touch_fraction must be >= 0.0")
    memory_span, loss_gate_enabled, loss_gate_cap = require_loss_realization_policy(config)
    return BacktestExecutionSettings(
        market_orders_allowed=market_orders_allowed,
        market_order_near_touch_fraction=market_order_near_touch_fraction,
        market_order_slippage_fraction=market_order_slippage_fraction,
        limit_order_fill_buffer_fraction=limit_order_fill_buffer_fraction,
        realized_loss_memory_ema_span_minutes=memory_span,
        loss_gate_enabled=loss_gate_enabled,
        loss_gate_max_drawdown_fraction=loss_gate_cap,
    )


def log_backtest_execution_settings(
    execution_settings: BacktestExecutionSettings | None,
) -> None:
    if execution_settings is None:
        return
    logging.info("[backtest] effective execution settings:")
    logging.info(
        "[backtest]   market_orders_allowed = %s (bot.portfolio.execution)",
        execution_settings.market_orders_allowed,
    )
    logging.info(
        "[backtest]   market_order_near_touch_fraction = %s (bot.portfolio.execution)",
        execution_settings.market_order_near_touch_fraction,
    )
    logging.info(
        "[backtest]   market_order_slippage_fraction = %s (backtest)",
        execution_settings.market_order_slippage_fraction,
    )
    logging.info(
        "[backtest]   limit_order_fill_buffer_fraction = %s (backtest)",
        execution_settings.limit_order_fill_buffer_fraction,
    )
    logging.info(
        "[backtest]   realized_loss_memory_ema_span_minutes = %s | gate_enabled=%s gate_cap=%s",
        execution_settings.realized_loss_memory_ema_span_minutes,
        execution_settings.loss_gate_enabled,
        execution_settings.loss_gate_max_drawdown_fraction,
    )


def _get_backtest_coin_override(config, mss, exchange, coin):
    overrides = config.get("coin_overrides", {})
    direct_override = overrides.get(coin)
    market_settings = mss.get(coin, {})
    venue = market_settings.get("exchange") or exchange
    if venue == "combined":
        return {}
    target_symbol = market_settings.get("symbol")
    aliases = {
        key: symbol for _, key, route_venue, symbol in prepared_override_aliases(config, target=coin)
        if route_venue == to_standard_exchange_name(venue) and key not in mss
    }
    if not target_symbol and aliases:
        target_symbol = next(iter(aliases.values()))
    if not target_symbol:
        try:
            target_symbol = coin_to_symbol(coin, venue, verbose=False)
        except (MarketIdentifierExchangeMismatch, UnknownMarketIdentifier):
            return direct_override or {}
    matches = [(coin, direct_override)] if direct_override is not None else []
    for identifier, override in overrides.items():
        if identifier == coin:
            continue
        if identifier in aliases:
            if aliases[identifier] == target_symbol:
                matches.append((identifier, override))
            continue
        if not (
            looks_like_exact_market_identifier(identifier)
            or looks_like_exact_market_identifier(coin)
        ):
            continue
        try:
            override_symbol = coin_to_symbol(identifier, venue, verbose=False)
        except (MarketIdentifierExchangeMismatch, UnknownMarketIdentifier):
            continue
        if override_symbol == target_symbol:
            matches.append((identifier, override))
    if len(matches) > 1:
        first_override = matches[0][1]
        if any(override != first_override for _, override in matches[1:]):
            raise ValueError(
                f"conflicting coin_overrides resolve to {coin!r} on {venue}: "
                f"{sorted(identifier for identifier, _ in matches)}"
            )
        return first_override
    return matches[0][1] if matches else {}


def prep_backtest_args(
    config,
    mss,
    exchange,
    exchange_params=None,
    backtest_params=None,
    execution_settings: BacktestExecutionSettings | None = None,
    *,
    is_runtime_compiled: bool = False,
    metrics_only: bool = False,
):
    from config.hsl import engine
    from config.ew import median_window_days, validate_ew_half_life_days
    from config.policy import effective_minimum_cost_filters
    from config.universe import always_include_matches, approval_allows_coin, require_side_universe_sources

    median_days = median_window_days(config.get("backtest", {}))
    ew_half_life_days = validate_ew_half_life_days(
        config.get("backtest", {}).get("ew_half_life_days")
    )
    engine(config)

    if not is_runtime_compiled:
        config = compile_runtime_config(config, runtime="backtest", record_step=False)
    if execution_settings is None:
        execution_settings = get_backtest_execution_settings(
            config, is_runtime_compiled=True
        )
    strategy_kind = normalize_strategy_kind(get_optional_config_value(config, 'bot.portfolio.strategy_kind'))
    coins = sorted(set(require_config_value(config, f"backtest.coins.{exchange}")))
    prepared_approvals = require_side_universe_sources(config, "approved_coins")
    approved_by_side = {
        pside: set(side_coins)
        for pside, side_coins in effective_backtest_approved_coins_by_side(
            config, prepared_approvals=prepared_approvals
        ).items()
    }
    candle_interval = int(
        config.get("backtest", {}).get("candle_interval_minutes", 1) or 1
    )
    bot_params_list = []
    hsl_coin_policies = {}
    strategy_params_list = []
    bot_params_template = require_config_value(config, "bot")
    strategy_template = get_active_strategy_config(config, strategy_kind=strategy_kind)
    for coin in coins:
        coin_specific_bot_params = {}
        coin_specific_strategy_params = {}
        coin_override = _get_backtest_coin_override(config, mss, exchange, coin)
        coin_override_bot = coin_override.get("bot", {})
        for pside in ["long", "short"]:
            override_side = coin_override_bot.get(pside, {})
            coin_specific_bot_params[pside] = merge_runtime_bot_side(
                bot_params_template[pside],
                strategy_template.get(pside, {}),
                pside=pside,
                override_side=override_side,
                strategy_kind=strategy_kind,
            )
            coin_specific_strategy_params[pside] = build_runtime_strategy_side(
                strategy_template.get(pside, {}),
                strategy_kind=strategy_kind,
                pside=pside,
                override_side=override_side,
            )
            coin_specific_bot_params[pside]["is_forced_active"] = coin_override.get(
                "live", {}
            ).get("modes", {}).get(pside, "") == "normal" or always_include_matches(
                config,
                pside,
                coin,
                exchange=mss.get(coin, {}).get("exchange") or exchange,
                market_symbol=mss.get(coin, {}).get("symbol"),
            )
        coin_key = normalize_backtest_coin(coin)
        for pside in POSITION_SIDES:
            approved_exact = approved_by_side[pside]
            approved = approval_allows_coin(prepared_approvals[pside], coin_key,
                exchange=mss.get(coin, {}).get("exchange") or exchange,
                market_symbol=mss.get(coin, {}).get("symbol"), members=approved_exact)
            if not approved:
                coin_specific_bot_params[pside]["wallet_exposure_limit_ratio"] = 0.0
            elif "wallet_exposure_limit_ratio" not in coin_override_bot.get(pside, {}):
                coin_specific_bot_params[pside]["wallet_exposure_limit_ratio"] = -1.0
            coin_specific_bot_params[pside]["entry_eligible"] = (
                coin_specific_bot_params[pside]["wallet_exposure_limit_ratio"] != 0.0
            )
        hsl_coin_policies[coin] = [
            {
                **deepcopy(bot_params_template[side]["risk"]["hsl"]),
                **deepcopy(coin_override_bot.get(side, {}).get("risk", {}).get("hsl", {})),
            }
            for side in POSITION_SIDES
        ]
        bot_params_list.append(coin_specific_bot_params)
        strategy_params_list.append(coin_specific_strategy_params)
    maker_fee_override_fraction = get_optional_config_value(
        config, "backtest.maker_fee_override_fraction", None
    )
    taker_fee_override_fraction = get_optional_config_value(
        config, "backtest.taker_fee_override_fraction", None
    )
    maker_fee_fraction, maker_fee_fractions_by_coin = _resolve_backtest_fee_fractions(
        coins=coins,
        mss=mss,
        fee_kind="maker",
        override_value=maker_fee_override_fraction,
    )
    taker_fee_fraction, taker_fee_fractions_by_coin = _resolve_backtest_fee_fractions(
        coins=coins,
        mss=mss,
        fee_kind="taker",
        override_value=taker_fee_override_fraction,
    )
    effective_mss = _effective_backtest_market_settings(config, mss, exchange, coins)
    missing_c_mult_warnings: set[tuple[str, str, str]] = set()
    if exchange_params is None:
        exchange_params = [
            {
                "qty_step": _required_float(
                    effective_mss[coin].get("qty_step"),
                    path=f"market settings {coin}.qty_step",
                ),
                "price_step": _required_float(
                    effective_mss[coin].get("price_step"),
                    path=f"market settings {coin}.price_step",
                ),
                "min_qty": _required_float(
                    effective_mss[coin].get("min_qty"),
                    path=f"market settings {coin}.min_qty",
                ),
                "min_cost": _required_float(
                    effective_mss[coin].get("min_cost"),
                    path=f"market settings {coin}.min_cost",
                ),
                "c_mult": _required_backtest_c_mult(
                    effective_mss[coin].get("c_mult"),
                    coin=coin,
                    payload_exchange=exchange,
                    market_settings=effective_mss[coin],
                    warned=missing_c_mult_warnings,
                ),
                "maker_fee_fraction": float(maker_fee_fractions_by_coin[coin]),
                "taker_fee_fraction": float(taker_fee_fractions_by_coin[coin]),
            }
            for coin in coins
        ]
    from config.forager_hysteresis import forager_score_hysteresis, validate_forager_score_hysteresis
    from config.activation import side_activation, validate_side_activation
    activation = side_activation(config)
    hysteresis = forager_score_hysteresis(config)
    age_days = [minimum_coin_age_days(config, side) for side in POSITION_SIDES]
    inception_facts = [inception_timestamp_ms(mss[coin].get("inception_timestamp_ms")) for coin in coins]
    if backtest_params is not None:
        if validate_side_activation(backtest_params.get("side_activation")) != activation:
            raise ValueError("cached side activation differs from the effective config")
        if validate_forager_score_hysteresis(backtest_params.get("forager_score_hysteresis")) != hysteresis:
            raise ValueError("cached Forager hysteresis differs from the effective config")
        if backtest_params.get("minimum_coin_age_days") != age_days or backtest_params.get("inception_timestamps_ms") != inception_facts:
            raise ValueError("cached age admission inputs differ from the effective config or market facts")
        if median_window_days(backtest_params) != median_days:
            raise ValueError("cached median window differs from the effective config")
        if backtest_params.get("ew_half_life_days") != ew_half_life_days:
            raise ValueError("cached EW half-life differs from the effective config")
        supplied_hsl = backtest_params["equity_hard_stop_loss"]
        if supplied_hsl != _resolve_backtest_hsl(config, hsl_coin_policies):
            raise ValueError("cached HSL policies differ from the effective config")
    if backtest_params is None:
        hard_stop_cfg_long = _resolve_backtest_hsl(config, hsl_coin_policies)
        equity_floor_fraction = float(
            get_optional_config_value(config, "backtest.equity_floor_fraction", 0.05)
            or 0.0
        )
        if not (0.0 <= equity_floor_fraction < 1.0):
            raise ValueError(
                "backtest.equity_floor_fraction must satisfy 0.0 <= x < 1.0"
            )
        btc_collateral_target_ratio = float(
            require_config_value(config, "backtest.btc_collateral_target_ratio")
        )
        max_usd_debt_to_wallet_value_ratio = require_config_value(
            config, "backtest.max_usd_debt_to_wallet_value_ratio"
        )
        if max_usd_debt_to_wallet_value_ratio is not None:
            max_usd_debt_to_wallet_value_ratio = float(max_usd_debt_to_wallet_value_ratio)
        backtest_params = {
            "starting_balance": require_config_value(
                config, "backtest.starting_balance"
            ),
            "strategy_kind": strategy_kind,
            "maker_fee_fraction": maker_fee_fraction,
            "taker_fee_fraction": taker_fee_fraction,
            "coins": coins,
            "btc_collateral_target_ratio": btc_collateral_target_ratio,
            "max_usd_debt_to_wallet_value_ratio": max_usd_debt_to_wallet_value_ratio,
            "requested_start_timestamp_ms": 0,
            "first_valid_indices": [],
            "last_valid_indices": [],
            "warmup_minutes": [],
            "trade_start_indices": [],
            "global_warmup_bars": 0,
            "metrics_only": bool(metrics_only),
            "ew_half_life_days": ew_half_life_days,
            "median_window_days": median_days,
            "hsl_detailed_report": require_config_value(
                config, "backtest.hsl_detailed_report"
            ),
            "side_activation": activation,
            "minimum_coin_age_days": age_days,
            "inception_timestamps_ms": inception_facts,
            "filter_by_min_effective_cost": effective_minimum_cost_filters(config),
            "dynamic_wel_by_tradability": bool(
                require_config_value(config, "backtest.dynamic_wel_by_tradability")
            ),
            "hedge_mode": bool(require_config_value(config, 'bot.portfolio.hedge_mode')),
            "loss_gate_enabled": execution_settings.loss_gate_enabled,
            "loss_gate_max_drawdown_fraction": execution_settings.loss_gate_max_drawdown_fraction,
            "realized_loss_memory_ema_span_minutes": execution_settings.realized_loss_memory_ema_span_minutes,
            "equity_hard_stop_loss": hard_stop_cfg_long,
            "market_order_slippage_fraction": execution_settings.market_order_slippage_fraction,
            "limit_order_fill_buffer_fraction": execution_settings.limit_order_fill_buffer_fraction,
            "market_orders_allowed": execution_settings.market_orders_allowed,
            "market_order_near_touch_fraction": execution_settings.market_order_near_touch_fraction,
            "forager_score_hysteresis": hysteresis,
            "equity_floor_fraction": equity_floor_fraction,
        }
    if backtest_params["equity_hard_stop_loss"].get("engine") == "hsl":
        # One authority for HSL policies: the explicit scope config above.
        for pair in bot_params_list:
            for side in POSITION_SIDES:
                for key in list(pair[side]):
                    if key.startswith("hsl_"):
                        del pair[side][key]
    return bot_params_list, strategy_params_list, exchange_params, backtest_params


def decode_core_analysis(analysis):
    """Validate native transport and attach display dates from its actual clocks."""
    from collections.abc import Mapping
    from config.metrics import CORE_METRIC_DEFINITION_VERSION, KNOWN_METRICS

    if not isinstance(analysis, Mapping):
        raise ValueError("Rust core analysis must be a mapping")
    result = dict(analysis)
    metadata = result.get("metric_metadata")
    if (not isinstance(metadata, Mapping)
            or isinstance(metadata.get("definition_version"), bool)
            or metadata.get("definition_version") != CORE_METRIC_DEFINITION_VERSION):
        raise ValueError("Rust core metric definition mismatch; rebuild and re-evaluate")
    tail_censored = metadata.get("peak_recovery_tail_censored")
    if tail_censored is not None and not isinstance(tail_censored, bool):
        raise ValueError("Rust recovery-tail censoring metadata must be boolean or null")
    statuses = result.get("metric_status", {})
    if not isinstance(statuses, Mapping):
        raise ValueError("Rust metric_status must be a mapping")
    support_keys = {"metric_metadata", "metric_status", "liquidated"}
    unknown = set(result) - KNOWN_METRICS - support_keys
    if unknown:
        raise ValueError(f"Unknown native core analysis fields: {sorted(unknown)}")
    if set(statuses) - (set(result) & KNOWN_METRICS):
        raise ValueError("Rust metric statuses refer to absent or unknown quantities")
    for name in set(result) & KNOWN_METRICS:
        value = result[name]
        if value is None:
            status = statuses.get(name)
            if not isinstance(status, Mapping) or status.get("status") not in {
                "positive_infinity", "negative_infinity", "undefined", "invalid"
            }:
                raise ValueError(f"Rust core metric {name!r} has no explicit unavailable/infinite status")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Rust core metric {name!r} has an invalid finite value")
        elif name in statuses:
            raise ValueError(f"Rust core metric {name!r} has conflicting value and status")
    if not isinstance(result.get("liquidated"), bool):
        raise ValueError("Rust core analysis must declare liquidation status")
    for clock, field in (("start_timestamp_ms", "effective_start_date"),
                         ("actual_end_timestamp_ms", "effective_end_date")):
        timestamp = metadata.get(clock)
        if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
            raise ValueError(f"Rust core metadata has an invalid {clock}")
        result[field] = datetime.fromtimestamp(timestamp / 1000, timezone.utc).isoformat().replace("+00:00", "Z")
    return result


def run_backtest(
    hlcvs,
    mss,
    config: dict,
    exchange: str,
    btc_usd_prices,
    timestamps=None,
    *,
    return_payload: bool = False,
):
    """
    Backwards-compatible entry point that builds a payload and executes it immediately.
    """

    logging.info(f"Backtesting {exchange}...")
    sts = utc_ms()
    payload = build_backtest_payload(
        hlcvs,
        mss,
        config,
        exchange,
        btc_usd_prices,
        timestamps,
    )
    log_backtest_execution_settings(payload.execution_settings)
    fills, equities_array, analysis = execute_backtest(payload, config)
    logging.info(f"seconds elapsed for backtest: {(utc_ms() - sts) / 1000:.4f}")
    if return_payload:
        return fills, equities_array, analysis, payload
    return fills, equities_array, analysis


def _create_backtest_output(
    config, exchange, hlcvs, btc, timestamps, mss, results_path
):
    from optimization.evaluation_implementation import (
        evaluation_implementation_identity,
    )
    from optimization.prepared_dataset_identity import materialized_dataset_identity
    from session_artifacts import create_session_dir, date_span, effective_setup_config

    effective = deepcopy(config)
    meta = mss.get("__meta__", {})
    for key in ("start_date", "end_date"):
        if meta.get(f"requested_{key}") is not None:
            effective["backtest"][key] = meta[f"requested_{key}"]
    span, span_metadata = date_span([effective])
    coins = config["backtest"]["coins"][exchange]
    directory, metadata = create_session_dir(
        results_path,
        coins=coins,
        source=exchange,
        span=span,
        setup={
            "version": 1,
            "config": effective_setup_config(effective),
            "data": materialized_dataset_identity(coins, hlcvs, btc, timestamps, mss),
            "implementation": evaluation_implementation_identity(),
        },
        metadata={
            "kind": "backtest",
            "coins": coins,
            "data_source": exchange,
            **span_metadata,
        },
    )
    return directory, metadata


def _finish_backtest_output(directory, metadata):
    from session_artifacts import (
        SESSION_MANIFEST,
        artifact_paths,
        utc_datetime,
        write_json,
    )

    metadata["completed_at"] = utc_datetime()
    metadata["artifacts"] = artifact_paths(directory, directory)
    write_json(directory / SESSION_MANIFEST, metadata)


def post_process(
    config,
    hlcvs,
    fills,
    equities_array,
    btc_usd_prices,
    analysis,
    results_path,
    exchange,
    label=None,
    plot_context: BacktestPlotContext | None = None,
    *,
    output_directory: Path | None = None,
    report_options=None,
    timing_context=None,
):
    from config.hsl import engine

    engine(config)
    from hsl_reporting import hsl_report

    hsl_report = hsl_report(plot_context.hard_stop_plot_data if plot_context else None)
    from backtest_reports import ReportOptions, render_reports
    from backtest_results import ResultStore, write_equity, write_hsl, write_json

    report_options = report_options or ReportOptions()
    post_started = time.perf_counter()
    context = timing_context or {"started": post_started, "stages_seconds": {}}
    stages = dict(context["stages_seconds"])
    disabled_plot_groups = parse_disabled_plot_groups(config.get("disable_plotting"))
    equities_array = np.asarray(equities_array)
    fdf, bal_eq = build_backtest_frames(fills, equities_array)
    stages["frames"] = time.perf_counter() - post_started
    logging.info("[backtest] reporting frames ready in %.3fs", stages["frames"])
    label_prefix = f"[{label}] " if label else ""
    logging.info(
        "%sBacktest metrics\n%s",
        label_prefix,
        format_backtest_metrics(
            analysis,
            config,
            fill_types=fdf["type"].unique() if "type" in fdf else (),
        ),
    )
    results_path = make_get_filepath(
        str(output_directory) + "/"
        if output_directory is not None
        else oj(results_path, f"{ts_to_date(utc_ms())[:19].replace(':', '_')}", "")
    )
    export_started = time.perf_counter()
    json.dump(
        analysis,
        open(f"{results_path}analysis.json", "w"),
        indent=4,
        sort_keys=True,
        allow_nan=False,
    )
    original_config = config.get("_original_backtest_config")
    if original_config is not None:
        dump_config(
            sanitize_prepared_config_for_dump(original_config),
            f"{results_path}config.original.json",
        )
    record = build_result_record(
        sanitize_prepared_config_for_dump(config),
        provenance={"dataset": "dataset.json"},
        metrics=build_standalone_metrics(analysis, exchange),
    )
    dump_config(record, f"{results_path}config.json")
    dump_backtest_dataset_metadata(config, exchange, results_path)
    stages["metadata_export"] = time.perf_counter() - export_started
    export_started = time.perf_counter()
    fdf.to_csv(f"{results_path}fills.csv")
    stages["fills_export"] = time.perf_counter() - export_started
    logging.info("[backtest] exporting exact equity and native HSL trace")
    export_started = time.perf_counter()
    equity_metadata = write_equity(Path(results_path), bal_eq)
    stages["equity_export"] = time.perf_counter() - export_started
    export_started = time.perf_counter()
    hsl_metadata = write_hsl(
        Path(results_path),
        hsl_report,
        trace=(
            plot_context.hard_stop_plot_data.get("hsl_trace")
            if plot_context and plot_context.hard_stop_plot_data
            else None
        ),
    )
    stages["hsl_export"] = time.perf_counter() - export_started
    write_json(
        Path(results_path) / "result.json",
        {
            "schema_version": 1,
            "equity": equity_metadata,
            "hsl": (
                None
                if hsl_metadata is None
                else {"metadata": "hsl_report.json", "trace": hsl_metadata.get("trace")}
            ),
            "fills": "fills.csv",
            "analysis": "analysis.json",
        },
    )
    logging.info("[backtest] facts saved; generating requested reports")
    report_started = time.perf_counter()
    report_status = "failed"
    try:
        rendered = render_reports(
            ResultStore(results_path),
            options=report_options,
            disabled=disabled_plot_groups,
        )
        report_status = rendered["status"]
    finally:
        stages["reports"] = time.perf_counter() - report_started
        total = time.perf_counter() - context["started"]
        write_json(
            Path(results_path) / "timings.json",
            {
                "schema_version": 1,
                "scope": "standalone" if timing_context else "post_process",
                "total_seconds": total,
                "stages_seconds": stages,
                "native_milliseconds": (
                    plot_context.native_profile if plot_context else None
                )
                or {},
                "report_status": report_status,
            },
        )
    logging.info(
        "[backtest] complete in %.3fs | equity export %.3fs | HSL export %.3fs | reports %.3fs | %s",
        total,
        stages["equity_export"],
        stages["hsl_export"],
        stages["reports"],
        results_path,
    )


async def main():
    main_started = time.perf_counter()
    from backtest_reports import add_report_arguments, options_from_args

    import_seconds = _BACKTEST_IMPORT_FINISHED - _BACKTEST_IMPORT_STARTED
    timing_context = {
        "started": main_started - import_seconds,
        "stages_seconds": {
            "startup": import_seconds,
        },
    }
    raw_argv = sys.argv[1:]
    help_all = help_all_requested(raw_argv)
    parser = build_command_parser(
        prog=get_cli_prog("backtest"),
        description="run backtest",
        usage="%(prog)s [config_path] [options]",
        epilog=(
            "Examples:\n"
            "  passivbot backtest configs/examples/default_trailing_martingale_long.json -s XMR -sd 2025 --suite n\n"
            "  passivbot backtest --bot.long.enabled y -e bybit -s BTC,ETH -sd 2024-01 -ed 2024-06\n"
            "\n"
            "Use --help-all to show every config override flag."
        ),
    )
    parser.add_argument(
        "config_path",
        type=str,
        default=None,
        nargs="?",
        help="path to JSON/HJSON config (uses the in-code starter if omitted)",
    )
    add_help_all_argument(
        parser,
        help_all=help_all,
        help_text="Show all backtest override flags, including advanced config overrides.",
    )

    logging_group = parser.add_argument_group("Logging")
    logging_group.add_argument(
        "--log-level",
        dest="log_level",
        default=None,
        help="Logging verbosity (warning, info, debug, trace or 0-3).",
    )
    suite_group = parser.add_argument_group("Suite")
    suite_group.add_argument(
        "--suite",
        nargs="?",
        const="true",
        default=None,
        type=str2bool,
        metavar="y/n",
        help="Enable or disable suite mode (omit to use config's suite_enabled setting).",
    )
    suite_group.add_argument(
        "--scenarios",
        "-sc",
        type=str,
        default=None,
        metavar="LABELS",
        help="Comma-separated list of scenario labels to run (implies --suite y). "
        "Example: --scenarios base,binance_only",
    )
    suite_group.add_argument(
        "--suite-config",
        type=str,
        default=None,
        help="Optional config file providing backtest.suite overrides.",
    )

    runtime_group = parser.add_argument_group("Backtest Runtime")
    add_report_arguments(runtime_group)
    runtime_group.add_argument(
        "--cm-debug",
        nargs="?",
        const=1,
        type=int,
        default=None,
        help=(
            "CandlestickManager debug level (0=off, 1=network only, 2=all). "
            "If passed without value, defaults to 1. Overrides config "
            "backtest.cm_debug_level."
            if help_all
            else argparse.SUPPRESS
        ),
    )
    runtime_group.add_argument(
        "--cm-progress",
        nargs="?",
        const=30.0,
        type=float,
        default=None,
        help=(
            "CandlestickManager INFO progress log interval in seconds (0 disables). "
            "If passed without value, defaults to 30. Overrides config "
            "backtest.cm_progress_log_interval_seconds."
            if help_all
            else argparse.SUPPRESS
        ),
    )
    runtime_group.add_argument(
        "--cm-remote",
        action="store_true",
        help=(
            "Show a per-exchange per-coin remote request progress bar "
            "(updates on every CCXT/archive request)."
            if help_all
            else argparse.SUPPRESS
        ),
    )
    runtime_group.add_argument(
        "--force-refetch-gaps",
        action="store_true",
        help=(
            "Force refetch all known gaps (clears gap cache before downloading). "
            "Useful when you suspect gaps may have been incorrectly marked as persistent."
            if help_all
            else argparse.SUPPRESS
        ),
    )

    group_map = {
        "Coin Selection": parser.add_argument_group("Coin Selection"),
        "Date Range": parser.add_argument_group("Date Range"),
        "Backtest Runtime": runtime_group,
        "Suite": suite_group,
        "Output / Analysis": parser.add_argument_group("Output / Analysis"),
        "Logging": logging_group,
        "Advanced Overrides": parser.add_argument_group("Advanced Overrides"),
    }

    template_config = project_template_config_for_cli(get_template_config(), "backtest")
    if "logging" in template_config and isinstance(template_config["logging"], dict):
        template_config["logging"].pop("level", None)
    allowed_config_keys = add_config_arguments(
        parser,
        template_config,
        command="backtest",
        help_all=help_all,
        group_map=group_map,
    )
    raw_args = _normalize_optional_bool_flag(expand_help_all_argv(raw_argv), "--suite")
    args = parser.parse_args(raw_args)
    cli_log_level = args.log_level
    initial_log_level = resolve_log_level(cli_log_level, None, fallback=1)
    configure_logging(debug=initial_log_level)
    source_config, base_config_path, raw_snapshot = load_input_config(
        args.config_path, allow_result_records=True, use_starter=True,
    )
    update_config_with_args(
        source_config, args, verbose=True, allowed_keys=allowed_config_keys
    )
    # External suite patches share the raw base's schema contract. Load and
    # gate them before preparation upgrades that schema and erases provenance.
    suite_override = None
    if args.suite_config:
        logging.info("loading suite config %s", args.suite_config)
        suite_override = load_suite_override_config(
            args.suite_config,
            source_config=source_config,
            base_config_path=base_config_path,
        )
    config = prepare_config(
        source_config,
        base_config_path=base_config_path,
        verbose=False,
        log_config_transforms=True,
        raw_snapshot=raw_snapshot,
    )
    report_options = options_from_args(args)
    from config.hsl import require_runtime_support

    require_runtime_support(config, supported_modes=("coin", "position_side", "portfolio"))
    config_logging_value = get_optional_config_value(config, "logging.level", None)
    effective_log_level = resolve_log_level(
        cli_log_level, config_logging_value, fallback=1
    )
    if effective_log_level != initial_log_level:
        configure_logging(debug=effective_log_level)
    logging_section = config.get("logging")
    if not isinstance(logging_section, dict):
        logging_section = {}
    config["logging"] = logging_section
    logging_section["level"] = effective_log_level

    if args.cm_debug is not None:
        config.setdefault("backtest", {})
        config["backtest"]["cm_debug_level"] = int(args.cm_debug)
    if args.cm_progress is not None:
        config.setdefault("backtest", {})
        config["backtest"]["cm_progress_log_interval_seconds"] = float(args.cm_progress)
    if bool(getattr(args, "cm_remote", False)):
        config.setdefault("backtest", {})
        config["backtest"]["cm_remote_fetch_bar"] = True
    backtest_exchanges = require_config_value(config, "backtest.exchanges")
    config = parse_overrides(config, verbose=True)

    suite_cfg = extract_suite_config(config, suite_override)

    # Handle --scenarios filter (implies --suite y)
    scenario_filter = getattr(args, "scenarios", None)
    if scenario_filter:
        labels = [
            label.strip() for label in scenario_filter.split(",") if label.strip()
        ]
        suite_cfg["scenarios"] = filter_scenarios_by_label(
            suite_cfg.get("scenarios", []), labels
        )
        suite_cfg["enabled"] = True  # --scenarios implies suite mode
        logging.info("Filtered to %d scenario(s): %s", len(labels), ", ".join(labels))

    # --suite CLI arg overrides config (applied after --scenarios so explicit --suite n wins)
    if args.suite is not None:
        recursive_config_update(
            config, "backtest.suite_enabled", bool(args.suite), verbose=True
        )
        suite_cfg["enabled"] = bool(args.suite)

    if suite_cfg.get("enabled"):
        logging.info(
            "Running backtest suite (%d scenarios)...",
            len(suite_cfg.get("scenarios", [])),
        )
        summary = await run_backtest_suite_async(
            config,
            suite_cfg,
            report_options=report_options,
        )
        logging.info(
            "Suite %s completed | scenarios=%d | output=%s",
            summary.suite_id,
            len(summary.scenarios),
            summary.output_dir,
        )
        return

    from simulation_validation import validate_simulation_config

    validate_simulation_config(config)
    preparation_started = time.perf_counter()
    timing_context["stages_seconds"]["configuration"] = (
        preparation_started - main_started
    )
    for ex in backtest_exchanges:
        await load_markets(ex, offline=config["backtest"].get("offline", False))
    await format_approved_ignored_coins(
        config, backtest_exchanges, prefer_backtest_coin_source_keys=True
    )
    validate_simulation_config(config, resolved=True)
    config["backtest"]["cache_dir"] = {}
    config["backtest"]["coins"] = {}
    if get_optional_config_value(config, "backtest.hlcvs_data_dir"):
        config["_original_backtest_config"] = deepcopy(config)
    force_refetch_gaps = getattr(args, "force_refetch_gaps", False)

    # New behavior: derive data strategy from exchange count
    # - Single exchange = use that exchange's data only
    # - Multiple exchanges = best-per-coin combination (combined)
    use_combined = len(backtest_exchanges) > 1

    if use_combined:
        exchange = "combined"
        coins, hlcvs, mss, results_path, cache_dir, btc_usd_prices, timestamps = (
            await prepare_hlcvs_mss(
                config, exchange, force_refetch_gaps=force_refetch_gaps
            )
        )
        try:
            exchange_preference = defaultdict(list)
            for coin in coins:
                exchange_preference[mss[coin]["exchange"]].append(coin)
            for ex in exchange_preference:
                logging.info(f"chose {ex} for {','.join(exchange_preference[ex])}")
            config["backtest"]["coins"][exchange] = coins
            config["backtest"]["cache_dir"][exchange] = str(cache_dir) if cache_dir is not None else None
            raise_if_backtest_cancel_requested("backtest execution")

            timing_context["stages_seconds"]["preparation"] = time.perf_counter() - preparation_started
            stage_started = time.perf_counter()
            output_directory, output_metadata = _create_backtest_output(
                config,
                exchange,
                hlcvs,
                btc_usd_prices,
                timestamps,
                mss,
                results_path,
            )
            timing_context["stages_seconds"]["identity"] = time.perf_counter() - stage_started
            stage_started = time.perf_counter()
            fills, equities_array, analysis, payload = run_backtest(
                hlcvs,
                mss,
                config,
                exchange,
                btc_usd_prices,
                timestamps,
                return_payload=True,
            )
            timing_context["stages_seconds"]["backtest"] = time.perf_counter() - stage_started
            post_process(
                config,
                hlcvs,
                fills,
                equities_array,
                btc_usd_prices,
                analysis,
                results_path,
                exchange,
                plot_context=BacktestPlotContext.from_payload(payload),
                output_directory=output_directory,
                report_options=report_options,
                timing_context=timing_context,
            )
            _finish_backtest_output(output_directory, output_metadata)
        finally:
            release_materialized_payload(hlcvs)
    else:
        # Single exchange mode
        configs = {exchange: deepcopy(config) for exchange in backtest_exchanges}
        tasks = {}
        for exchange in backtest_exchanges:
            tasks[exchange] = asyncio.create_task(
                prepare_hlcvs_mss(
                    configs[exchange], exchange, force_refetch_gaps=force_refetch_gaps
                )
            )
        for exchange in tasks:
            coins, hlcvs, mss, results_path, cache_dir, btc_usd_prices, timestamps = (
                await tasks[exchange]
            )
            try:
                configs[exchange]["backtest"]["coins"][exchange] = coins
                configs[exchange]["backtest"]["cache_dir"][exchange] = str(cache_dir) if cache_dir is not None else None
                raise_if_backtest_cancel_requested("backtest execution")
                timing_context["stages_seconds"]["preparation"] = time.perf_counter() - preparation_started
                stage_started = time.perf_counter()
                output_directory, output_metadata = _create_backtest_output(
                    configs[exchange],
                    exchange,
                    hlcvs,
                    btc_usd_prices,
                    timestamps,
                    mss,
                    results_path,
                )
                timing_context["stages_seconds"]["identity"] = (
                    time.perf_counter() - stage_started
                )
                stage_started = time.perf_counter()
                fills, equities_array, analysis, payload = run_backtest(
                    hlcvs,
                    mss,
                    configs[exchange],
                    exchange,
                    btc_usd_prices,
                    timestamps,
                    return_payload=True,
                )
                timing_context["stages_seconds"]["backtest"] = (
                    time.perf_counter() - stage_started
                )
                post_process(
                    configs[exchange],
                    hlcvs,
                    fills,
                    equities_array,
                    btc_usd_prices,
                    analysis,
                    results_path,
                    exchange,
                    plot_context=BacktestPlotContext.from_payload(payload),
                    output_directory=output_directory,
                    report_options=report_options,
                    timing_context=timing_context,
                )
                _finish_backtest_output(output_directory, output_metadata)
            finally:
                release_materialized_payload(hlcvs)


_BACKTEST_IMPORT_FINISHED = time.perf_counter()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except SimulationConfigError as exc:
        from simulation_validation import simulation_config_error_message

        print(
            simulation_config_error_message(exc, get_cli_prog("backtest")),
            file=sys.stderr,
        )
        sys.exit(2)
    except ValueError as exc:
        logging.error("Backtest failed: %s", exc, exc_info=True)
        sys.exit(1)
